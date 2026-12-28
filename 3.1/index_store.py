"""File x Run hybrid index cache with atomic persistence and manifest verification."""

from __future__ import annotations

import collections, contextlib, hashlib, json, os, shutil, stat, tempfile, threading, time, uuid
from dataclasses import asdict, dataclass
from pathlib import Path
import numpy as np

_HEAD_TAIL_BYTES = 1024 * 1024
_STALE_TMP_AGE_S = 3600.0
_NPY_FIELDS = (
    'sampled_times', 'track_tids', 'proto_matrix', 'proto_offsets', 'feature_matrix',
    'point_offsets', 'point_fidx', 'point_times', 'point_boxes', 'point_dims', 'point_flags',
    'sample_offsets', 'sample_fidx', 'sample_times', 'sample_quals', 'sample_confs',
    'sample_flags', 'sample_orders', 'sample_vecs',
)


class IndexCancelledError(Exception):
    """Raised when an index build is interrupted via cancel_event."""


class KeyedLocks:
    """Reference-counted per-key reentrant lock manager for singleflight execution."""

    def __init__(self) -> None:
        self._guard = threading.Lock()
        self._locks: dict[object, list[object]] = {}

    @contextlib.contextmanager
    def acquire(self, key: object):
        with self._guard:
            entry = self._locks.setdefault(key, [threading.RLock(), 0])
            entry[1] = int(entry[1]) + 1
        try:
            with entry[0]:  # type: ignore[union-attr]
                yield
        finally:
            with self._guard:
                entry[1] = int(entry[1]) - 1
                if entry[1] == 0 and self._locks.get(key) is entry:
                    self._locks.pop(key, None)

    def __call__(self, key: object):
        return self.acquire(key)

    def __getitem__(self, key: object):
        return self.acquire(key)


@dataclass(frozen=True)
class MediaFingerprint:
    """Immutable identity of a local media file for TOCTOU-safe cache validation."""

    realpath: str
    size: int
    mtime_ns: int
    ino: int
    head_tail_sha256: str

    def to_dict(self) -> dict[str, object]:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict[str, object]) -> MediaFingerprint:
        return cls(str(d['realpath']), int(d['size']), int(d['mtime_ns']), int(d['ino']), str(d['head_tail_sha256']))  # type: ignore[arg-type]


def compute_media_fingerprint(source: str | Path) -> MediaFingerprint | None:
    """Return a validated fingerprint for real non-ephemeral files, or None to bypass cache."""
    try:
        real = os.path.realpath(str(source))
        if 'ephemeral_rtsp' in Path(real).parts:
            return None
        st = os.stat(real)
        if not stat.S_ISREG(st.st_mode) or st.st_size <= 0:
            return None
        hasher = hashlib.sha256()
        with open(real, 'rb') as fh:
            hasher.update(fh.read(_HEAD_TAIL_BYTES))
            if st.st_size > _HEAD_TAIL_BYTES:
                fh.seek(max(_HEAD_TAIL_BYTES, st.st_size - _HEAD_TAIL_BYTES))
                hasher.update(fh.read(_HEAD_TAIL_BYTES))
        st2 = os.stat(real)
        if (st2.st_size, st2.st_mtime_ns, st2.st_ino) != (st.st_size, st.st_mtime_ns, st.st_ino):
            return None
        return MediaFingerprint(real, int(st.st_size), int(st.st_mtime_ns), int(st.st_ino), hasher.hexdigest())
    except (OSError, TypeError, ValueError):
        return None


@dataclass
class IndexRun:
    """Query-independent Pass 1-5 index run over [run_start, min(EOF, req_end)]."""

    run_start: float; req_end: float; eof: bool; total_grabbed: int
    sampled_times: np.ndarray; track_tids: np.ndarray
    proto_matrix: np.ndarray; proto_offsets: np.ndarray; feature_matrix: np.ndarray
    point_offsets: np.ndarray; point_fidx: np.ndarray; point_times: np.ndarray
    point_boxes: np.ndarray; point_dims: np.ndarray; point_flags: np.ndarray
    sample_offsets: np.ndarray; sample_fidx: np.ndarray; sample_times: np.ndarray
    sample_quals: np.ndarray; sample_confs: np.ndarray; sample_flags: np.ndarray
    sample_orders: np.ndarray; sample_vecs: np.ndarray; sample_jpegs: tuple[str, ...]

    @classmethod
    def empty(cls, run_start: float, req_end: float, eof: bool, total_grabbed: int,
              sampled_times: np.ndarray, dim: int = 512) -> IndexRun:
        z_i32, z_f64, z_u8 = np.zeros((0,), np.int32), np.zeros((0,), np.float64), np.zeros((0,), np.uint8)
        z_off, z_vec = np.zeros((1,), np.int64), np.zeros((0, dim), np.float32)
        return cls(
            run_start=run_start, req_end=req_end, eof=eof, total_grabbed=total_grabbed,
            sampled_times=sampled_times, track_tids=z_i32, proto_matrix=z_vec,
            proto_offsets=np.zeros((0,), np.int64), feature_matrix=z_vec.copy(),
            point_offsets=z_off, point_fidx=z_i32.copy(), point_times=z_f64,
            point_boxes=np.zeros((0, 4), np.float32), point_dims=np.zeros((0, 2), np.int32),
            point_flags=z_u8, sample_offsets=z_off.copy(), sample_fidx=z_i32.copy(),
            sample_times=z_f64.copy(), sample_quals=z_f64.copy(), sample_confs=z_f64.copy(),
            sample_flags=z_u8.copy(), sample_orders=z_i32.copy(), sample_vecs=z_vec.copy(),
            sample_jpegs=(),
        )

    def covers(self, start: float, end: float, eps: float = 1e-3) -> bool:
        return self.run_start <= start + eps and (self.eof or self.req_end >= end - eps)

    def dominates(self, other: IndexRun, eps: float = 1e-3) -> bool:
        return self.run_start <= other.run_start + eps and (
            self.eof or (not other.eof and self.req_end >= other.req_end - eps)
        )


def _sha256_file(path: Path) -> tuple[int, str]:
    h, total = hashlib.sha256(), 0
    with path.open('rb') as fh:
        while chunk := fh.read(1024 * 1024):
            h.update(chunk)
            total += len(chunk)
    return total, h.hexdigest()


def _fsync_file(path: Path) -> None:
    with contextlib.suppress(OSError):
        with path.open('rb') as fh:
            os.fsync(fh.fileno())


class IndexStore:
    """Thread-safe in-memory LRU + optional atomic on-disk store of IndexRun entries."""

    def __init__(self, index_dir: str | Path | None = None, *,
                 max_mem_runs: int = 32, max_disk_bytes: int = 2 * 1024 ** 3) -> None:
        self.index_dir = Path(index_dir) if index_dir is not None else None
        self.max_mem_runs = max(1, int(max_mem_runs))
        self.max_disk_bytes = max(1024 * 1024, int(max_disk_bytes))
        self._lock = threading.Lock()
        self._key_locks = KeyedLocks()
        self._mem: collections.OrderedDict[tuple[MediaFingerprint, str], list[IndexRun]] = collections.OrderedDict()

    def _purge_stale_fp_locked(self, fp: MediaFingerprint) -> None:
        for k in [k for k in self._mem if k[0].realpath == fp.realpath and k[0] != fp]:
            self._mem.pop(k, None)

    def _find_mem(self, fp: MediaFingerprint, pipeline_version: str, start: float, end: float) -> IndexRun | None:
        key = (fp, pipeline_version)
        with self._lock:
            self._purge_stale_fp_locked(fp)
            for run in self._mem.get(key, ()):
                if run.covers(start, end):
                    self._mem.move_to_end(key)
                    return run
        return None

    def _put_mem(self, fp: MediaFingerprint, pipeline_version: str, new_run: IndexRun) -> None:
        key = (fp, pipeline_version)
        with self._lock:
            self._purge_stale_fp_locked(fp)
            kept = [r for r in self._mem.get(key, ()) if not new_run.dominates(r)]
            kept.append(new_run)
            kept.sort(key=lambda r: r.run_start)
            self._mem[key] = kept
            self._mem.move_to_end(key)
            while sum(len(v) for v in self._mem.values()) > self.max_mem_runs and self._mem:
                self._mem.popitem(last=False)

    @staticmethod
    def _media_prefix(realpath: str, pipeline_version: str) -> str:
        return f"run_{hashlib.sha256(f'{realpath}\0{pipeline_version}'.encode('utf-8')).hexdigest()[:24]}_"

    def _load_disk_run(self, run_dir: Path, fp: MediaFingerprint, pipeline_version: str) -> IndexRun | None:
        meta_path = run_dir / 'meta.json'
        try:
            meta = json.loads(meta_path.read_text(encoding='utf-8'))
            if meta.get('pipeline_version') != pipeline_version:
                return None
            if MediaFingerprint.from_dict(meta['fingerprint']) != fp:
                shutil.rmtree(run_dir, ignore_errors=True)
                return None
            manifest = meta['manifest']
            if not isinstance(manifest, dict):
                raise ValueError('invalid manifest')
            for fname, spec in manifest.items():
                fpath = run_dir / fname
                if not fpath.is_file() or fpath.is_symlink():
                    raise ValueError(f'missing {fname}')
                sz, sha = _sha256_file(fpath)
                if sz != int(spec['size']) or sha != str(spec['sha256']):
                    raise ValueError(f'corrupt {fname}')
            arrays = {f: np.ascontiguousarray(np.load(run_dir / f'{f}.npy', allow_pickle=False)) for f in _NPY_FIELDS}
            jpegs = tuple(str(x) for x in json.loads((run_dir / 'samples.json').read_text(encoding='utf-8')))
            with contextlib.suppress(OSError):
                os.utime(meta_path, None)
            return IndexRun(
                run_start=float(meta['run_start']), req_end=float(meta['req_end']),
                eof=bool(meta['eof']), total_grabbed=int(meta['total_grabbed']),
                sample_jpegs=jpegs, **arrays,
            )
        except Exception:
            shutil.rmtree(run_dir, ignore_errors=True)
            return None

    def _find_disk(self, fp: MediaFingerprint, pipeline_version: str, start: float, end: float) -> IndexRun | None:
        if self.index_dir is None or not self.index_dir.is_dir():
            return None
        prefix = self._media_prefix(fp.realpath, pipeline_version)
        for run_dir in sorted(p for p in self.index_dir.iterdir() if p.is_dir() and p.name.startswith(prefix)):
            run = self._load_disk_run(run_dir, fp, pipeline_version)
            if run is not None and run.covers(start, end):
                self._put_mem(fp, pipeline_version, run)
                return run
        return None

    def _save_disk(self, fp: MediaFingerprint, pipeline_version: str, run: IndexRun) -> None:
        if self.index_dir is None:
            return
        self.index_dir.mkdir(parents=True, exist_ok=True)
        prefix = self._media_prefix(fp.realpath, pipeline_version)
        existing_dirs = [p for p in self.index_dir.iterdir() if p.is_dir() and p.name.startswith(prefix)]
        tmp_dir = Path(tempfile.mkdtemp(prefix='.tmp_run_', dir=self.index_dir))
        try:
            manifest: dict[str, dict[str, object]] = {}
            for field_name in _NPY_FIELDS:
                fpath = tmp_dir / f'{field_name}.npy'
                np.save(fpath, np.ascontiguousarray(getattr(run, field_name)), allow_pickle=False)
                _fsync_file(fpath)
                sz, sha = _sha256_file(fpath)
                manifest[fpath.name] = {'size': sz, 'sha256': sha}

            samples_path = tmp_dir / 'samples.json'
            samples_path.write_text(json.dumps(list(run.sample_jpegs), ensure_ascii=True), encoding='utf-8')
            _fsync_file(samples_path)
            sz, sha = _sha256_file(samples_path)
            manifest[samples_path.name] = {'size': sz, 'sha256': sha}

            meta = {
                'format': 'tracking31-run-v1', 'pipeline_version': pipeline_version,
                'fingerprint': fp.to_dict(), 'run_start': run.run_start, 'req_end': run.req_end,
                'eof': run.eof, 'total_grabbed': run.total_grabbed, 'manifest': manifest,
            }
            meta_path = tmp_dir / 'meta.json'
            meta_path.write_text(json.dumps(meta, ensure_ascii=False, sort_keys=True), encoding='utf-8')
            _fsync_file(meta_path)
            final_dir = self.index_dir / f'{prefix}{int(round(run.run_start * 1000)):010d}_{uuid.uuid4().hex[:8]}'
            os.replace(tmp_dir, final_dir)
        finally:
            if tmp_dir.exists():
                shutil.rmtree(tmp_dir, ignore_errors=True)

        for old_dir in existing_dirs:
            old_run = self._load_disk_run(old_dir, fp, pipeline_version)
            if old_run is None or run.dominates(old_run):
                shutil.rmtree(old_dir, ignore_errors=True)
        self.gc()

    def get_or_build(self, source: str | Path, start: float, end: float,
                     pipeline_version: str, build_fn, *, cancel_event=None) -> tuple[IndexRun | None, bool] | None:
        """Return (IndexRun, hit_cache) for real files, or None when cache must be bypassed."""
        fp = compute_media_fingerprint(source)
        if fp is None:
            return None
        if (cached := self._find_mem(fp, pipeline_version, start, end) or self._find_disk(fp, pipeline_version, start, end)) is not None:
            return cached, True

        with self._key_locks.acquire((fp.realpath, pipeline_version)):
            if cancel_event is not None and cancel_event.is_set():
                raise IndexCancelledError('扫描已取消')
            fp_now = compute_media_fingerprint(source)
            if fp_now is None:
                return None
            if (cached := self._find_mem(fp_now, pipeline_version, start, end) or self._find_disk(fp_now, pipeline_version, start, end)) is not None:
                return cached, True
            run = build_fn()
            if cancel_event is not None and cancel_event.is_set():
                raise IndexCancelledError('扫描已取消')
            if run is None:
                return None, False
            if compute_media_fingerprint(source) == fp_now and (cancel_event is None or not cancel_event.is_set()):
                self._put_mem(fp_now, pipeline_version, run)
                self._save_disk(fp_now, pipeline_version, run)
            return run, False

    def invalidate_media(self, source: str | Path) -> None:
        real = os.path.realpath(str(source))
        stem = Path(real).stem
        with self._lock:
            for k in [k for k in self._mem if k[0].realpath == real or (len(stem) == 32 and stem in k[0].realpath)]:
                self._mem.pop(k, None)
        if self.index_dir is None or not self.index_dir.is_dir():
            return
        for entry in list(self.index_dir.iterdir()):
            if entry.is_dir() and not entry.name.startswith('.tmp_run_'):
                with contextlib.suppress(Exception):
                    rec = str((json.loads((entry / 'meta.json').read_text(encoding='utf-8')).get('fingerprint') or {}).get('realpath') or '')
                    if rec == real or (len(stem) == 32 and stem in rec):
                        shutil.rmtree(entry, ignore_errors=True)

    def gc(self) -> None:
        if self.index_dir is None or not self.index_dir.is_dir():
            return
        now, total_bytes, live_entries = time.time(), 0, []
        for entry in list(self.index_dir.iterdir()):
            if not entry.is_dir():
                continue
            if entry.name.startswith('.tmp_run_'):
                with contextlib.suppress(OSError):
                    if now - entry.stat().st_mtime > _STALE_TMP_AGE_S:
                        shutil.rmtree(entry, ignore_errors=True)
                continue
            meta_path = entry / 'meta.json'
            try:
                fp_d = json.loads(meta_path.read_text(encoding='utf-8'))['fingerprint']
                st = os.stat(str(fp_d['realpath']))
                if not stat.S_ISREG(st.st_mode) or (st.st_size, st.st_mtime_ns, st.st_ino) != (
                    int(fp_d['size']), int(fp_d['mtime_ns']), int(fp_d['ino'])
                ):
                    shutil.rmtree(entry, ignore_errors=True)
                    continue
                dir_bytes = sum(p.stat().st_size for p in entry.iterdir() if p.is_file())
                live_entries.append((meta_path.stat().st_mtime_ns, dir_bytes, entry))
                total_bytes += dir_bytes
            except Exception:
                shutil.rmtree(entry, ignore_errors=True)

        for _, dir_bytes, entry in sorted(live_entries, key=lambda it: it[0]):
            if total_bytes <= self.max_disk_bytes:
                break
            shutil.rmtree(entry, ignore_errors=True)
            total_bytes -= dir_bytes
