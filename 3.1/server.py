import argparse, base64, collections, contextlib, copy, hashlib, inspect, io, ipaddress
import json, math, mimetypes, re, shutil, struct, sys, threading, time, uuid, warnings
from datetime import datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

ROOT = Path(__file__).resolve().parent
for _p in (str(ROOT.parent / '4.0' / 'app'), str(ROOT.parent / '3.0' / 'app')):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import cv2, numpy as np
from PIL import Image
_PIL_IMAGE_OPEN = Image.open
from search import TIME_EPS, follow, merge_clips, timeline
from tracking_core import (
    RERANK_FEEDBACK, RERANK_NONE, VALID_RERANK_MODES,
    rerank_with_feedback, select_feedback_observations,
)
from vision import Vision, probe_media, record

MAX_JSON_BYTES, MAX_UPLOAD_BYTES, MAX_IMAGE_PIXELS = 12_000_000, 512 * 1024 * 1024, 25_000_000
MAX_FINISHED_JOBS, MAX_DURATION_CACHE = 20, 512
REQUEST_TIMEOUT_S, MAX_JOB_WALL_S = 30.0, 1800.0
ORPHAN_UPLOAD_TTL_S, STALE_TMP_TTL_S = 24 * 3600.0, 3600.0
MIN_THRESHOLD, MAX_THRESHOLD = 0.05, 0.99
DERIVED_CAMERA_FIELDS = ('media_duration_s', 'source_kind')
STANDARD_CAMERA_FIELDS = frozenset({'name', 'floor', 'recorded_at', 'offset', 'duration', 'neighbors', 'media', 'stream'})
_LOCAL_HOSTS = frozenset({'localhost', '127.0.0.1', '::1'})
_UPLOAD_MIMES = frozenset({'', 'application/octet-stream', 'multipart/form-data', 'video/mp4'})
_VALID_ENTRY_MODES = frozenset({'photo', 'camera', 'video_crop'})
_DISCONNECT_ERRORS = (BrokenPipeError, ConnectionResetError, ConnectionAbortedError)
_RTSP_ALLOWED_NETS = tuple(ipaddress.ip_network(c) for c in (
    '127.0.0.0/8', '::1/128', '192.168.0.0/16', '10.0.0.0/8', '172.16.0.0/12',
))
_RANGE_RE = re.compile(r'bytes=(\d+)-(\d*)')


class KeyedLocks:
    def __init__(self):
        self._guard, self._locks = threading.Lock(), {}

    @contextlib.contextmanager
    def acquire(self, key):
        with self._guard:
            entry = self._locks.setdefault(key, [threading.Lock(), 0])
            entry[1] += 1
        try:
            with entry[0]:
                yield
        finally:
            with self._guard:
                entry[1] -= 1
                if entry[1] == 0 and self._locks.get(key) is entry:
                    self._locks.pop(key, None)


class ApiError(Exception):
    def __init__(self, status, code, message, field=None, headers=None, **extra):
        super().__init__(message)
        self.status, self.code, self.message, self.field = status, code, message, field
        self.headers, self.extra = (dict(headers) if headers else None), extra

    def to_dict(self):
        return {'code': self.code, 'error': self.message, **({'field': self.field} if self.field else {}), **self.extra}


def _is_finite_number(v):
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)
def _clean_str(v):
    return v.strip() if isinstance(v, str) else ''
def _require_str(data, field, msg):
    if not isinstance(val := data.get(field), str) or not val:
        raise ApiError(400, 'INVALID_INPUT', msg, field=field)
    return val
def _cameras_etag(raw):
    return f'"{hashlib.sha256(json.dumps(raw, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode()).hexdigest()[:32]}"'
def _if_match_satisfied(header_val, current_etag):
    if header_val is None:
        return True
    text, bare = header_val.strip(), current_etag.strip('"')
    return bool(text) and (text == '*' or any((t := p.strip()) and not t.startswith('W/') and t in (current_etag, bare) for p in text.split(',')))
def _resolve_camera_origin(cam, legacy_origin):
    return float(cam['recorded_at']) if _is_finite_number(cam.get('recorded_at')) else float(legacy_origin) + (float(cam['offset']) if _is_finite_number(cam.get('offset')) else 0.0)
def _has_dual_source(cam):
    return bool(_clean_str(cam.get('stream')) and _clean_str(cam.get('media')))
def _extract_local_host(host_header):
    raw = _clean_str(host_header)
    if not raw or any(ch in raw for ch in '/\\?#@ \t\r\n'):
        return None
    if raw == '::1':
        return '::1'
    try:
        parsed = urlsplit(f'//{raw}')
        _ = parsed.port
        return (parsed.hostname or '').lower() or None
    except ValueError:
        return None

def _validate_rtsp_url(stream_clean):
    bad = ApiError(422, 'INVALID_INPUT', '仅支持本机或局域网私网的无账号密码 rtsp:// 地址', field='stream')
    if not stream_clean or stream_clean.startswith('-') or any(ord(c) <= 0x20 or ord(c) == 0x7F for c in stream_clean):
        raise bad
    try:
        url = urlsplit(stream_clean)
        port = url.port
        if (url.scheme.lower() != 'rtsp' or not url.hostname or url.username is not None
                or url.password is not None or '@' in url.netloc or (port is not None and not (1 <= port <= 65535))):
            raise bad
        if (host := url.hostname.lower()) == 'localhost':
            return
        ip = ipaddress.ip_address(host)
    except ValueError as exc:
        raise bad from exc
    ip = getattr(ip, 'ipv4_mapped', None) or ip
    if not any(ip in net for net in _RTSP_ALLOWED_NETS):
        raise bad

def _parse_number(value, field, message):
    try:
        if isinstance(value, bool) or not isinstance(value, (int, float, str)):
            raise ValueError
        num = float(value.strip()) if isinstance(value, str) else float(value)
        if not math.isfinite(num):
            raise ValueError
        return num
    except ValueError as exc:
        raise ApiError(400, 'INVALID_INPUT', message, field=field) from exc

_JPEG_SOF_MARKERS = frozenset({
    0xC0, 0xC1, 0xC2, 0xC3, 0xC5, 0xC6, 0xC7,
    0xC9, 0xCA, 0xCB, 0xCD, 0xCE, 0xCF,
})


def _unpatched_pil_open():
    # ultralytics patches PIL.Image.open to run check_requirements("pi-heif") on any open error.
    if getattr(_PIL_IMAGE_OPEN, '__module__', None) == 'PIL.Image':
        return _PIL_IMAGE_OPEN
    patches = sys.modules.get('ultralytics.utils.patches')
    orig = getattr(patches, '_image_open', None) if patches is not None else None
    if callable(orig) and getattr(orig, '__module__', None) == 'PIL.Image':
        return orig
    return _PIL_IMAGE_OPEN


def _probe_image_header_size(raw):
    n = len(raw)
    if n >= 24 and raw[:8] == b'\x89PNG\r\n\x1a\n' and raw[8:16] == b'\x00\x00\x00\x0dIHDR':
        return struct.unpack_from('>II', raw, 16)
    if n >= 10 and raw[:6] in (b'GIF87a', b'GIF89a'):
        return struct.unpack_from('<HH', raw, 6)
    if n >= 22 and raw[:2] == b'BM':
        dib_size = struct.unpack_from('<I', raw, 14)[0]
        if dib_size == 12:
            return struct.unpack_from('<HH', raw, 18)
        if dib_size >= 40 and n >= 26:
            w, h = struct.unpack_from('<ii', raw, 18)
            return w, abs(h)
        return None
    if n >= 16 and raw[:4] == b'RIFF' and raw[8:12] == b'WEBP':
        chunk = raw[12:16]
        if chunk == b'VP8 ' and n >= 30 and raw[23:26] == b'\x9d\x01\x2a':
            w, h = struct.unpack_from('<HH', raw, 26)
            return w & 0x3FFF, h & 0x3FFF
        if chunk == b'VP8L' and n >= 25 and raw[20] == 0x2F:
            bits = struct.unpack_from('<I', raw, 21)[0]
            return (bits & 0x3FFF) + 1, ((bits >> 14) & 0x3FFF) + 1
        if chunk == b'VP8X' and n >= 30:
            return 1 + int.from_bytes(raw[24:27], 'little'), 1 + int.from_bytes(raw[27:30], 'little')
        return None
    if n >= 4 and raw[:2] == b'\xff\xd8':
        i = 2
        while i < n:
            if raw[i] != 0xFF:
                return None
            while i < n and raw[i] == 0xFF:
                i += 1
            if i >= n:
                return None
            marker = raw[i]
            i += 1
            if marker in (0x01, 0xD8) or 0xD0 <= marker <= 0xD7:
                continue
            if marker in (0x00, 0xD9, 0xDA) or i + 2 > n:
                return None
            seg_len = struct.unpack_from('>H', raw, i)[0]
            if seg_len < 2 or i + seg_len > n:
                return None
            if marker in _JPEG_SOF_MARKERS:
                if seg_len < 7:
                    return None
                h, w = struct.unpack_from('>HH', raw, i + 3)
                return w, h
            i += seg_len
    return None


def _decode_image_data_url(data_url):
    bad = lambda msg: ApiError(422, 'INVALID_IMAGE', msg, field='image')
    if not isinstance(data_url, str) or ',' not in data_url:
        raise bad('请提供有效的目标参考图像')
    header, encoded = data_url.split(',', 1)
    if not header.lower().startswith('data:image/') or ';base64' not in header.lower():
        raise bad('参考图像必须为 Base64 Data URL 格式')
    try:
        raw = base64.b64decode(encoded, validate=True)
    except Exception as exc:
        raise bad('目标图像编码无效') from exc
    if not raw:
        raise bad('目标图像为空')
    # Pure-Python header check rejects common oversized images before Pillow or cv2.imdecode.
    header_size = _probe_image_header_size(raw)
    if header_size is not None:
        hw, hh = header_size
        if hw < 4 or hh < 4:
            raise bad('目标图像尺寸不符合要求')
        if hw * hh > MAX_IMAGE_PIXELS:
            raise bad('目标图像像素尺寸超出安全上限')
    # Bypass ultralytics' PIL.Image.open monkeypatch so errors never trigger pip install pi-heif.
    pil_open = _unpatched_pil_open()
    try:
        with warnings.catch_warnings():
            warnings.simplefilter('error', Image.DecompressionBombWarning)
            with pil_open(io.BytesIO(raw)) as im:
                pw, ph = im.size
    except (Image.DecompressionBombError, Image.DecompressionBombWarning) as exc:
        raise bad('目标图像像素尺寸超出安全上限') from exc
    except Exception as exc:
        raise bad('无法解码目标图像') from exc
    if pw < 4 or ph < 4 or pw * ph > MAX_IMAGE_PIXELS:
        raise bad('目标图像尺寸不符合要求')
    frame = cv2.imdecode(np.frombuffer(raw, dtype=np.uint8), cv2.IMREAD_COLOR)
    if frame is None or frame.ndim != 3:
        raise bad('无法解码目标图像')
    if min(frame.shape[:2]) < 4 or frame.shape[0] * frame.shape[1] > MAX_IMAGE_PIXELS:
        raise bad('目标图像尺寸不符合要求')
    return frame

def _latest_ids(clips):
    max_end = max((c['end'] for c in clips), default=None)
    return [c['id'] for c in clips if abs(c['end'] - max_end) <= 1e-6] if max_end is not None else []

def _resolve_rtsp_timing(rec_meta, probed_dur, before_rec, after_rec, req_dur):
    probed = round(float(probed_dur), 3) if _is_finite_number(probed_dur) and float(probed_dur) > 0 else req_dur
    if isinstance(rec_meta, dict) and _is_finite_number(rec_meta.get('captured_at')):
        md = rec_meta.get('duration')
        dur = round(float(md), 3) if _is_finite_number(md) and float(md) > 0 else probed
        return float(rec_meta['captured_at']), dur, bool(rec_meta.get('time_estimated', True)), str(rec_meta.get('time_basis') or 'rtsp_first_frame_estimated')
    if probed and after_rec > before_rec and (after_rec - before_rec) > probed + 0.2:
        return max(before_rec, after_rec - probed), probed, True, 'rtsp_finish_backcalc_estimated'
    return before_rec, probed, True, 'rtsp_capture_estimated'

def _apply_feedback_rerank(clips_copy, reviews_copy, query_vec_ro, clip_reps_ro, seed_camera, entry_mode):
    pending_order = [c['id'] for c in clips_copy if reviews_copy.get(c['id'], 'pending') == 'pending']
    if query_vec_ro is None or not clip_reps_ro:
        return False, pending_order
    mapped_dec, pos_seeds, obs_list = {}, set(), []
    for c in clips_copy:
        cid, dec = c['id'], reviews_copy.get(c['id'], 'pending')
        mapped_dec[cid] = mapped = 'rejected' if dec == 'excluded' else dec
        if dec == 'confirmed' and entry_mode != 'photo' and c.get('camera') == seed_camera:
            pos_seeds.add(cid)
        if (rep := clip_reps_ro.get(cid)) is not None:
            obs_list.append({**rep, 'status': mapped})
    pos_obs, neg_obs = select_feedback_observations(obs_list, mapped_dec, seed_ids=pos_seeds) if obs_list else ([], [])
    if not (pos_obs or neg_obs):
        return False, pending_order
    bds = rerank_with_feedback(query_vec_ro, obs_list, pos_observations=pos_obs, neg_observations=neg_obs, seed_ids=pos_seeds, mode=RERANK_FEEDBACK, only_pending=True)
    bd_by_id = {b.observation_id: b for b in bds}
    for c in clips_copy:
        if reviews_copy.get(c['id'], 'pending') == 'pending' and (b := bd_by_id.get(c['id'])):
            c['appearance_score'], c['feedback_delta'], c['score'] = float(c['score']), float(b.score - b.appearance_score), float(b.score)
    ranked = [b.observation_id for b in bds if reviews_copy.get(b.observation_id, 'pending') == 'pending']
    return True, ranked + [cid for cid in pending_order if cid not in set(ranked)]


def create_handler(
    data_dir, detector='yolov8n.pt', reid=None, vision_factory=None, record_fn=None, probe_fn=None,
    time_fn=None, max_finished_jobs=MAX_FINISHED_JOBS, max_upload_bytes=MAX_UPLOAD_BYTES, max_job_wall_s=MAX_JOB_WALL_S,
):
    data_dir = Path(data_dir)
    data_dir.mkdir(parents=True, exist_ok=True)
    ephemeral_dir, index_cache_dir = data_dir / 'ephemeral_rtsp', data_dir / '.index_cache'
    reid = reid or str(ROOT.parent / '3.0/app/models/osnet_x0_25_msmt17.pth')
    record_fn, probe_fn, time_fn = record_fn or record, probe_fn or probe_media, time_fn or time.time
    if vision_factory is None:
        def vision_factory():
            kw = {'reid_cache_dir': data_dir / '.reid_cache'}
            if 'index_dir' in inspect.signature(Vision.__init__).parameters:
                kw['index_dir'] = index_cache_dir
            return Vision(detector, reid, **kw)
    config = data_dir / 'cameras.json'
    lock, model_lock, cache_lock = threading.Lock(), threading.Lock(), threading.Lock()
    probe_locks, duration_cache = KeyedLocks(), collections.OrderedDict()
    jobs, finished_order, active_job_id, model, last_orphan_gc = {}, [], None, None, 0.0

    def asset(key):
        if not isinstance(key, str):
            raise ValueError('无效的媒体标识')
        fname = uuid.UUID(key).hex + '.mp4'
        return p if (p := data_dir / fname).is_file() else (e if (e := ephemeral_dir / fname).is_file() else p)
    def _cache_op(key, entry=None):
        with cache_lock:
            if entry is None:
                if (val := duration_cache.get(key)) is not None:
                    duration_cache.move_to_end(key)
                return val
            duration_cache[key] = entry
            duration_cache.move_to_end(key)
            while len(duration_cache) > MAX_DURATION_CACHE:
                duration_cache.popitem(last=False)
    def _invalidate_media_cache(media_key):
        if not media_key:
            return
        with cache_lock:
            duration_cache.pop(media_key, None)
        with contextlib.suppress(ValueError, TypeError):
            mhex = uuid.UUID(media_key).hex
            for meth in ('invalidate_media', 'evict_media'):
                if model is not None and callable(fn := getattr(model, meth, None)):
                    with contextlib.suppress(Exception):
                        fn(data_dir / f'{mhex}.mp4')
            if index_cache_dir.is_dir():
                for e in list(index_cache_dir.iterdir()):
                    with contextlib.suppress(OSError):
                        if mhex in e.name or (e.is_dir() and (m := e / 'meta.json').is_file() and mhex in m.read_text(encoding='utf-8', errors='ignore')):
                            shutil.rmtree(e, ignore_errors=True) if e.is_dir() else e.unlink(missing_ok=True)

    def _normalize_cameras(data, existing=None, *, strict=True):
        def fail(msg, field=None, status=400, code='INVALID_INPUT'):
            if strict:
                raise ApiError(status, code, msg, field=field)
        if not isinstance(data, dict):
            return fail('摄像头配置格式无效') or {}
        normalized, prev_map = {}, (existing if isinstance(existing, dict) else {})
        for key, raw_cam in data.items():
            try:
                if not isinstance(key, str):
                    raise ValueError
                uuid.UUID(key)
            except ValueError as exc:
                if strict:
                    raise ApiError(400, 'INVALID_INPUT', '机位标识必须为 UUID' if isinstance(key, str) else '机位标识格式无效') from exc
                continue
            if not isinstance(raw_cam, dict):
                fail('机位配置项格式无效')
                continue
            prev = prev_map.get(key)
            cam = ({k: copy.deepcopy(v) for k, v in prev.items() if k not in STANDARD_CAMERA_FIELDS and k not in DERIVED_CAMERA_FIELDS}
                   if isinstance(prev, dict) else {})
            cam.update({k: copy.deepcopy(v) for k, v in raw_cam.items() if k not in DERIVED_CAMERA_FIELDS})
            cam['name'] = _clean_str(cam.get('name')) or (fail('请核对机位名称、时间偏移和采集时长', 'name') or key[:8])
            for tf in ('recorded_at', 'offset'):
                if tf in cam:
                    val = cam[tf]
                    if _is_finite_number(val):
                        cam[tf] = float(val)
                    else:
                        if val is not None and not (isinstance(val, str) and not val.strip()):
                            fail('请核对机位名称、时间偏移和采集时长', tf)
                        cam.pop(tf, None)
            if ('recorded_at' not in raw_cam and 'offset' not in raw_cam and isinstance(prev, dict)
                    and not _is_finite_number(prev.get('recorded_at')) and _is_finite_number(prev.get('offset'))):
                cam['offset'] = float(prev['offset'])
            dur = cam.get('duration')
            cam['duration'] = float(dur) if _is_finite_number(dur) and 1 <= float(dur) <= 300 else (fail('请核对机位名称、时间偏移和采集时长', 'duration') or 10.0)
            if 'floor' in cam:
                if isinstance(cam['floor'], str):
                    cam['floor'] = cam['floor'].strip()
                else:
                    if cam['floor'] is not None:
                        fail('楼层字段必须为字符串', 'floor')
                    cam.pop('floor', None)
            if not isinstance(raw_nb := cam.get('neighbors'), list):
                fail('邻接机位无效', 'neighbors')
                raw_nb = []
            seen, cam['neighbors'] = set(), []
            for nb in raw_nb:
                if not isinstance(nb, str) or nb == key or nb not in data:
                    fail('邻接机位无效', 'neighbors')
                elif nb not in seen:
                    seen.add(nb)
                    cam['neighbors'].append(nb)
            cleaned = {}
            for sf, bad_msg in (('media', '录像标识无效'), ('stream', 'RTSP 地址无效')):
                if isinstance(val := cam.get(sf), str) and val.strip():
                    cam[sf] = cleaned[sf] = val.strip()
                else:
                    if val is not None and not isinstance(val, str):
                        fail(bad_msg, sf)
                    cam.pop(sf, None)
                    cleaned[sf] = ''
            if strict:
                if cleaned['media'] and cleaned['stream']:
                    raise ApiError(422, 'SOURCE_CONFLICT', '同一机位不能同时配置本地录像与 RTSP 流，请只保留一种来源', field='stream')
                if cleaned['media']:
                    try:
                        if not asset(cleaned['media']).is_file():
                            raise ApiError(400, 'INVALID_INPUT', '录像未上传', field='media')
                    except ValueError as exc:
                        raise ApiError(400, 'INVALID_INPUT', '录像标识无效', field='media') from exc
                if cleaned['stream']:
                    _validate_rtsp_url(cleaned['stream'])
            normalized[key] = cam
        if not strict:
            for cam in normalized.values():
                cam['neighbors'] = [n for n in cam['neighbors'] if n in normalized]
        return normalized

    def _load_cameras_startup():
        if not config.exists():
            return {}
        try:
            if not isinstance(raw := json.loads(config.read_text(encoding='utf-8')), dict):
                raise ValueError('顶层非 JSON 对象')
            return _normalize_cameras(raw, strict=False)
        except Exception as exc:
            print(f'[tracking3.1] 警告：cameras.json 加载失败，已备份并回退空配置：{exc}', file=sys.stderr)
            with contextlib.suppress(OSError):
                shutil.copy2(config, config.with_name(f'cameras.json.corrupt-{int(time.time())}.bak'))
            return {}
    cameras = _load_cameras_startup()

    def _referenced_media_keys_locked():
        refs = {_clean_str(c.get('media')) for c in cameras.values()}
        for j in jobs.values():
            refs.update(_clean_str(c.get('media')) for c in j.get('clips', ()))
            refs.update(j.get('_media_keys', ()))
        return refs - {''}
    def _gc_orphans(startup=False):
        nonlocal last_orphan_gc
        now = time.time()
        if not startup and (now - last_orphan_gc) < 3600.0:
            return
        last_orphan_gc = now
        if startup and ephemeral_dir.is_dir():
            for p in ephemeral_dir.iterdir():
                if p.is_file():
                    p.unlink(missing_ok=True)
        with lock:
            refs = _referenced_media_keys_locked()
        for p in data_dir.iterdir():
            if not p.is_file():
                continue
            with contextlib.suppress(OSError):
                age = now - p.stat().st_mtime
                if p.name.endswith('.tmp') and p.name.startswith(('.upload-', '.cameras-')) and (startup or age > STALE_TMP_TTL_S):
                    p.unlink(missing_ok=True)
                elif p.suffix == '.mp4' and len(p.stem) == 32 and age > ORPHAN_UPLOAD_TTL_S:
                    with contextlib.suppress(ValueError):
                        if (mkey := uuid.UUID(p.stem).hex) not in refs:
                            p.unlink(missing_ok=True)
                            _invalidate_media_cache(mkey)
    _gc_orphans(startup=True)
    def cached_media_duration(media_key, raise_on_error=False):
        if not media_key:
            return None
        try:
            path = asset(media_key)
            sig = (media_key, (st := path.stat()).st_mtime_ns, st.st_size)
        except (ValueError, OSError):
            if raise_on_error:
                raise ValueError('录像文件不存在或无法读取')
            return None
        def _unwrap(e):
            if e[1][0]:
                return e[1][1]
            if raise_on_error:
                raise ValueError('录像文件无效或无法解码有效视频帧')
            return None
        if (c := _cache_op(media_key)) is not None and c[0] == sig:
            return _unwrap(c)
        with probe_locks.acquire(media_key):
            if (c := _cache_op(media_key)) is not None and c[0] == sig:
                return _unwrap(c)
            try:
                valid, dur = probe_fn(path)
            except Exception as exc:
                if raise_on_error:
                    raise ValueError('录像探测失败，请检查文件是否损坏') from exc
                return None
            _cache_op(media_key, e := (sig, (bool(valid), round(float(dur), 3) if valid and _is_finite_number(dur) and float(dur) > 0 else None)))
            return _unwrap(e)
    def enrich_cameras(raw_cameras):
        out = {}
        for key, cam in raw_cameras.items():
            try:
                kind = 'rtsp' if _clean_str(cam.get('stream')) else ('file' if (m := _clean_str(cam.get('media'))) and asset(m).is_file() else 'missing')
            except ValueError:
                kind = 'missing'
            out[key] = {**cam, 'source_kind': kind, 'media_duration_s': cached_media_duration(cam.get('media')) if kind == 'file' else None}
        return out
    def prune_finished_jobs_locked():
        evicted = [ep for _ in range(max(0, len(finished_order) - max_finished_jobs))
                   if (oldest := finished_order.pop(0)) != active_job_id and (old := jobs.pop(oldest, None))
                   for ep in (old.get('_ephemeral_files') or ())]
        if evicted:
            refs = _referenced_media_keys_locked()
            for ep in evicted:
                if ep.stem not in refs:
                    ep.unlink(missing_ok=True)
                    _invalidate_media_cache(ep.stem)
    def finalize_job_locked(job, status, *, code=None, error=None, clips=None, query_vec=None, clip_reps=None, coverage=None):
        nonlocal active_job_id
        if job.get('_finalized'):
            return
        if coverage is not None:
            job['coverage'] = coverage
        if status == 'done':
            for e in job['coverage']:
                if e['state'] in ('queued', 'scanning'):
                    e['state'] = 'outside_window' if e['state'] == 'queued' else 'failed'
        job.update({'status': status, '_finalized': True, 'revision': job['revision'] + 1,
                    'progress': {'active_camera_id': None, 'scanned_count': sum(1 for x in job['coverage'] if x['state'] == 'scanned'), 'queued_count': 0}})
        for k, v in (('clips', clips), ('_query_vec', query_vec), ('_clip_reps', clip_reps), ('code', code), ('error', error)):
            if v is not None:
                job[k] = v
        if active_job_id == job['id']:
            active_job_id = None
        finished_order.append(job['id'])
        prune_finished_jobs_locked()
    def get_model():
        nonlocal model
        if model is None:
            with model_lock:
                model = model or vision_factory()
        return model

    def run(job, frame, query, setup):
        job_id = job['id']
        start, end, threshold, seed = query['start'], query['end'], query['threshold'], query['camera']
        cancel_event, done_event, started_mono = job['_cancel_event'], job['_done_event'], time.monotonic()
        cov_order, cov_map = [seed], {seed: {'camera': seed, 'state': 'queued', 'from_s': None, 'to_s': None}}
        def check_cancelled():
            if cancel_event.is_set():
                raise ApiError(409, 'JOB_CANCELLED', '任务已取消')
            if (time.monotonic() - started_mono) > max_job_wall_s:
                raise ApiError(408, 'JOB_TIMEOUT', '查找任务超过最大运行时限，已自动终止')
        def sync_cov_locked(active_cam=None):
            if not job.get('_finalized'):
                job.update({'coverage': [dict(cov_map[c]) for c in cov_order], 'revision': job['revision'] + 1,
                            'progress': {'active_camera_id': active_cam,
                                         'scanned_count': sum(1 for x in cov_map.values() if x['state'] == 'scanned'),
                                         'queued_count': sum(1 for x in cov_map.values() if x['state'] == 'queued')}})
        def set_coverage(cam_id, state, from_s=None, to_s=None, active_cam=None, time_estimated=False, time_basis=None):
            if (entry := cov_map.get(cam_id)) is None:
                cov_order.append(cam_id)
                entry = cov_map[cam_id] = {'camera': cam_id, 'state': state, 'from_s': from_s, 'to_s': to_s}
            else:
                entry['state'] = state
                if from_s is not None:
                    entry['from_s'] = from_s if entry['from_s'] is None else min(entry['from_s'], from_s)
                if to_s is not None:
                    entry['to_s'] = to_s if entry['to_s'] is None else max(entry['to_s'], to_s)
            if time_estimated:
                entry.update({'time_estimated': True, **({'time_basis': time_basis} if time_basis else {})})
            with lock:
                sync_cov_locked(active_cam=active_cam)
        def append_log(text, at):
            with lock:
                if not job.get('_finalized'):
                    job['logs'].append({'text': text, 'time': at})
                    job['revision'] += 1
        def fail_cov():
            return [dict(cov_map[c]) for c in cov_order]
        try:
            check_cancelled()
            vision = get_model()
            with model_lock:
                ref = vision.feature(frame)
            scan_kw = {'cancel_event': cancel_event} if 'cancel_event' in inspect.signature(vision.scan).parameters else {}
            sources, legacy_origin = {}, datetime.fromtimestamp(start).replace(hour=0, minute=0, second=0, microsecond=0).timestamp()

            def _prepare_source(key, camera, at, until):
                if stream_url := _clean_str(camera.get('stream')):
                    _validate_rtsp_url(stream_url)
                    now, req_dur = float(time_fn()), float(camera['duration'])
                    if until <= now or at >= now + req_dur:
                        append_log(f"{'RTSP 实时源不支持历史时段' if until <= now else 'RTSP 实时源查询时段超出当前采集窗口'} · {camera['name']}", at)
                        return set_coverage(key, 'outside_window')
                    media = uuid.uuid4().hex
                    ephemeral_dir.mkdir(parents=True, exist_ok=True)
                    media_path = ephemeral_dir / f'{media}.mp4'
                    t0, rec_meta, t1 = float(time_fn()), record_fn(stream_url, media_path, req_dur), float(time_fn())
                    check_cancelled()
                    valid_rec, probed_dur = probe_fn(media_path)
                    if not valid_rec:
                        media_path.unlink(missing_ok=True)
                        raise ValueError('RTSP 录像采集失败：未解码到有效视频帧')
                    with lock:
                        job['_ephemeral_files'].append(media_path)
                        job['_media_keys'].add(media)
                    cap_at, act_dur, t_est, t_basis = _resolve_rtsp_timing(rec_meta, probed_dur, t0, t1, req_dur)
                    append_log(f"RTSP 实时采集完成（时基估计：{t_basis}）· {camera['name']}", cap_at)
                    return (media, media_path, cap_at, act_dur, t_est, t_basis)
                media_key = _clean_str(camera.get('media'))
                try:
                    media_path = asset(media_key) if media_key else None
                except ValueError:
                    media_path = None
                if not media_path or not media_path.is_file():
                    append_log(f"缺少录像 · {camera['name']}", at)
                    return set_coverage(key, 'missing')
                offset, dur = _resolve_camera_origin(camera, legacy_origin), cached_media_duration(media_key, raise_on_error=True)
                with lock:
                    job['_media_keys'].add(media_key)
                return (media_key, media_path, float(offset), dur, False, None)

            def scan(key, at, until, gallery):
                check_cancelled()
                camera = setup[key]
                set_coverage(key, 'scanning', active_cam=key)
                try:
                    if _has_dual_source(camera):
                        raise ApiError(422, 'SOURCE_CONFLICT', f"机位「{camera['name']}」同时配置了本地录像与 RTSP 流，请先在摄像头管理中只保留一种来源", field='stream')
                    if key not in sources:
                        if (src := _prepare_source(key, camera, at, until)) is None:
                            return
                        sources[key] = src
                    media, media_path, offset, dur, t_est, t_basis = sources[key]
                    scan_from, scan_to = max(at, offset), (min(until, offset + dur) if dur is not None else until)
                    rel_start, rel_end = max(0.0, scan_from - offset), max(0.0, until - offset)
                    if until <= offset or (dur is not None and at >= offset + dur) or rel_start >= rel_end:
                        return set_coverage(key, 'outside_window')
                    yielded = []
                    with model_lock:
                        has_stats = hasattr(vision, 'last_scan_stats')
                        if has_stats:
                            vision.last_scan_stats = None
                        for clip in vision.scan(media_path, rel_start, rel_end, gallery, media, threshold, **scan_kw):
                            check_cancelled()
                            clip['seek'] = clip['start']
                            for f in ('start', 'end', 'edge'):
                                if clip[f] is not None:
                                    clip[f] += offset
                            if t_est:
                                clip['time_estimated'], clip['time_basis'] = True, t_basis
                            yielded.append(clip)
                            if (edge_t := clip.get('edge')) is not None and edge_t >= at - TIME_EPS and max(at, edge_t) < end - TIME_EPS:
                                if added := [nb for nb in camera.get('neighbors', ()) if nb in setup and nb not in cov_map]:
                                    cov_order.extend(added)
                                    cov_map.update({nb: {'camera': nb, 'state': 'queued', 'from_s': None, 'to_s': None} for nb in added})
                                    with lock:
                                        sync_cov_locked(active_cam=key)
                            yield clip
                        stats = getattr(vision, 'last_scan_stats', None) if has_stats else None
                    if isinstance(stats, dict):
                        if stats.get('frames_read', 0) > 0 and stats.get('first_at') is not None and stats.get('last_at') is not None:
                            set_coverage(key, 'scanned', offset + float(stats['first_at']), offset + float(stats['last_at']), time_estimated=t_est, time_basis=t_basis)
                        elif rel_start <= TIME_EPS and stats.get('total_grabbed', 0) == 0:
                            append_log(f"录像无有效视频帧 · {camera['name']}", at)
                            set_coverage(key, 'failed')
                        else:
                            set_coverage(key, 'outside_window')
                    elif dur is not None or yielded:
                        set_coverage(key, 'scanned', scan_from if dur is not None else min(c['start'] for c in yielded),
                                     scan_to if dur is not None else max(c['end'] for c in yielded), time_estimated=t_est, time_basis=t_basis)
                    else:
                        set_coverage(key, 'outside_window')
                except Exception:
                    set_coverage(key, 'failed')
                    raise

            raw_clips = follow(setup, seed, start, end, ref, scan, append_log)
            check_cancelled()
            final_clips, clip_reps = merge_clips(raw_clips), {}
            for idx, clip in enumerate(final_clips):
                clip['id'], clip['order'] = f'{job_id[:8]}-{idx:04d}', idx
                raw_protos, raw_feat = clip.pop('_prototypes', None), clip.pop('_feature', None)
                if raw_protos or raw_feat:
                    clip_reps[clip['id']] = {
                        'id': clip['id'], 'prototype_aggregation': 'max',
                        **({'prototypes': [list(p) for p in raw_protos]} if raw_protos else {}),
                        **({'feature': list(raw_feat)} if raw_feat else {}),
                    }
                cam_nbs = [k for k in setup[clip['camera']].get('neighbors', ()) if k in setup]
                occ_key = round(float(clip['edge']), 3) if clip.get('edge') is not None and clip.get('edge_kind') == 'occluded' else None
                for alert in clip.get('alerts', ()):
                    alert['target_ids'] = list(cam_nbs)
                    alert['kind'] = 'occluded' if (occ_key is not None and round(float(alert['time']), 3) == occ_key) else 'direct'
            ref_arr = np.asarray(ref, dtype=np.float64)
            q_vec = (tuple(float(v) for v in (ref_arr / nrm))
                     if ref_arr.ndim == 1 and ref_arr.size > 0 and np.isfinite(ref_arr).all() and (nrm := float(np.linalg.norm(ref_arr))) > 1e-12
                     else None)
            with lock:
                finalize_job_locked(job, 'done', clips=final_clips, query_vec=q_vec, clip_reps=clip_reps, coverage=fail_cov())
        except ApiError as err:
            with lock:
                finalize_job_locked(job, 'error', code=err.code, error=err.message, coverage=fail_cov())
        except Exception as err:
            with lock:
                finalize_job_locked(job, 'error', code='SEARCH_FAILED', error=str(err) if isinstance(err, ValueError) else '查找任务执行失败，请检查录像与配置后重试', coverage=fail_cov())
        finally:
            done_event.set()

    class Handler(BaseHTTPRequestHandler):
        def setup(self):
            super().setup()
            self.connection.settimeout(REQUEST_TIMEOUT_S)
        def log_message(self, *_):
            pass
        def check_local(self, *, check_cross_site=False):
            host_raw = _clean_str(self.headers.get('Host'))
            if _extract_local_host(host_raw) not in _LOCAL_HOSTS:
                raise ApiError(403, 'FORBIDDEN', '只允许本地访问')
            if (origin := self.headers.get('Origin')) is not None:
                o = urlsplit(origin.strip())
                same = o.netloc.lower() == host_raw.lower() or (host_raw == '::1' and o.netloc.lower() == '[::1]')
                if o.scheme not in ('http', 'https') or _extract_local_host(o.netloc) not in _LOCAL_HOSTS or not same:
                    raise ApiError(403, 'FORBIDDEN', '拒绝跨站请求')
            if check_cross_site and _clean_str(self.headers.get('Sec-Fetch-Site')).lower() == 'cross-site':
                raise ApiError(403, 'FORBIDDEN', '拒绝跨站请求')
        def _send_headers(self, status, kind, content_len, headers=None):
            self.send_response(status)
            for k, v in {'Content-Type': kind, 'Content-Length': str(content_len), 'X-Content-Type-Options': 'nosniff', **(headers or {})}.items():
                self.send_header(k, v)
            self.end_headers()
        def send_bytes(self, body, kind='application/json', status=200, headers=None):
            with contextlib.suppress(*_DISCONNECT_ERRORS):
                self._send_headers(status, kind, len(body), headers)
                self.wfile.write(body)
        def output(self, obj, status=200, headers=None):
            self.send_bytes(json.dumps(obj, ensure_ascii=False).encode('utf-8'), status=status, headers=headers)
        def send_error_json(self, err):
            self.output(err.to_dict(), err.status, headers=err.headers)
        def send_file(self, path):
            if not path.is_file():
                raise ApiError(404, 'NOT_FOUND', '请求的资源不存在')
            size = path.stat().st_size
            start_pos, end_pos, status = 0, max(0, size - 1), 200
            if range_header := self.headers.get('Range'):
                if not (match := _RANGE_RE.fullmatch(range_header.strip())) or size == 0:
                    return self.send_bytes(b'', status=416)
                start_pos, end_pos = int(match[1]), min(int(match[2]) if match[2] else size - 1, size - 1)
                if start_pos > end_pos or start_pos >= size:
                    return self.send_bytes(b'', status=416)
                status = 206
            content_len = (end_pos - start_pos + 1) if size > 0 else 0
            extra = {'Accept-Ranges': 'bytes', **({'Content-Range': f'bytes {start_pos}-{end_pos}/{size}'} if status == 206 else {})}
            with contextlib.suppress(*_DISCONNECT_ERRORS):
                self._send_headers(status, mimetypes.guess_type(path)[0] or 'application/octet-stream', content_len, extra)
                if content_len:
                    with path.open('rb') as fh:
                        fh.seek(start_pos)
                        rem = content_len
                        while rem > 0 and (block := fh.read(min(1048576, rem))):
                            self.wfile.write(block)
                            rem -= len(block)
        def _read_json_body(self, length):
            if length <= 0 or length > MAX_JSON_BYTES:
                raise ApiError(413, 'PAYLOAD_TOO_LARGE', '请求大小超限') if length > MAX_JSON_BYTES else ApiError(400, 'INVALID_INPUT', '请求体不能为空')
            if len(body := self.rfile.read(length)) != length:
                raise ApiError(400, 'INVALID_INPUT', '请求体读取不完整')
            try:
                return json.loads(body)
            except ValueError as exc:
                raise ApiError(400, 'INVALID_INPUT', '请求 JSON 格式无效') from exc
        def _dispatch(self, fn):
            try:
                fn()
            except (*_DISCONNECT_ERRORS, TimeoutError):
                return
            except ApiError as err:
                self.send_error_json(err)
            except Exception:
                self.send_error_json(ApiError(500, 'INTERNAL_ERROR', '服务内部异常，请稍后重试'))
        def _handle_upload(self, length):
            if length <= 0 or length > max_upload_bytes:
                raise ApiError(413, 'PAYLOAD_TOO_LARGE', '上传视频体积超过限制') if length > max_upload_bytes else ApiError(400, 'INVALID_INPUT', '上传文件不能为空')
            key, tmp_path = uuid.uuid4().hex, data_dir / f'.upload-{uuid.uuid4().hex}.tmp'
            try:
                with tmp_path.open('wb') as target:
                    rem = length
                    while rem > 0:
                        if not (chunk := self.rfile.read(min(1048576, rem))):
                            raise ApiError(400, 'INVALID_INPUT', '上传中断，请重试')
                        target.write(chunk)
                        rem -= len(chunk)
                try:
                    valid, duration = probe_fn(tmp_path)
                    if not valid:
                        raise ValueError
                except Exception as exc:
                    raise ApiError(422, 'INVALID_INPUT', '无法解析上传的视频文件，请确认为有效 MP4 录像') from exc
                duration = round(float(duration), 3) if _is_finite_number(duration) and float(duration) > 0 else None
                final_path = data_dir / f'{key}.mp4'
                tmp_path.replace(final_path)
                st = final_path.stat()
                _cache_op(key, ((key, st.st_mtime_ns, st.st_size), (True, duration)))
            finally:
                tmp_path.unlink(missing_ok=True)
            _gc_orphans()
            self.output({'media': key, 'media_duration_s': duration})
        def _handle_cameras_post(self, data):
            nonlocal cameras
            if_match = self.headers.get('If-Match')
            with lock:
                current_etag = _cameras_etag(cameras)
                if not _if_match_satisfied(if_match, current_etag):
                    raise ApiError(409, 'CAMERAS_CONFLICT', '摄像头配置已更新，请刷新后再保存', current_etag=current_etag, headers={'ETag': current_etag, 'Cache-Control': 'no-store'})
                prev_media = {_clean_str(c.get('media')) for c in cameras.values()} - {''}
                normalized = _normalize_cameras(data, existing=cameras, strict=True)
                tmp_cfg = config.with_name(f'.cameras-{uuid.uuid4().hex}.tmp')
                try:
                    tmp_cfg.write_text(json.dumps(normalized, ensure_ascii=False), encoding='utf-8')
                    tmp_cfg.replace(config)
                finally:
                    tmp_cfg.unlink(missing_ok=True)
                cameras = normalized
                new_etag, snapshot, removed = _cameras_etag(cameras), copy.deepcopy(cameras), prev_media - _referenced_media_keys_locked()
            for mkey in removed:
                _invalidate_media_cache(mkey)
            self.output(enrich_cameras(snapshot), headers={'ETag': new_etag, 'Cache-Control': 'no-store'})
        def _handle_search_post(self, data):
            nonlocal active_job_id
            if not isinstance(data, dict):
                raise ApiError(400, 'INVALID_INPUT', '查找请求格式无效')
            seed = _require_str(data, 'camera', '请选择起点摄像头')
            start, end = _parse_number(data.get('start'), 'start', '请检查开始时间'), _parse_number(data.get('end'), 'end', '请检查结束时间')
            threshold = _parse_number(data.get('threshold'), 'threshold', '请检查相似度阈值')
            if not (0 <= start < end and end - start <= 86400):
                raise ApiError(400, 'INVALID_INPUT', '检查时间范围与相似度')
            if not (MIN_THRESHOLD <= threshold <= MAX_THRESHOLD):
                raise ApiError(400, 'INVALID_INPUT', f'相似度阈值需在 {MIN_THRESHOLD} 至 {MAX_THRESHOLD} 之间', field='threshold')
            if not isinstance(replace_active := data.get('replace_active', False), bool):
                raise ApiError(400, 'INVALID_INPUT', 'replace_active 必须为布尔值', field='replace_active')
            if (entry_mode := data.get('entry_mode')) is not None and (not isinstance(entry_mode, str) or entry_mode not in _VALID_ENTRY_MODES):
                raise ApiError(400, 'INVALID_INPUT', 'entry_mode 参数无效', field='entry_mode')
            frame = _decode_image_data_url(data.get('image'))
            old_id, old_done = None, None
            with lock:
                if active_job_id is not None:
                    if not replace_active:
                        raise ApiError(409, 'JOB_BUSY', '已有查找在运行', active_job_id=active_job_id)
                    old_id = active_job_id
                    if (old_job := jobs.get(old_id)) is not None:
                        old_job['_cancel_event'].set()
                        old_done = old_job['_done_event']
            if old_done is not None:
                old_done.wait(timeout=0.5)
            with lock:
                if active_job_id is not None:
                    if not (replace_active and active_job_id == old_id):
                        raise ApiError(409, 'JOB_BUSY', '已有查找在运行', active_job_id=active_job_id)
                    if (old_job := jobs.get(old_id)) is not None:
                        finalize_job_locked(old_job, 'error', code='JOB_CANCELLED', error='任务已被新查找取代')
                    active_job_id = None
                if seed not in cameras:
                    raise ApiError(400, 'INVALID_INPUT', '请选择起点摄像头', field='camera')
                seed_cam = cameras[seed]
                if _has_dual_source(seed_cam):
                    raise ApiError(422, 'SOURCE_CONFLICT', '起点机位同时配置了本地录像与 RTSP 流，请先在摄像头管理中只保留一种来源', field='stream')
                if seed_stream := _clean_str(seed_cam.get('stream')):
                    _validate_rtsp_url(seed_stream)
                    now_ts, seed_dur = float(time_fn()), float(seed_cam.get('duration', 0))
                    if end <= now_ts or start >= now_ts + seed_dur:
                        raise ApiError(422, 'INVALID_INPUT',
                                       'RTSP 实时源不支持已结束的历史时段查询，请使用本地录像或调整至当前时段' if end <= now_ts
                                       else 'RTSP 实时源查询开始时间超出当前可采集窗口，请调整至当前时段',
                                       field='end' if end <= now_ts else 'start')
                key = uuid.uuid4().hex
                query = {'camera': seed, 'start': start, 'end': end, 'threshold': threshold, **({'entry_mode': entry_mode} if entry_mode is not None else {})}
                job = {'id': key, 'status': 'running', 'revision': 1, 'query': query, 'clips': [], 'logs': [], 'reviews': {},
                       'progress': {'active_camera_id': None, 'scanned_count': 0, 'queued_count': 1},
                       'coverage': [{'camera': seed, 'state': 'queued', 'from_s': None, 'to_s': None}],
                       '_cancel_event': threading.Event(), '_done_event': threading.Event(),
                       '_ephemeral_files': [], '_media_keys': set(), '_finalized': False}
                jobs[key], active_job_id, setup = job, key, copy.deepcopy(cameras)
                try:
                    threading.Thread(target=run, args=(job, frame, query, setup), daemon=True).start()
                except Exception as exc:
                    finalize_job_locked(job, 'error', code='INTERNAL_ERROR', error='无法启动查找线程，请重试')
                    job['_done_event'].set()
                    raise ApiError(500, 'INTERNAL_ERROR', '无法启动查找任务') from exc
            self.output({'id': key})
        def _handle_review_post(self, data):
            if not isinstance(data, dict):
                raise ApiError(400, 'INVALID_INPUT', '审核请求格式无效')
            job_id, clip_id = _require_str(data, 'job', '缺少任务标识'), _require_str(data, 'clip', '缺少片段标识')
            if (decision := data.get('decision')) not in ('confirmed', 'excluded', 'pending'):
                raise ApiError(400, 'INVALID_INPUT', '审核状态无效', field='decision')
            with lock:
                if (job := jobs.get(job_id)) is None:
                    raise ApiError(404, 'JOB_NOT_FOUND', '任务不存在或已过期')
                if job['status'] != 'done':
                    raise ApiError(409, 'JOB_NOT_DONE', '任务尚未完成，暂不可审核')
                if clip_id not in {c['id'] for c in job['clips']}:
                    raise ApiError(404, 'CLIP_NOT_FOUND', '片段不存在或不属于当前任务')
                raw_rev = data.get('expected_revision')
                if 'expected_revision' not in data or isinstance(raw_rev, bool) or not isinstance(raw_rev, int):
                    raise ApiError(428, 'REVISION_REQUIRED', '审核请求必须提供整数 expected_revision', field='expected_revision', current_revision=job['revision'])
                if raw_rev != job['revision']:
                    raise ApiError(409, 'REVISION_CONFLICT', '审核版本已更新，请刷新结果后再核对', current_revision=job['revision'])
                if job['reviews'].get(clip_id, 'pending') != decision:
                    job['revision'] += 1
                job['reviews'][clip_id] = decision
                new_rev = job['revision']
            self.output({'ok': True, 'job': job_id, 'clip': clip_id, 'decision': decision, 'revision': new_rev})
        def _handle_job_get(self, job_id, query_params):
            view, rerank_mode = (query_params.get('view') or [''])[0], RERANK_NONE
            if 'rerank' in query_params:
                raw_rr = query_params.get('rerank') or []
                if len(raw_rr) != 1 or raw_rr[0] not in VALID_RERANK_MODES:
                    raise ApiError(400, 'INVALID_INPUT', 'rerank 参数仅支持 none 或 feedback', field='rerank')
                rerank_mode = raw_rr[0]
            with lock:
                if (job := jobs.get(job_id)) is None:
                    raise ApiError(404, 'JOB_NOT_FOUND', '任务不存在或已过期')
                base = {**{k: job[k] for k in ('id', 'status', 'revision', 'code', 'error') if k in job},
                        'query': dict(job['query']), 'progress': dict(job['progress']),
                        'coverage': [dict(x) for x in job['coverage']], 'logs': list(job['logs'])}
                clips_copy, reviews_copy = [dict(c) for c in job['clips']], dict(job['reviews'])
                q_vec_ro, reps_ro = job.get('_query_vec'), job.get('_clip_reps') or {}
            if view == 'summary':
                return self.output(base)
            for c in clips_copy:
                c['appearance_score'], c['feedback_delta'] = (float(c['score']) if _is_finite_number(c.get('score')) else 0.0), 0.0
            fb_active, pending_order = (
                _apply_feedback_rerank(clips_copy, reviews_copy, q_vec_ro, reps_ro, base['query'].get('camera'), base['query'].get('entry_mode'))
                if rerank_mode == RERANK_FEEDBACK else (False, [c['id'] for c in clips_copy if reviews_copy.get(c['id'], 'pending') == 'pending'])
            )
            tl, accepted = timeline(clips_copy, reviews_copy), [c for c in clips_copy if reviews_copy.get(c['id']) != 'excluded']
            self.output({
                **base, 'clips': clips_copy, 'reviews': reviews_copy, 'nodes': tl['nodes'], 'last': tl['last'],
                'last_ids': _latest_ids(accepted),
                'last_confirmed_ids': _latest_ids([c for c in accepted if reviews_copy.get(c['id']) == 'confirmed']),
                'last_pending_ids': _latest_ids([c for c in accepted if reviews_copy.get(c['id'], 'pending') == 'pending']),
                'rerank_mode': rerank_mode, 'feedback_active': fb_active, 'pending_order': pending_order,
            })
        def do_GET(self):
            def _run():
                parsed = urlsplit(self.path)
                path, q = parsed.path, parse_qs(parsed.query)
                self.check_local(check_cross_site=path.startswith('/api/'))
                if path == '/api/cameras':
                    with lock:
                        snapshot, etag = copy.deepcopy(cameras), _cameras_etag(cameras)
                    self.output(enrich_cameras(snapshot), headers={'ETag': etag, 'Cache-Control': 'no-store'})
                elif path.startswith('/api/job/'):
                    self._handle_job_get(path.rsplit('/', 1)[-1], q)
                elif path.startswith('/video/'):
                    try:
                        if not (target := asset(path.rsplit('/', 1)[-1])).is_file():
                            raise ValueError
                    except ValueError as exc:
                        raise ApiError(404, 'NOT_FOUND', '录像不存在') from exc
                    self.send_file(target)
                elif path in ('/', '/app.js', '/style.css'):
                    self.send_file(ROOT / 'static' / ('index.html' if path == '/' else path[1:]))
                else:
                    raise ApiError(404, 'NOT_FOUND', '路径不存在')
            self._dispatch(_run)
        def do_POST(self):
            def _run():
                self.check_local(check_cross_site=True)
                path = urlsplit(self.path).path
                routes = {'/api/cameras': self._handle_cameras_post, '/api/search': self._handle_search_post, '/api/review': self._handle_review_post}
                if path != '/api/upload' and path not in routes:
                    raise ApiError(404, 'NOT_FOUND', '路径不存在')
                ctype = (self.headers.get('Content-Type') or '').split(';', 1)[0].strip().lower()
                if (path == '/api/upload' and ctype not in _UPLOAD_MIMES) or (path != '/api/upload' and ctype != 'application/json'):
                    raise ApiError(415, 'UNSUPPORTED_MEDIA_TYPE', '不支持的请求内容类型')
                try:
                    length = int(self.headers.get('Content-Length'))
                except (TypeError, ValueError) as exc:
                    raise ApiError(400, 'INVALID_INPUT', '缺少有效的请求长度') from exc
                self._handle_upload(length) if path == '/api/upload' else routes[path](self._read_json_body(length))
            self._dispatch(_run)

    return Handler


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--port', type=int, default=8731)
    parser.add_argument('--data', type=Path, default=ROOT / 'workspace')
    parser.add_argument('--detector', default='yolov8n.pt')
    parser.add_argument('--reid', default=str(ROOT.parent / '3.0/app/models/osnet_x0_25_msmt17.pth'))
    args = parser.parse_args()
    print(f'http://127.0.0.1:{args.port}', flush=True)
    ThreadingHTTPServer(('127.0.0.1', args.port), create_handler(args.data, detector=args.detector, reid=args.reid)).serve_forever()


if __name__ == '__main__':
    main()
