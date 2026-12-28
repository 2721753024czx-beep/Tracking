"""Model, streaming Pass 1-5 index builder, and vectorized Pass 6 query engine for 3.1."""

import base64, collections, contextlib, errno, hashlib, importlib.util, json, math, os
import shutil, subprocess, sys, tempfile, threading, time
from pathlib import Path

_THIS_DIR = Path(__file__).resolve().parent
_REPO_ROOT = _THIS_DIR.parent
for _extra_path in (str(_REPO_ROOT / '4.0' / 'app'), str(_REPO_ROOT / '3.0' / 'app')):
    if _extra_path not in sys.path:
        sys.path.insert(0, _extra_path)

import cv2
import numpy as np
from PIL import Image
from ultralytics import YOLO
from ultralytics.trackers.track import on_predict_postprocess_end, register_tracker

from index_store import IndexCancelledError, IndexRun, IndexStore
from search import CLIP_GAP, TIME_EPS, edge, infer_occluded_exits
from tracking_core import (
    AppearanceTracker, RecoveryConfig, TrackerConfig, apply_low_conf_recovery,
    box_quality_metrics, clamp_box, frame_quality, normalize, plan_low_conf_recovery, prototypes,
)

RETAIN_CONFIDENCE, CORE_DET_MIN_CONF = 0.25, 0.05
SAME_CAM_MIN_SIM, SAME_CAM_BRIDGE_SIM = 0.58, 0.80
BRIDGE_MAX_DT, BRIDGE_SCORE_SLACK = 0.55, 0.10
FAST_PATH_MIN_MAX_DT, FAST_PATH_MAX_DT_CAP, FAST_PATH_DT_MULT = 0.40, 0.50, 1.6

SLOT_REUSE_MIN_SIM, SLOT_MAX_SPEED_NORM, SLOT_BASE_SLACK_NORM = 0.56, 0.60, 0.15
SAMPLE_POOL_CAP, _SAMPLE_GRID_HZ = 12, 4.0
_MOTION_GATE_DIFF, _MOTION_GATE_FRAC, _MOTION_GATE_HEARTBEAT = 12, 0.005, 8
_VEC_MEM_LIMIT_BYTES, _LOW_CONF_CROP_CACHE_MAX_BYTES = 64 * 1024 * 1024, 32 * 1024 * 1024

_STILL_IMAGE_BRANDS = {b'heic', b'heix', b'mif1', b'msf1', b'avif', b'avis'}
_STILL_IMAGE_CODECS = {'png', 'bmp', 'webp', 'gif', 'tiff', 'ppm', 'pgm', 'pbm'}
_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)
_REID_BACKENDS = ('auto', 'onnx', 'torch')
_REID_BATCH_SIZE = 32
_EXPORT_LOCK = threading.Lock()

CORE_TRACKER_CONFIG = TrackerConfig(
    high_conf_thresh=0.25, low_conf_thresh=0.15, stage2_min_iou=0.25, stage2_min_cos=0.58,
)


def _empty_scan_stats() -> dict:
    return {'frames_read': 0, 'total_grabbed': 0, 'first_at': None, 'last_at': None}


def _preprocess_reid_rgb(rgb: np.ndarray) -> np.ndarray:
    """Stretch-bilinear RGB 128x256 + ImageNet normalization (NCHW float32)."""
    if rgb.ndim != 3 or rgb.shape[2] != 3 or not rgb.size:
        raise ValueError('目标图像必须为非空RGB图像')
    resized = Image.fromarray(rgb).resize((128, 256), Image.Resampling.BILINEAR)
    arr = (np.asarray(resized, dtype=np.float32) / 255.0 - _MEAN) / _STD
    return arr.transpose(2, 0, 1)


def _normalize_f32(vecs: np.ndarray) -> np.ndarray:
    arr = np.asarray(vecs, dtype=np.float32)
    norms = np.linalg.norm(arr, axis=-1, keepdims=True)
    return np.ascontiguousarray(arr / np.maximum(norms, np.float32(1e-12)), dtype=np.float32)


def _pick_spaced_samples(candidates: list[tuple], max_samples: int = 4) -> list[tuple]:
    """Greedily pick up to max_samples items spaced >= 1.0s by priority, sorted chronologically."""
    if not candidates:
        return []
    candidates.sort(key=lambda item: item[0], reverse=True)
    chosen = []
    for item in candidates:
        if all(abs(item[1] - ex[1]) >= 1.0 - TIME_EPS for ex in chosen):
            chosen.append(item)
            if len(chosen) >= max_samples:
                break
    if not chosen:
        chosen.append(candidates[0])
    chosen.sort(key=lambda item: (item[1], item[2]))
    return chosen


def _osnet_vendor_source_path() -> Path:
    from tracking3.vendor import osnet as vendor_osnet
    return Path(vendor_osnet.__file__).resolve()


def _load_torch_osnet_x0_25(weights_path: Path):
    import torch
    from tracking3.vendor.osnet import osnet_x0_25

    state = torch.load(weights_path, map_location='cpu', weights_only=True)
    if isinstance(state, dict) and 'state_dict' in state:
        state = state['state_dict']
    if not isinstance(state, dict):
        raise ValueError('OSNet权重必须为state_dict')
    state = {k.removeprefix('module.'): v for k, v in state.items()}
    classifier = state.get('classifier.weight')
    if classifier is None or classifier.ndim != 2 or classifier.shape[1] != 512:
        raise ValueError('权重与OSNet x0.25 / 512维协议不符')
    model = osnet_x0_25(num_classes=classifier.shape[0], pretrained=False)
    model.load_state_dict(state, strict=True)
    model.eval().to('cpu')
    return torch, model


def _create_ort_session(onnx_path: Path):
    import onnxruntime as ort

    opts = ort.SessionOptions()
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    session = ort.InferenceSession(str(onnx_path), sess_options=opts, providers=['CPUExecutionProvider'])
    if 'CPUExecutionProvider' not in session.get_providers():
        raise RuntimeError(f'ONNX Runtime 未启用 CPUExecutionProvider：{session.get_providers()}')
    inputs, outputs = session.get_inputs(), session.get_outputs()
    if len(inputs) != 1 or len(inputs[0].shape) != 4 or list(inputs[0].shape[1:]) != [3, 256, 128]:
        raise ValueError(f'ONNX模型输入形状与 [batch,3,256,128] 协议不符：{inputs[0].shape if inputs else None}')
    if not outputs or len(outputs[0].shape) != 2 or outputs[0].shape[1] != 512:
        raise ValueError(f'ONNX模型输出形状与 [batch,512] 协议不符：{outputs[0].shape if outputs else None}')
    return session, inputs[0].name


def _publish_atomic(temporary: Path, destination: Path) -> None:
    try:
        os.link(temporary, destination)
    except FileExistsError:
        if destination.is_symlink() or not destination.is_file():
            raise ValueError(f'{destination.name}: 缓存目标路径不是普通文件')
    except OSError as exc:
        unsupported = tuple(
            e for e in (getattr(errno, n, None) for n in ('EXDEV', 'EOPNOTSUPP', 'ENOTSUP', 'EPERM')) if e is not None
        )
        if exc.errno not in unsupported:
            raise
        try:
            fd = os.open(destination, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        except FileExistsError:
            if destination.is_symlink() or not destination.is_file():
                raise ValueError(f'{destination.name}: 缓存目标路径不是普通文件')
        else:
            with os.fdopen(fd, 'wb') as out, temporary.open('rb') as src:
                shutil.copyfileobj(src, out, 1024 * 1024)
                out.flush()
                os.fsync(out.fileno())


def _export_osnet_onnx_atomic(weights_path: Path, target_onnx: Path, torch_mod, model, opset: int = 17) -> Path:
    """Export OSNet x0.25 .pth read-only into an atomic cached .onnx file."""
    if target_onnx.resolve() == weights_path.resolve():
        raise ValueError('ONNX缓存路径不能与源权重路径相同')
    if target_onnx.is_symlink() or (target_onnx.exists() and not target_onnx.is_file()):
        raise ValueError(f'{target_onnx.name}: 已有缓存路径不是普通文件')

    target_onnx.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix='.' + target_onnx.name + '-', suffix='.part', dir=target_onnx.parent)
    os.close(fd)
    temporary = Path(tmp_name)
    try:
        dummy = torch_mod.randn(2, 3, 256, 128)
        with _EXPORT_LOCK:
            orig_fn, onnx_proto_utils = None, None
            if importlib.util.find_spec('onnx') is None:
                try:
                    from torch.onnx._internal.torchscript_exporter import onnx_proto_utils as _opu
                except ImportError:
                    _opu = None
                if _opu is not None and hasattr(_opu, '_add_onnxscript_fn'):
                    onnx_proto_utils, orig_fn = _opu, _opu._add_onnxscript_fn

                    def _passthrough(model_bytes: bytes, custom_opsets):
                        if custom_opsets:
                            raise RuntimeError(f'缺少 onnx 包且存在 custom_opsets：{custom_opsets}')
                        return model_bytes

                    _opu._add_onnxscript_fn = _passthrough
            try:
                torch_mod.onnx.export(
                    model, (dummy,), str(temporary), input_names=['images'], output_names=['embeddings'],
                    dynamic_axes={'images': {0: 'batch'}, 'embeddings': {0: 'batch'}},
                    opset_version=int(opset), do_constant_folding=True, dynamo=False,
                )
            finally:
                if onnx_proto_utils is not None and orig_fn is not None:
                    onnx_proto_utils._add_onnxscript_fn = orig_fn

        sess, input_name = _create_ort_session(temporary)
        probe_out = sess.run(None, {input_name: np.zeros((1, 3, 256, 128), dtype=np.float32)})[0]
        if probe_out.shape != (1, 512) or not np.isfinite(probe_out).all() or float(np.linalg.norm(probe_out)) <= 0.0:
            raise ValueError('导出的ONNX模型烟雾推理输出无效')
        del sess
        with temporary.open('rb') as handle:
            os.fsync(handle.fileno())
        _publish_atomic(temporary, target_onnx)
    finally:
        temporary.unlink(missing_ok=True)
    return target_onnx


class OSNetORTAdapter:
    """OSNet x0.25 CPU ONNX Runtime adapter with automatic PyTorch CPU fallback."""

    def __init__(self, weights, *, backend: str = 'auto', cache_dir=None, batch_size: int = _REID_BATCH_SIZE):
        if backend not in _REID_BACKENDS:
            raise ValueError(f'未知OSNet推理后端：{backend}')
        if int(batch_size) < 1:
            raise ValueError('batch_size 必须为正整数')
        weights_path = Path(weights)
        if not weights_path.is_file():
            raise ValueError(f'OSNet权重不存在：{weights_path}')

        self.weights_path, self.batch_size = weights_path, int(batch_size)
        self.lock = threading.Lock()
        self.torch = self._model = self.ort_session = self.ort_input_name = self.onnx_path = None
        self.backend = 'torch'

        weights_hash = hashlib.sha256(weights_path.read_bytes()).hexdigest()
        arch_hash = hashlib.sha256(_osnet_vendor_source_path().read_bytes()).hexdigest()
        self.version = f'osnet-x0.25:rgb-bilinear-imagenet-256x128-v1:{arch_hash[:16]}:{weights_hash}'

        if weights_path.suffix.lower() == '.onnx':
            if backend == 'torch':
                raise ValueError('传入 .onnx 权重时不能指定 torch 后端')
            try:
                import onnxruntime  # noqa: F401
            except (ImportError, OSError) as exc:
                raise ValueError('当前环境不可用 onnxruntime，无法加载 .onnx 模型') from exc
            self.ort_session, self.ort_input_name = _create_ort_session(weights_path)
            self.onnx_path, self.backend = weights_path, 'onnx'
            return

        if backend in ('auto', 'onnx'):
            ort_available = False
            try:
                import onnxruntime  # noqa: F401
                ort_available = True
            except (ImportError, OSError) as exc:
                if backend == 'onnx':
                    raise ValueError('当前环境不可用 onnxruntime，无法启用 ONNX 后端') from exc

            if ort_available:
                base_cache = Path(cache_dir) if cache_dir is not None else (Path(tempfile.gettempdir()) / 'tracking31_reid_cache')
                cached_onnx = base_cache / f'osnet_x0_25_{arch_hash[:16]}_{weights_hash[:16]}.onnx'
                if cached_onnx.is_file() and not cached_onnx.is_symlink():
                    with contextlib.suppress(Exception):
                        self.ort_session, self.ort_input_name = _create_ort_session(cached_onnx)
                        self.onnx_path, self.backend = cached_onnx, 'onnx'
                        return

                torch_mod, model = _load_torch_osnet_x0_25(weights_path)
                try:
                    exported = _export_osnet_onnx_atomic(weights_path, cached_onnx, torch_mod, model)
                    self.ort_session, self.ort_input_name = _create_ort_session(exported)
                    self.onnx_path, self.backend = exported, 'onnx'
                    return
                except Exception:
                    if backend == 'onnx':
                        raise
                    self.torch, self._model, self.backend = torch_mod, model, 'torch'
                    return

        self.torch, self._model = _load_torch_osnet_x0_25(weights_path)
        self.backend = 'torch'

    def _run_locked(self, chunk: np.ndarray) -> np.ndarray:
        arr = np.ascontiguousarray(chunk, dtype=np.float32)
        if self.ort_session is not None:
            with self.lock:
                return self.ort_session.run(None, {self.ort_input_name: arr})[0]
        with self.lock, self.torch.inference_mode():
            return self._model(self.torch.from_numpy(arr)).cpu().numpy()

    def extract(self, rgb: np.ndarray) -> list[float]:
        vector = self._run_locked(_preprocess_reid_rgb(rgb)[None])[0]
        if vector.shape != (512,) or not np.isfinite(vector).all():
            raise ValueError('OSNet未返回有效512维特征')
        norm = float(np.linalg.norm(vector))
        if norm <= 0.0:
            raise ValueError('OSNet返回零特征')
        return (vector / norm).astype(float).tolist()

    def extract_batch_np(self, rgb_list, *, batch_size: int | None = None) -> np.ndarray:
        """Chunked micro-batch preprocessing + inference without full-list float32 pre-allocation."""
        if not rgb_list:
            return np.zeros((0, 512), dtype=np.float64)
        bs = int(batch_size or self.batch_size)
        if bs < 1:
            raise ValueError('batch_size 必须为正整数')
        chunks = [
            self._run_locked(np.stack([_preprocess_reid_rgb(rgb) for rgb in rgb_list[off:off + bs]], axis=0))
            for off in range(0, len(rgb_list), bs)
        ]
        stacked = np.vstack(chunks).astype(np.float64)
        if stacked.ndim != 2 or stacked.shape[1] != 512 or not np.isfinite(stacked).all():
            raise ValueError('OSNet批推理未返回有效512维特征')
        norms = np.linalg.norm(stacked, axis=1, keepdims=True)
        if not np.isfinite(norms).all() or (norms <= 0.0).any():
            raise ValueError('OSNet批推理返回零特征')
        return stacked / norms

    def extract_batch(self, rgb_list, *, batch_size: int | None = None) -> list[list[float]]:
        return self.extract_batch_np(rgb_list, batch_size=batch_size).tolist()


class _VectorSpillBuffer:
    """Contiguous float32 vector accumulator with automatic temporary memmap overflow."""

    def __init__(self, mem_limit_bytes: int = _VEC_MEM_LIMIT_BYTES) -> None:
        self.mem_limit_bytes = max(0, int(mem_limit_bytes))
        self.count = self.dim = self._mem_bytes = 0
        self._mem_chunks: list[np.ndarray] = []
        self._tmp_file = None
        self._tmp_path: Path | None = None
        self._mmap: np.ndarray | None = None

    def append_batch(self, vecs: np.ndarray) -> int:
        arr = _normalize_f32(vecs)
        if arr.ndim != 2 or arr.shape[0] == 0:
            return self.count
        if self.dim == 0:
            self.dim = int(arr.shape[1])
        start_idx = self.count
        if self._tmp_file is None and (self._mem_bytes + int(arr.nbytes) > self.mem_limit_bytes):
            fd, name = tempfile.mkstemp(prefix='tracking31_vecs_', suffix='.bin')
            self._tmp_path, self._tmp_file = Path(name), os.fdopen(fd, 'w+b')
            for chunk in self._mem_chunks:
                self._tmp_file.write(chunk.tobytes())
            self._mem_chunks.clear()
            self._mem_bytes = 0
        if self._tmp_file is not None:
            self._tmp_file.write(arr.tobytes())
        else:
            self._mem_chunks.append(arr)
            self._mem_bytes += int(arr.nbytes)
        self.count += int(arr.shape[0])
        return start_idx

    def materialize(self) -> np.ndarray:
        if self.count == 0 or self.dim == 0:
            return np.zeros((0, max(1, self.dim)), dtype=np.float32)
        if self._tmp_file is not None and self._tmp_path is not None:
            self._tmp_file.flush()
            self._mmap = np.memmap(self._tmp_path, dtype=np.float32, mode='r', shape=(self.count, self.dim))
            return self._mmap
        if len(self._mem_chunks) == 1:
            return self._mem_chunks[0]
        merged = np.ascontiguousarray(np.vstack(self._mem_chunks), dtype=np.float32)
        self._mem_chunks = [merged]
        return merged

    def close(self) -> None:
        self._mmap = None
        self._mem_chunks.clear()
        if self._tmp_file is not None:
            with contextlib.suppress(OSError):
                self._tmp_file.close()
            self._tmp_file = None
        if self._tmp_path is not None:
            with contextlib.suppress(OSError):
                self._tmp_path.unlink(missing_ok=True)
            self._tmp_path = None


class _SamplePool:
    """Per-track bounded pool (<=12) of compact 96x144 JPEG Data URLs + float32 vectors."""

    def __init__(self, cap: int = SAMPLE_POOL_CAP) -> None:
        self.cap, self.seen, self.items = max(4, int(cap)), 0, []

    def consider(self, fidx: int, media_s: float, quality_score: float, confidence: float,
                 is_recovered: bool, vec: np.ndarray, rgb_crop: np.ndarray | None, encode_fn) -> None:
        if rgb_crop is None or rgb_crop.size == 0:
            return
        order_idx = self.seen
        self.seen += 1
        prio = (0 if is_recovered else 1, float(quality_score), float(confidence), -order_idx)
        cand = {
            'fidx': int(fidx), 'media_s': float(media_s), 'qual': float(quality_score),
            'conf': float(confidence), 'recovered': 1 if is_recovered else 0,
            'order': int(order_idx), 'prio': prio, 'vec': _normalize_f32(vec), 'jpeg': None,
        }
        if len(self.items) < self.cap:
            cand['jpeg'] = encode_fn(rgb_crop)
            self.items.append(cand)
            return

        pool = sorted(self.items + [cand], key=lambda it: (it['media_s'], it['fidx']))
        close_pair = None
        for i in range(len(pool) - 1):
            dt = pool[i + 1]['media_s'] - pool[i]['media_s']
            if dt < 1.0 - TIME_EPS:
                weaker = i if pool[i]['prio'] <= pool[i + 1]['prio'] else (i + 1)
                pair_key = (round(dt, 4), pool[weaker]['prio'])
                if close_pair is None or pair_key < close_pair[0]:
                    close_pair = (pair_key, weaker)

        if close_pair is not None:
            victim_idx = close_pair[1]
        else:
            evictable = [
                i for i in range(len(pool))
                if (i > 0 and pool[i]['media_s'] - pool[i - 1]['media_s'] <= CLIP_GAP)
                or (i + 1 < len(pool) and pool[i + 1]['media_s'] - pool[i]['media_s'] <= CLIP_GAP)
            ] or list(range(len(pool)))
            victim_idx = min(evictable, key=lambda i: pool[i]['prio'])

        if pool[victim_idx] is cand:
            return
        cand['jpeg'] = encode_fn(rgb_crop)
        del pool[victim_idx]
        self.items = pool


def box_iou(first, second):
    inter = max(0.0, min(first[2], second[2]) - max(first[0], second[0])) * max(
        0.0, min(first[3], second[3]) - max(first[1], second[1])
    )
    if inter <= 0:
        return 0.0
    area_a = max(0.0, first[2] - first[0]) * max(0.0, first[3] - first[1])
    area_b = max(0.0, second[2] - second[0]) * max(0.0, second[3] - second[1])
    denom = area_a + area_b - inter
    return inter / denom if denom > 0 else 0.0


def continuous_motion(previous, current, dt, width, height):
    """Bound target motion over dt seconds to bridge 4 Hz breaks and brief occlusion."""
    x1, y1, x2, y2 = previous
    a, b, c, d = current
    prev_h, cur_h = max(1.0, y2 - y1), max(1.0, d - b)
    if not (0.4 <= (cur_h / prev_h) <= 2.5):
        return False
    ref_h, step = max(prev_h, cur_h), max(0.25, float(dt))
    dx, dy = abs(((a + c) - (x1 + x2)) / 2), abs(((b + d) - (y1 + y2)) / 2)
    return dx <= min(0.55 * width, ref_h * (0.6 + 2.4 * step)) and dy <= min(0.35 * height, ref_h * (0.4 + 1.2 * step))


def _detector_signature(detector) -> str:
    with contextlib.suppress(OSError, TypeError, ValueError):
        p = Path(detector)
        if p.is_file():
            h = hashlib.sha256()
            with p.open('rb') as fh:
                h.update(fh.read(512 * 1024))
            return f'{p.name}:{p.stat().st_size}:{h.hexdigest()[:16]}'
    return str(detector)


def _norm_box_center(box, width: float, height: float) -> tuple[float, float]:
    return (
        (float(box[0]) + float(box[2])) / (2.0 * max(1.0, float(width))),
        (float(box[1]) + float(box[3])) / (2.0 * max(1.0, float(height))),
    )


class Vision:
    motion_gating: bool = False
    index_dir: Path | None = None
    _index_store: IndexStore | None = None
    _detector_sig: str = 'yolo'

    def __init__(self, detector, reid, *, reid_backend='auto', reid_cache_dir=None,
                 index_dir: str | Path | None = None, motion_gating: bool = False):
        self.model = YOLO(detector)
        self.encoder = OSNetORTAdapter(reid, backend=reid_backend, cache_dir=reid_cache_dir)
        self.motion_gating = bool(motion_gating)
        self.index_dir = Path(index_dir) if index_dir is not None else None
        self._index_store = IndexStore(self.index_dir)
        self._detector_sig = _detector_signature(detector)
        self._scan_lock = threading.Lock()
        self._feature_lock = threading.Lock()
        self._raw = None
        self.last_scan_stats = None
        register_tracker(self.model, persist=True)
        callbacks = self.model.callbacks['on_predict_postprocess_end']
        pos = next(i for i, cb in enumerate(callbacks) if getattr(cb, 'func', None) is on_predict_postprocess_end)
        callbacks.insert(pos, self._capture_raw)
        self._callback_order = tuple(getattr(cb, 'func', cb) for cb in callbacks)

    def _pipeline_version(self) -> str:
        enc_ver = getattr(getattr(self, 'encoder', None), 'version', 'custom-encoder')
        det_sig = getattr(self, '_detector_sig', 'custom-detector')
        mg = int(bool(getattr(self, 'motion_gating', False)))
        spec = (f'pts-grid-4hz-v1|mg={mg}|det={det_sig}|min_conf={CORE_DET_MIN_CONF}'
                f'|trk={CORE_TRACKER_CONFIG!r}|rec={RecoveryConfig()!r}|pool={SAMPLE_POOL_CAP}|enc={enc_ver}')
        return hashlib.sha256(spec.encode('utf-8')).hexdigest()[:32]

    def invalidate_media(self, source) -> None:
        if (store := getattr(self, '_index_store', None)) is not None:
            store.invalidate_media(source)

    evict_media = invalidate_media

    def _capture_raw(self, predictor):
        if getattr(getattr(predictor, 'args', None), 'mode', None) != 'track':
            return
        if len(predictor.results) != 1:
            raise ValueError('检测批次不符合单帧索引要求')
        boxes = predictor.results[0].boxes
        self._raw = [
            (coords, float(conf))
            for coords, conf, cls in zip(boxes.xyxy.cpu().tolist(), boxes.conf.cpu().tolist(), boxes.cls.cpu().tolist())
            if int(cls) == 0 and float(conf) >= RETAIN_CONFIDENCE
        ]

    def feature(self, frame):
        with self._feature_lock:
            return np.asarray(self.encoder.extract(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)), dtype=np.float64)

    def features_batch(self, rgb_crops, *, batch_size=_REID_BATCH_SIZE):
        if not rgb_crops:
            return np.zeros((0, 512), dtype=np.float64)
        with self._feature_lock:
            return self.encoder.extract_batch_np(rgb_crops, batch_size=batch_size)

    def _crop(self, frame, coords):
        x1, y1, x2, y2 = map(int, coords)
        crop = frame[max(0, y1):y2, max(0, x1):x2]
        return crop if crop.size else None

    def _crop_rgb(self, frame_bgr, coords):
        h, w = frame_bgr.shape[:2]
        clamped = clamp_box(coords, w, h)
        if clamped is None:
            return None
        x1, y1 = max(0, min(w - 1, int(math.floor(clamped[0])))), max(0, min(h - 1, int(math.floor(clamped[1]))))
        x2, y2 = max(x1 + 1, min(w, int(math.ceil(clamped[2])))), max(y1 + 1, min(h, int(math.ceil(clamped[3]))))
        crop_bgr = frame_bgr[y1:y2, x1:x2]
        return cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2RGB) if crop_bgr.size else None

    def _predict_frame(self, frame):
        """Run person detection at conf>=0.05 without ByteTrack state."""
        boxes = self.model.predict(frame, classes=[0], conf=CORE_DET_MIN_CONF, device='cpu', verbose=False)[0].boxes
        if boxes is None or len(boxes) == 0:
            return []
        h, w = frame.shape[:2]
        dets = []
        for coords, conf, cls in zip(boxes.xyxy.cpu().tolist(), boxes.conf.cpu().tolist(), boxes.cls.cpu().tolist()):
            if int(cls) == 0 and float(conf) >= CORE_DET_MIN_CONF and (clamped := clamp_box(coords, w, h)) is not None:
                dets.append((clamped, float(conf)))
        return dets

    def _track_frame(self, frame):
        self._raw = None
        result = self.model.track(frame, persist=True, classes=[0], tracker='bytetrack.yaml', device='cpu', verbose=False)[0]
        order = tuple(getattr(cb, 'func', cb) for cb in self.model.callbacks['on_predict_postprocess_end'])
        if order != self._callback_order or self._raw is None:
            raise ValueError('检测跟踪回调已变化，请核对 SDK 后重试')
        boxes = result.boxes
        coords, confs = boxes.xyxy.cpu().tolist(), boxes.conf.cpu().tolist()
        ids = boxes.id.cpu().tolist() if boxes.id is not None else [None] * len(coords)
        return [(int(i), float(c), b) for i, c, b in zip(ids, confs, coords) if i is not None], self._raw

    def scan(self, source, start, end, reference, media, threshold, *, cancel_event=None, soft_margin=0.03):
        if type(self)._track_frame is not Vision._track_frame and type(self)._scan_with_core is Vision._scan_with_core:
            with self._scan_lock:
                clips = self._scan_locked(source, start, end, reference, media, threshold)
            yield from clips
            return

        if type(self)._scan_with_core is not Vision._scan_with_core:
            with self._scan_lock:
                clips = self._scan_with_core(source, start, end, reference, media, threshold)
            yield from clips
            return

        s_clamped, e_val = max(0.0, float(start)), float(end)
        if not (math.isfinite(s_clamped) and math.isfinite(e_val)) or s_clamped >= e_val:
            self.last_scan_stats = _empty_scan_stats()
            return

        lock = getattr(self, '_scan_lock', None) or contextlib.nullcontext()
        if (store := getattr(self, '_index_store', None)) is not None:
            built_stats = None

            def _locked_build():
                nonlocal built_stats
                with lock:
                    run_built, built_stats = self.build_index(source, s_clamped, e_val, cancel_event=cancel_event)
                    return run_built

            try:
                cached_res = store.get_or_build(
                    source, s_clamped, e_val, self._pipeline_version(), _locked_build, cancel_event=cancel_event,
                )
            except IndexCancelledError:
                self.last_scan_stats = built_stats or _empty_scan_stats()
                return

            if cached_res is not None:
                run_obj, _ = cached_res
                if run_obj is None:
                    self.last_scan_stats = built_stats or _empty_scan_stats()
                    return
                clips, self.last_scan_stats = self.query(
                    run_obj, s_clamped, e_val, reference, media, threshold, soft_margin=soft_margin,
                )
                yield from clips
                return

        with lock:
            clips = self._scan_with_core(
                source, s_clamped, e_val, reference, media, threshold,
                cancel_event=cancel_event, soft_margin=soft_margin,
            )
        yield from clips

    def _encode_sample_jpeg_from_rgb(self, rgb_crop: np.ndarray) -> str:
        """Encode an RGB crop as a 96x144 JPEG Data URL via BGR conversion (prevents blue-face)."""
        _, encoded = cv2.imencode('.jpg', cv2.resize(cv2.cvtColor(rgb_crop, cv2.COLOR_RGB2BGR), (96, 144)))
        return 'data:image/jpeg;base64,' + base64.b64encode(encoded).decode()

    def _select_samples(self, points, ref_unit: np.ndarray, max_samples: int = 4) -> list[dict]:
        """Select up to 4 representative samples preferring high-score non-recovered frames."""
        candidates = []
        for idx, pt in enumerate(points):
            rgb_crop = pt.get('rgb_crop')
            if rgb_crop is None or rgb_crop.size == 0:
                continue
            vec = pt.get('vector')
            sim = float(np.dot(ref_unit, vec)) if vec is not None else 0.0
            prio = (0 if pt.get('is_recovered') else 1, sim * 0.65 + float(pt.get('quality_score', 0.0)) * 0.35,
                    float(pt['confidence']), -idx)
            candidates.append((prio, float(pt['media_s']), int(pt['frame_index']), rgb_crop))
        return [{'time': t, 'image': self._encode_sample_jpeg_from_rgb(crop)}
                for _, t, _, crop in _pick_spaced_samples(candidates, max_samples)]

    @staticmethod
    def _select_samples_from_run(run: IndexRun, track_idx: int, seg_start: float, seg_end: float,
                                 q_f32: np.ndarray, max_samples: int = 4) -> list[dict]:
        s0, s1 = int(run.sample_offsets[track_idx]), int(run.sample_offsets[track_idx + 1])
        if s0 >= s1:
            return []
        times = run.sample_times[s0:s1]
        rel_indices = np.flatnonzero((times >= seg_start - TIME_EPS) & (times <= seg_end + TIME_EPS))
        if rel_indices.size == 0:
            return []
        sims = run.sample_vecs[s0 + rel_indices] @ q_f32
        candidates = [
            ((0 if int(run.sample_flags[gi]) else 1, float(sims[k]) * 0.65 + float(run.sample_quals[gi]) * 0.35,
              float(run.sample_confs[gi]), -int(run.sample_orders[gi])),
             float(run.sample_times[gi]), int(run.sample_fidx[gi]), run.sample_jpegs[gi])
            for k, rel_i in enumerate(rel_indices)
            for gi in (s0 + int(rel_i),)
        ]
        return [{'time': t, 'image': jpeg} for _, t, _, jpeg in _pick_spaced_samples(candidates, max_samples)]

    @staticmethod
    def _assign_person_slots(track_entries: list[dict]) -> dict[str, int]:
        """Assign distinct person_slot IDs to coexisting or incompatible tracks (A-02 hardened)."""
        ordered = sorted(track_entries, key=lambda item: (item['start'], item['end'], item['oid']))
        slots: list[dict] = []
        assigned: dict[str, int] = {}

        for entry in ordered:
            t_start, t_end, t_frames = float(entry['start']), float(entry['end']), entry['frames']
            t_protos = normalize(np.asarray(entry['protos'], dtype=np.float64))
            if t_protos.ndim == 1:
                t_protos = t_protos[None, :]

            first_center, last_center = entry.get('first_center'), entry.get('last_center')
            if (first_center is None or last_center is None) and (pts := entry.get('points')):
                first_center = _norm_box_center(pts[0]['box'], pts[0]['width'], pts[0]['height'])
                last_center = _norm_box_center(pts[-1]['box'], pts[-1]['width'], pts[-1]['height'])

            best_slot_idx, best_key = None, None
            for idx, sl in enumerate(slots):
                if not t_frames.isdisjoint(sl['frames']) or sl['end'] > t_start - TIME_EPS:
                    continue
                sim = float(np.max(t_protos @ sl['protos'].T))
                if sim < SLOT_REUSE_MIN_SIM:
                    continue
                gap_s = max(0.0, t_start - sl['end'])
                if gap_s <= CLIP_GAP and first_center is not None and sl.get('last_center') is not None:
                    dist = math.hypot(first_center[0] - sl['last_center'][0], first_center[1] - sl['last_center'][1])
                    if dist > SLOT_BASE_SLACK_NORM + SLOT_MAX_SPEED_NORM * gap_s:
                        continue
                key = (sim, -gap_s)
                if best_key is None or key > best_key:
                    best_key, best_slot_idx = key, idx

            if best_slot_idx is None:
                slot_id = len(slots)
                slots.append({'slot': slot_id, 'end': t_end, 'frames': set(t_frames),
                              'protos': t_protos, 'last_center': last_center})
                assigned[entry['oid']] = slot_id
            else:
                sl = slots[best_slot_idx]
                if t_end >= sl['end'] - TIME_EPS and last_center is not None:
                    sl['last_center'] = last_center
                sl['end'] = max(sl['end'], t_end)
                sl['frames'].update(t_frames)
                sl['protos'] = np.vstack([sl['protos'], t_protos])
                assigned[entry['oid']] = sl['slot']
        return assigned

    def build_index(self, source, start, end, *, cancel_event=None,
                    vector_mem_limit_bytes: int = _VEC_MEM_LIMIT_BYTES) -> tuple[IndexRun | None, dict]:
        """Pass 1-5 streaming index builder with fixed 4 Hz PTS grid and bounded RAM."""
        start, end = max(0.0, float(start)), float(end)
        if not (math.isfinite(start) and math.isfinite(end)) or start >= end:
            return None, _empty_scan_stats()

        capture = cv2.VideoCapture(str(source))
        if not capture.isOpened():
            raise ValueError('无法读取录像')
        if start > TIME_EPS:
            capture.set(cv2.CAP_PROP_POS_MSEC, start * 1000.0)

        use_motion_gate = bool(getattr(self, 'motion_gating', False))
        tracker = AppearanceTracker(CORE_TRACKER_CONFIG)
        vec_buf = _VectorSpillBuffer(mem_limit_bytes=vector_mem_limit_bytes)

        pending_frames: collections.deque[dict] = collections.deque()
        crop_queue: list[np.ndarray] = []
        ready_vecs: collections.deque[np.ndarray] = collections.deque()

        index_frames, sampled_times, rec_metas = [], [], []
        frame_meta_by_fidx: dict[int, tuple[int, float, int, int]] = {}
        low_conf_by_frame: dict[int, list[tuple[list[float], float]]] = {}
        low_conf_crop_cache: dict[tuple[int, int], np.ndarray] = {}
        low_conf_cache_bytes = 0
        obs_bounds: dict[str, list[float]] = {}
        obs_local_track: dict[str, int] = {}
        points_by_oid: dict[str, list[tuple]] = collections.defaultdict(list)
        sample_pools: dict[str, _SamplePool] = collections.defaultdict(_SamplePool)

        def _flush_ready(*, force_all: bool = False) -> None:
            while len(crop_queue) >= _REID_BATCH_SIZE or (force_all and crop_queue):
                if cancel_event is not None and cancel_event.is_set():
                    raise IndexCancelledError('扫描已取消')
                batch = crop_queue[:_REID_BATCH_SIZE]
                del crop_queue[:_REID_BATCH_SIZE]
                for row in self.features_batch(batch, batch_size=_REID_BATCH_SIZE):
                    ready_vecs.append(row)
                del batch

            while pending_frames and len(ready_vecs) >= len(pending_frames[0]['boxes']):
                pf = pending_frames.popleft()
                fidx, at_s, w, h = pf['fidx'], pf['media_s'], pf['width'], pf['height']
                boxes, confs, crops = pf['boxes'], pf['confs'], pf['crops']
                frame_dets = []
                if boxes:
                    vecs = np.asarray([ready_vecs.popleft() for _ in range(len(boxes))], dtype=np.float64)
                    qualities = box_quality_metrics(boxes, w, h)
                    tids = tracker.update(boxes, confs, vecs, media_s=at_s, frame_index=fidx,
                                          width=w, height=h, qualities=qualities)
                    base_vidx = vec_buf.append_batch(vecs)
                    for det_i, tid in enumerate(tids):
                        if tid is None:
                            continue
                        oid = f't{tid}'
                        obs_local_track[oid] = int(tid)
                        box, conf, qual = list(boxes[det_i]), float(confs[det_i]), qualities[det_i]
                        q_score = frame_quality({'quality': qual, 'confidence': conf})
                        frame_dets.append({'observation_id': oid, 'local_track': str(tid), 'box': box,
                                           'confidence': conf, 'quality': qual, 'detection_kind': 'tracked'})
                        rec_metas.append({'vec_idx': base_vidx + det_i, 'box': box, 'frame_index': fidx,
                                          'media_s': at_s, 'confidence': conf, 'observation_id': oid,
                                          'local_track': str(tid), 'quality': qual})
                        bounds = obs_bounds.setdefault(oid, [at_s, at_s])
                        bounds[0], bounds[1] = min(bounds[0], at_s), max(bounds[1], at_s)
                        points_by_oid[oid].append((fidx, at_s, box[0], box[1], box[2], box[3], w, h, conf, 0))
                        sample_pools[oid].consider(fidx, at_s, q_score, conf, False, vecs[det_i], crops[det_i],
                                                   self._encode_sample_jpeg_from_rgb)
                else:
                    tracker.update([], [], [], media_s=at_s, frame_index=fidx, width=w, height=h, qualities=[])
                crops.clear()
                index_frames.append({'frame_index': fidx, 'media_s': at_s, 'width': w, 'height': h, 'detections': frame_dets})

        last_at = first_frame_at = last_frame_at = prev_eval_gray = None
        frames_read = total_grabbed = decode_errors = 0
        hit_eof = started = prev_had_det = False
        next_sample_s = start

        try:
            try:
                while True:
                    if cancel_event is not None and cancel_event.is_set():
                        raise IndexCancelledError('扫描已取消')
                    if not capture.grab():
                        hit_eof = True
                        break
                    total_grabbed += 1
                    at = capture.get(cv2.CAP_PROP_POS_MSEC) / 1000.0
                    if not math.isfinite(at):
                        continue
                    if not started:
                        if at < start - TIME_EPS:
                            continue
                        started = True
                    elif last_at is not None and at < last_at - TIME_EPS:
                        continue
                    if at > end:
                        break
                    if at + TIME_EPS < next_sample_s:
                        continue

                    last_at = at
                    next_sample_s = (math.floor((at + TIME_EPS) * _SAMPLE_GRID_HZ) + 1) / _SAMPLE_GRID_HZ
                    ok_ret, frame = capture.retrieve()
                    if not ok_ret or frame is None or frame.size == 0:
                        decode_errors += 1
                        continue

                    fidx = frames_read
                    frames_read += 1
                    if first_frame_at is None:
                        first_frame_at = at
                    last_frame_at = at
                    sampled_times.append(float(at))
                    height, width = frame.shape[:2]
                    frame_meta_by_fidx[fidx] = (total_grabbed, float(at), int(width), int(height))

                    if use_motion_gate:
                        small_gray = cv2.cvtColor(
                            cv2.resize(frame, (160, 90), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY,
                        )
                        has_active = bool(crop_queue) or any(
                            tr.lost_since_s is None and (at - tr.last_s) <= 0.75 for tr in tracker.tracks
                        )
                        if not (
                            prev_eval_gray is None or prev_had_det or has_active
                            or (fidx % _MOTION_GATE_HEARTBEAT == 0)
                            or (float(np.mean(cv2.absdiff(small_gray, prev_eval_gray) >= _MOTION_GATE_DIFF)) >= _MOTION_GATE_FRAC)
                        ):
                            continue
                        prev_eval_gray = small_gray

                    raw_dets = self._predict_frame(frame)
                    if use_motion_gate:
                        prev_had_det = any(c >= CORE_TRACKER_CONFIG.low_conf_thresh for _, c in raw_dets)

                    tr_boxes, tr_confs, tr_crops, low_list = [], [], [], []
                    for box, conf in raw_dets:
                        if conf >= CORE_TRACKER_CONFIG.low_conf_thresh and (rgb_crop := self._crop_rgb(frame, box)) is not None:
                            tr_boxes.append(box)
                            tr_confs.append(conf)
                            tr_crops.append(rgb_crop)
                            crop_queue.append(rgb_crop)
                        if CORE_DET_MIN_CONF <= conf < CORE_TRACKER_CONFIG.high_conf_thresh:
                            cidx = len(low_list)
                            low_list.append((box, conf))
                            rgb_low = self._crop_rgb(frame, box)
                            if rgb_low is not None and low_conf_cache_bytes + rgb_low.nbytes <= _LOW_CONF_CROP_CACHE_MAX_BYTES:
                                low_conf_crop_cache[(fidx, cidx)] = rgb_low
                                low_conf_cache_bytes += rgb_low.nbytes
                    if low_list:
                        low_conf_by_frame[fidx] = low_list

                    pending_frames.append({
                        'fidx': fidx, 'media_s': float(at), 'width': int(width), 'height': int(height),
                        'boxes': tr_boxes, 'confs': tr_confs, 'crops': tr_crops,
                    })
                    _flush_ready(force_all=False)
            finally:
                capture.release()

            _flush_ready(force_all=True)

            eff_grabbed = 0 if (frames_read == 0 and decode_errors > 0) else total_grabbed
            stats = {'frames_read': frames_read, 'total_grabbed': eff_grabbed,
                     'first_at': first_frame_at, 'last_at': last_frame_at}
            if frames_read == 0 and decode_errors > 0:
                return None, stats

            vec_mat = vec_buf.materialize()
            dim = int(vec_mat.shape[1]) if vec_buf.count > 0 else 512
            track_protos_f32: dict[str, np.ndarray] = {}
            track_feat_f32: dict[str, np.ndarray] = {}

            if obs_bounds:
                feature_records = [{**{k: v for k, v in rm.items() if k != 'vec_idx'}, 'vector': vec_mat[rm['vec_idx']]}
                                   for rm in rec_metas]
                observations = [{'id': oid, 'local_track': str(obs_local_track[oid]), 'start': b[0], 'end': b[1]}
                                for oid, b in obs_bounds.items()]
                recs_by_oid: dict[str, list[dict]] = collections.defaultdict(list)
                for rec in feature_records:
                    recs_by_oid[rec['observation_id']].append(rec)
                for oid, recs in recs_by_oid.items():
                    p3, p1 = prototypes(recs, count=3), prototypes(recs, count=1)
                    track_protos_f32[oid] = _normalize_f32(np.asarray(p3, dtype=np.float32))
                    track_feat_f32[oid] = _normalize_f32(np.asarray(p1[0] if p1 else p3[0], dtype=np.float32))

                plan = plan_low_conf_recovery(index_frames, observations, feature_records, low_conf_by_frame, config=RecoveryConfig())
                if not plan.is_empty:
                    if cancel_event is not None and cancel_event.is_set():
                        raise IndexCancelledError('扫描已取消')
                    c1_crops, missing_keys = [], []
                    for key in plan.ordered_keys:
                        cached = low_conf_crop_cache.get((key.frame_index, key.candidate_index))
                        if cached is None:
                            missing_keys.append((len(c1_crops), key))
                        c1_crops.append(cached)

                    if missing_keys:
                        grab_to_fidx = {frame_meta_by_fidx[k.frame_index][0]: k.frame_index
                                        for _, k in missing_keys if k.frame_index in frame_meta_by_fidx}
                        if grab_to_fidx and (recap := cv2.VideoCapture(str(source))).isOpened():
                            try:
                                if start > TIME_EPS:
                                    recap.set(cv2.CAP_PROP_POS_MSEC, start * 1000.0)
                                frame_cache, r_grab, max_grab = {}, 0, max(grab_to_fidx)
                                while r_grab < max_grab and recap.grab():
                                    r_grab += 1
                                    if r_grab in grab_to_fidx:
                                        ok_r, r_frame = recap.retrieve()
                                        if ok_r and r_frame is not None and r_frame.size > 0:
                                            frame_cache[grab_to_fidx[r_grab]] = r_frame
                                for pos, key in missing_keys:
                                    if (r_frame := frame_cache.get(key.frame_index)) is not None:
                                        c1_crops[pos] = self._crop_rgb(r_frame, key.box)
                            finally:
                                recap.release()

                    valid_pos = [i for i, c in enumerate(c1_crops) if c is not None]
                    c1_vectors: list[np.ndarray | None] = [None] * len(plan.ordered_keys)
                    if valid_pos:
                        for i, vec in zip(valid_pos, self.features_batch([c1_crops[i] for i in valid_pos], batch_size=_REID_BATCH_SIZE)):
                            c1_vectors[i] = vec

                    _, _, added_records, _ = apply_low_conf_recovery(plan, c1_vectors)
                    c1_crop_by_box = {(k.frame_index, tuple(round(v, 2) for v in k.box)): crop
                                      for k, crop in zip(plan.ordered_keys, c1_crops) if crop is not None}
                    for arec in added_records:
                        oid, fidx = arec['observation_id'], int(arec['frame_index'])
                        _, _, w, h = frame_meta_by_fidx[fidx]
                        box, conf, at_s = list(arec['box']), float(arec['confidence']), float(arec['media_s'])
                        vec = np.asarray(arec['vector'], dtype=np.float64)
                        box_key = (fidx, tuple(round(float(v), 2) for v in box))
                        points_by_oid[oid].append((fidx, at_s, box[0], box[1], box[2], box[3], w, h, conf, 1))
                        sample_pools[oid].consider(fidx, at_s, frame_quality(arec), conf, True, vec,
                                                   c1_crop_by_box.get(box_key), self._encode_sample_jpeg_from_rgb)

            return self._pack_index_run(
                start, end, hit_eof, eff_grabbed, sampled_times, dim,
                obs_local_track, track_protos_f32, track_feat_f32, points_by_oid, sample_pools,
            ), stats
        finally:
            vec_buf.close()

    @staticmethod
    def _pack_index_run(start: float, end: float, hit_eof: bool, total_grabbed: int,
                        sampled_times: list[float], dim: int, obs_local_track: dict[str, int],
                        track_protos_f32: dict[str, np.ndarray], track_feat_f32: dict[str, np.ndarray],
                        points_by_oid: dict[str, list[tuple]], sample_pools: dict[str, _SamplePool]) -> IndexRun:
        sampled_arr = np.asarray(sampled_times, dtype=np.float64)
        oids = [oid for oid in sorted(track_protos_f32, key=lambda k: obs_local_track[k]) if points_by_oid.get(oid)]
        n_tracks = len(oids)
        if n_tracks == 0:
            return IndexRun.empty(start, end, hit_eof, total_grabbed, sampled_arr, dim)

        tids = np.empty((n_tracks,), dtype=np.int32)
        proto_offsets = np.empty((n_tracks,), dtype=np.int64)
        pt_offsets, sp_offsets = np.zeros((n_tracks + 1,), np.int64), np.zeros((n_tracks + 1,), np.int64)
        proto_chunks, feat_rows, all_pts, all_samples = [], [], [], []
        p_cursor = 0

        for idx, oid in enumerate(oids):
            tids[idx] = int(obs_local_track[oid])
            p_mat = track_protos_f32[oid]
            p_mat = p_mat[None, :] if p_mat.ndim == 1 else p_mat
            proto_offsets[idx] = p_cursor
            p_cursor += int(p_mat.shape[0])
            proto_chunks.append(p_mat)
            feat_rows.append(track_feat_f32[oid].reshape(-1))
            all_pts.extend(sorted(points_by_oid[oid], key=lambda r: (float(r[1]), int(r[0]))))
            pt_offsets[idx + 1] = len(all_pts)
            all_samples.extend(sorted(sample_pools[oid].items, key=lambda it: (float(it['media_s']), int(it['fidx']))))
            sp_offsets[idx + 1] = len(all_samples)

        n_pts, n_sp = len(all_pts), len(all_samples)
        if n_sp > 0:
            sp_fidx = np.fromiter((s['fidx'] for s in all_samples), np.int32, n_sp)
            sp_times = np.fromiter((s['media_s'] for s in all_samples), np.float64, n_sp)
            sp_quals = np.fromiter((s['qual'] for s in all_samples), np.float64, n_sp)
            sp_confs = np.fromiter((s['conf'] for s in all_samples), np.float64, n_sp)
            sp_flags = np.fromiter((s['recovered'] for s in all_samples), np.uint8, n_sp)
            sp_orders = np.fromiter((s['order'] for s in all_samples), np.int32, n_sp)
            sp_vecs = np.ascontiguousarray(np.vstack([s['vec'].reshape(1, -1) for s in all_samples]), np.float32)
            sp_jpegs = tuple(str(s['jpeg']) for s in all_samples)
        else:
            sp_fidx, sp_orders = np.zeros((0,), np.int32), np.zeros((0,), np.int32)
            sp_times, sp_quals, sp_confs = np.zeros((0,), np.float64), np.zeros((0,), np.float64), np.zeros((0,), np.float64)
            sp_flags, sp_vecs, sp_jpegs = np.zeros((0,), np.uint8), np.zeros((0, dim), np.float32), ()

        return IndexRun(
            run_start=start, req_end=end, eof=hit_eof, total_grabbed=total_grabbed,
            sampled_times=sampled_arr, track_tids=tids,
            proto_matrix=np.ascontiguousarray(np.vstack(proto_chunks), np.float32),
            proto_offsets=proto_offsets,
            feature_matrix=np.ascontiguousarray(np.vstack(feat_rows), np.float32),
            point_offsets=pt_offsets,
            point_fidx=np.fromiter((r[0] for r in all_pts), np.int32, n_pts),
            point_times=np.fromiter((r[1] for r in all_pts), np.float64, n_pts),
            point_boxes=np.asarray([[r[2], r[3], r[4], r[5]] for r in all_pts], np.float32),
            point_dims=np.asarray([[r[6], r[7]] for r in all_pts], np.int32),
            point_flags=np.fromiter((r[9] for r in all_pts), np.uint8, n_pts),
            sample_offsets=sp_offsets, sample_fidx=sp_fidx, sample_times=sp_times,
            sample_quals=sp_quals, sample_confs=sp_confs, sample_flags=sp_flags,
            sample_orders=sp_orders, sample_vecs=sp_vecs, sample_jpegs=sp_jpegs,
        )

    @staticmethod
    def _build_track_segments(run: IndexRun, track_idx: int, lo: int, hi: int) -> tuple[list[tuple[int, int]], bool | None]:
        pt_s = int(run.point_offsets[track_idx])
        times = run.point_times[pt_s:int(run.point_offsets[track_idx + 1])]
        pre_near = None
        if lo > 0 and (float(times[lo]) - float(times[lo - 1]) <= CLIP_GAP):
            pre_w, pre_h = run.point_dims[pt_s + lo - 1]
            pre_near = edge(run.point_boxes[pt_s + lo - 1], float(pre_w), float(pre_h))
        segs, seg_lo = [], lo
        for k in range(lo + 1, hi):
            if float(times[k]) - float(times[k - 1]) > CLIP_GAP:
                segs.append((pt_s + seg_lo, pt_s + k))
                seg_lo = k
        segs.append((pt_s + seg_lo, pt_s + hi))
        return segs, pre_near

    @staticmethod
    def _segment_boxes_and_direct_edge(run: IndexRun, tid: int, g_lo: int, g_hi: int,
                                       initial_prev_near: bool | None) -> tuple[list[list], float | None]:
        previous, clip_edge, boxes_out = initial_prev_near, None, []
        for g in range(g_lo, g_hi):
            at_pt = float(run.point_times[g])
            x1, y1, x2, y2 = (float(v) for v in run.point_boxes[g])
            w, h = float(run.point_dims[g, 0]), float(run.point_dims[g, 1])
            boxes_out.append([at_pt, x1 / w, y1 / h, x2 / w, y2 / h, None if bool(run.point_flags[g]) else tid])
            near = edge((x1, y1, x2, y2), w, h)
            if near and previous is False and clip_edge is None:
                clip_edge = at_pt
            previous = near
        return boxes_out, clip_edge

    @classmethod
    def _extract_track_segments(cls, run: IndexRun, ti: int, tid: int, lo: int, hi: int) -> list[tuple[float, float, list[list], float | None]]:
        segs, pre_near = cls._build_track_segments(run, ti, lo, hi)
        out = []
        for seg_i, (g_lo, g_hi) in enumerate(segs):
            boxes_out, clip_edge = cls._segment_boxes_and_direct_edge(run, tid, g_lo, g_hi, pre_near if seg_i == 0 else None)
            out.append((float(run.point_times[g_lo]), float(run.point_times[g_hi - 1]), boxes_out, clip_edge))
        return out

    def query(self, run: IndexRun, start: float, end: float, reference, media,
              threshold: float, *, soft_margin: float = 0.0) -> tuple[list[dict], dict]:
        """Pass 6 vectorized float32 BLAS query over an IndexRun with zero cold/hot drift."""
        start, end = max(0.0, float(start)), float(end)
        in_win = run.sampled_times[(run.sampled_times >= start - TIME_EPS) & (run.sampled_times <= end)]
        frames_read = int(in_win.size)
        last_at = float(in_win[-1]) if frames_read > 0 else None
        stats = {'frames_read': frames_read, 'total_grabbed': int(run.total_grabbed),
                 'first_at': float(in_win[0]) if frames_read > 0 else None, 'last_at': last_at}
        if frames_read == 0 or run.track_tids.size == 0:
            return [], stats

        ref_arr = np.asarray(reference, dtype=np.float64)
        ref_norm = float(np.linalg.norm(ref_arr))
        if ref_arr.ndim != 1 or ref_arr.size == 0 or not math.isfinite(ref_norm) or ref_norm <= 1e-12:
            return [], stats
        q_f32 = _normalize_f32(ref_arr / ref_norm)

        track_scores = np.maximum.reduceat(run.proto_matrix @ q_f32, run.proto_offsets)
        eff_soft = max(0.0, float(soft_margin))
        cand_indices = np.flatnonzero(track_scores >= float(threshold) - eff_soft)
        if cand_indices.size == 0:
            return [], stats

        n_tracks = int(run.track_tids.size)
        hard_tracks: list[dict] = []
        soft_tracks: list[tuple[int, float, int, int]] = []

        for ti_raw in cand_indices:
            ti, score = int(ti_raw), float(track_scores[int(ti_raw)])
            pt_s, pt_e = int(run.point_offsets[ti]), int(run.point_offsets[ti + 1])
            times_i = run.point_times[pt_s:pt_e]
            lo = int(np.searchsorted(times_i, start - TIME_EPS, side='left'))
            hi = int(np.searchsorted(times_i, end, side='right'))
            if lo >= hi:
                continue
            if score >= threshold:
                p_lo = int(run.proto_offsets[ti])
                p_hi = int(run.proto_offsets[ti + 1]) if ti + 1 < n_tracks else int(run.proto_matrix.shape[0])
                g_first, g_last, tid = pt_s + lo, pt_s + hi - 1, int(run.track_tids[ti])
                hard_tracks.append({
                    'track_idx': ti, 'oid': f't{tid}', 'tid': tid, 'score': score,
                    'protos': run.proto_matrix[p_lo:p_hi], 'feature': run.feature_matrix[ti],
                    'lo': lo, 'hi': hi, 'start': float(times_i[lo]), 'end': float(times_i[hi - 1]),
                    'frames': set(int(x) for x in run.point_fidx[g_first:g_last + 1]),
                    'first_center': _norm_box_center(run.point_boxes[g_first], run.point_dims[g_first, 0], run.point_dims[g_first, 1]),
                    'last_center': _norm_box_center(run.point_boxes[g_last], run.point_dims[g_last, 0], run.point_dims[g_last, 1]),
                })
            elif eff_soft > 0.0:
                soft_tracks.append((ti, score, lo, hi))

        window_continues = bool(run.eof and last_at is not None and end >= last_at + 0.5)
        clips: list[dict] = []

        if hard_tracks:
            slot_by_oid = self._assign_person_slots(hard_tracks)
            for tr in hard_tracks:
                ti, tid, slot_id = tr['track_idx'], tr['tid'], slot_by_oid[tr['oid']]
                protos_list = [row.astype(float).tolist() for row in tr['protos']]
                feat_list = tr['feature'].astype(float).tolist()
                for seg_start, seg_end, boxes_out, clip_edge in self._extract_track_segments(run, ti, tid, tr['lo'], tr['hi']):
                    clips.append({
                        'start': seg_start, 'end': seg_end, 'media': media, 'edge': clip_edge,
                        'samples': self._select_samples_from_run(run, ti, seg_start, seg_end, q_f32, max_samples=4),
                        'boxes': boxes_out, 'score': tr['score'], 'person_slot': slot_id,
                        '_prototypes': protos_list, '_feature': feat_list,
                    })
            clips.sort(key=lambda item: (item['start'], item['end'], item['person_slot']))
            infer_occluded_exits(clips, last_at, window_continues=window_continues)

        if soft_tracks:
            earliest_hard_edge = min((float(c['edge']) for c in clips if c.get('edge') is not None), default=None)
            best_soft = None
            for ti, score, lo, hi in soft_tracks:
                tid = int(run.track_tids[ti])
                soft_segs = [
                    {'start': s0, 'end': s1, 'media': media, 'edge': c_edge, 'samples': [],
                     'boxes': b_out, 'score': score, 'person_slot': 0, '_soft_trigger': True}
                    for s0, s1, b_out, c_edge in self._extract_track_segments(run, ti, tid, lo, hi)
                ]
                infer_occluded_exits(soft_segs, last_at, window_continues=window_continues)
                for s_clip in soft_segs:
                    s_edge = s_clip.get('edge')
                    if s_edge is not None and s_edge < end - TIME_EPS and (earliest_hard_edge is None or earliest_hard_edge > s_edge + TIME_EPS):
                        if best_soft is None or (s_edge, -s_clip['score']) < (best_soft['edge'], -best_soft['score']):
                            best_soft = s_clip
            if best_soft is not None:
                clips.append(best_soft)

        return clips, stats

    def _scan_with_core(self, source, start, end, reference, media, threshold, *,
                        cancel_event=None, soft_margin: float = 0.0):
        """Pure-compute facade: build_index (Pass 1-5) + query (Pass 6) without disk cache."""
        self.last_scan_stats = _empty_scan_stats()
        start, end = max(0.0, float(start)), float(end)
        if not (math.isfinite(start) and math.isfinite(end)) or start >= end:
            return []
        ref_arr = np.asarray(reference, dtype=np.float64)
        ref_norm = float(np.linalg.norm(ref_arr))
        if ref_arr.ndim != 1 or ref_arr.size == 0 or not math.isfinite(ref_norm) or ref_norm <= 1e-12:
            return []
        try:
            run, self.last_scan_stats = self.build_index(source, start, end, cancel_event=cancel_event)
        except IndexCancelledError:
            return []
        if run is None:
            return []
        clips, self.last_scan_stats = self.query(run, start, end, reference, media, threshold, soft_margin=soft_margin)
        return clips

    def _scan_locked(self, source, start, end, reference, media, threshold):
        self.last_scan_stats = _empty_scan_stats()
        start = max(0.0, float(start))
        end = float(end)
        if not (math.isfinite(start) and math.isfinite(end)) or start >= end:
            return []
        capture = cv2.VideoCapture(str(source))
        if not capture.isOpened():
            raise ValueError('无法读取录像')
        self.model.predictor = None
        capture.set(cv2.CAP_PROP_POS_MSEC, start * 1000)
        fps = capture.get(cv2.CAP_PROP_FPS)
        eff_fps = fps if math.isfinite(fps) and fps > 0 else 25.0
        interval = max(1, round(eff_fps / 4))
        expected_step = interval / eff_fps
        max_fast_dt = min(FAST_PATH_MAX_DT_CAP, max(FAST_PATH_MIN_MAX_DT, expected_step * FAST_PATH_DT_MULT))
        active = None
        fast_track_ok = False
        previous = None
        last_box = None
        anchor = None
        clip = None
        clips = []
        last_at = None
        last_sample_at = None
        first_frame_at = None
        last_frame_at = None
        frames_read = 0
        total_grabbed = 0
        started = False
        index = 0
        try:
            while True:
                ok = capture.grab()
                if not ok:
                    break
                total_grabbed += 1
                at = capture.get(cv2.CAP_PROP_POS_MSEC) / 1000
                if not math.isfinite(at):
                    fast_track_ok = False
                    continue
                if not started:
                    if at < start - TIME_EPS:
                        continue
                    started = True
                    index = 0
                elif last_at is not None and at < last_at - TIME_EPS:
                    fast_track_ok = False
                    continue
                index += 1
                if (index - 1) % interval:
                    continue
                if at > end:
                    break
                if last_sample_at is not None:
                    sample_dt = at - last_sample_at
                    if sample_dt <= TIME_EPS or sample_dt > max_fast_dt:
                        fast_track_ok = False
                last_at = at
                last_sample_at = at
                ok, frame = capture.retrieve()
                if not ok or frame is None or frame.size == 0:
                    raise ValueError('录像解码失败')
                frames_read += 1
                if first_frame_at is None:
                    first_frame_at = at
                last_frame_at = at
                if clip and at - clip['end'] > CLIP_GAP:
                    clips.append(clip)
                    clip, active, fast_track_ok, previous, last_box, anchor = None, None, False, None, None, None
                tracked, raw = self._track_frame(frame)
                height, width = frame.shape[:2]
                matched = None
                rejected_active = None

                if clip is not None and active is not None and fast_track_ok:
                    dt = at - clip['end']
                    if dt <= TIME_EPS or dt > max_fast_dt:
                        fast_track_ok = False
                    else:
                        for ident, conf, coords in tracked:
                            if ident != active:
                                continue
                            crop = self._crop(frame, coords)
                            if crop is None:
                                fast_track_ok = False
                                break
                            if not continuous_motion(last_box, coords, dt, width, height):
                                rejected_active = ident
                                active = None
                                fast_track_ok = False
                                break
                            if conf >= RETAIN_CONFIDENCE:
                                matched = (1.0, ident, coords, crop, None, True)
                            else:
                                feat = self.feature(crop)
                                score = float(reference @ feat)
                                if score >= threshold and float(anchor @ feat) >= SAME_CAM_MIN_SIM:
                                    matched = (score, ident, coords, crop, feat, False)
                                else:
                                    rejected_active = ident
                                    active = None
                                    fast_track_ok = False
                            break

                if matched is None and clip is None:
                    candidates = []
                    for ident, conf, coords in tracked:
                        if conf < RETAIN_CONFIDENCE:
                            continue
                        crop = self._crop(frame, coords)
                        if crop is None:
                            continue
                        feat = self.feature(crop)
                        score = float(reference @ feat)
                        if score < threshold:
                            continue
                        candidates.append((score, ident, coords, crop, feat, True))
                    if candidates:
                        matched = max(candidates, key=lambda row: row[0])

                if matched is None and clip is not None:
                    pool = [(ident, conf, coords) for ident, conf, coords in tracked
                            if conf >= RETAIN_CONFIDENCE and ident != rejected_active]
                    tracked_boxes = [coords for _, _, coords in pool]
                    for coords, conf in raw:
                        if any(box_iou(coords, tb) >= 0.5 for tb in tracked_boxes):
                            continue
                        pool.append((None, conf, coords))
                    dt = at - clip['end']
                    candidates = []
                    for ident, conf, coords in pool:
                        if not continuous_motion(last_box, coords, dt, width, height):
                            continue
                        crop = self._crop(frame, coords)
                        if crop is None:
                            continue
                        feat = self.feature(crop)
                        score = float(reference @ feat)
                        same_sim = float(anchor @ feat)
                        ok_confirmed = ident is not None and score >= threshold and same_sim >= SAME_CAM_MIN_SIM
                        ok_raw = ident is None and score >= threshold and same_sim >= SAME_CAM_MIN_SIM
                        ok_bridge = (dt <= BRIDGE_MAX_DT and same_sim >= SAME_CAM_BRIDGE_SIM
                                     and score >= max(0.50, threshold - BRIDGE_SCORE_SLACK))
                        if not (ok_confirmed or ok_raw or ok_bridge):
                            continue
                        candidates.append((score, same_sim, ident, coords, crop, feat))
                    if candidates:
                        score, _, ident, coords, crop, feat = max(
                            candidates, key=lambda row: (row[0] + row[1], row[2] is not None)
                        )
                        matched = (score, ident, coords, crop, feat, ident is not None)

                if matched is None:
                    fast_track_ok = False
                    continue

                score, ident, coords, crop, feat, next_fast_ok = matched
                if clip is None:
                    clip = dict(start=at, end=at, media=media, edge=None, samples=[], boxes=[], score=score)
                    anchor = feat
                if ident is not None:
                    active = ident
                    fast_track_ok = bool(next_fast_ok)
                else:
                    active = None
                    fast_track_ok = False
                last_box = coords
                clip['end'] = at
                clip['boxes'].append([at, coords[0]/width, coords[1]/height, coords[2]/width, coords[3]/height,
                                      int(ident) if ident is not None else None])
                near = edge(coords, width, height)
                if near and previous is False and clip['edge'] is None:
                    clip['edge'] = at
                previous = near
                if len(clip['samples']) < 4 and (not clip['samples'] or at - clip['samples'][-1]['time'] >= 1):
                    _, encoded = cv2.imencode('.jpg', cv2.resize(crop, (96, 144)))
                    clip['samples'].append(dict(time=at, image='data:image/jpeg;base64,' +
                                                base64.b64encode(encoded).decode()))
            if clip:
                clips.append(clip)
        finally:
            self.last_scan_stats = {
                'frames_read': frames_read,
                'total_grabbed': total_grabbed,
                'first_at': first_frame_at,
                'last_at': last_frame_at,
            }
            capture.release()
        infer_occluded_exits(clips, last_at)
        return clips


def _has_mp4_ftyp(target):
    try:
        with target.open('rb') as fh:
            header = fh.read(16)
    except OSError:
        return False
    if len(header) < 12 or header[4:8] != b'ftyp':
        return False
    box_size = int.from_bytes(header[:4], 'big')
    return (box_size >= 12 or box_size == 1) and header[8:12] not in _STILL_IMAGE_BRANDS


def probe_media(path):
    """Probe a local MP4 video file via container check, ffprobe, and OpenCV frame decode."""
    target = Path(path)
    try:
        if not target.is_file() or target.stat().st_size <= 0:
            return False, None
    except OSError:
        return False, None
    if not _has_mp4_ftyp(target):
        return False, None

    ffprobe_dur = None
    try:
        result = subprocess.run(
            ['ffprobe', '-v', 'error', '-select_streams', 'v:0',
             '-show_entries', 'stream=codec_type,codec_name,duration:format=format_name,duration',
             '-of', 'json', str(target)],
            capture_output=True, text=True, timeout=5,
        )
        if result.returncode != 0 or not result.stdout.strip():
            return False, None
        info = json.loads(result.stdout)
        fmt = info.get('format') or {}
        fmt_names = {part.strip().lower() for part in str(fmt.get('format_name') or '').split(',') if part.strip()}
        video_streams = [
            s for s in (info.get('streams') or [])
            if s.get('codec_type') == 'video' and str(s.get('codec_name') or '').lower() not in _STILL_IMAGE_CODECS
        ]
        if 'mp4' not in fmt_names or not video_streams:
            return False, None
        for raw_dur in (fmt.get('duration'), video_streams[0].get('duration')):
            if raw_dur is not None:
                with contextlib.suppress(TypeError, ValueError):
                    if math.isfinite(dur := float(raw_dur)) and dur > 0:
                        ffprobe_dur = round(dur, 3)
                        break
    except FileNotFoundError:
        pass
    except (OSError, subprocess.SubprocessError, ValueError):
        return False, None

    capture = cv2.VideoCapture(str(target))
    try:
        if not capture.isOpened():
            return False, None
        ok, frame = capture.read()
        if not ok or frame is None or frame.size == 0:
            return False, None
        if ffprobe_dur is not None:
            return True, ffprobe_dur
        fps, frames = capture.get(cv2.CAP_PROP_FPS), capture.get(cv2.CAP_PROP_FRAME_COUNT)
        if math.isfinite(fps) and fps > 0 and math.isfinite(frames) and frames > 0:
            return True, round(frames / fps, 3)
        return True, None
    except Exception:
        return False, None
    finally:
        capture.release()


def record(url, path, duration, time_fn=None, *, cancel_event=None):
    """Capture an RTSP stream to MP4 and return calibrated (estimated) timing metadata."""
    clock, target = time_fn or time.time, Path(path)
    started_at, first_frame_at, timed_out = float(clock()), None, threading.Event()
    proc = subprocess.Popen(
        ['ffmpeg', '-nostdin', '-loglevel', 'error', '-rtsp_transport', 'tcp',
         '-i', url, '-t', str(duration), '-an', '-c:v', 'libx264',
         '-pix_fmt', 'yuv420p', '-movflags', '+faststart', '-progress', 'pipe:1', '-nostats', str(target)],
        stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
    )

    def _on_timeout():
        timed_out.set()
        with contextlib.suppress(OSError):
            proc.kill()

    timer = threading.Timer(float(duration) + 20.0, _on_timeout)
    timer.start()

    def _drain_stderr():
        if proc.stderr is not None:
            with contextlib.suppress(OSError):
                proc.stderr.read()

    err_thread = threading.Thread(target=_drain_stderr, daemon=True)
    err_thread.start()
    try:
        if proc.stdout is not None:
            for line in proc.stdout:
                if cancel_event is not None and cancel_event.is_set():
                    with contextlib.suppress(OSError):
                        proc.kill()
                    break
                if first_frame_at is None:
                    stripped = line.strip()
                    if stripped.startswith('frame='):
                        with contextlib.suppress(ValueError):
                            if int(stripped.split('=', 1)[1].strip()) >= 1:
                                first_frame_at = float(clock())
                    elif stripped.startswith(('out_time_us=', 'out_time_ms=')):
                        with contextlib.suppress(ValueError):
                            if int(stripped.split('=', 1)[1].strip()) > 0:
                                first_frame_at = float(clock())
        returncode = proc.wait(timeout=5.0)
        err_thread.join(timeout=2.0)
    except Exception:
        with contextlib.suppress(Exception):
            proc.kill()
            proc.wait(timeout=5.0)
        target.unlink(missing_ok=True)
        raise ValueError('RTSP 录像采集失败，请检查连接与授权')
    finally:
        timer.cancel()

    if cancel_event is not None and cancel_event.is_set():
        target.unlink(missing_ok=True)
        raise ValueError('RTSP 录像采集已取消')
    finished_at = float(clock())
    if timed_out.is_set():
        target.unlink(missing_ok=True)
        raise ValueError('RTSP 录像采集超时，请检查连接与授权')
    if returncode != 0:
        target.unlink(missing_ok=True)
        raise ValueError('RTSP 录像采集失败，请检查连接与授权')
    valid, actual_dur = probe_media(target)
    if not valid:
        target.unlink(missing_ok=True)
        raise ValueError('RTSP 录像采集失败：未解码到有效视频帧')

    if first_frame_at is not None:
        captured_at, time_basis = first_frame_at, 'rtsp_first_frame_estimated'
    elif actual_dur is not None and (finished_at - started_at) > actual_dur + 0.2:
        captured_at, time_basis = max(started_at, finished_at - actual_dur), 'rtsp_finish_backcalc_estimated'
    else:
        captured_at, time_basis = started_at, 'rtsp_capture_estimated'
    return {'captured_at': captured_at, 'duration': actual_dur, 'time_estimated': True, 'time_basis': time_basis}
