"""Model and media adapter for the 3.1 search service."""

import base64
import errno
import hashlib
import importlib.util
import json
import math
import os
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from collections import defaultdict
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

from tracking_core import (
    AppearanceTracker,
    RecoveryConfig,
    TrackerConfig,
    appearance_score,
    apply_low_conf_recovery,
    box_quality_metrics,
    clamp_box,
    frame_quality,
    normalize,
    plan_low_conf_recovery,
    prototypes,
)
from search import CLIP_GAP, TIME_EPS, edge, infer_occluded_exits

RETAIN_CONFIDENCE = 0.25
SAME_CAM_MIN_SIM = 0.58
SAME_CAM_BRIDGE_SIM = 0.80
BRIDGE_MAX_DT = 0.55
BRIDGE_SCORE_SLACK = 0.10
FAST_PATH_MIN_MAX_DT = 0.40
FAST_PATH_MAX_DT_CAP = 0.50
FAST_PATH_DT_MULT = 1.6
_STILL_IMAGE_BRANDS = {b'heic', b'heix', b'mif1', b'msf1', b'avif', b'avis'}
_STILL_IMAGE_CODECS = {'png', 'bmp', 'webp', 'gif', 'tiff', 'ppm', 'pgm', 'pbm'}

_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)
_REID_BACKENDS = ('auto', 'onnx', 'torch')
_REID_BATCH_SIZE = 32
_LOW_CONF_CROP_CACHE_MAX_BYTES = 32 * 1024 * 1024
_EXPORT_LOCK = threading.Lock()

CORE_TRACKER_CONFIG = TrackerConfig(
    high_conf_thresh=0.25,
    low_conf_thresh=0.15,
    stage2_min_iou=0.25,
    stage2_min_cos=0.58,
)
CORE_DET_MIN_CONF = 0.05


def _preprocess_reid_rgb(rgb: np.ndarray) -> np.ndarray:
    """Stretch-bilinear RGB 128x256 + ImageNet normalization (NCHW float32)."""
    if rgb.ndim != 3 or rgb.shape[2] != 3 or not rgb.size:
        raise ValueError('目标图像必须为非空RGB图像')
    resized = Image.fromarray(rgb).resize((128, 256), Image.Resampling.BILINEAR)
    arr = np.asarray(resized, dtype=np.float32) / 255.0
    arr = (arr - _MEAN) / _STD
    return arr.transpose(2, 0, 1)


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
    inputs = session.get_inputs()
    outputs = session.get_outputs()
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
            e for e in (
                getattr(errno, 'EXDEV', None),
                getattr(errno, 'EOPNOTSUPP', None),
                getattr(errno, 'ENOTSUP', None),
                getattr(errno, 'EPERM', None),
            ) if e is not None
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
            orig_fn = None
            onnx_proto_utils = None
            # When the optional Python `onnx` package is absent, PyTorch's C++
            # TorchScript serializer still emits a valid standard-op protobuf
            # whenever `custom_opsets` is empty; validate natively with ORT below.
            if importlib.util.find_spec('onnx') is None:
                try:
                    from torch.onnx._internal.torchscript_exporter import onnx_proto_utils as _opu
                except ImportError:
                    _opu = None
                if _opu is not None and hasattr(_opu, '_add_onnxscript_fn'):
                    onnx_proto_utils = _opu
                    orig_fn = _opu._add_onnxscript_fn

                    def _passthrough(model_bytes: bytes, custom_opsets):
                        if custom_opsets:
                            raise RuntimeError(f'缺少 onnx 包且存在 custom_opsets：{custom_opsets}')
                        return model_bytes

                    _opu._add_onnxscript_fn = _passthrough
            try:
                torch_mod.onnx.export(
                    model,
                    (dummy,),
                    str(temporary),
                    input_names=['images'],
                    output_names=['embeddings'],
                    dynamic_axes={'images': {0: 'batch'}, 'embeddings': {0: 'batch'}},
                    opset_version=int(opset),
                    do_constant_folding=True,
                    dynamo=False,
                )
            finally:
                if onnx_proto_utils is not None and orig_fn is not None:
                    onnx_proto_utils._add_onnxscript_fn = orig_fn

        sess, input_name = _create_ort_session(temporary)
        probe = np.zeros((1, 3, 256, 128), dtype=np.float32)
        probe_out = sess.run(None, {input_name: probe})[0]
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
    """OSNet x0.25 CPU ONNX Runtime adapter with automatic PyTorch CPU fallback.

    Reuses public ``tracking3.vendor.osnet`` without touching or modifying source ``.pth`` weights.
    Never silently falls back to HSV histograms.
    """

    def __init__(self, weights, *, backend: str = 'auto', cache_dir=None, batch_size: int = _REID_BATCH_SIZE):
        if backend not in _REID_BACKENDS:
            raise ValueError(f'未知OSNet推理后端：{backend}')
        if int(batch_size) < 1:
            raise ValueError('batch_size 必须为正整数')
        weights_path = Path(weights)
        if not weights_path.is_file():
            raise ValueError(f'OSNet权重不存在：{weights_path}')

        self.weights_path = weights_path
        self.batch_size = int(batch_size)
        self.lock = threading.Lock()
        self.torch = None
        self._model = None
        self.ort_session = None
        self.ort_input_name = None
        self.onnx_path = None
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
            self.onnx_path = weights_path
            self.backend = 'onnx'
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
                    try:
                        self.ort_session, self.ort_input_name = _create_ort_session(cached_onnx)
                        self.onnx_path = cached_onnx
                        self.backend = 'onnx'
                        return
                    except Exception:
                        # Corrupt/stale cache entry; rebuild below or fall back cleanly.
                        pass

                torch_mod, model = _load_torch_osnet_x0_25(weights_path)
                try:
                    exported = _export_osnet_onnx_atomic(weights_path, cached_onnx, torch_mod, model)
                    self.ort_session, self.ort_input_name = _create_ort_session(exported)
                    self.onnx_path = exported
                    self.backend = 'onnx'
                    return
                except Exception:
                    if backend == 'onnx':
                        raise
                    # Auto fallback to validated PyTorch CPU model (never HSV).
                    self.torch, self._model = torch_mod, model
                    self.backend = 'torch'
                    return

        self.torch, self._model = _load_torch_osnet_x0_25(weights_path)
        self.backend = 'torch'

    def _forward_chunk(self, chunk: np.ndarray) -> np.ndarray:
        if self.ort_session is not None:
            arr = np.ascontiguousarray(chunk, dtype=np.float32)
            return self.ort_session.run(None, {self.ort_input_name: arr})[0]
        tensor = self.torch.from_numpy(np.ascontiguousarray(chunk))
        return self._model(tensor).cpu().numpy()

    def extract(self, rgb: np.ndarray) -> list[float]:
        arr = _preprocess_reid_rgb(rgb)
        if self.ort_session is not None:
            with self.lock:
                vector = self._forward_chunk(arr[None])[0]
        else:
            with self.lock, self.torch.inference_mode():
                vector = self._forward_chunk(arr[None])[0]
        if vector.shape != (512,) or not np.isfinite(vector).all():
            raise ValueError('OSNet未返回有效512维特征')
        norm = float(np.linalg.norm(vector))
        if norm <= 0.0:
            raise ValueError('OSNet返回零特征')
        return (vector / norm).astype(float).tolist()

    def extract_batch_np(self, rgb_list, *, batch_size: int | None = None) -> np.ndarray:
        if not rgb_list:
            return np.zeros((0, 512), dtype=np.float64)
        bs = int(batch_size or self.batch_size)
        if bs < 1:
            raise ValueError('batch_size 必须为正整数')
        arrays = [_preprocess_reid_rgb(rgb) for rgb in rgb_list]
        chunks = []
        if self.ort_session is not None:
            with self.lock:
                for offset in range(0, len(arrays), bs):
                    vecs = self._forward_chunk(np.stack(arrays[offset:offset + bs], axis=0))
                    chunks.append(vecs)
        else:
            with self.lock, self.torch.inference_mode():
                for offset in range(0, len(arrays), bs):
                    vecs = self._forward_chunk(np.stack(arrays[offset:offset + bs], axis=0))
                    chunks.append(vecs)
        stacked = np.vstack(chunks).astype(np.float64)
        if stacked.ndim != 2 or stacked.shape[1] != 512 or not np.isfinite(stacked).all():
            raise ValueError('OSNet批推理未返回有效512维特征')
        norms = np.linalg.norm(stacked, axis=1, keepdims=True)
        if not np.isfinite(norms).all() or (norms <= 0.0).any():
            raise ValueError('OSNet批推理返回零特征')
        return stacked / norms

    def extract_batch(self, rgb_list, *, batch_size: int | None = None) -> list[list[float]]:
        return self.extract_batch_np(rgb_list, batch_size=batch_size).tolist()


def box_iou(first, second):
    x1 = max(first[0], second[0])
    y1 = max(first[1], second[1])
    x2 = min(first[2], second[2])
    y2 = min(first[3], second[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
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
    prev_h = max(1.0, y2 - y1)
    cur_h = max(1.0, d - b)
    scale = cur_h / prev_h
    if not (0.4 <= scale <= 2.5):
        return False
    ref_h = max(prev_h, cur_h)
    step = max(0.25, float(dt))
    dx = abs(((a + c) - (x1 + x2)) / 2)
    dy = abs(((b + d) - (y1 + y2)) / 2)
    max_dx = min(0.55 * width, ref_h * (0.6 + 2.4 * step))
    max_dy = min(0.35 * height, ref_h * (0.4 + 1.2 * step))
    return dx <= max_dx and dy <= max_dy


class Vision:
    def __init__(self, detector, reid, *, reid_backend='auto', reid_cache_dir=None):
        self.model = YOLO(detector)
        self.encoder = OSNetORTAdapter(reid, backend=reid_backend, cache_dir=reid_cache_dir)
        self._scan_lock = threading.Lock()
        self._feature_lock = threading.Lock()
        self._raw = None
        self.last_scan_stats = None
        register_tracker(self.model, persist=True)
        callbacks = self.model.callbacks['on_predict_postprocess_end']
        position = next(i for i, cb in enumerate(callbacks)
                        if getattr(cb, 'func', None) is on_predict_postprocess_end)
        callbacks.insert(position, self._capture_raw)
        self._callback_order = tuple(getattr(cb, 'func', cb) for cb in callbacks)

    def _capture_raw(self, predictor):
        if len(predictor.results) != 1:
            raise ValueError('检测批次不符合单帧索引要求')
        boxes = predictor.results[0].boxes
        self._raw = [
            (coords, float(conf))
            for coords, conf, cls in zip(
                boxes.xyxy.cpu().tolist(),
                boxes.conf.cpu().tolist(),
                boxes.cls.cpu().tolist(),
            )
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
        x1, y1, x2, y2 = int(math.floor(clamped[0])), int(math.floor(clamped[1])), int(math.ceil(clamped[2])), int(math.ceil(clamped[3]))
        x1 = max(0, min(w - 1, x1))
        y1 = max(0, min(h - 1, y1))
        x2 = max(x1 + 1, min(w, x2))
        y2 = max(y1 + 1, min(h, y2))
        crop_bgr = frame_bgr[y1:y2, x1:x2]
        if crop_bgr.size == 0:
            return None
        return cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2RGB)

    def _predict_frame(self, frame):
        """Run person detection at conf>=0.05 without ByteTrack state."""
        result = self.model.predict(
            frame,
            classes=[0],
            conf=CORE_DET_MIN_CONF,
            device='cpu',
            verbose=False,
        )[0]
        boxes = result.boxes
        if boxes is None or len(boxes) == 0:
            return []
        h, w = frame.shape[:2]
        dets = []
        for coords, conf, cls in zip(
            boxes.xyxy.cpu().tolist(),
            boxes.conf.cpu().tolist(),
            boxes.cls.cpu().tolist(),
        ):
            if int(cls) != 0:
                continue
            c = float(conf)
            if c < CORE_DET_MIN_CONF:
                continue
            clamped = clamp_box(coords, w, h)
            if clamped is not None:
                dets.append((clamped, c))
        return dets

    def _track_frame(self, frame):
        self._raw = None
        result = self.model.track(frame, persist=True, classes=[0], tracker='bytetrack.yaml',
                                  device='cpu', verbose=False)[0]
        order = tuple(getattr(cb, 'func', cb) for cb in self.model.callbacks['on_predict_postprocess_end'])
        if order != self._callback_order or self._raw is None:
            raise ValueError('检测跟踪回调已变化，请核对 SDK 后重试')
        boxes = result.boxes
        coords = boxes.xyxy.cpu().tolist()
        confs = boxes.conf.cpu().tolist()
        ids = boxes.id.cpu().tolist() if boxes.id is not None else [None] * len(coords)
        tracked = [(int(ident), float(conf), box)
                   for ident, conf, box in zip(ids, confs, coords)
                   if ident is not None]
        return tracked, self._raw

    def scan(self, source, start, end, reference, media, threshold):
        with self._scan_lock:
            use_legacy = (
                type(self)._track_frame is not Vision._track_frame
                and type(self)._scan_with_core is Vision._scan_with_core
            )
            if use_legacy:
                clips = self._scan_locked(source, start, end, reference, media, threshold)
            else:
                clips = self._scan_with_core(source, start, end, reference, media, threshold)
        yield from clips

    def _encode_sample_jpeg_from_rgb(self, rgb_crop: np.ndarray) -> str:
        """Encode an RGB crop as a 96x144 JPEG Data URL via BGR conversion (prevents blue-face)."""
        bgr_crop = cv2.cvtColor(rgb_crop, cv2.COLOR_RGB2BGR)
        _, encoded = cv2.imencode('.jpg', cv2.resize(bgr_crop, (96, 144)))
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
            qual = float(pt.get('quality_score', 0.0))
            is_primary = 0 if pt.get('is_recovered') else 1
            priority = (is_primary, sim * 0.65 + qual * 0.35, float(pt['confidence']), -idx)
            candidates.append((priority, pt))
        if not candidates:
            return []
        candidates.sort(key=lambda item: item[0], reverse=True)
        chosen = []
        for _, pt in candidates:
            t = float(pt['media_s'])
            if all(abs(t - float(existing['media_s'])) >= 1.0 - TIME_EPS for existing in chosen):
                chosen.append(pt)
                if len(chosen) >= max_samples:
                    break
        if not chosen:
            chosen.append(candidates[0][1])
        chosen.sort(key=lambda pt: (float(pt['media_s']), int(pt['frame_index'])))
        return [
            {'time': float(pt['media_s']), 'image': self._encode_sample_jpeg_from_rgb(pt['rgb_crop'])}
            for pt in chosen
        ]

    @staticmethod
    def _assign_person_slots(track_entries: list[dict]) -> dict[str, int]:
        """Assign distinct person_slot IDs to tracks coexisting on the same frame or overlapping in time.

        Non-overlapping tracks (e.g. single person disappearing and reappearing) reuse a compatible
        slot (preferring highest prototype similarity) so merge_clips and occluded-exit revocation work.
        """
        ordered = sorted(track_entries, key=lambda item: (item['start'], item['end'], item['oid']))
        slots: list[dict] = []  # [{'slot': int, 'end': float, 'frames': set[int], 'protos': np.ndarray}]
        assigned: dict[str, int] = {}

        for entry in ordered:
            t_start = float(entry['start'])
            t_end = float(entry['end'])
            t_frames = entry['frames']
            t_protos = normalize(np.asarray(entry['protos'], dtype=np.float64))
            if t_protos.ndim == 1:
                t_protos = t_protos[None, :]

            best_slot_idx = None
            best_key = None
            for idx, sl in enumerate(slots):
                # Coexisting on any sampled frame or strictly overlapping time interval -> distinct person.
                if not t_frames.isdisjoint(sl['frames']):
                    continue
                if sl['end'] > t_start - TIME_EPS:
                    continue
                sim = float(np.max(t_protos @ sl['protos'].T))
                gap_s = max(0.0, t_start - sl['end'])
                key = (sim, -gap_s)
                if best_key is None or key > best_key:
                    best_key = key
                    best_slot_idx = idx

            if best_slot_idx is None:
                slot_id = len(slots)
                slots.append({
                    'slot': slot_id,
                    'end': t_end,
                    'frames': set(t_frames),
                    'protos': t_protos,
                })
                assigned[entry['oid']] = slot_id
            else:
                sl = slots[best_slot_idx]
                sl['end'] = max(sl['end'], t_end)
                sl['frames'].update(t_frames)
                sl['protos'] = np.vstack([sl['protos'], t_protos])
                assigned[entry['oid']] = sl['slot']

        return assigned

    def _scan_with_core(self, source, start, end, reference, media, threshold):
        """Scan [start, end] using tracking_core (AppearanceTracker + k3-max + C1) and batched OSNet."""
        self.last_scan_stats = {
            'frames_read': 0,
            'total_grabbed': 0,
            'first_at': None,
            'last_at': None,
        }
        start = max(0.0, float(start))
        end = float(end)
        if not (math.isfinite(start) and math.isfinite(end)) or start >= end:
            return []

        ref_arr = np.asarray(reference, dtype=np.float64)
        ref_norm = float(np.linalg.norm(ref_arr))
        if ref_arr.ndim != 1 or ref_arr.size == 0 or not math.isfinite(ref_norm) or ref_norm <= 1e-12:
            return []
        ref_unit = ref_arr / ref_norm

        capture = cv2.VideoCapture(str(source))
        if not capture.isOpened():
            raise ValueError('无法读取录像')

        fps = capture.get(cv2.CAP_PROP_FPS)
        eff_fps = fps if math.isfinite(fps) and fps > 0 else 25.0
        interval = max(1, round(eff_fps / 4))
        capture.set(cv2.CAP_PROP_POS_MSEC, start * 1000)

        sampled_frames = []
        tracker_crops: list[np.ndarray] = []
        low_conf_by_frame: dict[int, list[tuple[list[float], float]]] = {}
        low_conf_crop_cache: dict[tuple[int, int], np.ndarray] = {}
        low_conf_cache_bytes = 0
        last_at = None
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
                at = capture.get(cv2.CAP_PROP_POS_MSEC) / 1000.0
                if not math.isfinite(at):
                    continue
                if not started:
                    if at < start - TIME_EPS:
                        continue
                    started = True
                    index = 0
                elif last_at is not None and at < last_at - TIME_EPS:
                    continue
                index += 1
                if (index - 1) % interval:
                    continue
                if at > end:
                    break
                last_at = at
                ok, frame = capture.retrieve()
                if not ok or frame is None or frame.size == 0:
                    raise ValueError('录像解码失败')
                fidx = frames_read
                frames_read += 1
                if first_frame_at is None:
                    first_frame_at = at
                last_frame_at = at

                height, width = frame.shape[:2]
                raw_dets = self._predict_frame(frame)
                tr_boxes = []
                tr_confs = []
                tr_crop_indices = []
                low_list = []

                for box, conf in raw_dets:
                    if conf >= CORE_TRACKER_CONFIG.low_conf_thresh:
                        rgb_crop = self._crop_rgb(frame, box)
                        if rgb_crop is not None:
                            tr_crop_indices.append(len(tracker_crops))
                            tracker_crops.append(rgb_crop)
                            tr_boxes.append(box)
                            tr_confs.append(conf)
                    if CORE_DET_MIN_CONF <= conf < CORE_TRACKER_CONFIG.high_conf_thresh:
                        cidx = len(low_list)
                        low_list.append((box, conf))
                        rgb_low = self._crop_rgb(frame, box)
                        if rgb_low is not None and low_conf_cache_bytes + rgb_low.nbytes <= _LOW_CONF_CROP_CACHE_MAX_BYTES:
                            low_conf_crop_cache[(fidx, cidx)] = rgb_low
                            low_conf_cache_bytes += rgb_low.nbytes

                if low_list:
                    low_conf_by_frame[fidx] = low_list

                sampled_frames.append({
                    'frame_index': fidx,
                    'media_s': at,
                    'width': width,
                    'height': height,
                    'boxes': tr_boxes,
                    'confs': tr_confs,
                    'crop_indices': tr_crop_indices,
                })
        finally:
            self.last_scan_stats = {
                'frames_read': frames_read,
                'total_grabbed': total_grabbed,
                'first_at': first_frame_at,
                'last_at': last_frame_at,
            }
            capture.release()

        if not sampled_frames:
            return []

        # Pass 2: Cross-frame batched OSNet feature extraction (batch=32).
        all_vecs = self.features_batch(tracker_crops, batch_size=_REID_BATCH_SIZE)

        # Pass 3: AppearanceTracker online association with audited parameters.
        tracker = AppearanceTracker(CORE_TRACKER_CONFIG)
        index_frames = []
        feature_records = []
        obs_bounds: dict[str, list[float]] = {}
        obs_local_track: dict[str, int] = {}
        points_by_oid: dict[str, list[dict]] = defaultdict(list)

        for sf in sampled_frames:
            fidx = sf['frame_index']
            at = sf['media_s']
            w, h = sf['width'], sf['height']
            boxes = sf['boxes']
            confs = sf['confs']
            crop_indices = sf['crop_indices']
            frame_dets = []
            if boxes:
                vecs = all_vecs[crop_indices]
                qualities = box_quality_metrics(boxes, w, h)
                tids = tracker.update(
                    boxes,
                    confs,
                    vecs,
                    media_s=at,
                    frame_index=fidx,
                    width=w,
                    height=h,
                    qualities=qualities,
                )
                for det_i, tid in enumerate(tids):
                    if tid is None:
                        continue
                    oid = f't{tid}'
                    obs_local_track[oid] = int(tid)
                    vec = vecs[det_i]
                    box = boxes[det_i]
                    conf = float(confs[det_i])
                    qual = qualities[det_i]
                    frame_dets.append({
                        'observation_id': oid,
                        'local_track': str(tid),
                        'box': list(box),
                        'confidence': conf,
                        'quality': qual,
                        'detection_kind': 'tracked',
                    })
                    rec = {
                        'vector': vec.tolist(),
                        'box': list(box),
                        'frame_index': fidx,
                        'media_s': at,
                        'confidence': conf,
                        'observation_id': oid,
                        'local_track': str(tid),
                        'quality': qual,
                    }
                    feature_records.append(rec)
                    if oid not in obs_bounds:
                        obs_bounds[oid] = [at, at]
                    else:
                        obs_bounds[oid][0] = min(obs_bounds[oid][0], at)
                        obs_bounds[oid][1] = max(obs_bounds[oid][1], at)
                    points_by_oid[oid].append({
                        'frame_index': fidx,
                        'media_s': at,
                        'box': list(box),
                        'width': w,
                        'height': h,
                        'confidence': conf,
                        'tid': int(tid),
                        'vector': vec,
                        'quality_score': frame_quality(rec),
                        'rgb_crop': tracker_crops[crop_indices[det_i]],
                        'is_recovered': False,
                    })
            else:
                tracker.update([], [], [], media_s=at, frame_index=fidx, width=w, height=h, qualities=[])

            index_frames.append({
                'frame_index': fidx,
                'media_s': at,
                'width': w,
                'height': h,
                'detections': frame_dets,
            })

        if not obs_bounds:
            return []

        observations = [
            {
                'id': oid,
                'local_track': str(obs_local_track[oid]),
                'start': bounds[0],
                'end': bounds[1],
            }
            for oid, bounds in obs_bounds.items()
        ]

        # Pass 4: Build k3-max prototypes BEFORE C1 (strict invariant: C1 never alters prototypes).
        recs_by_oid: dict[str, list[dict]] = defaultdict(list)
        for rec in feature_records:
            recs_by_oid[rec['observation_id']].append(rec)

        track_protos: dict[str, list[list[float]]] = {}
        track_feature: dict[str, list[float]] = {}
        track_score: dict[str, float] = {}
        for oid, recs in recs_by_oid.items():
            protos = prototypes(recs, count=3)
            feat_single = prototypes(recs, count=1)
            track_protos[oid] = protos
            track_feature[oid] = feat_single[0] if feat_single else protos[0]
            track_score[oid] = appearance_score(
                ref_unit,
                {'prototypes': protos, 'prototype_aggregation': 'max'},
            )

        # Pass 5: C1 low-confidence recovery (plan -> on-demand batched ReID -> apply).
        plan = plan_low_conf_recovery(
            index_frames,
            observations,
            feature_records,
            low_conf_by_frame,
            config=RecoveryConfig(),
        )
        if not plan.is_empty:
            c1_crops: list[np.ndarray | None] = []
            missing_keys = []
            for key in plan.ordered_keys:
                cached = low_conf_crop_cache.get((key.frame_index, key.candidate_index))
                if cached is None:
                    missing_keys.append((len(c1_crops), key))
                c1_crops.append(cached)

            if missing_keys:
                needed_fidx = {key.frame_index for _, key in missing_keys}
                recap = cv2.VideoCapture(str(source))
                if recap.isOpened():
                    try:
                        recap.set(cv2.CAP_PROP_POS_MSEC, start * 1000)
                        r_started = False
                        r_index = 0
                        r_last_at = None
                        r_fidx = 0
                        frame_cache = {}
                        while r_fidx <= max(needed_fidx):
                            if not recap.grab():
                                break
                            r_at = recap.get(cv2.CAP_PROP_POS_MSEC) / 1000.0
                            if not math.isfinite(r_at):
                                continue
                            if not r_started:
                                if r_at < start - TIME_EPS:
                                    continue
                                r_started = True
                                r_index = 0
                            elif r_last_at is not None and r_at < r_last_at - TIME_EPS:
                                continue
                            r_index += 1
                            if (r_index - 1) % interval:
                                continue
                            if r_at > end:
                                break
                            r_last_at = r_at
                            if r_fidx in needed_fidx:
                                ok_r, r_frame = recap.retrieve()
                                if ok_r and r_frame is not None and r_frame.size > 0:
                                    frame_cache[r_fidx] = r_frame
                            r_fidx += 1
                        for pos, key in missing_keys:
                            r_frame = frame_cache.get(key.frame_index)
                            if r_frame is not None:
                                c1_crops[pos] = self._crop_rgb(r_frame, key.box)
                    finally:
                        recap.release()

            valid_positions = [i for i, crop in enumerate(c1_crops) if crop is not None]
            c1_vectors: list[np.ndarray | None] = [None] * len(plan.ordered_keys)
            if valid_positions:
                valid_vecs = self.features_batch(
                    [c1_crops[i] for i in valid_positions],
                    batch_size=_REID_BATCH_SIZE,
                )
                for i, vec in zip(valid_positions, valid_vecs):
                    c1_vectors[i] = vec

            _, _, added_records, _ = apply_low_conf_recovery(plan, c1_vectors)
            frame_meta_by_fidx = {sf['frame_index']: sf for sf in sampled_frames}
            c1_crop_by_box: dict[tuple[int, tuple[float, ...]], np.ndarray] = {}
            for key, crop in zip(plan.ordered_keys, c1_crops):
                if crop is not None:
                    c1_crop_by_box[(key.frame_index, tuple(round(v, 2) for v in key.box))] = crop

            for arec in added_records:
                oid = arec['observation_id']
                fidx = int(arec['frame_index'])
                sf = frame_meta_by_fidx[fidx]
                vec = np.asarray(arec['vector'], dtype=np.float64)
                box_key = (fidx, tuple(round(float(v), 2) for v in arec['box']))
                points_by_oid[oid].append({
                    'frame_index': fidx,
                    'media_s': float(arec['media_s']),
                    'box': list(arec['box']),
                    'width': sf['width'],
                    'height': sf['height'],
                    'confidence': float(arec['confidence']),
                    'tid': obs_local_track[oid],
                    'vector': vec,
                    'quality_score': frame_quality(arec),
                    'rgb_crop': c1_crop_by_box.get(box_key),
                    'is_recovered': True,
                })

        # Pass 6: Filter qualifying tracks, assign person_slot, and compute start/end/boxes/edge/samples
        # strictly AFTER C1 recovery in ascending time order.
        matched_tracks = []
        for oid, score in track_score.items():
            if score < threshold:
                continue
            pts = sorted(points_by_oid[oid], key=lambda pt: (float(pt['media_s']), int(pt['frame_index'])))
            if not pts:
                continue
            matched_tracks.append({
                'oid': oid,
                'tid': obs_local_track[oid],
                'score': float(score),
                'protos': track_protos[oid],
                'feature': track_feature[oid],
                'points': pts,
                'start': float(pts[0]['media_s']),
                'end': float(pts[-1]['media_s']),
                'frames': {int(pt['frame_index']) for pt in pts},
            })

        if not matched_tracks:
            return []

        slot_by_oid = self._assign_person_slots(matched_tracks)
        clips = []
        for track in matched_tracks:
            pts = track['points']
            segments = []
            cur_seg = [pts[0]]
            for pt in pts[1:]:
                if float(pt['media_s']) - float(cur_seg[-1]['media_s']) > CLIP_GAP:
                    segments.append(cur_seg)
                    cur_seg = [pt]
                else:
                    cur_seg.append(pt)
            segments.append(cur_seg)

            slot_id = slot_by_oid[track['oid']]
            for seg in segments:
                previous = None
                clip_edge = None
                boxes_out = []
                for pt in seg:
                    at_pt = float(pt['media_s'])
                    x1, y1, x2, y2 = pt['box']
                    w, h = pt['width'], pt['height']
                    boxes_out.append([
                        at_pt,
                        x1 / w,
                        y1 / h,
                        x2 / w,
                        y2 / h,
                        int(pt['tid']) if not pt['is_recovered'] else None,
                    ])
                    near = edge(pt['box'], w, h)
                    if near and previous is False and clip_edge is None:
                        clip_edge = at_pt
                    previous = near

                clips.append({
                    'start': float(seg[0]['media_s']),
                    'end': float(seg[-1]['media_s']),
                    'media': media,
                    'edge': clip_edge,
                    'samples': self._select_samples(seg, ref_unit, max_samples=4),
                    'boxes': boxes_out,
                    'score': float(track['score']),
                    'person_slot': slot_id,
                    '_prototypes': [list(p) for p in track['protos']],
                    '_feature': list(track['feature']),
                })

        clips.sort(key=lambda item: (item['start'], item['end'], item['person_slot']))
        infer_occluded_exits(clips, last_at)
        return clips

    def _scan_locked(self, source, start, end, reference, media, threshold):
        self.last_scan_stats = {
            'frames_read': 0,
            'total_grabbed': 0,
            'first_at': None,
            'last_at': None,
        }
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

                # 1. Fast path: only when the immediately preceding sample matched the same
                # active ByteTrack ID without mismatch, PTS delta stays within max_fast_dt,
                # motion remains continuous, and detection confidence is sufficient.
                # Large PTS jumps, duplicate/backwards PTS, or low-confidence detections
                # clear the fast path and fall back to motion + dual-appearance re-verification.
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

                # 2. Search state (non-recovery): only confirmed tracks above retain confidence.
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

                # 3. Recovery / re-verification state: bridge 4fps ByteTrack drops, brief
                # occlusion ID switches, and post-raw / post-gap re-verification with both
                # motion and same-camera anchor consistency.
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
    if box_size < 12 and box_size != 1:
        return False
    if header[8:12] in _STILL_IMAGE_BRANDS:
        return False
    return True


def probe_media(path):
    """Probe a local MP4 video file via container check, ffprobe, and OpenCV frame decode.

    Returns ``(is_valid_mp4_video, duration_seconds_or_None)``. Never raises.
    """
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
            [
                'ffprobe', '-v', 'error',
                '-select_streams', 'v:0',
                '-show_entries', 'stream=codec_type,codec_name,duration:format=format_name,duration',
                '-of', 'json',
                str(target),
            ],
            capture_output=True,
            text=True,
            timeout=5,
        )
        if result.returncode != 0 or not result.stdout.strip():
            return False, None
        info = json.loads(result.stdout)
        fmt = info.get('format') or {}
        fmt_names = {part.strip().lower() for part in str(fmt.get('format_name') or '').split(',') if part.strip()}
        if 'mp4' not in fmt_names:
            return False, None
        streams = info.get('streams') or []
        video_streams = [
            s for s in streams
            if s.get('codec_type') == 'video'
            and str(s.get('codec_name') or '').lower() not in _STILL_IMAGE_CODECS
        ]
        if not video_streams:
            return False, None
        for raw_dur in (fmt.get('duration'), video_streams[0].get('duration')):
            if raw_dur is None:
                continue
            try:
                dur = float(raw_dur)
            except (TypeError, ValueError):
                continue
            if math.isfinite(dur) and dur > 0:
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
        fps = capture.get(cv2.CAP_PROP_FPS)
        frames = capture.get(cv2.CAP_PROP_FRAME_COUNT)
        if math.isfinite(fps) and fps > 0 and math.isfinite(frames) and frames > 0:
            return True, round(frames / fps, 3)
        return True, None
    except Exception:
        return False, None
    finally:
        capture.release()


def media_duration(path):
    valid, duration = probe_media(path)
    return duration if valid else None


def record(url, path, duration, time_fn=None):
    """Capture an RTSP stream to MP4 and return calibrated (estimated) timing metadata."""
    clock = time_fn or time.time
    target = Path(path)
    timeout_s = float(duration) + 20.0
    started_at = float(clock())
    first_frame_at = None
    timed_out = threading.Event()
    proc = subprocess.Popen(
        [
            'ffmpeg', '-nostdin', '-loglevel', 'error', '-rtsp_transport', 'tcp',
            '-i', url, '-t', str(duration), '-an', '-c:v', 'libx264',
            '-pix_fmt', 'yuv420p', '-movflags', '+faststart',
            '-progress', 'pipe:1', '-nostats', str(target),
        ],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )

    def _on_timeout():
        timed_out.set()
        try:
            proc.kill()
        except OSError:
            pass

    timer = threading.Timer(timeout_s, _on_timeout)
    timer.start()
    stderr_chunks = []

    def _drain_stderr():
        if proc.stderr is not None:
            try:
                stderr_chunks.append(proc.stderr.read())
            except OSError:
                pass

    err_thread = threading.Thread(target=_drain_stderr, daemon=True)
    err_thread.start()
    try:
        if proc.stdout is not None:
            for line in proc.stdout:
                if first_frame_at is None:
                    stripped = line.strip()
                    if stripped.startswith('frame='):
                        try:
                            if int(stripped.split('=', 1)[1].strip()) >= 1:
                                first_frame_at = float(clock())
                        except ValueError:
                            pass
                    elif stripped.startswith(('out_time_us=', 'out_time_ms=')):
                        try:
                            if int(stripped.split('=', 1)[1].strip()) > 0:
                                first_frame_at = float(clock())
                        except ValueError:
                            pass
        returncode = proc.wait(timeout=5.0)
        err_thread.join(timeout=2.0)
    except Exception:
        try:
            proc.kill()
            proc.wait(timeout=5.0)
        except Exception:
            pass
        target.unlink(missing_ok=True)
        raise ValueError('RTSP 录像采集失败，请检查连接与授权')
    finally:
        timer.cancel()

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
        captured_at = first_frame_at
        time_basis = 'rtsp_first_frame_estimated'
    elif actual_dur is not None and (finished_at - started_at) > actual_dur + 0.2:
        captured_at = max(started_at, finished_at - actual_dur)
        time_basis = 'rtsp_finish_backcalc_estimated'
    else:
        captured_at = started_at
        time_basis = 'rtsp_capture_estimated'

    return {
        'captured_at': captured_at,
        'duration': actual_dur,
        'time_estimated': True,
        'time_basis': time_basis,
    }
