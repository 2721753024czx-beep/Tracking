"""Model and media adapter for the 3.1 search service."""

import base64
import subprocess
import threading
from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO
from ultralytics.trackers.track import on_predict_postprocess_end, register_tracker

from tracking3.reid import OSNetEncoder
from search import CLIP_GAP, edge, infer_occluded_exits

RETAIN_CONFIDENCE = 0.25
SAME_CAM_MIN_SIM = 0.58
SAME_CAM_BRIDGE_SIM = 0.80
BRIDGE_MAX_DT = 0.55
BRIDGE_SCORE_SLACK = 0.10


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
    def __init__(self, detector, reid):
        self.model = YOLO(detector)
        self.encoder = OSNetEncoder(reid)
        self._scan_lock = threading.Lock()
        self._feature_lock = threading.Lock()
        self._raw = None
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
            return np.asarray(self.encoder.extract(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)))

    def _crop(self, frame, coords):
        x1, y1, x2, y2 = map(int, coords)
        crop = frame[max(0, y1):y2, max(0, x1):x2]
        return crop if crop.size else None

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
            clips = self._scan_locked(source, start, end, reference, media, threshold)
        yield from clips

    def _scan_locked(self, source, start, end, reference, media, threshold):
        capture = cv2.VideoCapture(str(source))
        if not capture.isOpened():
            raise ValueError('无法读取录像')
        self.model.predictor = None
        capture.set(cv2.CAP_PROP_POS_MSEC, start * 1000)
        interval = max(1, round(capture.get(cv2.CAP_PROP_FPS) / 4))
        active = None
        previous = None
        last_box = None
        anchor = None
        clip = None
        clips = []
        last_at = None
        index = 0
        try:
            while True:
                ok = capture.grab()
                if not ok:
                    break
                index += 1
                if (index - 1) % interval:
                    continue
                at = capture.get(cv2.CAP_PROP_POS_MSEC) / 1000
                if at > end:
                    break
                last_at = at
                ok, frame = capture.retrieve()
                if not ok:
                    raise ValueError('录像解码失败')
                if clip and at - clip['end'] > CLIP_GAP:
                    clips.append(clip)
                    clip, active, previous, last_box, anchor = None, None, None, None, None
                tracked, raw = self._track_frame(frame)
                height, width = frame.shape[:2]
                matched = None
                rejected_active = None

                # 1. Fast path: active ByteTrack ID is present in this frame.
                if clip is not None and active is not None:
                    for ident, conf, coords in tracked:
                        if ident != active:
                            continue
                        crop = self._crop(frame, coords)
                        if crop is None:
                            break
                        dt = at - clip['end']
                        if continuous_motion(last_box, coords, dt, width, height):
                            matched = (1.0, ident, coords, crop, None)
                        else:
                            feat = self.feature(crop)
                            score = float(reference @ feat)
                            if score >= threshold and float(anchor @ feat) >= SAME_CAM_MIN_SIM:
                                matched = (score, ident, coords, crop, feat)
                            else:
                                rejected_active = ident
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
                        candidates.append((score, ident, coords, crop, feat))
                    if candidates:
                        matched = max(candidates, key=lambda row: row[0])

                # 3. Recovery state: bridge 4fps ByteTrack drops and brief occlusion ID switches.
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
                        ok_confirmed = ident is not None and score >= threshold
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
                        matched = (score, ident, coords, crop, feat)

                if matched is None:
                    continue

                score, ident, coords, crop, feat = matched
                if clip is None:
                    clip = dict(start=at, end=at, media=media, edge=None, samples=[], boxes=[], score=score)
                    anchor = feat
                if ident is not None:
                    active = ident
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
            capture.release()
        infer_occluded_exits(clips, last_at)
        return clips


def record(url, path, duration):
    result = subprocess.run(['ffmpeg', '-nostdin', '-loglevel', 'error', '-rtsp_transport', 'tcp',
                             '-i', url, '-t', str(duration), '-an', '-c:v', 'libx264',
                             '-pix_fmt', 'yuv420p', '-movflags', '+faststart', str(path)],
                            capture_output=True, timeout=duration + 20)
    if result.returncode:
        Path(path).unlink(missing_ok=True)
        raise ValueError('RTSP 录像采集失败，请检查连接与授权')
