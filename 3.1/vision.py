"""Model and media adapter for the 3.1 search service."""

import base64
import json
import math
import subprocess
import threading
import time
from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO
from ultralytics.trackers.track import on_predict_postprocess_end, register_tracker

from tracking3.reid import OSNetEncoder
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
