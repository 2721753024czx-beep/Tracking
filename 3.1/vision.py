"""Model and media adapter for the 3.1 search service."""

import base64
import subprocess
from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO

from tracking3.reid import OSNetEncoder
from search import edge, infer_occluded_exits


class Vision:
    def __init__(self, detector, reid):
        self.model = YOLO(detector)
        self.encoder = OSNetEncoder(reid)

    def feature(self, frame):
        return np.asarray(self.encoder.extract(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)))

    def scan(self, source, start, end, reference, media, threshold):
        capture = cv2.VideoCapture(str(source))
        if not capture.isOpened():
            raise ValueError('无法读取录像')
        self.model.predictor = None
        capture.set(cv2.CAP_PROP_POS_MSEC, start * 1000)
        interval = max(1, round(capture.get(cv2.CAP_PROP_FPS) / 4))
        active = None
        previous = None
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
                if clip and at - clip['end'] > 2:
                    clips.append(clip)
                    clip, active, previous = None, None, None
                boxes = self.model.track(frame, persist=True, classes=[0], tracker='bytetrack.yaml',
                                         device='cpu', verbose=False)[0].boxes
                ids = boxes.id.tolist() if boxes.id is not None else [None] * len(boxes)
                candidates = []
                height, width = frame.shape[:2]
                for ident, coords in zip(ids, boxes.xyxy.tolist()):
                    x1, y1, x2, y2 = map(int, coords)
                    crop = frame[max(0, y1):y2, max(0, x1):x2]
                    if crop.size == 0:
                        continue
                    if active is not None:
                        if ident != active:
                            continue
                        score = 1
                    else:
                        score = float(reference @ self.feature(crop))
                        if score < threshold:
                            continue
                    candidates.append((score, ident, coords, crop))
                if not candidates:
                    continue
                score, active, coords, crop = max(candidates, key=lambda row: row[0])
                if clip is None:
                    clip = dict(start=at, end=at, media=media, edge=None, samples=[], boxes=[], score=score)
                clip['end'] = at
                clip['boxes'].append([at, coords[0]/width, coords[1]/height, coords[2]/width, coords[3]/height,
                                      int(active) if active is not None else None])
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
        yield from clips


def record(url, path, duration):
    result = subprocess.run(['ffmpeg', '-nostdin', '-loglevel', 'error', '-rtsp_transport', 'tcp',
                             '-i', url, '-t', str(duration), '-an', '-c:v', 'libx264',
                             '-pix_fmt', 'yuv420p', '-movflags', '+faststart', str(path)],
                            capture_output=True, timeout=duration + 20)
    if result.returncode:
        Path(path).unlink(missing_ok=True)
        raise ValueError('RTSP 录像采集失败，请检查连接与授权')
