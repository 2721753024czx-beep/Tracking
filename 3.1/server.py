import argparse
import base64
import copy
import hashlib
import json
import math
import sys
import threading
import time
import uuid
from datetime import datetime
from http.server import ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

ROOT = Path(__file__).resolve().parent
for _extra_path in (str(ROOT.parent / '4.0' / 'app'), str(ROOT.parent / '3.0' / 'app')):
    if _extra_path not in sys.path:
        sys.path.insert(0, _extra_path)

import cv2
import numpy as np

from search import TIME_EPS, follow, merge_clips, timeline
from tracking3.server import make_handler
from tracking_core import (
    RERANK_FEEDBACK,
    RERANK_NONE,
    VALID_RERANK_MODES,
    rerank_with_feedback,
    select_feedback_observations,
)
from vision import Vision, probe_media, record

MAX_JSON_BYTES = 12_000_000
MAX_UPLOAD_BYTES = 512 * 1024 * 1024
MAX_IMAGE_PIXELS = 25_000_000
MAX_FINISHED_JOBS = 20
DERIVED_CAMERA_FIELDS = ('media_duration_s', 'source_kind')
STANDARD_CAMERA_FIELDS = frozenset({
    'name', 'floor', 'recorded_at', 'offset', 'duration', 'neighbors', 'media', 'stream',
})


class ApiError(Exception):
    def __init__(self, status, code, message, field=None, headers=None, **extra):
        super().__init__(message)
        self.status = status
        self.code = code
        self.message = message
        self.field = field
        self.headers = dict(headers) if headers else None
        self.extra = extra

    def to_dict(self):
        payload = {'code': self.code, 'error': self.message}
        if self.field:
            payload['field'] = self.field
        payload.update(self.extra)
        return payload


def _is_finite_number(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def _is_empty_time_value(value):
    return value is None or (isinstance(value, str) and not value.strip())


def _cameras_etag(raw_cameras):
    canonical = json.dumps(raw_cameras, ensure_ascii=False, sort_keys=True, separators=(',', ':')).encode('utf-8')
    return f'"{hashlib.sha256(canonical).hexdigest()[:32]}"'


def _if_match_satisfied(header_val, current_etag):
    if header_val is None:
        return True
    text = header_val.strip()
    if not text:
        return False
    if text == '*':
        return True
    bare_current = current_etag.strip('"')
    for part in text.split(','):
        token = part.strip()
        if not token or token.startswith('W/'):
            continue
        if token == current_etag or token == bare_current:
            return True
    return False


def _resolve_camera_origin(camera, legacy_origin):
    rec = camera.get('recorded_at')
    if _is_finite_number(rec):
        return float(rec)
    off = camera.get('offset')
    if _is_finite_number(off):
        return float(legacy_origin) + float(off)
    return float(legacy_origin)


def _has_dual_source(camera):
    stream = camera.get('stream')
    media = camera.get('media')
    has_stream = isinstance(stream, str) and bool(stream.strip())
    has_media = isinstance(media, str) and bool(media.strip())
    return has_stream and has_media


def _parse_number(value, field, message):
    if isinstance(value, bool):
        raise ApiError(400, 'INVALID_INPUT', message, field=field)
    if isinstance(value, str):
        text = value.strip()
        if not text:
            raise ApiError(400, 'INVALID_INPUT', message, field=field)
        try:
            value = float(text)
        except ValueError as exc:
            raise ApiError(400, 'INVALID_INPUT', message, field=field) from exc
    elif isinstance(value, (int, float)):
        value = float(value)
    else:
        raise ApiError(400, 'INVALID_INPUT', message, field=field)
    if not math.isfinite(value):
        raise ApiError(400, 'INVALID_INPUT', message, field=field)
    return value


def _decode_image_data_url(data_url):
    if not isinstance(data_url, str) or ',' not in data_url:
        raise ApiError(422, 'INVALID_IMAGE', '请提供有效的目标参考图像', field='image')
    header, encoded = data_url.split(',', 1)
    if not header.lower().startswith('data:image/') or ';base64' not in header.lower():
        raise ApiError(422, 'INVALID_IMAGE', '参考图像必须为 Base64 Data URL 格式', field='image')
    try:
        raw = base64.b64decode(encoded, validate=True)
    except Exception as exc:
        raise ApiError(422, 'INVALID_IMAGE', '目标图像编码无效', field='image') from exc
    if not raw:
        raise ApiError(422, 'INVALID_IMAGE', '目标图像为空', field='image')
    frame = cv2.imdecode(np.frombuffer(raw, dtype=np.uint8), cv2.IMREAD_COLOR)
    if frame is None or frame.ndim != 3:
        raise ApiError(422, 'INVALID_IMAGE', '无法解码目标图像', field='image')
    height, width = frame.shape[:2]
    if width < 4 or height < 4 or width * height > MAX_IMAGE_PIXELS:
        raise ApiError(422, 'INVALID_IMAGE', '目标图像尺寸不符合要求', field='image')
    return frame


def _latest_ids(clips):
    if not clips:
        return []
    max_end = max(clip['end'] for clip in clips)
    return [clip['id'] for clip in clips if abs(clip['end'] - max_end) <= 1e-6]


def create_handler(
    data_dir,
    detector='yolov8n.pt',
    reid=None,
    vision_factory=None,
    record_fn=None,
    probe_fn=None,
    time_fn=None,
    max_finished_jobs=MAX_FINISHED_JOBS,
    max_upload_bytes=MAX_UPLOAD_BYTES,
):
    data_dir = Path(data_dir)
    data_dir.mkdir(parents=True, exist_ok=True)
    reid = reid or str(ROOT.parent / '3.0/app/models/osnet_x0_25_msmt17.pth')
    vision_factory = vision_factory or (lambda: Vision(detector, reid, reid_cache_dir=data_dir / '.reid_cache'))
    record_fn = record_fn or record
    probe_fn = probe_fn or probe_media
    time_fn = time_fn or time.time

    config = data_dir / 'cameras.json'
    cameras = json.loads(config.read_text()) if config.exists() else {}
    lock = threading.Lock()
    model_lock = threading.Lock()
    cache_lock = threading.Lock()
    duration_cache = {}
    jobs = {}
    finished_order = []
    active_job_id = None
    model = None

    def asset(key):
        if not isinstance(key, str):
            raise ValueError('无效的媒体标识')
        return data_dir / (uuid.UUID(key).hex + '.mp4')

    def cached_media_duration(media_key, raise_on_error=False):
        if not media_key:
            return None
        try:
            path = asset(media_key)
            stat = path.stat()
        except (ValueError, OSError):
            if raise_on_error:
                raise ValueError('录像文件不存在或无法读取')
            return None
        sig = (media_key, stat.st_mtime_ns, stat.st_size)
        with cache_lock:
            cached = duration_cache.get(media_key)
        if cached is not None and cached[0] == sig:
            cached_valid, cached_val = cached[1]
            if not cached_valid:
                if raise_on_error:
                    raise ValueError('录像文件无效或无法解码有效视频帧')
                return None
            return cached_val
        try:
            valid, dur = probe_fn(path)
        except Exception as exc:
            if raise_on_error:
                raise ValueError('录像探测失败，请检查文件是否损坏') from exc
            return None
        value = round(float(dur), 3) if valid and _is_finite_number(dur) and float(dur) > 0 else None
        with cache_lock:
            duration_cache[media_key] = (sig, (bool(valid), value))
        if not valid:
            if raise_on_error:
                raise ValueError('录像文件无效或无法解码有效视频帧')
            return None
        return value

    def camera_source_kind(camera):
        stream = (camera.get('stream') or '').strip() if isinstance(camera.get('stream'), str) else ''
        media = (camera.get('media') or '').strip() if isinstance(camera.get('media'), str) else ''
        if stream:
            return 'rtsp'
        if media:
            try:
                if asset(media).is_file():
                    return 'file'
            except ValueError:
                return 'missing'
        return 'missing'

    def enrich_cameras(raw_cameras):
        enriched = {}
        for key, cam in raw_cameras.items():
            item = dict(cam)
            kind = camera_source_kind(cam)
            item['source_kind'] = kind
            item['media_duration_s'] = cached_media_duration(cam.get('media')) if kind == 'file' else None
            enriched[key] = item
        return enriched

    def validate_and_normalize_cameras(data, existing_cameras=None):
        if not isinstance(data, dict):
            raise ApiError(400, 'INVALID_INPUT', '摄像头配置格式无效')
        normalized = {}
        existing_map = existing_cameras if isinstance(existing_cameras, dict) else {}
        for key, raw_camera in data.items():
            if not isinstance(key, str):
                raise ApiError(400, 'INVALID_INPUT', '机位标识格式无效')
            try:
                uuid.UUID(key)
            except ValueError as exc:
                raise ApiError(400, 'INVALID_INPUT', '机位标识必须为 UUID') from exc
            if not isinstance(raw_camera, dict):
                raise ApiError(400, 'INVALID_INPUT', '机位配置项格式无效')

            prev = existing_map.get(key)
            camera = {}
            # Preserve unedited custom/extended fields from existing camera config.
            if isinstance(prev, dict):
                for prev_k, prev_v in prev.items():
                    if prev_k not in STANDARD_CAMERA_FIELDS and prev_k not in DERIVED_CAMERA_FIELDS:
                        camera[prev_k] = copy.deepcopy(prev_v)
            for raw_k, raw_v in raw_camera.items():
                if raw_k not in DERIVED_CAMERA_FIELDS:
                    camera[raw_k] = copy.deepcopy(raw_v)

            name = camera.get('name')
            if not isinstance(name, str) or not name.strip():
                raise ApiError(400, 'INVALID_INPUT', '请核对机位名称、时间偏移和采集时长', field='name')
            camera['name'] = name.strip()

            has_rec_key = 'recorded_at' in raw_camera
            has_off_key = 'offset' in raw_camera

            if 'recorded_at' in camera:
                if _is_empty_time_value(camera['recorded_at']):
                    camera.pop('recorded_at', None)
                elif _is_finite_number(camera['recorded_at']):
                    camera['recorded_at'] = float(camera['recorded_at'])
                else:
                    raise ApiError(400, 'INVALID_INPUT', '请核对机位名称、时间偏移和采集时长', field='recorded_at')

            if 'offset' in camera:
                if _is_empty_time_value(camera['offset']):
                    camera.pop('offset', None)
                elif _is_finite_number(camera['offset']):
                    camera['offset'] = float(camera['offset'])
                else:
                    raise ApiError(400, 'INVALID_INPUT', '请核对机位名称、时间偏移和采集时长', field='offset')

            # If caller omitted both time fields completely, preserve existing legacy offset semantics.
            if (
                not has_rec_key
                and not has_off_key
                and isinstance(prev, dict)
                and not _is_finite_number(prev.get('recorded_at'))
                and _is_finite_number(prev.get('offset'))
            ):
                camera['offset'] = float(prev['offset'])

            duration = camera.get('duration')
            if not _is_finite_number(duration) or not (1 <= float(duration) <= 300):
                raise ApiError(400, 'INVALID_INPUT', '请核对机位名称、时间偏移和采集时长', field='duration')
            camera['duration'] = float(duration)

            if 'floor' in camera:
                if camera['floor'] is None:
                    camera.pop('floor', None)
                elif isinstance(camera['floor'], str):
                    camera['floor'] = camera['floor'].strip()
                else:
                    raise ApiError(400, 'INVALID_INPUT', '楼层字段必须为字符串', field='floor')

            neighbors = camera.get('neighbors')
            if not isinstance(neighbors, list):
                raise ApiError(400, 'INVALID_INPUT', '邻接机位无效', field='neighbors')
            deduped_neighbors = []
            seen_neighbors = set()
            for neighbor in neighbors:
                if not isinstance(neighbor, str) or neighbor == key or neighbor not in data:
                    raise ApiError(400, 'INVALID_INPUT', '邻接机位无效', field='neighbors')
                if neighbor not in seen_neighbors:
                    seen_neighbors.add(neighbor)
                    deduped_neighbors.append(neighbor)
            camera['neighbors'] = deduped_neighbors

            media = camera.get('media')
            if media is None:
                camera.pop('media', None)
                media_clean = ''
            elif isinstance(media, str):
                media_clean = media.strip()
                if media_clean:
                    camera['media'] = media_clean
                else:
                    camera.pop('media', None)
            else:
                raise ApiError(400, 'INVALID_INPUT', '录像标识无效', field='media')

            stream = camera.get('stream')
            if stream is None:
                camera.pop('stream', None)
                stream_clean = ''
            elif isinstance(stream, str):
                stream_clean = stream.strip()
                if stream_clean:
                    camera['stream'] = stream_clean
                else:
                    camera.pop('stream', None)
            else:
                raise ApiError(400, 'INVALID_INPUT', 'RTSP 地址无效', field='stream')

            if media_clean and stream_clean:
                raise ApiError(
                    422,
                    'SOURCE_CONFLICT',
                    '同一机位不能同时配置本地录像与 RTSP 流，请只保留一种来源',
                    field='stream',
                )

            if media_clean:
                try:
                    if not asset(media_clean).is_file():
                        raise ApiError(400, 'INVALID_INPUT', '录像未上传', field='media')
                except ValueError as exc:
                    raise ApiError(400, 'INVALID_INPUT', '录像标识无效', field='media') from exc

            if stream_clean:
                url = urlsplit(stream_clean)
                if url.scheme != 'rtsp' or not url.hostname or url.username is not None or url.password is not None:
                    raise ApiError(400, 'INVALID_INPUT', '请使用无账号密码的本机 RTSP 转发地址', field='stream')

            normalized[key] = camera
        return normalized

    def prune_finished_jobs_locked():
        while len(finished_order) > max_finished_jobs:
            oldest = finished_order.pop(0)
            if oldest != active_job_id:
                jobs.pop(oldest, None)

    def get_model():
        nonlocal model
        if model is None:
            with model_lock:
                if model is None:
                    model = vision_factory()
        return model

    def run(job, frame, query, setup):
        nonlocal active_job_id
        job_id = job['id']
        start = query['start']
        end = query['end']
        threshold = query['threshold']
        seed = query['camera']

        cov_order = [seed]
        cov_map = {
            seed: {'camera': seed, 'state': 'queued', 'from_s': None, 'to_s': None}
        }

        def scanned_count_now():
            return sum(1 for item in cov_map.values() if item['state'] == 'scanned')

        def sync_coverage_locked(active_cam=None):
            job['coverage'] = [dict(cov_map[cid]) for cid in cov_order]
            queued_count = sum(1 for item in cov_map.values() if item['state'] == 'queued')
            job['progress'] = {
                'active_camera_id': active_cam,
                'scanned_count': scanned_count_now(),
                'queued_count': queued_count,
            }
            job['revision'] += 1

        def set_coverage(cam_id, state, from_s=None, to_s=None, active_cam=None,
                         time_estimated=False, time_basis=None):
            if cam_id not in cov_map:
                cov_order.append(cam_id)
                cov_map[cam_id] = {'camera': cam_id, 'state': state, 'from_s': from_s, 'to_s': to_s}
            else:
                entry = cov_map[cam_id]
                entry['state'] = state
                if from_s is not None:
                    entry['from_s'] = from_s if entry['from_s'] is None else min(entry['from_s'], from_s)
                if to_s is not None:
                    entry['to_s'] = to_s if entry['to_s'] is None else max(entry['to_s'], to_s)
            if time_estimated:
                cov_map[cam_id]['time_estimated'] = True
                if time_basis:
                    cov_map[cam_id]['time_basis'] = time_basis
            with lock:
                sync_coverage_locked(active_cam=active_cam)

        def append_log(text, at):
            with lock:
                job['logs'].append({'text': text, 'time': at})
                job['revision'] += 1

        try:
            vision = get_model()
            ref = vision.feature(frame)
            sources = {}
            legacy_origin = datetime.fromtimestamp(start).replace(
                hour=0, minute=0, second=0, microsecond=0
            ).timestamp()

            def scan(key, at, until, gallery):
                camera = setup[key]
                set_coverage(key, 'scanning', active_cam=key)
                try:
                    if _has_dual_source(camera):
                        raise ApiError(
                            422,
                            'SOURCE_CONFLICT',
                            f"机位「{camera['name']}」同时配置了本地录像与 RTSP 流，请先在摄像头管理中只保留一种来源",
                            field='stream',
                        )
                    stream_url = (camera.get('stream') or '').strip() if isinstance(camera.get('stream'), str) else ''
                    if key not in sources:
                        if stream_url:
                            now = float(time_fn())
                            req_dur = float(camera['duration'])
                            # Check intersection between query [at, until] and live window [now, now + req_dur] BEFORE recording.
                            if until <= now:
                                append_log(f"RTSP 实时源不支持历史时段 · {camera['name']}", at)
                                set_coverage(key, 'outside_window', active_cam=None)
                                return
                            if at >= now + req_dur:
                                append_log(f"RTSP 实时源查询时段超出当前采集窗口 · {camera['name']}", at)
                                set_coverage(key, 'outside_window', active_cam=None)
                                return
                            media = uuid.uuid4().hex
                            media_path = asset(media)
                            before_rec = float(time_fn())
                            rec_meta = record_fn(stream_url, media_path, req_dur)
                            after_rec = float(time_fn())
                            valid_rec, probed_dur = probe_fn(media_path)
                            if not valid_rec:
                                media_path.unlink(missing_ok=True)
                                raise ValueError('RTSP 录像采集失败：未解码到有效视频帧')
                            if isinstance(rec_meta, dict) and _is_finite_number(rec_meta.get('captured_at')):
                                captured_at = float(rec_meta['captured_at'])
                                meta_dur = rec_meta.get('duration')
                                actual_dur = (
                                    round(float(meta_dur), 3)
                                    if _is_finite_number(meta_dur) and float(meta_dur) > 0
                                    else (round(float(probed_dur), 3) if _is_finite_number(probed_dur) and float(probed_dur) > 0 else req_dur)
                                )
                                time_estimated = bool(rec_meta.get('time_estimated', True))
                                time_basis = str(rec_meta.get('time_basis') or 'rtsp_first_frame_estimated')
                            else:
                                actual_dur = (
                                    round(float(probed_dur), 3)
                                    if _is_finite_number(probed_dur) and float(probed_dur) > 0
                                    else req_dur
                                )
                                if actual_dur is not None and after_rec > before_rec and (after_rec - before_rec) > actual_dur + 0.2:
                                    captured_at = max(before_rec, after_rec - actual_dur)
                                    time_basis = 'rtsp_finish_backcalc_estimated'
                                else:
                                    captured_at = before_rec
                                    time_basis = 'rtsp_capture_estimated'
                                time_estimated = True
                            sources[key] = (media, captured_at, actual_dur, time_estimated, time_basis)
                            append_log(f"RTSP 实时采集完成（时基估计：{time_basis}）· {camera['name']}", captured_at)
                        else:
                            media_key = camera.get('media')
                            if not media_key:
                                append_log(f"缺少录像 · {camera['name']}", at)
                                set_coverage(key, 'missing', active_cam=None)
                                return
                            try:
                                media_path = asset(media_key)
                            except ValueError:
                                append_log(f"缺少录像 · {camera['name']}", at)
                                set_coverage(key, 'missing', active_cam=None)
                                return
                            if not media_path.is_file():
                                append_log(f"缺少录像 · {camera['name']}", at)
                                set_coverage(key, 'missing', active_cam=None)
                                return
                            offset = _resolve_camera_origin(camera, legacy_origin)
                            dur = cached_media_duration(media_key, raise_on_error=True)
                            sources[key] = (media_key, float(offset), dur, False, None)

                    media, offset, dur, time_estimated, time_basis = sources[key]
                    if until <= offset or (dur is not None and at >= offset + dur):
                        set_coverage(key, 'outside_window', active_cam=None)
                        return

                    scan_from = max(at, offset)
                    scan_to = min(until, offset + dur) if dur is not None else until
                    rel_start = max(0.0, scan_from - offset)
                    rel_end = max(0.0, until - offset)
                    if rel_start >= rel_end:
                        set_coverage(key, 'outside_window', active_cam=None)
                        return

                    has_stats_attr = hasattr(vision, 'last_scan_stats')
                    if has_stats_attr:
                        vision.last_scan_stats = None
                    yielded_clips = []
                    for clip in vision.scan(asset(media), rel_start, rel_end, gallery, media, threshold):
                        clip['seek'] = clip['start']
                        for field in ('start', 'end', 'edge'):
                            if clip[field] is not None:
                                clip[field] += offset
                        if time_estimated:
                            clip['time_estimated'] = True
                            clip['time_basis'] = time_basis
                        yielded_clips.append(clip)
                        if clip.get('edge') is not None and clip['edge'] >= at - TIME_EPS and clip['edge'] < end:
                            added_nb = False
                            for nb in camera.get('neighbors', ()):
                                if nb in setup and nb not in cov_map:
                                    cov_order.append(nb)
                                    cov_map[nb] = {'camera': nb, 'state': 'queued', 'from_s': None, 'to_s': None}
                                    added_nb = True
                            if added_nb:
                                with lock:
                                    sync_coverage_locked(active_cam=key)
                        yield clip

                    stats = getattr(vision, 'last_scan_stats', None) if has_stats_attr else None
                    if isinstance(stats, dict):
                        if stats.get('frames_read', 0) > 0 and stats.get('first_at') is not None and stats.get('last_at') is not None:
                            actual_from = offset + float(stats['first_at'])
                            actual_to = offset + float(stats['last_at'])
                            set_coverage(
                                key,
                                'scanned',
                                from_s=actual_from,
                                to_s=actual_to,
                                active_cam=None,
                                time_estimated=time_estimated,
                                time_basis=time_basis,
                            )
                        elif rel_start <= TIME_EPS and stats.get('total_grabbed', 0) == 0:
                            append_log(f"录像无有效视频帧 · {camera['name']}", at)
                            set_coverage(key, 'failed', active_cam=None)
                        else:
                            set_coverage(key, 'outside_window', active_cam=None)
                    elif dur is not None:
                        set_coverage(
                            key,
                            'scanned',
                            from_s=scan_from,
                            to_s=scan_to,
                            active_cam=None,
                            time_estimated=time_estimated,
                            time_basis=time_basis,
                        )
                    elif yielded_clips:
                        set_coverage(
                            key,
                            'scanned',
                            from_s=min(c['start'] for c in yielded_clips),
                            to_s=max(c['end'] for c in yielded_clips),
                            active_cam=None,
                            time_estimated=time_estimated,
                            time_basis=time_basis,
                        )
                    else:
                        set_coverage(key, 'outside_window', active_cam=None)
                except Exception:
                    set_coverage(key, 'failed', active_cam=None)
                    raise

            raw_clips = follow(setup, seed, start, end, ref, scan, append_log)
            final_clips = merge_clips(raw_clips)
            clip_reps = {}
            for idx, clip in enumerate(final_clips):
                clip['id'] = f'{job_id[:8]}-{idx:04d}'
                clip['order'] = idx
                raw_protos = clip.pop('_prototypes', None)
                raw_feat = clip.pop('_feature', None)
                if raw_protos or raw_feat:
                    rep = {'id': clip['id'], 'prototype_aggregation': 'max'}
                    if raw_protos:
                        rep['prototypes'] = [list(p) for p in raw_protos]
                    if raw_feat:
                        rep['feature'] = list(raw_feat)
                    clip_reps[clip['id']] = rep
                cam_neighbors = [k for k in setup[clip['camera']].get('neighbors', ()) if k in setup]
                occ_key = (
                    round(float(clip['edge']), 3)
                    if clip.get('edge') is not None and clip.get('edge_kind') == 'occluded'
                    else None
                )
                for alert in clip.get('alerts', ()):
                    alert['target_ids'] = list(cam_neighbors)
                    alert['kind'] = (
                        'occluded'
                        if (occ_key is not None and round(float(alert['time']), 3) == occ_key)
                        else 'direct'
                    )

            ref_vec_arr = np.asarray(ref, dtype=np.float64)
            query_vec_ro = None
            if ref_vec_arr.ndim == 1 and ref_vec_arr.size > 0 and np.isfinite(ref_vec_arr).all():
                ref_norm = float(np.linalg.norm(ref_vec_arr))
                if ref_norm > 1e-12:
                    query_vec_ro = tuple(float(v) for v in (ref_vec_arr / ref_norm))

            with lock:
                job['clips'] = final_clips
                job['_query_vec'] = query_vec_ro
                job['_clip_reps'] = clip_reps
                job['status'] = 'done'
                job['coverage'] = [dict(cov_map[cid]) for cid in cov_order]
                job['progress'] = {
                    'active_camera_id': None,
                    'scanned_count': scanned_count_now(),
                    'queued_count': 0,
                }
                job['revision'] += 1
                if active_job_id == job_id:
                    active_job_id = None
                finished_order.append(job_id)
                prune_finished_jobs_locked()
        except ApiError as err:
            with lock:
                job['status'] = 'error'
                job['code'] = err.code
                job['error'] = err.message
                job['coverage'] = [dict(cov_map[cid]) for cid in cov_order]
                job['progress'] = {
                    'active_camera_id': None,
                    'scanned_count': scanned_count_now(),
                    'queued_count': 0,
                }
                job['revision'] += 1
                if active_job_id == job_id:
                    active_job_id = None
                finished_order.append(job_id)
                prune_finished_jobs_locked()
        except Exception as err:
            safe_msg = str(err) if isinstance(err, ValueError) else '查找任务执行失败，请检查录像与配置后重试'
            with lock:
                job['status'] = 'error'
                job['code'] = 'SEARCH_FAILED'
                job['error'] = safe_msg
                job['coverage'] = [dict(cov_map[cid]) for cid in cov_order]
                job['progress'] = {
                    'active_camera_id': None,
                    'scanned_count': scanned_count_now(),
                    'queued_count': 0,
                }
                job['revision'] += 1
                if active_job_id == job_id:
                    active_job_id = None
                finished_order.append(job_id)
                prune_finished_jobs_locked()

    class Handler(make_handler(None, None, None)):
        def send_bytes(self, body, kind='application/json', status=200, headers=None):
            self.send_response(status)
            self.send_header('Content-Type', kind)
            self.send_header('Content-Length', str(len(body)))
            self.send_header('X-Content-Type-Options', 'nosniff')
            if headers:
                for header_name, header_val in headers.items():
                    self.send_header(header_name, header_val)
            self.end_headers()
            self.wfile.write(body)

        def output(self, obj, status=200, headers=None):
            self.send_bytes(json.dumps(obj, ensure_ascii=False).encode(), status=status, headers=headers)

        def send_error_json(self, err):
            self.output(err.to_dict(), err.status, headers=err.headers)

        def do_GET(self):
            try:
                self.check_local()
                parsed = urlsplit(self.path)
                path = parsed.path
                query_params = parse_qs(parsed.query)
                if path == '/api/cameras':
                    with lock:
                        snapshot = copy.deepcopy(cameras)
                        etag = _cameras_etag(cameras)
                    self.output(
                        enrich_cameras(snapshot),
                        headers={'ETag': etag, 'Cache-Control': 'no-store'},
                    )
                elif path.startswith('/api/job/'):
                    job_id = path.rsplit('/', 1)[-1]
                    view = (query_params.get('view') or [''])[0]
                    rerank_mode = RERANK_NONE
                    if 'rerank' in query_params:
                        raw_rerank = query_params.get('rerank') or []
                        if len(raw_rerank) != 1 or raw_rerank[0] not in VALID_RERANK_MODES:
                            raise ApiError(
                                400,
                                'INVALID_INPUT',
                                'rerank 参数仅支持 none 或 feedback',
                                field='rerank',
                            )
                        rerank_mode = raw_rerank[0]

                    with lock:
                        job = jobs.get(job_id)
                        if job is None:
                            raise ApiError(404, 'JOB_NOT_FOUND', '任务不存在或已过期')
                        base = {
                            'id': job['id'],
                            'status': job['status'],
                            'revision': job['revision'],
                            'query': dict(job['query']),
                            'progress': dict(job['progress']),
                            'coverage': [dict(item) for item in job['coverage']],
                            'logs': list(job['logs']),
                        }
                        if 'code' in job:
                            base['code'] = job['code']
                        if 'error' in job:
                            base['error'] = job['error']
                        # Shallow-copy each clip per request to prevent concurrent mutation.
                        clips_copy = [dict(c) for c in job['clips']]
                        reviews_copy = dict(job['reviews'])
                        query_vec_ro = job.get('_query_vec')
                        clip_reps_ro = job.get('_clip_reps') or {}

                    if view == 'summary':
                        self.output(base)
                        return

                    for clip in clips_copy:
                        orig_score = float(clip['score']) if 'score' in clip and _is_finite_number(clip['score']) else 0.0
                        clip['appearance_score'] = orig_score
                        clip['feedback_delta'] = 0.0

                    pending_order = [
                        c['id'] for c in clips_copy
                        if reviews_copy.get(c['id'], 'pending') == 'pending'
                    ]
                    feedback_active = False

                    if rerank_mode == RERANK_FEEDBACK and query_vec_ro is not None and clip_reps_ro:
                        seed_camera = base['query'].get('camera')
                        mapped_decisions = {}
                        pos_seed_ids = set()
                        obs_list = []
                        for clip in clips_copy:
                            cid = clip['id']
                            dec = reviews_copy.get(cid, 'pending')
                            mapped_status = 'rejected' if dec == 'excluded' else dec
                            mapped_decisions[cid] = mapped_status
                            if dec == 'confirmed' and clip.get('camera') == seed_camera:
                                pos_seed_ids.add(cid)
                            rep = clip_reps_ro.get(cid)
                            if rep is not None:
                                obs_list.append({**rep, 'status': mapped_status})

                        if obs_list:
                            pos_obs, neg_obs = select_feedback_observations(
                                obs_list,
                                mapped_decisions,
                                seed_ids=pos_seed_ids,
                            )
                            if pos_obs or neg_obs:
                                feedback_active = True
                                breakdowns = rerank_with_feedback(
                                    query_vec_ro,
                                    obs_list,
                                    pos_observations=pos_obs,
                                    neg_observations=neg_obs,
                                    seed_ids=pos_seed_ids,
                                    mode=RERANK_FEEDBACK,
                                    only_pending=True,
                                )
                                bd_by_id = {bd.observation_id: bd for bd in breakdowns}
                                for clip in clips_copy:
                                    cid = clip['id']
                                    if reviews_copy.get(cid, 'pending') == 'pending' and cid in bd_by_id:
                                        bd = bd_by_id[cid]
                                        clip['appearance_score'] = float(clip['score'])
                                        clip['feedback_delta'] = float(bd.score - bd.appearance_score)
                                        clip['score'] = float(bd.score)
                                ranked_pending = [
                                    bd.observation_id for bd in breakdowns
                                    if reviews_copy.get(bd.observation_id, 'pending') == 'pending'
                                ]
                                ranked_set = set(ranked_pending)
                                tail_pending = [cid for cid in pending_order if cid not in ranked_set]
                                pending_order = ranked_pending + tail_pending

                    tl = timeline(clips_copy, reviews_copy)
                    accepted = [c for c in clips_copy if reviews_copy.get(c['id']) != 'excluded']
                    confirmed = [c for c in accepted if reviews_copy.get(c['id']) == 'confirmed']
                    pending = [c for c in accepted if reviews_copy.get(c['id'], 'pending') == 'pending']
                    payload = {
                        **base,
                        'clips': clips_copy,
                        'reviews': reviews_copy,
                        'nodes': tl['nodes'],
                        'last': tl['last'],
                        'last_ids': _latest_ids(accepted),
                        'last_confirmed_ids': _latest_ids(confirmed),
                        'last_pending_ids': _latest_ids(pending),
                        'rerank_mode': rerank_mode,
                        'feedback_active': feedback_active,
                        'pending_order': pending_order,
                    }
                    self.output(payload)
                elif path.startswith('/video/'):
                    media_key = path.rsplit('/', 1)[-1]
                    try:
                        target = asset(media_key)
                    except ValueError as exc:
                        raise ApiError(404, 'NOT_FOUND', '录像不存在') from exc
                    if not target.is_file():
                        raise ApiError(404, 'NOT_FOUND', '录像不存在')
                    self.send_file(target)
                elif path in ('/', '/app.js', '/style.css'):
                    self.send_file(ROOT / 'static' / ('index.html' if path == '/' else path[1:]))
                else:
                    raise ApiError(404, 'NOT_FOUND', '路径不存在')
            except ApiError as err:
                self.send_error_json(err)
            except (ValueError, KeyError, OSError):
                self.send_error_json(ApiError(404, 'NOT_FOUND', '请求的资源不存在'))

        def do_POST(self):
            nonlocal cameras, active_job_id
            try:
                self.check_local()
                raw_len = self.headers.get('Content-Length')
                try:
                    length = int(raw_len)
                except (TypeError, ValueError) as exc:
                    raise ApiError(400, 'INVALID_INPUT', '缺少有效的请求长度') from exc
                path = urlsplit(self.path).path

                if path == '/api/upload':
                    if length <= 0:
                        raise ApiError(400, 'INVALID_INPUT', '上传文件不能为空')
                    if length > max_upload_bytes:
                        raise ApiError(413, 'PAYLOAD_TOO_LARGE', '上传视频体积超过限制')
                    key = uuid.uuid4().hex
                    tmp_path = data_dir / f'.upload-{key}-{uuid.uuid4().hex}.tmp'
                    try:
                        with tmp_path.open('wb') as target:
                            remaining = length
                            while remaining > 0:
                                chunk = self.rfile.read(min(1048576, remaining))
                                if not chunk:
                                    raise ApiError(400, 'INVALID_INPUT', '上传中断，请重试')
                                target.write(chunk)
                                remaining -= len(chunk)
                        try:
                            valid, duration = probe_fn(tmp_path)
                        except Exception as exc:
                            raise ApiError(
                                422,
                                'INVALID_INPUT',
                                '无法解析上传的视频文件，请确认为有效 MP4 录像',
                            ) from exc
                        if not valid:
                            raise ApiError(422, 'INVALID_INPUT', '无法解析上传的视频文件，请确认为有效 MP4 录像')
                        duration = round(float(duration), 3) if _is_finite_number(duration) and float(duration) > 0 else None
                        final_path = asset(key)
                        tmp_path.replace(final_path)
                        stat = final_path.stat()
                        with cache_lock:
                            duration_cache[key] = ((key, stat.st_mtime_ns, stat.st_size), (True, duration))
                    finally:
                        tmp_path.unlink(missing_ok=True)
                    self.output({'media': key, 'media_duration_s': duration})
                    return

                if length <= 0:
                    raise ApiError(400, 'INVALID_INPUT', '请求体不能为空')
                if length > MAX_JSON_BYTES:
                    raise ApiError(413, 'PAYLOAD_TOO_LARGE', '请求大小超限')
                body = self.rfile.read(length)
                if len(body) != length:
                    raise ApiError(400, 'INVALID_INPUT', '请求体读取不完整')
                try:
                    data = json.loads(body)
                except ValueError as exc:
                    raise ApiError(400, 'INVALID_INPUT', '请求 JSON 格式无效') from exc

                if path == '/api/cameras':
                    if_match = self.headers.get('If-Match')
                    with lock:
                        current_etag = _cameras_etag(cameras)
                        if not _if_match_satisfied(if_match, current_etag):
                            raise ApiError(
                                409,
                                'CAMERAS_CONFLICT',
                                '摄像头配置已更新，请刷新后再保存',
                                current_etag=current_etag,
                                headers={'ETag': current_etag, 'Cache-Control': 'no-store'},
                            )
                        normalized = validate_and_normalize_cameras(data, existing_cameras=cameras)
                        tmp_cfg = config.with_name(f'.cameras-{uuid.uuid4().hex}.tmp')
                        try:
                            tmp_cfg.write_text(json.dumps(normalized, ensure_ascii=False))
                            tmp_cfg.replace(config)
                        finally:
                            tmp_cfg.unlink(missing_ok=True)
                        cameras = normalized
                        new_etag = _cameras_etag(cameras)
                        snapshot = copy.deepcopy(cameras)
                    self.output(
                        enrich_cameras(snapshot),
                        headers={'ETag': new_etag, 'Cache-Control': 'no-store'},
                    )
                    return

                if path == '/api/search':
                    if not isinstance(data, dict):
                        raise ApiError(400, 'INVALID_INPUT', '查找请求格式无效')
                    seed = data.get('camera')
                    if not isinstance(seed, str) or not seed:
                        raise ApiError(400, 'INVALID_INPUT', '请选择起点摄像头', field='camera')
                    start = _parse_number(data.get('start'), 'start', '请检查开始时间')
                    end = _parse_number(data.get('end'), 'end', '请检查结束时间')
                    threshold = _parse_number(data.get('threshold'), 'threshold', '请检查相似度阈值')
                    if not (0 <= start < end and end - start <= 86400 and 0 < threshold <= 1):
                        raise ApiError(400, 'INVALID_INPUT', '检查时间范围与相似度')
                    frame = _decode_image_data_url(data.get('image'))

                    with lock:
                        if active_job_id is not None:
                            raise ApiError(
                                409,
                                'JOB_BUSY',
                                '已有查找在运行',
                                active_job_id=active_job_id,
                            )
                        if seed not in cameras:
                            raise ApiError(400, 'INVALID_INPUT', '请选择起点摄像头', field='camera')
                        seed_cam = cameras[seed]
                        if _has_dual_source(seed_cam):
                            raise ApiError(
                                422,
                                'SOURCE_CONFLICT',
                                '起点机位同时配置了本地录像与 RTSP 流，请先在摄像头管理中只保留一种来源',
                                field='stream',
                            )
                        seed_stream = (seed_cam.get('stream') or '').strip() if isinstance(seed_cam.get('stream'), str) else ''
                        if seed_stream:
                            now_ts = float(time_fn())
                            seed_dur = float(seed_cam.get('duration', 0))
                            if end <= now_ts:
                                raise ApiError(
                                    422,
                                    'INVALID_INPUT',
                                    'RTSP 实时源不支持已结束的历史时段查询，请使用本地录像或调整至当前时段',
                                    field='end',
                                )
                            if start >= now_ts + seed_dur:
                                raise ApiError(
                                    422,
                                    'INVALID_INPUT',
                                    'RTSP 实时源查询开始时间超出当前可采集窗口，请调整至当前时段',
                                    field='start',
                                )

                        key = uuid.uuid4().hex
                        query = {
                            'camera': seed,
                            'start': start,
                            'end': end,
                            'threshold': threshold,
                        }
                        job = {
                            'id': key,
                            'status': 'running',
                            'revision': 1,
                            'query': query,
                            'progress': {
                                'active_camera_id': None,
                                'scanned_count': 0,
                                'queued_count': 1,
                            },
                            'coverage': [
                                {'camera': seed, 'state': 'queued', 'from_s': None, 'to_s': None}
                            ],
                            'clips': [],
                            'logs': [],
                            'reviews': {},
                        }
                        setup = copy.deepcopy(cameras)
                        jobs[key] = job
                        active_job_id = key
                        try:
                            thread = threading.Thread(
                                target=run,
                                args=(job, frame, query, setup),
                                daemon=True,
                            )
                            thread.start()
                        except Exception as exc:
                            job['status'] = 'error'
                            job['code'] = 'INTERNAL_ERROR'
                            job['error'] = '无法启动查找线程，请重试'
                            job['revision'] += 1
                            active_job_id = None
                            finished_order.append(key)
                            prune_finished_jobs_locked()
                            raise ApiError(500, 'INTERNAL_ERROR', '无法启动查找任务') from exc
                    self.output({'id': key})
                    return

                if path == '/api/review':
                    if not isinstance(data, dict):
                        raise ApiError(400, 'INVALID_INPUT', '审核请求格式无效')
                    job_id = data.get('job')
                    clip_id = data.get('clip')
                    decision = data.get('decision')
                    if not isinstance(job_id, str) or not job_id:
                        raise ApiError(400, 'INVALID_INPUT', '缺少任务标识', field='job')
                    if not isinstance(clip_id, str) or not clip_id:
                        raise ApiError(400, 'INVALID_INPUT', '缺少片段标识', field='clip')
                    if decision not in ('confirmed', 'excluded', 'pending'):
                        raise ApiError(400, 'INVALID_INPUT', '审核状态无效', field='decision')

                    with lock:
                        job = jobs.get(job_id)
                        if job is None:
                            raise ApiError(404, 'JOB_NOT_FOUND', '任务不存在或已过期')
                        if job['status'] != 'done':
                            raise ApiError(409, 'JOB_NOT_DONE', '任务尚未完成，暂不可审核')
                        if clip_id not in {clip['id'] for clip in job['clips']}:
                            raise ApiError(404, 'CLIP_NOT_FOUND', '片段不存在或不属于当前任务')
                        raw_rev = data.get('expected_revision')
                        if (
                            'expected_revision' not in data
                            or raw_rev is None
                            or isinstance(raw_rev, bool)
                            or not isinstance(raw_rev, int)
                        ):
                            raise ApiError(
                                428,
                                'REVISION_REQUIRED',
                                '审核请求必须提供整数 expected_revision',
                                field='expected_revision',
                                current_revision=job['revision'],
                            )
                        if raw_rev != job['revision']:
                            raise ApiError(
                                409,
                                'REVISION_CONFLICT',
                                '审核版本已更新，请刷新结果后再核对',
                                current_revision=job['revision'],
                            )
                        previous = job['reviews'].get(clip_id, 'pending')
                        job['reviews'][clip_id] = decision
                        if previous != decision:
                            job['revision'] += 1
                        new_rev = job['revision']

                    self.output({
                        'ok': True,
                        'job': job_id,
                        'clip': clip_id,
                        'decision': decision,
                        'revision': new_rev,
                    })
                    return

                raise ApiError(404, 'NOT_FOUND', '路径不存在')
            except ApiError as err:
                self.send_error_json(err)
            except (ValueError, KeyError, TypeError, OSError):
                self.send_error_json(ApiError(400, 'INVALID_INPUT', '请求参数无效，请检查后重试'))

    return Handler


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--port', type=int, default=8731)
    parser.add_argument('--data', type=Path, default=ROOT / 'workspace')
    parser.add_argument('--detector', default='yolov8n.pt')
    parser.add_argument('--reid', default=str(ROOT.parent / '3.0/app/models/osnet_x0_25_msmt17.pth'))
    args = parser.parse_args()
    handler = create_handler(args.data, detector=args.detector, reid=args.reid)
    print(f'http://127.0.0.1:{args.port}', flush=True)
    ThreadingHTTPServer(('127.0.0.1', args.port), handler).serve_forever()


if __name__ == '__main__':
    main()
