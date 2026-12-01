"""Register individual recordings or a reviewed recorder export manifest."""
import re
from pathlib import PurePosixPath
from subprocess import TimeoutExpired

from .media import finite, probe
from .store import fingerprint, uid
from .timing import metadata
from .venue import camera as venue_camera


def media_item(store, data, path, digest, timing):
    camera_id = str(data['camera_id']).strip()
    if not camera_id:
        raise ValueError('请输入摄像头编号')
    profile = venue_camera(store, camera_id) or {}
    return dict(id=uid(), path=data['path'], name=data['name'], camera_id=camera_id,
                location=data.get('location') or profile.get('area') or profile.get('label', ''),
                venue_camera=profile or None, fingerprint=digest, status='unprocessed',
                processed_until=-1, time_version=1, **timing, **probe(path))


def media_key(media):
    return media['camera_id'], media['fingerprint']


def single(store, data):
    path = store.asset(data['path'])
    item = media_item(store, data, path, fingerprint(path), metadata(data))
    with store.lock:
        if any(media_key(old) == media_key(item) for old in store.list('media')):
            raise ValueError('同摄像头已导入该素材，避免重复证据')
        return store.put('media', item)


def manifest_timing(data):
    if not isinstance(data, dict):
        raise ValueError('time 必须是对象')
    mode = data.get('mode')
    evidence = data.get('evidence')
    if not isinstance(evidence, str) or not evidence.strip():
        raise ValueError('须填写已核验的时间依据，或时间未知的原因')
    if mode == 'unknown' and set(data) <= {'mode', 'evidence'}:
        return metadata({'time_evidence': evidence})
    if mode != 'verified_first_frame' or not set(data) <= {
        'mode', 'evidence', 'first_frame', 'offset_s', 'uncertainty_s'
    }:
        raise ValueError('time 字段与选定的时间模式不符')
    start = data.get('first_frame')
    if not isinstance(start, str) or not start.strip():
        raise ValueError('须填写包含时区的实际首帧时间')
    error = data.get('uncertainty_s')
    offset = data.get('offset_s', 0)
    if type(error) not in (int, float) or type(offset) not in (int, float):
        raise ValueError('误差上界和校正偏差须为 JSON 数字')
    if finite(error, '误差上界') <= 0:
        raise ValueError('请登记大于零的误差上界；无法估计时使用 unknown')
    return metadata(dict(start=start, offset=offset, uncertainty=error, time_evidence=evidence))


def manifest_clip(store, clip):
    if not isinstance(clip, dict) or set(clip) - {'path', 'sha256', 'camera_id', 'location', 'time'}:
        raise ValueError('片段条目包含无效字段')
    relative = clip.get('path')
    if (not isinstance(relative, str) or not relative.startswith('uploads/')
            or '\\' in relative or any(part in ('', '.', '..') for part in relative.split('/'))):
        raise ValueError('录像路径必须相对于工作区的 uploads/，且不含路径跳转')
    camera = clip.get('camera_id')
    location = clip.get('location', '')
    if not isinstance(camera, str) or not camera.strip() or not isinstance(location, str):
        raise ValueError('机位编号和位置须为文本，机位编号不能为空')
    expected = clip.get('sha256')
    if not isinstance(expected, str) or not re.fullmatch(r'[0-9a-fA-F]{64}', expected):
        raise ValueError('须填写文件的完整 SHA256')
    timing = manifest_timing(clip.get('time'))
    path = store.asset(relative)
    if not path.is_relative_to(store.root / 'uploads'):
        raise ValueError('录像须存放在 uploads/ 内')
    before = path.stat()
    digest = fingerprint(path)
    if digest != expected.lower():
        raise ValueError('SHA256 不一致，请核对导出文件与清单')
    data = dict(path=relative, camera_id=camera, location=location, name=PurePosixPath(relative).name)
    item = media_item(store, data, path, digest, timing)
    after = path.stat()
    if (before.st_ino, before.st_size, before.st_mtime_ns, before.st_ctime_ns) != (
        after.st_ino, after.st_size, after.st_mtime_ns, after.st_ctime_ns
    ):
        raise ValueError('核验期间文件发生变化，请等复制完成再重试')
    return item, timing


def nvr_manifest(store, manifest, *, apply=False):
    if not isinstance(manifest, dict) or set(manifest) != {'schema', 'clips'}:
        raise ValueError('清单须包含 schema 和 clips 两个字段')
    clips = manifest['clips']
    if manifest['schema'] != 'nvr-import-v1' or not isinstance(clips, list) or not 1 <= len(clips) <= 32:
        raise ValueError('需要 nvr-import-v1 清单，每批须有 1 至 32 个片段')
    incoming = {}
    for index, clip in enumerate(clips, 1):
        try:
            item, timing = manifest_clip(store, clip)
            key = media_key(item)
            if key in incoming:
                raise ValueError('清单中同机位重复登记相同文件')
            incoming[key] = (index, item, timing)
        except TimeoutExpired as exc:
            raise ValueError(f'清单第 {index} 段：读取视频信息超时') from exc
        except (ValueError, OSError, OverflowError) as exc:
            raise ValueError(f'清单第 {index} 段：{exc}') from exc

    with store.lock:
        existing = {media_key(old): old for old in store.list('media') if 'fingerprint' in old}
        results = []
        additions = []
        for key, (index, item, timing) in incoming.items():
            old = existing.get(key)
            if old is None:
                additions.append(('media', item))
                status = 'registered' if apply else 'ready'
            else:
                if old['path'] != item['path'] or any(old.get(field) != value for field, value in timing.items()):
                    raise ValueError(f'清单第 {index} 段：同机位录像已登记，路径或时间不同，请先人工核对')
                status = 'already_registered'
            results.append(dict(path=item['path'], sha256=item['fingerprint'], camera_id=item['camera_id'],
                                location=(old or item)['location'], status=status,
                                media_id=old['id'] if old else item['id'] if apply else None,
                                duration=item['duration'], **timing))
        if apply and additions:
            store.batch(additions)
    return dict(applied=apply, clips=results)
