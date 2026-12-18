"""Follow a seeded track and open only its configured neighbors on edge contact."""

from collections import deque


def merge_clips(clips, gap=2.5):
    merged = {}
    for clip in sorted(clips, key=lambda item: item['start']):
        chain = merged.setdefault((clip['camera'], clip['media']), [])
        if chain and clip['start'] - chain[-1]['end'] <= gap:
            current = chain[-1]
            current['end'] = max(current['end'], clip['end'])
            current['score'] = max(current['score'], clip['score'])
            current['samples'] = current['samples'] + clip['samples']
            current['boxes'] = current.get('boxes', []) + clip.get('boxes', [])
            current['alerts'] = current.get('alerts', []) + clip.get('alerts', [])
        else:
            chain.append(dict(clip))
    return sorted((clip for chain in merged.values() for clip in chain), key=lambda clip: clip['start'])


def timeline(clips, reviews):
    accepted = sorted((clip for clip in clips if reviews.get(clip['id']) != 'excluded'),
                      key=lambda clip: (clip['start'], clip['id']))
    groups = []
    for clip in accepted:
        if groups and clip['start'] < groups[-1]['end']:
            groups[-1]['clips'].append(clip)
            groups[-1]['end'] = max(groups[-1]['end'], clip['end'])
        else:
            groups.append(dict(start=clip['start'], end=clip['end'], clips=[clip]))
    last = max(accepted, key=lambda clip: (clip['end'], clip['id']), default=None)
    return dict(nodes=groups, last=last)


def edge(box, width, height):
    x1, y1, x2, y2 = box
    return x1 <= width * .03 or x2 >= width * .97 or y1 <= height * .03 or y2 >= height * .97


def occluded_exit(boxes, near_margin=0.12, approach_margin=0.30, min_speed=0.06, horizon=2.5):
    if len(boxes) < 2:
        return False
    t1, x1, y1, x2, y2 = boxes[-1][:5]
    ref = next((box for box in reversed(boxes[:-1]) if t1 - box[0] >= 0.75), boxes[0])
    dt = t1 - ref[0]
    if dt <= 0:
        return False
    vx = ((x1 + x2) - (ref[1] + ref[3])) / (2 * dt)
    vy = ((y1 + y2) - (ref[2] + ref[4])) / (2 * dt)
    first = boxes[0]
    dx_all = ((x1 + x2) - (first[1] + first[3])) / 2
    dy_all = ((y1 + y2) - (first[2] + first[4])) / 2
    edges = (
        (max(0.0, x1), -vx, -dx_all),
        (max(0.0, 1.0 - x2), vx, dx_all),
        (max(0.0, y1), -vy, -dy_all),
        (max(0.0, 1.0 - y2), vy, dy_all),
    )
    for dist, speed, disp_all in edges:
        if dist <= near_margin and speed >= -0.02 and (speed > 0 or disp_all > 0.02):
            return True
        if dist <= approach_margin and speed >= min_speed and dist / speed <= horizon:
            return True
    return False


def infer_occluded_exits(clips, scan_end=None, vanish_gap=0.5):
    if not clips:
        return clips
    last = clips[-1]
    if last.get('edge') is not None:
        return clips
    if scan_end is not None and scan_end - last['end'] < vanish_gap:
        return clips
    if occluded_exit(last.get('boxes', [])):
        last['edge'] = last['end']
        last['edge_kind'] = 'occluded'
    return clips


def follow(cameras, seed, start, end, reference, scan, report):
    queue = deque([(seed, start, reference)])
    scanned = {}
    clips = []
    while queue:
        camera, at, gallery = queue.popleft()
        if at >= end or scanned.get(camera, end) <= at:
            continue
        scanned[camera] = at
        report(f"检索 {cameras[camera]['name']}", at)
        for clip in scan(camera, at, end, gallery):
            clip.update(id=str(len(clips)), camera=camera, name=cameras[camera]['name'])
            clips.append(clip)
            when = clip.get('edge')
            if when is None:
                continue
            neighbors = [key for key in cameras[camera]['neighbors'] if key in cameras]
            targets = '、'.join(cameras[key]['name'] for key in neighbors) or '无相邻摄像头'
            clip['alerts'] = [dict(time=when, targets=[cameras[key]['name'] for key in neighbors])]
            reason = '边缘遮挡触发' if clip.get('edge_kind') == 'occluded' else '边缘触发'
            report(f"由 {clip['name']} {reason} → {targets}", when)
            for neighbor in neighbors:
                queue.append((neighbor, when, gallery))
    return clips
