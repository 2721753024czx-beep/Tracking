"""Follow a seeded track and open only its configured neighbors on edge contact."""

from collections import deque

CLIP_GAP = 2.5


def _dedup_boxes(boxes):
    by_time = {}
    for box in sorted(boxes, key=lambda item: item[0]):
        key = round(float(box[0]), 3)
        existing = by_time.get(key)
        if existing is None or (len(existing) > 5 and existing[5] is None and len(box) > 5 and box[5] is not None):
            by_time[key] = box
    return [by_time[key] for key in sorted(by_time)]


def _dedup_samples(samples):
    by_time = {}
    for sample in sorted(samples, key=lambda item: item['time'] if isinstance(item, dict) else item):
        at = sample['time'] if isinstance(sample, dict) else sample
        key = round(float(at), 3)
        by_time.setdefault(key, sample)
    return [by_time[key] for key in sorted(by_time)]


def _dedup_alerts(alerts):
    seen = {}
    for alert in sorted(alerts, key=lambda item: item['time']):
        key = (round(float(alert['time']), 3), tuple(alert.get('targets', ())))
        seen.setdefault(key, alert)
    return [seen[key] for key in sorted(seen, key=lambda item: (item[0], item[1]))]


def merge_clips(clips, gap=CLIP_GAP):
    merged = {}
    for clip in sorted(clips, key=lambda item: (item['start'], item.get('end', item['start']))):
        chain = merged.setdefault((clip['camera'], clip['media']), [])
        if chain and clip['start'] - chain[-1]['end'] <= gap:
            current = chain[-1]
            cur_edge = current.get('edge')
            cur_kind = current.get('edge_kind')
            new_edge = clip.get('edge')
            new_kind = clip.get('edge_kind')
            cur_alerts = list(current.get('alerts', []))
            new_alerts = list(clip.get('alerts', []))

            # If the earlier segment ended with an inferred occluded exit and the target
            # reappears later in the same camera within the merge window, revoke the
            # pseudo-occluded exit and adopt the later segment's real exit (if any).
            if cur_edge is not None and cur_kind == 'occluded' and clip['end'] > cur_edge:
                revoked_key = round(float(cur_edge), 3)
                cur_alerts = [a for a in cur_alerts if round(float(a['time']), 3) != revoked_key]
                current['edge'] = None
                current.pop('edge_kind', None)
                cur_edge, cur_kind = None, None

            if new_edge is not None:
                if cur_edge is None:
                    current['edge'] = new_edge
                    if new_kind is not None:
                        current['edge_kind'] = new_kind
                    else:
                        current.pop('edge_kind', None)
                elif cur_kind == 'occluded' and new_kind != 'occluded':
                    # A real edge contact overrides an inferred occluded exit.
                    revoked_key = round(float(cur_edge), 3)
                    cur_alerts = [a for a in cur_alerts if round(float(a['time']), 3) != revoked_key]
                    current['edge'] = new_edge
                    current.pop('edge_kind', None)
                elif (cur_kind == new_kind) and new_edge < cur_edge:
                    current['edge'] = new_edge

            current['end'] = max(current['end'], clip['end'])
            current['score'] = max(current['score'], clip['score'])
            if 'seek' in current and 'seek' in clip:
                current['seek'] = min(current['seek'], clip['seek'])
            current['samples'] = _dedup_samples(current.get('samples', []) + clip.get('samples', []))
            current['boxes'] = _dedup_boxes(current.get('boxes', []) + clip.get('boxes', []))
            current['alerts'] = _dedup_alerts(cur_alerts + new_alerts)
        else:
            item = dict(clip)
            if 'samples' in item:
                item['samples'] = _dedup_samples(item['samples'])
            if 'boxes' in item:
                item['boxes'] = _dedup_boxes(item['boxes'])
            if 'alerts' in item:
                item['alerts'] = _dedup_alerts(item['alerts'])
            chain.append(item)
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
