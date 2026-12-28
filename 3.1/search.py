"""Follow a seeded track and open only its configured neighbors on edge contact."""

import heapq
import math

CLIP_GAP = 2.5
LOOP_REENTRY_GAP = 5.0
TIME_EPS = 1e-3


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


def _merge_group(group):
    base = dict(group[0])
    final_end = max(clip['end'] for clip in group)
    base['start'] = min(clip['start'] for clip in group)
    base['end'] = final_end
    scores = [clip['score'] for clip in group if 'score' in clip]
    if scores:
        base['score'] = max(scores)
    seeks = [clip['seek'] for clip in group if 'seek' in clip]
    if seeks:
        base['seek'] = min(seeks)

    direct_edges = []
    valid_occ_edges = []
    direct_alerts = []
    valid_occ_alerts = []

    for clip in group:
        clip_edge = clip.get('edge')
        clip_kind = clip.get('edge_kind')
        occ_key = None
        if clip_edge is not None:
            if clip_kind == 'occluded':
                occ_key = round(float(clip_edge), 3)
                if final_end <= clip_edge:
                    valid_occ_edges.append(clip_edge)
            else:
                direct_edges.append(clip_edge)

        for alert in clip.get('alerts', ()):
            alert_time = alert['time']
            is_occ_alert = (
                alert.get('kind') == 'occluded'
                or (occ_key is not None and round(float(alert_time), 3) == occ_key)
            )
            if is_occ_alert:
                if final_end <= alert_time:
                    valid_occ_alerts.append(alert)
            else:
                direct_alerts.append(alert)

    if direct_edges:
        base['edge'] = min(direct_edges)
        base.pop('edge_kind', None)
        alerts = _dedup_alerts(direct_alerts)
    elif valid_occ_edges:
        base['edge'] = min(valid_occ_edges)
        base['edge_kind'] = 'occluded'
        alerts = _dedup_alerts(direct_alerts + valid_occ_alerts)
    else:
        base['edge'] = None
        base.pop('edge_kind', None)
        alerts = _dedup_alerts(direct_alerts)

    if any('samples' in clip for clip in group):
        base['samples'] = _dedup_samples([s for clip in group for s in clip.get('samples', ())])
    if any('boxes' in clip for clip in group):
        base['boxes'] = _dedup_boxes([b for clip in group for b in clip.get('boxes', ())])
    if any('alerts' in clip for clip in group) or alerts:
        base['alerts'] = alerts

    ranked_group = sorted(group, key=lambda item: float(item.get('score', -1.0)), reverse=True)
    best_feat = next((clip['_feature'] for clip in ranked_group if clip.get('_feature')), None)
    if best_feat is not None:
        base['_feature'] = list(best_feat)
    merged_protos = []
    for clip in ranked_group:
        for proto in clip.get('_prototypes') or ():
            if proto and all(proto != existing for existing in merged_protos):
                merged_protos.append(list(proto))
                if len(merged_protos) >= 3:
                    break
        if len(merged_protos) >= 3:
            break
    if merged_protos:
        base['_prototypes'] = merged_protos
    return base


def merge_clips(clips, gap=CLIP_GAP):
    hard_clips = (clip for clip in clips if not clip.get('_soft_trigger'))
    grouped = {}
    for clip in sorted(hard_clips, key=lambda item: (item['start'], item.get('end', item['start']))):
        chains = grouped.setdefault((clip['camera'], clip.get('media'), clip.get('person_slot')), [])
        if chains and clip['start'] - chains[-1]['end'] <= gap:
            chains[-1]['items'].append(clip)
            chains[-1]['end'] = max(chains[-1]['end'], clip['end'])
        else:
            chains.append(dict(end=clip['end'], items=[clip]))
    result = [_merge_group(chain['items']) for chains in grouped.values() for chain in chains]
    return sorted(result, key=lambda clip: clip['start'])


def timeline(clips, reviews):
    accepted = sorted(
        (clip for clip in clips if not clip.get('_soft_trigger') and reviews.get(clip['id']) != 'excluded'),
        key=lambda clip: (clip['start'], clip['id']),
    )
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


def _border_kinematics(boxes):
    t1, x1, y1, x2, y2 = boxes[-1][:5]
    ref = next((box for box in reversed(boxes[:-1]) if t1 - box[0] >= 0.75), boxes[0])
    dt = t1 - ref[0]
    if dt <= 0:
        return None
    vx = ((x1 + x2) - (ref[1] + ref[3])) / (2 * dt)
    vy = ((y1 + y2) - (ref[2] + ref[4])) / (2 * dt)
    first = boxes[0]
    dx_all = ((x1 + x2) - (first[1] + first[3])) / 2
    dy_all = ((y1 + y2) - (first[2] + first[4])) / 2
    borders = (
        (max(0.0, x1), max(0.0, first[1]), -vx, -dx_all),
        (max(0.0, 1.0 - x2), max(0.0, 1.0 - first[3]), vx, dx_all),
        (max(0.0, y1), max(0.0, first[2]), -vy, -dy_all),
        (max(0.0, 1.0 - y2), max(0.0, 1.0 - first[4]), vy, dy_all),
    )
    return borders, math.hypot(dx_all, dy_all)


def occluded_exit(boxes, near_margin=0.12, approach_margin=0.30, min_speed=0.06, horizon=2.5):
    if len(boxes) < 2:
        return False
    kin = _border_kinematics(boxes)
    if kin is None:
        return False
    borders, total_disp = kin
    for dist, first_dist, speed, disp_all in borders:
        if dist <= near_margin and speed >= -0.02 and (speed > 0 or disp_all > 0.02):
            return True
        if dist <= approach_margin and speed >= min_speed and dist / speed <= horizon:
            return True
        # Border-skimming target staying inside 3% edge band while moving tangentially to exit.
        if dist <= 0.03 and first_dist <= 0.03 and speed >= -0.005 and total_disp >= 0.02:
            return True
    return False


def _video_tail_border_exit(boxes, tail_margin=0.06, min_speed=0.04, min_disp=0.05):
    """Detect exit cut short right at a video file boundary when global search window continues."""
    if len(boxes) < 2:
        return False
    kin = _border_kinematics(boxes)
    if kin is None:
        return False
    borders, _ = kin
    return any(
        dist <= tail_margin and speed >= min_speed and disp_all >= min_disp
        for dist, _, speed, disp_all in borders
    )


def infer_occluded_exits(clips, scan_end=None, vanish_gap=0.5, *, window_continues=False):
    if not clips:
        return clips
    by_slot = {}
    for clip in clips:
        by_slot.setdefault(clip.get('person_slot'), []).append(clip)
    for group in by_slot.values():
        for idx, clip in enumerate(group):
            if clip.get('edge') is not None:
                continue
            boxes = clip.get('boxes', [])
            if idx < len(group) - 1:
                nxt = group[idx + 1]
                gap = float(nxt['start']) - float(clip['end'])
                if gap <= CLIP_GAP:
                    continue
                nxt_boxes = nxt.get('boxes') or ()
                reentered_at_edge = bool(nxt_boxes and edge(nxt_boxes[0][1:5], 1.0, 1.0))
                if gap <= LOOP_REENTRY_GAP and not reentered_at_edge:
                    continue
                if occluded_exit(boxes):
                    clip['edge'] = clip['end']
                    clip['edge_kind'] = 'occluded'
                continue

            if scan_end is not None and scan_end - clip['end'] < vanish_gap:
                if window_continues and _video_tail_border_exit(boxes):
                    clip['edge'] = clip['end']
                    clip['edge_kind'] = 'occluded'
                continue
            if occluded_exit(boxes):
                clip['edge'] = clip['end']
                clip['edge_kind'] = 'occluded'
    return clips


def _trim_clip_to_since(clip, since):
    """Trim a clip starting before ``since`` and recompute any stale pre-trigger exit."""
    if clip['end'] < since - TIME_EPS:
        return None
    if clip['start'] >= since - TIME_EPS:
        return dict(clip)

    trimmed = dict(clip)
    origin = (clip['start'] - clip['seek']) if 'seek' in clip else 0.0
    rel_since = since - origin
    dropped_boxes = []

    if 'boxes' in clip:
        orig_boxes = clip.get('boxes') or []
        dropped_boxes = [box for box in orig_boxes if box[0] < rel_since - TIME_EPS]
        kept_boxes = [box for box in orig_boxes if box[0] >= rel_since - TIME_EPS]
        if orig_boxes and not kept_boxes:
            return None
        trimmed['boxes'] = kept_boxes
    else:
        kept_boxes = None

    if 'samples' in clip:
        trimmed['samples'] = [
            s for s in (clip.get('samples') or ())
            if (s['time'] if isinstance(s, dict) else s) >= rel_since - TIME_EPS
        ]

    orig_alerts = clip.get('alerts') or ()
    orig_targets = next((list(a.get('targets', ())) for a in orig_alerts if a.get('targets')), None)
    kept_alerts = [dict(a) for a in orig_alerts if a['time'] >= since - TIME_EPS]
    if 'alerts' in clip:
        trimmed['alerts'] = kept_alerts

    new_start = max(since, kept_boxes[0][0] + origin) if kept_boxes else max(clip['start'], since)
    if new_start > trimmed['end'] + TIME_EPS:
        return None
    trimmed['start'] = new_start
    if 'seek' in trimmed:
        trimmed['seek'] = max(0.0, new_start - origin)

    if trimmed.get('edge') is not None and trimmed['edge'] < since - TIME_EPS:
        trimmed['edge'] = None
        trimmed.pop('edge_kind', None)
        if kept_boxes:
            prev_near = (
                edge(dropped_boxes[-1][1:5], 1.0, 1.0)
                if dropped_boxes and (kept_boxes[0][0] - dropped_boxes[-1][0] <= CLIP_GAP)
                else None
            )
            for box in kept_boxes:
                near = edge(box[1:5], 1.0, 1.0)
                if near and prev_near is False:
                    trimmed['edge'] = box[0] + origin
                    break
                prev_near = near
        if trimmed['edge'] is None and kept_alerts:
            earliest = min(kept_alerts, key=lambda item: item['time'])
            trimmed['edge'] = earliest['time']
            if earliest.get('kind') == 'occluded':
                trimmed['edge_kind'] = 'occluded'
        if trimmed['edge'] is not None:
            if not any(abs(a['time'] - trimmed['edge']) <= TIME_EPS for a in kept_alerts):
                if orig_targets is not None:
                    kept_alerts.append(dict(time=trimmed['edge'], targets=list(orig_targets)))
            if 'alerts' in clip or kept_alerts:
                trimmed['alerts'] = _dedup_alerts(kept_alerts)
        elif 'alerts' in clip:
            trimmed['alerts'] = []

    if trimmed.get('edge') is None:
        trimmed.pop('edge_kind', None)
    return trimmed


def _prune_revoked_branches(cameras, seed, start, batches, clip_batches, scan=None, end=None, reference=None):
    """After a camera rescan revokes a pseudo-occluded exit, keep only cameras/clips
    still reachable via valid surviving exits in the merged result.
    """
    valid_since = {seed: start}
    rescanned = {}
    previously_scanned = {b['camera'] for b in batches}

    def _scan_fresh(cam, since):
        cache_key = (cam, round(float(since), 4))
        if cache_key not in rescanned:
            fresh = []
            neighbors = [key for key in cameras[cam]['neighbors'] if key in cameras]
            for item in scan(cam, since, end, reference):
                if item.get('_soft_trigger') or item['end'] < since - TIME_EPS:
                    continue
                item = _trim_clip_to_since(item, since) if item['start'] < since - TIME_EPS else dict(item)
                if item is None:
                    continue
                item.update(camera=cam, name=cameras[cam]['name'])
                when = item.get('edge')
                if when is not None:
                    if when < since - TIME_EPS:
                        item['edge'] = None
                        item.pop('edge_kind', None)
                        item['alerts'] = []
                    else:
                        item['alerts'] = [dict(time=when, targets=[cameras[k]['name'] for k in neighbors])]
                fresh.append(item)
            rescanned[cache_key] = fresh
        return [dict(c) for c in rescanned[cache_key]]

    def _clips_for_camera(cam, since):
        raw_cam_clips = [clip for clip, b_idx in clip_batches if batches[b_idx]['camera'] == cam]
        if not raw_cam_clips:
            if scan is not None and end is not None and cam not in previously_scanned and since < end:
                return _scan_fresh(cam, since)
            return []
        needs_trim = any(
            clip['start'] < since - TIME_EPS and clip['end'] >= since - TIME_EPS
            for clip in raw_cam_clips
        )
        has_batch_at_since = any(
            batches[b_idx]['camera'] == cam and abs(batches[b_idx]['at'] - since) <= TIME_EPS
            for _, b_idx in clip_batches
        )
        if scan is not None and end is not None and needs_trim and not has_batch_at_since:
            return _scan_fresh(cam, since)
        result = []
        for clip in raw_cam_clips:
            trimmed = _trim_clip_to_since(clip, since)
            if trimmed is not None:
                result.append(trimmed)
        return result

    while True:
        active_clips = []
        for cam, since in list(valid_since.items()):
            active_clips.extend(_clips_for_camera(cam, since))
        merged = merge_clips(active_clips)
        changed = False
        for clip in merged:
            cam = clip['camera']
            cam_since = valid_since[cam]
            neighbors = [key for key in cameras[cam]['neighbors'] if key in cameras]
            exit_times = [a['time'] for a in clip.get('alerts', ()) if a['time'] >= cam_since - TIME_EPS]
            if clip.get('edge') is not None and clip['edge'] >= cam_since - TIME_EPS:
                exit_times.append(clip['edge'])
            for when in exit_times:
                trigger_at = max(cam_since, when)
                if end is not None and trigger_at >= end:
                    continue
                for neighbor in neighbors:
                    prev = valid_since.get(neighbor)
                    if prev is None or trigger_at < prev - TIME_EPS:
                        valid_since[neighbor] = trigger_at
                        changed = True
        if not changed:
            break

    kept = []
    seen_cams = []
    for _, b_idx in clip_batches:
        cam = batches[b_idx]['camera']
        if cam in valid_since and cam not in seen_cams:
            seen_cams.append(cam)
    for cam in valid_since:
        if cam not in seen_cams:
            seen_cams.append(cam)
    for cam in seen_cams:
        for clip in _clips_for_camera(cam, valid_since[cam]):
            clip['id'] = str(len(kept))
            kept.append(clip)
    return kept


def follow(cameras, seed, start, end, reference, scan, report, cancel_event=None):
    seq = 0
    heap = [(start, seq, seed, reference)]
    scanned = {}
    scan_count = {}
    batches = []
    clip_batches = []
    clips = []
    while heap:
        if cancel_event is not None and cancel_event.is_set():
            break
        at, _, camera, gallery = heapq.heappop(heap)
        if at >= end or (camera in scanned and scanned[camera] <= at + TIME_EPS):
            continue
        scanned[camera] = at
        scan_count[camera] = scan_count.get(camera, 0) + 1
        batch_idx = len(batches)
        batches.append(dict(camera=camera, at=at))
        cam_name = cameras[camera]['name']
        neighbors = [key for key in cameras[camera]['neighbors'] if key in cameras]
        target_names = [cameras[key]['name'] for key in neighbors]
        targets_text = '、'.join(target_names) or '无相邻摄像头'
        report(f'检索 {cam_name}', at)
        for clip in scan(camera, at, end, gallery):
            if cancel_event is not None and cancel_event.is_set():
                break
            is_soft = bool(clip.get('_soft_trigger'))
            if clip['end'] < at - TIME_EPS:
                continue
            if clip['start'] < at - TIME_EPS:
                clip = _trim_clip_to_since(clip, at)
                if clip is None:
                    continue
            when = clip.get('edge')
            if is_soft:
                if when is None or when < at - TIME_EPS:
                    continue
                trigger_at = max(at, when)
                if trigger_at >= end:
                    continue
                reason = '边缘遮挡软触发' if clip.get('edge_kind') == 'occluded' else '边缘软触发'
                report(f'由 {cam_name} {reason} → {targets_text}', when)
                for neighbor in neighbors:
                    seq += 1
                    heapq.heappush(heap, (trigger_at, seq, neighbor, gallery))
                continue

            clip.update(id=str(len(clips)), camera=camera, name=cam_name)
            clips.append(clip)
            clip_batches.append((clip, batch_idx))
            if when is None:
                continue
            if when < at - TIME_EPS:
                clip['edge'] = None
                clip.pop('edge_kind', None)
                continue
            trigger_at = max(at, when)
            clip['alerts'] = [dict(time=when, targets=list(target_names))]
            reason = '边缘遮挡触发' if clip.get('edge_kind') == 'occluded' else '边缘触发'
            report(f"由 {clip['name']} {reason} → {targets_text}", when)
            for neighbor in neighbors:
                seq += 1
                heapq.heappush(heap, (trigger_at, seq, neighbor, gallery))
    if cancel_event is not None and cancel_event.is_set():
        return clips
    if any(count > 1 for count in scan_count.values()):
        return _prune_revoked_branches(
            cameras, seed, start, batches, clip_batches,
            scan=scan, end=end, reference=reference,
        )
    return clips
