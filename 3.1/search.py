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
        if groups and clip['start'] <= groups[-1]['end']:
            groups[-1]['clips'].append(clip)
            groups[-1]['end'] = max(groups[-1]['end'], clip['end'])
        else:
            groups.append(dict(start=clip['start'], end=clip['end'], clips=[clip]))
    last = max(accepted, key=lambda clip: (clip['end'], clip['id']), default=None)
    return dict(nodes=groups, last=last)


def edge(box, width, height):
    x1, y1, x2, y2 = box
    return x1 <= width * .03 or x2 >= width * .97 or y1 <= height * .03 or y2 >= height * .97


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
            report(f"由 {clip['name']} 边缘触发 → {targets}", when)
            for neighbor in neighbors:
                queue.append((neighbor, when, gallery))
    return clips
