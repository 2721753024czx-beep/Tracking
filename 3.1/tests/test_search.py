import unittest

from search import CLIP_GAP, edge, follow, infer_occluded_exits, merge_clips, occluded_exit, timeline


class SearchTests(unittest.TestCase):
    def test_edge_limits_camera_work(self):
        cameras = {key: dict(name=key, neighbors=neighbors) for key, neighbors in
                   [('A', ['B', 'C']), ('B', []), ('C', []), ('D', [])]}
        calls, logs = [], []

        def scan(camera, start, end, reference):
            calls.append((camera, start))
            return iter([dict(start=start, end=start + 2, edge=3 if camera == 'A' else None)])

        clips = follow(cameras, 'A', 1, 20, None, scan, lambda message, at: logs.append((message, at)))
        self.assertEqual(calls, [('A', 1), ('B', 3), ('C', 3)])
        self.assertEqual(logs[1], ('由 A 边缘触发 → B、C', 3))
        nodes = timeline(clips, {})['nodes']
        self.assertEqual([[clip['camera'] for clip in node['clips']] for node in nodes], [['A'], ['B', 'C']])
        self.assertTrue(edge([30, 30, 98, 75], 100, 100))
        self.assertFalse(edge([30, 30, 80, 75], 100, 100))

    def test_short_same_camera_gap_merges_without_swallowing_parallel_candidate(self):
        def clip(key, camera, start, end):
            return dict(id=key, camera=camera, media=camera, start=start, end=end,
                        seek=start, score=.8, samples=[])

        merged = merge_clips([clip('a', '入口', 0, 1), clip('b', '入口', 3.25, 4.25),
                              clip('c', '走廊', 4, 8), clip('d', '入口', 10, 12)])
        self.assertEqual([(row['id'], row['start'], row['end']) for row in merged],
                         [('a', 0, 4.25), ('c', 4, 8), ('d', 10, 12)])
        self.assertEqual(len(timeline(merged, {})['nodes'][0]['clips']), 2)

    def test_last_follows_latest_remaining_appearance(self):
        clips = [dict(id='a', start=1, end=3), dict(id='b', start=8, end=12),
                 dict(id='c', start=10, end=11)]
        result = timeline(clips, {})
        self.assertEqual(len(result['nodes']), 2)
        self.assertEqual(result['last']['id'], 'b')
        self.assertEqual(timeline(clips, {'b': 'excluded'})['last']['end'], 11)
        self.assertIsNone(timeline([], {})['last'])

    def test_no_neighbor_or_unmatched_neighbor_keeps_last(self):
        for neighbors in ([], ['B']):
            cameras = {'A': dict(name='入口', neighbors=neighbors),
                       'B': dict(name='出口', neighbors=[])}
            clips = follow(cameras, 'A', 0, 10, None,
                           lambda camera, *_: [dict(start=1, end=4, edge=3)] if camera == 'A' else [],
                           lambda *_: None)
            self.assertEqual(timeline(clips, {})['last']['name'], '入口')
            self.assertEqual(timeline(clips, {})['last']['end'], 4)

    def test_back_to_back_clips_stay_separate_nodes(self):
        clips = [
            dict(id='0', camera='A', start=1.25, end=5.75),
            dict(id='1', camera='B', start=122.25, end=126.25),
            dict(id='2', camera='C', start=126.25, end=130.75),
        ]
        result = timeline(clips, {})
        self.assertEqual([[clip['camera'] for clip in node['clips']] for node in result['nodes']],
                         [['A'], ['B'], ['C']])
        self.assertEqual(result['last']['camera'], 'C')

        overlapping = [
            dict(id='0', camera='A', start=1.75, end=6.25),
            dict(id='1', camera='B', start=6.75, end=12.25),
            dict(id='2', camera='C', start=6.75, end=11.50),
        ]
        self.assertEqual([[clip['camera'] for clip in node['clips']] for node in timeline(overlapping, {})['nodes']],
                         [['A'], ['B', 'C']])

    def test_occluded_exit_triggers_neighbor(self):
        # Target walks left-to-right and disappears behind obstacle near right edge at t=4.75
        boxes = [
            [3.75, 0.49, 0.37, 0.60, 0.84, 1],
            [4.00, 0.53, 0.37, 0.64, 0.83, 1],
            [4.25, 0.57, 0.36, 0.67, 0.80, 1],
            [4.50, 0.61, 0.36, 0.71, 0.78, 1],
            [4.75, 0.65, 0.35, 0.74, 0.77, 1],
        ]
        self.assertTrue(occluded_exit(boxes))
        cameras = {
            'A': dict(name='门厅', neighbors=['B']),
            'B': dict(name='车棚口', neighbors=[]),
            'C': dict(name='通道', neighbors=[]),
        }
        calls, logs = [], []

        def scan(camera, start, end, reference):
            calls.append((camera, start))
            if camera == 'A':
                clips = [dict(start=1.5, end=4.75, edge=None, boxes=boxes)]
                return iter(infer_occluded_exits(clips, scan_end=10.0))
            if camera == 'B':
                return iter([dict(start=7.25, end=10.25, edge=9.5, boxes=[])])
            return iter([])

        clips = follow(cameras, 'A', 0, 12, None, scan, lambda message, at: logs.append((message, at)))
        self.assertEqual(calls, [('A', 0), ('B', 4.75)])
        self.assertEqual(logs[1], ('由 门厅 边缘遮挡触发 → 车棚口', 4.75))
        result = timeline(clips, {})
        self.assertEqual([[clip['camera'] for clip in node['clips']] for node in result['nodes']], [['A'], ['B']])
        self.assertEqual(result['last']['camera'], 'B')

    def test_center_brief_occlusion_and_non_exit_do_not_trigger(self):
        # 1. Disappears in center and reappears later in the same camera
        first = dict(start=1.0, end=3.0, edge=None, boxes=[
            [2.0, 0.35, 0.30, 0.45, 0.70, 1],
            [2.5, 0.40, 0.30, 0.50, 0.70, 1],
            [3.0, 0.45, 0.30, 0.55, 0.70, 1],
        ])
        second = dict(start=6.0, end=8.0, edge=None, boxes=[
            [7.0, 0.48, 0.30, 0.58, 0.70, 2],
            [8.0, 0.50, 0.30, 0.60, 0.70, 2],
        ])
        infer_occluded_exits([first, second], scan_end=10.0)
        self.assertIsNone(first['edge'])
        self.assertIsNone(second['edge'])

        # 2. Even near edge, if target reappears later in the same camera, earlier clip does not trigger
        near_first = dict(start=1.0, end=3.0, edge=None, boxes=[
            [2.0, 0.60, 0.30, 0.70, 0.70, 1],
            [3.0, 0.76, 0.30, 0.86, 0.70, 1],
        ])
        reappear = dict(start=6.0, end=8.0, edge=None, boxes=[
            [7.0, 0.45, 0.30, 0.55, 0.70, 2],
            [8.0, 0.45, 0.30, 0.55, 0.70, 2],
        ])
        infer_occluded_exits([near_first, reappear], scan_end=10.0)
        self.assertIsNone(near_first['edge'])
        self.assertIsNone(reappear['edge'])

        # 3. Still visible at the end of video/search window -> not a tracking break
        at_end = dict(start=7.0, end=9.75, edge=None, boxes=[
            [8.75, 0.60, 0.30, 0.70, 0.70, 1],
            [9.75, 0.75, 0.30, 0.85, 0.70, 1],
        ])
        infer_occluded_exits([at_end], scan_end=10.0)
        self.assertIsNone(at_end['edge'])

        # 4. Entering from left edge and moving inward -> not an exit
        entering = [
            [1.0, 0.01, 0.30, 0.11, 0.70, 1],
            [1.5, 0.05, 0.30, 0.15, 0.70, 1],
            [2.0, 0.09, 0.30, 0.19, 0.70, 1],
        ]
        self.assertFalse(occluded_exit(entering))

    def test_merge_preserves_later_edge_and_does_not_mutate_inputs(self):
        cameras = {'A': dict(name='A', neighbors=['B']), 'B': dict(name='B', neighbors=[])}
        for kind in (None, 'occluded'):
            with self.subTest(kind=kind):
                calls = []

                def scan(camera, start, end, reference):
                    calls.append((camera, start))
                    if camera == 'A':
                        yield dict(start=0.0, end=1.0, media='a', samples=[], boxes=[], score=0.9, edge=None)
                        later = dict(start=3.25, end=4.0, media='a', samples=[], boxes=[], score=0.8, edge=4.0)
                        if kind:
                            later['edge_kind'] = kind
                        yield later

                clips = follow(cameras, 'A', 0, 10, None, scan, lambda *_: None)
                merged, = merge_clips(clips)
                self.assertEqual(calls, [('A', 0), ('B', 4.0)])
                self.assertEqual(merged['edge'], 4.0)
                self.assertEqual(merged.get('edge_kind'), kind)
                self.assertEqual(merged['alerts'], [dict(time=4.0, targets=['B'])])
                self.assertIsNone(clips[0]['edge'])

    def test_merge_revokes_pseudo_occluded_exit_on_reappearance(self):
        earlier = dict(
            id='0', camera='M04', name='M04', media='m04',
            start=2.0, end=5.25, seek=2.0, score=0.88,
            edge=5.25, edge_kind='occluded',
            samples=[dict(time=2.0, image='a'), dict(time=5.0, image='b')],
            boxes=[[5.0, 0.71, 0.41, 0.77, 0.61, 4], [5.25, 0.75, 0.42, 0.80, 0.54, 4]],
            alerts=[dict(time=5.25, targets=[])],
        )
        later = dict(
            id='1', camera='M04', name='M04', media='m04',
            start=6.0, end=7.25, seek=6.0, score=0.72,
            edge=6.75,
            samples=[dict(time=6.0, image='c')],
            boxes=[[6.0, 0.82, 0.47, 0.89, 0.73, None], [6.75, 0.89, 0.45, 0.97, 0.75, 6]],
            alerts=[dict(time=6.75, targets=[])],
        )
        merged, = merge_clips([earlier, later])
        self.assertEqual(merged['start'], 2.0)
        self.assertEqual(merged['end'], 7.25)
        self.assertEqual(merged['edge'], 6.75)
        self.assertNotIn('edge_kind', merged)
        self.assertEqual(merged['alerts'], [dict(time=6.75, targets=[])])

        # If target reappears and stays visible without any later edge, pseudo-occluded alert is cleared.
        later_no_edge = dict(later, edge=None, alerts=[])
        merged_no_edge, = merge_clips([earlier, later_no_edge])
        self.assertIsNone(merged_no_edge['edge'])
        self.assertNotIn('edge_kind', merged_no_edge)
        self.assertEqual(merged_no_edge['alerts'], [])

    def test_merge_deduplicates_and_sorts_overlapping_rescan(self):
        first = dict(
            id='0', camera='A', name='A', media='a',
            start=2.0, end=6.0, seek=2.0, score=0.80, edge=5.5,
            samples=[dict(time=4.0, image='s4'), dict(time=2.0, image='s2')],
            boxes=[
                [4.0, 0.4, 0.3, 0.5, 0.7, None],
                [2.0, 0.2, 0.3, 0.3, 0.7, 1],
                [5.5, 0.9, 0.3, 0.99, 0.7, 1],
            ],
            alerts=[dict(time=5.5, targets=['B']), dict(time=5.5, targets=['B'])],
        )
        overlap = dict(
            id='1', camera='A', name='A', media='a',
            start=1.0, end=5.5, seek=1.0, score=0.90, edge=5.0,
            samples=[dict(time=2.0, image='s2-dup'), dict(time=1.0, image='s1')],
            boxes=[
                [1.0, 0.1, 0.3, 0.2, 0.7, 1],
                [4.0, 0.4, 0.3, 0.5, 0.7, 1],
            ],
            alerts=[dict(time=5.0, targets=['B'])],
        )
        merged, = merge_clips([first, overlap])
        self.assertEqual(merged['start'], 1.0)
        self.assertEqual(merged['end'], 6.0)
        self.assertEqual(merged['seek'], 1.0)
        self.assertEqual(merged['edge'], 5.0)
        self.assertEqual([b[0] for b in merged['boxes']], [1.0, 2.0, 4.0, 5.5])
        # Duplicate timestamp 4.0 prefers confirmed track_id over None.
        self.assertEqual(merged['boxes'][2][5], 1)
        self.assertEqual([s['time'] for s in merged['samples']], [1.0, 2.0, 4.0])
        self.assertEqual([a['time'] for a in merged['alerts']], [5.0, 5.5])
        self.assertEqual(CLIP_GAP, 2.5)


class P0AlgorithmRegressionTests(unittest.TestCase):
    def test_merge_revokes_occluded_exit_in_reverse_containment(self):
        long_no_edge = dict(
            id='0', camera='A', name='A', media='a',
            start=0.0, end=9.0, seek=0.0, score=0.9, edge=None,
            samples=[], boxes=[], alerts=[],
        )
        inner_occ = dict(
            id='1', camera='A', name='A', media='a',
            start=2.0, end=5.0, seek=2.0, score=0.8,
            edge=5.0, edge_kind='occluded',
            samples=[], boxes=[], alerts=[dict(time=5.0, targets=['B'])],
        )
        merged, = merge_clips([long_no_edge, inner_occ])
        self.assertEqual(merged['end'], 9.0)
        self.assertIsNone(merged['edge'])
        self.assertNotIn('edge_kind', merged)
        self.assertEqual(merged['alerts'], [])

        long_direct = dict(
            long_no_edge,
            edge=9.0,
            alerts=[dict(time=9.0, targets=['B'])],
        )
        merged_direct, = merge_clips([long_direct, inner_occ])
        self.assertEqual(merged_direct['edge'], 9.0)
        self.assertNotIn('edge_kind', merged_direct)
        self.assertEqual(merged_direct['alerts'], [dict(time=9.0, targets=['B'])])

    def test_follow_min_heap_prevents_late_earlier_rescan(self):
        cameras = {
            'A': dict(name='A', neighbors=['B', 'C']),
            'B': dict(name='B', neighbors=['X']),
            'C': dict(name='C', neighbors=['X']),
            'X': dict(name='X', neighbors=['D']),
            'D': dict(name='D', neighbors=[]),
        }
        calls = []

        def scan(camera, start, end, reference):
            calls.append((camera, start))
            if camera == 'A':
                return iter([dict(start=0.0, end=1.0, media='a', score=0.9, edge=1.0)])
            if camera == 'B':
                return iter([dict(start=1.0, end=8.0, media='b', score=0.9, edge=8.0)])
            if camera == 'C':
                return iter([dict(start=1.0, end=2.0, media='c', score=0.9, edge=2.0)])
            if camera == 'X':
                if start >= 8.0:
                    return iter([dict(start=8.0, end=9.0, media='x', score=0.8, edge=9.0, edge_kind='occluded')])
                return iter([dict(start=2.0, end=10.0, media='x', score=0.9, edge=None)])
            if camera == 'D':
                return iter([dict(start=9.0, end=10.0, media='d', score=0.8, edge=None)])
            return iter([])

        clips = follow(cameras, 'A', 0.0, 20.0, None, scan, lambda *_: None)
        # X must be scanned at t=2.0 before t=8.0, so X@8.0 and D are never scanned.
        self.assertEqual(calls, [('A', 0.0), ('B', 1.0), ('C', 1.0), ('X', 2.0)])
        self.assertNotIn('D', [c['camera'] for c in clips])

    def test_follow_prunes_downstream_when_rescan_revokes_occluded_exit(self):
        from search import _prune_revoked_branches

        # 1. follow() must reject backwards triggers (C@8.0 returning edge=2.0,
        #    and sub-tolerance jitter T@5.0 returning edge=4.9995).
        cameras_back = {
            'A': dict(name='A', neighbors=['X', 'T']),
            'X': dict(name='X', neighbors=['D']),
            'T': dict(name='T', neighbors=['X']),
            'D': dict(name='D', neighbors=[]),
        }
        calls = []

        def scan_back(camera, start, end, reference):
            calls.append((camera, start))
            if camera == 'A':
                return iter([dict(start=0.0, end=5.0, media='a', score=0.9, edge=5.0)])
            if camera == 'X':
                return iter([dict(start=5.0, end=6.0, media='x', score=0.8, edge=6.0, edge_kind='occluded')])
            if camera == 'T':
                # Emit both a sub-millisecond jitter edge (4.9995) and an illegal backwards edge (2.0).
                return iter([
                    dict(start=1.5, end=2.0, media='t', score=0.9, edge=2.0),
                    dict(start=4.9995, end=5.5, media='t', score=0.9, edge=4.9995),
                ])
            if camera == 'D':
                return iter([dict(start=6.0, end=7.0, media='d', score=0.8, edge=None)])
            return iter([])

        follow(cameras_back, 'A', 0.0, 20.0, None, scan_back, lambda *_: None)
        # X is scanned only once at 5.0; neither 2.0 nor 4.9995 causes a backwards rescan of X.
        self.assertEqual([c for c in calls if c[0] == 'X'], [('X', 5.0)])

        # 2. _prune_revoked_branches() on GPT's partial-overlap counterexample:
        #    X rescanned [4.9995, 9] (no edge) + [13, 14] (edge=14) revokes X's old 6s occluded exit.
        #    D previously had [6, 15] with early edge=7 -> E [7, 8].
        #    Without rescan callback, D must be trimmed to [14, 15], early edge=7 removed, E pruned.
        cameras_prune = {
            'A': dict(name='A', neighbors=['X']),
            'X': dict(name='X', neighbors=['D']),
            'D': dict(name='D', neighbors=['E']),
            'E': dict(name='E', neighbors=[]),
        }
        batches = [
            dict(camera='A', at=0.0),
            dict(camera='X', at=5.0),
            dict(camera='D', at=6.0),
            dict(camera='E', at=7.0),
            dict(camera='X', at=4.9995),
        ]
        clip_batches = [
            (dict(id='0', camera='A', name='A', media='a', start=0.0, end=5.0, edge=5.0,
                  alerts=[dict(time=5.0, targets=['X'])]), 0),
            (dict(id='1', camera='X', name='X', media='x', start=5.0, end=6.0, edge=6.0, edge_kind='occluded',
                  alerts=[dict(time=6.0, targets=['D'])]), 1),
            (dict(id='2', camera='D', name='D', media='d', start=6.0, end=15.0, seek=6.0, edge=7.0,
                  boxes=[[6.0, 0.4, 0.3, 0.5, 0.7, 1], [7.0, 0.98, 0.3, 1.0, 0.7, 1], [14.5, 0.5, 0.3, 0.6, 0.7, 1]],
                  samples=[dict(time=6.0, image='s6'), dict(time=14.5, image='s14')],
                  alerts=[dict(time=7.0, targets=['E'])]), 2),
            (dict(id='3', camera='E', name='E', media='e', start=7.0, end=8.0, edge=None, alerts=[]), 3),
            (dict(id='4', camera='X', name='X', media='x', start=4.9995, end=9.0, edge=None, alerts=[]), 4),
            (dict(id='5', camera='X', name='X', media='x', start=13.0, end=14.0, edge=14.0,
                  alerts=[dict(time=14.0, targets=['D'])]), 4),
        ]
        pruned = merge_clips(_prune_revoked_branches(cameras_prune, 'A', 0.0, batches, clip_batches))
        cams = [c['camera'] for c in pruned]
        self.assertNotIn('E', cams)
        d_clip = next(c for c in pruned if c['camera'] == 'D')
        self.assertGreaterEqual(d_clip['start'], 14.0)
        self.assertIsNone(d_clip['edge'])
        self.assertEqual(d_clip['alerts'], [])
        self.assertEqual([b[0] for b in d_clip['boxes']], [14.5])
        self.assertEqual([s['time'] for s in d_clip['samples']], [14.5])

        # 3. With a scan callback provided, D is rescanned from its new valid trigger 14.0.
        rescan_calls = []

        def rescan_fn(cam, since, end_t, ref):
            rescan_calls.append((cam, since))
            if cam == 'D':
                return iter([dict(start=14.0, end=15.0, media='d', score=0.9, edge=14.75)])
            return iter([])

        pruned_rescan = merge_clips(
            _prune_revoked_branches(cameras_prune, 'A', 0.0, batches, clip_batches, scan=rescan_fn, end=20.0)
        )
        self.assertEqual(rescan_calls, [('D', 14.0)])
        d_rescanned = next(c for c in pruned_rescan if c['camera'] == 'D')
        self.assertEqual(d_rescanned['start'], 14.0)
        self.assertEqual(d_rescanned['edge'], 14.75)
        self.assertNotIn('E', [c['camera'] for c in pruned_rescan])

    def _run_isolated_vision_scan(self, frames_spec, start=0.0, end=10.0, threshold=0.65, ref_vec=(1.0, 0.0)):
        import numpy as np
        import vision as vision_mod

        class FakeCapture:
            def __init__(self, specs):
                self._specs = specs
                self._idx = -1

            def isOpened(self):
                return True

            def set(self, prop, value):
                return True

            def get(self, prop):
                if prop == vision_mod.cv2.CAP_PROP_FPS:
                    return 4.0
                if prop == vision_mod.cv2.CAP_PROP_POS_MSEC:
                    return self._specs[self._idx]['t'] * 1000.0
                return 0.0

            def grab(self):
                self._idx += 1
                return self._idx < len(self._specs)

            def retrieve(self):
                frame = np.zeros((100, 100, 3), dtype=np.uint8)
                frame[:, :, 0] = self._idx + 1
                return True, frame

            def release(self):
                pass

        class FakeVision(vision_mod.Vision):
            def __init__(self, specs):
                self.model = type('M', (), {'predictor': None})()
                self._specs = specs
                self._step = 0
                self.feature_calls = 0
                self._feat_map = {}

            def _track_frame(self, frame):
                spec = self._specs[int(frame[0, 0, 0]) - 1]
                self._feat_map = spec.get('features', {})
                return spec.get('tracked', []), spec.get('raw', [])

            def feature(self, crop):
                self.feature_calls += 1
                # Identify candidate by crop pixel tag written via _crop override.
                return np.asarray(crop, dtype=float)

            def _crop(self, frame, coords):
                key = tuple(int(v) for v in coords)
                return self._feat_map.get(key)

        # Monkeypatch VideoCapture & imencode for fast deterministic isolation.
        orig_cap = vision_mod.cv2.VideoCapture
        orig_enc = vision_mod.cv2.imencode
        orig_resize = vision_mod.cv2.resize
        vision_mod.cv2.VideoCapture = lambda *_: FakeCapture(frames_spec)
        vision_mod.cv2.resize = lambda crop, size: np.zeros((10, 10, 3), dtype=np.uint8)
        vision_mod.cv2.imencode = lambda ext, img: (True, np.frombuffer(b'jpg', dtype=np.uint8))
        try:
            fv = FakeVision(frames_spec)
            clips = fv._scan_locked('fake.mp4', start, end, np.asarray(ref_vec, dtype=float), 'm', threshold)
            return clips, fv.feature_calls
        finally:
            vision_mod.cv2.VideoCapture = orig_cap
            vision_mod.cv2.imencode = orig_enc
            vision_mod.cv2.resize = orig_resize

    def test_vision_id_switch_cannot_bypass_same_cam_anchor(self):
        box = [40, 20, 50, 65]
        specs = [
            dict(t=0.00, tracked=[(1, 0.9, box)], features={tuple(box): (0.8, 0.6)}),
            # ID 2 has score 0.8 >= 0.65 against reference (1,0), but same-cam sim with (0.8,0.6) is 0.28 < 0.58.
            dict(t=0.25, tracked=[(2, 0.9, box)], features={tuple(box): (0.8, -0.6)}),
        ]
        clips, _ = self._run_isolated_vision_scan(specs)
        self.assertEqual(len(clips), 1)
        self.assertEqual([b[5] for b in clips[0]['boxes']], [1])

    def test_vision_old_id_cannot_reclaim_after_raw_or_jump_or_low_conf_mismatch(self):
        b1 = [40, 20, 50, 65]
        b_jump = [88, 20, 98, 65]
        # 1) [1, raw, 1(low conf, opposite appearance)] -> third frame must NOT be accepted.
        specs_raw = [
            dict(t=0.00, tracked=[(1, 0.9, b1)], features={tuple(b1): (1.0, 0.0)}),
            dict(t=0.25, tracked=[], raw=[(b1, 0.8)], features={tuple(b1): (1.0, 0.0)}),
            dict(t=0.50, tracked=[(1, 0.15, b1)], features={tuple(b1): (-1.0, 0.0)}),
        ]
        clips, _ = self._run_isolated_vision_scan(specs_raw)
        self.assertEqual([b[5] for b in clips[0]['boxes']], [1, None])

        # 2) [1, discontinuous jump rejected at 0.25s, 1(bad appearance at 0.50s within expanded dt)]
        #    -> must NOT reclaim without re-verification.
        b_far = [88, 20, 98, 30]  # scale 10/45 < 0.4 -> rejected as discontinuous motion
        specs_jump = [
            dict(t=0.00, tracked=[(1, 0.9, b1)], features={tuple(b1): (1.0, 0.0)}),
            dict(t=0.25, tracked=[(1, 0.9, b_far)], features={tuple(b_far): (-1.0, 0.0)}),
            dict(t=0.50, tracked=[(1, 0.9, b_jump)], features={tuple(b_jump): (-1.0, 0.0)}),
        ]
        clips_jump, _ = self._run_isolated_vision_scan(specs_jump)
        self.assertEqual([b[0] for b in clips_jump[0]['boxes']], [0.0])

        # 3) Continuous ID drops to low confidence with bad appearance (M01 7.25s case) -> rejected.
        specs_low_bad = [
            dict(t=0.00, tracked=[(1, 0.9, b1)], features={tuple(b1): (1.0, 0.0)}),
            dict(t=0.25, tracked=[(1, 0.15, b1)], features={tuple(b1): (0.4, 0.9)}),
        ]
        clips_low_bad, calls_bad = self._run_isolated_vision_scan(specs_low_bad)
        self.assertEqual([b[0] for b in clips_low_bad[0]['boxes']], [0.0])
        self.assertEqual(calls_bad, 2)  # Re-verified appearance instead of fast-pathing.

        # 4) Continuous ID drops to low confidence near exit but strong appearance (M03/M07 case) -> accepted after re-verify.
        specs_low_good = [
            dict(t=0.00, tracked=[(1, 0.9, b1)], features={tuple(b1): (1.0, 0.0)}),
            dict(t=0.25, tracked=[(1, 0.15, b1)], features={tuple(b1): (0.95, 0.31)}),
        ]
        clips_low_good, calls_good = self._run_isolated_vision_scan(specs_low_good)
        self.assertEqual([b[0] for b in clips_low_good[0]['boxes']], [0.0, 0.25])
        self.assertEqual(calls_good, 2)

        # 5) After a missing frame gap, returning old ID must re-verify appearance.
        specs_gap = [
            dict(t=0.00, tracked=[(1, 0.9, b1)], features={tuple(b1): (1.0, 0.0)}),
            dict(t=0.25, tracked=[], features={}),
            dict(t=0.50, tracked=[(1, 0.9, b1)], features={tuple(b1): (-1.0, 0.0)}),
        ]
        clips_gap, calls_gap = self._run_isolated_vision_scan(specs_gap)
        self.assertEqual([b[0] for b in clips_gap[0]['boxes']], [0.0])
        self.assertEqual(calls_gap, 2)

    def test_vision_skips_frames_before_requested_start_pts(self):
        b1 = [40, 20, 50, 65]
        specs = [
            dict(t=0.00, tracked=[(1, 0.9, b1)], features={tuple(b1): (1.0, 0.0)}),
            dict(t=0.25, tracked=[(1, 0.9, b1)], features={tuple(b1): (1.0, 0.0)}),
            dict(t=0.50, tracked=[(1, 0.9, b1)], features={tuple(b1): (1.0, 0.0)}),
        ]
        clips, _ = self._run_isolated_vision_scan(specs, start=0.255, end=1.0)
        self.assertEqual(len(clips), 1)
        self.assertEqual(clips[0]['start'], 0.50)

    def test_vision_pts_jump_duplicate_and_backwards_bypass_fast_path(self):
        # 1. GPT P1 H counterexample: 0s -> 2s PTS jump with same ID=1, conf=0.9, opposite feature (-1,0)
        #    must clear fast path and re-verify appearance (rejected, no 2s edge).
        b_start = [35, 20, 45, 60]
        b_edge = [88, 20, 98, 60]
        specs_jump_bad = [
            dict(t=0.0, tracked=[(1, 0.9, b_start)], features={tuple(b_start): (1.0, 0.0)}),
            dict(t=2.0, tracked=[(1, 0.9, b_edge)], features={tuple(b_edge): (-1.0, 0.0)}),
        ]
        clips_bad, calls_bad = self._run_isolated_vision_scan(specs_jump_bad)
        self.assertEqual(calls_bad, 2)
        self.assertEqual([b[0] for b in clips_bad[0]['boxes']], [0.0])
        self.assertIsNone(clips_bad[0]['edge'])

        # 2. Same PTS jump with genuine matching appearance (1,0) passes after dual-appearance check.
        specs_jump_good = [
            dict(t=0.0, tracked=[(1, 0.9, b_start)], features={tuple(b_start): (1.0, 0.0)}),
            dict(t=2.0, tracked=[(1, 0.9, b_edge)], features={tuple(b_edge): (1.0, 0.0)}),
        ]
        clips_good, calls_good = self._run_isolated_vision_scan(specs_jump_good)
        self.assertEqual(calls_good, 2)
        self.assertEqual([b[0] for b in clips_good[0]['boxes']], [0.0, 2.0])

        # 3. Duplicate PTS (dt=0) cannot use fast path.
        specs_dup = [
            dict(t=0.0, tracked=[(1, 0.9, b_start)], features={tuple(b_start): (1.0, 0.0)}),
            dict(t=0.0, tracked=[(1, 0.9, b_start)], features={tuple(b_start): (-1.0, 0.0)}),
        ]
        clips_dup, calls_dup = self._run_isolated_vision_scan(specs_dup)
        self.assertEqual(calls_dup, 2)
        self.assertEqual([b[0] for b in clips_dup[0]['boxes']], [0.0])

        # 4. Backwards PTS clears fast path for the subsequent frame.
        specs_back = [
            dict(t=0.00, tracked=[(1, 0.9, b_start)], features={tuple(b_start): (1.0, 0.0)}),
            dict(t=-0.50, tracked=[(1, 0.9, b_start)], features={tuple(b_start): (1.0, 0.0)}),
            dict(t=0.25, tracked=[(1, 0.9, b_start)], features={tuple(b_start): (-1.0, 0.0)}),
        ]
        clips_back, calls_back = self._run_isolated_vision_scan(specs_back)
        self.assertEqual(calls_back, 2)
        self.assertEqual([b[0] for b in clips_back[0]['boxes']], [0.0])


class ServerContractAndConcurrencyTests(unittest.TestCase):
    def setUp(self):
        import base64
        import tempfile
        import cv2
        import numpy as np

        self.tmp = tempfile.TemporaryDirectory()
        self.data_dir = self.tmp.name
        img = np.full((32, 32, 3), 180, dtype=np.uint8)
        ok, buf = cv2.imencode('.jpg', img)
        assert ok
        self.sample_image = 'data:image/jpeg;base64,' + base64.b64encode(buf.tobytes()).decode()

    def tearDown(self):
        self.tmp.cleanup()

    def _start_server(self, vision_factory=None, record_fn=None, probe_fn=None, time_fn=None, max_finished_jobs=20):
        import threading
        from http.server import ThreadingHTTPServer
        from server import create_handler

        handler = create_handler(
            self.data_dir,
            vision_factory=vision_factory,
            record_fn=record_fn,
            probe_fn=probe_fn or (lambda p: (True, 10.0) if p.stat().st_size > 4 else (False, None)),
            time_fn=time_fn,
            max_finished_jobs=max_finished_jobs,
        )
        httpd = ThreadingHTTPServer(('127.0.0.1', 0), handler)
        port = httpd.server_address[1]
        thread = threading.Thread(target=httpd.serve_forever, daemon=True)
        thread.start()
        self.addCleanup(httpd.server_close)
        self.addCleanup(httpd.shutdown)
        return port

    def _req_full(self, port, method, path, body=None, content_type='application/json', extra_headers=None):
        import http.client
        import json

        conn = http.client.HTTPConnection('127.0.0.1', port, timeout=10)
        headers = {'Host': f'127.0.0.1:{port}'}
        if extra_headers:
            headers.update(extra_headers)
        payload = None
        if body is not None:
            if isinstance(body, (bytes, bytearray)):
                payload = bytes(body)
                headers['Content-Type'] = content_type
            else:
                payload = json.dumps(body).encode()
                headers['Content-Type'] = 'application/json'
            headers['Content-Length'] = str(len(payload))
        conn.request(method, path, body=payload, headers=headers)
        resp = conn.getresponse()
        raw = resp.read()
        resp_headers = {k.lower(): v for k, v in resp.getheaders()}
        conn.close()
        return resp.status, json.loads(raw.decode()), resp_headers

    def _req(self, port, method, path, body=None, content_type='application/json', extra_headers=None):
        status, data, _ = self._req_full(port, method, path, body=body, content_type=content_type, extra_headers=extra_headers)
        return status, data

    def test_cameras_contract_media_duration_floor_and_source_conflict(self):
        import json
        import uuid
        from pathlib import Path

        port = self._start_server(probe_fn=lambda p: (True, 12.5))
        c1, c2, c3 = uuid.uuid4().hex, uuid.uuid4().hex, uuid.uuid4().hex
        status, up = self._req(port, 'POST', '/api/upload', b'fake-mp4-bytes', 'application/octet-stream')
        self.assertEqual(status, 200)
        self.assertEqual(up['media_duration_s'], 12.5)
        media_id = up['media']

        cfg = {
            c1: {'name': '1F-入口', 'floor': '1F', 'recorded_at': 1000.0, 'duration': 10, 'media': media_id, 'neighbors': [c2]},
            c2: {'name': '2F-走廊', 'recorded_at': 1010.0, 'duration': 20, 'stream': 'rtsp://127.0.0.1:8554/live', 'neighbors': []},
            c3: {'name': '空机位', 'offset': 0, 'duration': 15, 'neighbors': []},
        }
        status, saved = self._req(port, 'POST', '/api/cameras', cfg)
        self.assertEqual(status, 200)
        self.assertEqual(saved[c1]['media_duration_s'], 12.5)
        self.assertEqual(saved[c1]['source_kind'], 'file')
        self.assertEqual(saved[c1]['floor'], '1F')
        self.assertIsNone(saved[c2]['media_duration_s'])
        self.assertEqual(saved[c2]['source_kind'], 'rtsp')
        self.assertNotIn('floor', saved[c2])
        self.assertIsNone(saved[c3]['media_duration_s'])
        self.assertEqual(saved[c3]['source_kind'], 'missing')

        # Re-posting enriched GET payload must ignore derived fields and not persist them.
        status, got = self._req(port, 'GET', '/api/cameras')
        self.assertEqual(status, 200)
        status, resaved = self._req(port, 'POST', '/api/cameras', got)
        self.assertEqual(status, 200)
        persisted = json.loads((Path(self.data_dir) / 'cameras.json').read_text())
        self.assertNotIn('media_duration_s', persisted[c1])
        self.assertNotIn('source_kind', persisted[c1])
        self.assertEqual(persisted[c1]['floor'], '1F')

        # Dual source (both media and stream) must be rejected with 422 SOURCE_CONFLICT.
        conflict = {c1: {'name': '冲突机位', 'recorded_at': 1000.0, 'duration': 10, 'media': media_id,
                         'stream': 'rtsp://127.0.0.1:8554/live', 'neighbors': []}}
        status, err = self._req(port, 'POST', '/api/cameras', conflict)
        self.assertEqual(status, 422)
        self.assertEqual(err['code'], 'SOURCE_CONFLICT')
        self.assertIn('error', err)

        # Invalid payload types must return 400 INVALID_INPUT safely.
        status, err = self._req(port, 'POST', '/api/cameras', [1, 2, 3])
        self.assertEqual(status, 400)
        self.assertEqual(err['code'], 'INVALID_INPUT')

    def test_upload_concurrent_and_invalid_cleanup(self):
        import concurrent.futures
        from pathlib import Path

        port = self._start_server(probe_fn=lambda p: (True, 10.0) if p.stat().st_size >= 8 else (False, None))

        def do_upload(i):
            return self._req(port, 'POST', '/api/upload', f'video-data-{i:04d}'.encode(), 'application/octet-stream')

        with concurrent.futures.ThreadPoolExecutor(max_workers=6) as pool:
            results = list(pool.map(do_upload, range(6)))
        self.assertTrue(all(st == 200 and 'media' in body for st, body in results))
        self.assertEqual(len({body['media'] for _, body in results}), 6)

        # Invalid short file -> 422 and no leftover temp/mp4 file.
        before_mp4 = set(Path(self.data_dir).glob('*.mp4'))
        status, err = self._req(port, 'POST', '/api/upload', b'bad', 'application/octet-stream')
        self.assertEqual(status, 422)
        self.assertEqual(err['code'], 'INVALID_INPUT')
        self.assertEqual(set(Path(self.data_dir).glob('*.mp4')), before_mp4)
        self.assertEqual(list(Path(self.data_dir).glob('.upload-*.tmp')), [])

    def test_search_review_revision_conflict_unique_ids_and_concurrent_consistency(self):
        import concurrent.futures
        import time
        import uuid

        c_m04, c_m05, c_m12 = uuid.uuid4().hex, uuid.uuid4().hex, uuid.uuid4().hex
        m_m04, m_m05, m_m12 = uuid.uuid4().hex, uuid.uuid4().hex, uuid.uuid4().hex

        class FakeVision:
            def feature(self, frame):
                return [1.0]

            def scan(self, source, start, end, reference, media, threshold):
                if media == m_m04:
                    yield dict(start=4.25, end=7.25, media=media, edge=7.0, samples=[], boxes=[], score=0.91)
                elif media == m_m05:
                    yield dict(start=3.0, end=6.5, media=media, edge=6.5, edge_kind='occluded', samples=[], boxes=[], score=0.68)
                elif media == m_m12:
                    yield dict(start=2.75, end=8.0, media=media, edge=7.75, samples=[], boxes=[], score=0.79)

        port = self._start_server(vision_factory=FakeVision, probe_fn=lambda p: (True, 10.0), max_finished_jobs=2)
        for mid in (m_m04, m_m05, m_m12):
            (self._path(mid)).write_bytes(b'0123456789')

        base = 1767232800.0
        cfg = {
            c_m04: {'name': '1F-M04', 'floor': '1F', 'recorded_at': base + 18.0, 'duration': 10, 'media': m_m04, 'neighbors': [c_m05, c_m12]},
            c_m05: {'name': '1F-M05', 'floor': '1F', 'recorded_at': base + 20.0, 'duration': 10, 'media': m_m05, 'neighbors': []},
            c_m12: {'name': '2F-M12', 'floor': '2F', 'recorded_at': base + 144.0, 'duration': 10, 'media': m_m12, 'neighbors': []},
        }
        self.assertEqual(self._req(port, 'POST', '/api/cameras', cfg)[0], 200)

        # Invalid image is rejected synchronously with 422 INVALID_IMAGE.
        st_bad, err_bad = self._req(port, 'POST', '/api/search', {
            'camera': c_m04, 'start': base, 'end': base + 154, 'threshold': '0.65', 'image': 'not-an-image'
        })
        self.assertEqual(st_bad, 422)
        self.assertEqual(err_bad['code'], 'INVALID_IMAGE')

        def run_search(end_s):
            st, res = self._req(port, 'POST', '/api/search', {
                'camera': c_m04, 'start': base, 'end': base + end_s, 'threshold': '0.65', 'image': self.sample_image
            })
            self.assertEqual(st, 200)
            jid = res['id']
            for _ in range(50):
                st_g, snap = self._req(port, 'GET', f'/api/job/{jid}')
                self.assertEqual(st_g, 200)
                if snap['status'] in ('done', 'error'):
                    return jid, snap
                time.sleep(0.02)
            self.fail('job did not finish')

        job_full, snap_full = run_search(154.0)
        self.assertEqual(snap_full['id'], job_full)
        self.assertEqual(snap_full['status'], 'done')
        self.assertEqual(snap_full['query'], {'camera': c_m04, 'start': base, 'end': base + 154.0, 'threshold': 0.65})
        self.assertGreaterEqual(snap_full['revision'], 2)
        self.assertEqual(snap_full['progress']['scanned_count'], 3)
        self.assertEqual({c['camera']: c['state'] for c in snap_full['coverage']}, {c_m04: 'scanned', c_m05: 'scanned', c_m12: 'scanned'})
        self.assertEqual(snap_full['last']['camera'], c_m12)

        # Summary view works.
        st_sum, summary = self._req(port, 'GET', f'/api/job/{job_full}?view=summary')
        self.assertEqual(st_sum, 200)
        self.assertNotIn('clips', summary)
        self.assertEqual(summary['id'], job_full)

        # Short window [0, 32]: M12 is outside_window, M05 is initial last, excluding M05 falls back to M04.
        # P1 O: scanned_count must only count state=='scanned' (2, NOT 3).
        job_short, snap_short = run_search(32.0)
        self.assertEqual({c['camera']: c['state'] for c in snap_short['coverage']},
                         {c_m04: 'scanned', c_m05: 'scanned', c_m12: 'outside_window'})
        self.assertEqual(snap_short['progress']['scanned_count'], 2)
        self.assertEqual(snap_short['last']['camera'], c_m05)

        # Clip IDs across jobs A and B are disjoint; posting job_full's clip ID to job_short fails with 404.
        full_ids = {c['id'] for c in snap_full['clips']}
        short_ids = {c['id'] for c in snap_short['clips']}
        self.assertTrue(full_ids.isdisjoint(short_ids))
        st_cross, err_cross = self._req(port, 'POST', '/api/review', {
            'job': job_short, 'clip': next(iter(full_ids)), 'decision': 'excluded',
            'expected_revision': snap_short['revision'],
        })
        self.assertEqual(st_cross, 404)
        self.assertEqual(err_cross['code'], 'CLIP_NOT_FOUND')

        # P0 C: missing, null, or non-integer expected_revision must return 428 REVISION_REQUIRED with current_revision.
        m05_full_id = next(c['id'] for c in snap_full['clips'] if c['camera'] == c_m05)
        rev0 = snap_full['revision']
        for bad_payload in (
            {'job': job_full, 'clip': m05_full_id, 'decision': 'excluded'},
            {'job': job_full, 'clip': m05_full_id, 'decision': 'excluded', 'expected_revision': None},
            {'job': job_full, 'clip': m05_full_id, 'decision': 'excluded', 'expected_revision': str(rev0)},
            {'job': job_full, 'clip': m05_full_id, 'decision': 'excluded', 'expected_revision': True},
            {'job': job_full, 'clip': m05_full_id, 'decision': 'excluded', 'expected_revision': float(rev0)},
        ):
            st_req, err_req = self._req(port, 'POST', '/api/review', bad_payload)
            self.assertEqual(st_req, 428)
            self.assertEqual(err_req['code'], 'REVISION_REQUIRED')
            self.assertEqual(err_req['current_revision'], rev0)
            self.assertIn('error', err_req)

        # Exclude M05 on full job with expected_revision -> last stays M12, stale revision -> 409.
        st_rev, body_rev = self._req(port, 'POST', '/api/review', {
            'job': job_full, 'clip': m05_full_id, 'decision': 'excluded', 'expected_revision': rev0
        })
        self.assertEqual(st_rev, 200)
        self.assertEqual(body_rev['revision'], rev0 + 1)

        st_stale, err_stale = self._req(port, 'POST', '/api/review', {
            'job': job_full, 'clip': m05_full_id, 'decision': 'confirmed', 'expected_revision': rev0
        })
        self.assertEqual(st_stale, 409)
        self.assertEqual(err_stale['code'], 'REVISION_CONFLICT')
        self.assertEqual(err_stale['current_revision'], rev0 + 1)

        _, snap_after_full = self._req(port, 'GET', f'/api/job/{job_full}')
        self.assertEqual(snap_after_full['last']['camera'], c_m12)
        self.assertNotIn(m05_full_id, [c['id'] for n in snap_after_full['nodes'] for c in n['clips']])

        # Exclude M05 on short job with expected_revision -> last falls back to M04.
        m05_short_id = next(c['id'] for c in snap_short['clips'] if c['camera'] == c_m05)
        short_rev = snap_short['revision']
        st_short_rev, body_short_rev = self._req(port, 'POST', '/api/review', {
            'job': job_short, 'clip': m05_short_id, 'decision': 'excluded', 'expected_revision': short_rev
        })
        self.assertEqual(st_short_rev, 200)
        short_rev = body_short_rev['revision']
        _, snap_after_short = self._req(port, 'GET', f'/api/job/{job_short}')
        self.assertEqual(snap_after_short['last']['camera'], c_m04)
        self.assertNotIn(m05_short_id, [c['id'] for n in snap_after_short['nodes'] for c in n['clips']])

        # Concurrent GET & POST /api/review must NEVER return excluded clip inside nodes or last.
        def toggle_reviews():
            cur_rev = short_rev
            for i in range(30):
                dec = 'excluded' if i % 2 == 0 else 'pending'
                st_t, body_t = self._req(port, 'POST', '/api/review', {
                    'job': job_short, 'clip': m05_short_id, 'decision': dec, 'expected_revision': cur_rev
                })
                self.assertEqual(st_t, 200)
                cur_rev = body_t['revision']

        def read_snapshots():
            for _ in range(40):
                st_g, s = self._req(port, 'GET', f'/api/job/{job_short}')
                self.assertEqual(st_g, 200)
                excluded = {cid for cid, dec in s['reviews'].items() if dec == 'excluded'}
                node_ids = {c['id'] for n in s['nodes'] for c in n['clips']}
                self.assertTrue(excluded.isdisjoint(node_ids))
                if s['last'] is not None:
                    self.assertNotIn(s['last']['id'], excluded)

        with concurrent.futures.ThreadPoolExecutor(max_workers=3) as pool:
            f1 = pool.submit(toggle_reviews)
            f2 = pool.submit(read_snapshots)
            f3 = pool.submit(read_snapshots)
            for f in (f1, f2, f3):
                f.result()

        # Bounded job cleanup (max_finished_jobs=2): creating a 3rd job prunes the oldest (job_full).
        job_3, _ = run_search(32.0)
        self.assertEqual(self._req(port, 'GET', f'/api/job/{job_3}')[0], 200)
        st_old, err_old = self._req(port, 'GET', f'/api/job/{job_full}')
        self.assertEqual(st_old, 404)
        self.assertEqual(err_old['code'], 'JOB_NOT_FOUND')

    def test_rtsp_rejects_history_and_uses_real_capture_time(self):
        import time
        import uuid

        c_rtsp = uuid.uuid4().hex
        recorded_calls = []
        scan_calls = []
        now_ts = 2_000_000_000.0

        def fake_record(url, path, duration):
            recorded_calls.append((url, duration))
            path.write_bytes(b'rtsp-mp4-data')

        class FakeVision:
            def feature(self, frame):
                return [1.0]

            def scan(self, source, start, end, reference, media, threshold):
                scan_calls.append((start, end))
                yield dict(start=1.0, end=2.0, media=media, edge=None, samples=[], boxes=[], score=0.9)

        port = self._start_server(
            vision_factory=FakeVision,
            record_fn=fake_record,
            probe_fn=lambda p: (True, 10.0),
            time_fn=lambda: now_ts,
        )
        cfg = {c_rtsp: {'name': '实时路', 'recorded_at': 0.0, 'duration': 10,
                        'stream': 'rtsp://127.0.0.1:8554/cam1', 'neighbors': []}}
        self.assertEqual(self._req(port, 'POST', '/api/cameras', cfg)[0], 200)

        # Historical query window on RTSP seed must be rejected synchronously without recording.
        st_hist, err_hist = self._req(port, 'POST', '/api/search', {
            'camera': c_rtsp, 'start': 1_700_000_000.0, 'end': 1_700_000_060.0,
            'threshold': 0.65, 'image': self.sample_image,
        })
        self.assertEqual(st_hist, 422)
        self.assertEqual(err_hist['code'], 'INVALID_INPUT')
        self.assertEqual(recorded_calls, [])

        # Live window [now - 5, now + 30]: clip start must use real capture time (now_ts + 1.0), NOT historical at (now_ts - 5 + 1.0).
        st_live, res_live = self._req(port, 'POST', '/api/search', {
            'camera': c_rtsp, 'start': now_ts - 5.0, 'end': now_ts + 30.0,
            'threshold': 0.65, 'image': self.sample_image,
        })
        self.assertEqual(st_live, 200)
        jid = res_live['id']
        for _ in range(50):
            _, snap = self._req(port, 'GET', f'/api/job/{jid}')
            if snap['status'] in ('done', 'error'):
                break
            time.sleep(0.02)
        self.assertEqual(snap['status'], 'done')
        self.assertEqual(len(recorded_calls), 1)
        self.assertEqual(snap['clips'][0]['start'], now_ts + 1.0)
        self.assertEqual(snap['clips'][0]['end'], now_ts + 2.0)
        self.assertTrue(snap['clips'][0].get('time_estimated'))
        self.assertTrue(snap['clips'][0].get('time_basis'))

    def test_cameras_etag_if_match_and_custom_field_offset_preservation(self):
        import json
        import uuid
        from pathlib import Path

        c1, c2 = uuid.uuid4().hex, uuid.uuid4().hex
        m1 = uuid.uuid4().hex
        (Path(self.data_dir) / f'{m1}.mp4').write_bytes(b'0123456789')
        # Seed legacy cameras.json with custom fields, legacy offset, and epoch-0 recorded_at.
        initial_cfg = {
            c1: {
                'name': '旧机位', 'offset': 12.0, 'duration': 10.0, 'media': m1, 'neighbors': [c2],
                'vendor': 'hikvision', 'custom_meta': {'zone': 'east'},
            },
            c2: {'name': '零时刻', 'recorded_at': 0.0, 'duration': 10.0, 'neighbors': []},
        }
        (Path(self.data_dir) / 'cameras.json').write_text(json.dumps(initial_cfg))

        port = self._start_server(probe_fn=lambda p: (True, 10.0))

        # P0 E: GET /api/cameras returns flat JSON + ETag header.
        st_g, body_g, hdr_g = self._req_full(port, 'GET', '/api/cameras')
        self.assertEqual(st_g, 200)
        self.assertIn(c1, body_g)
        etag1 = hdr_g.get('etag')
        self.assertTrue(etag1 and etag1.startswith('"'))

        # P1 K: POST with matching If-Match omitting custom fields & time fields preserves custom fields & legacy offset;
        # strips derived fields; preserves recorded_at=0.
        edit_payload = {
            c1: {
                'name': '新名称', 'duration': 15, 'media': m1, 'neighbors': [c2],
                'media_duration_s': 999, 'source_kind': 'fake',
            },
            c2: {'name': '零时刻', 'recorded_at': 0, 'duration': 10, 'neighbors': []},
        }
        st_p, body_p, hdr_p = self._req_full(
            port, 'POST', '/api/cameras', edit_payload, extra_headers={'If-Match': etag1}
        )
        self.assertEqual(st_p, 200)
        etag2 = hdr_p.get('etag')
        self.assertTrue(etag2 and etag2 != etag1)
        persisted = json.loads((Path(self.data_dir) / 'cameras.json').read_text())
        self.assertEqual(persisted[c1]['vendor'], 'hikvision')
        self.assertEqual(persisted[c1]['custom_meta'], {'zone': 'east'})
        self.assertEqual(persisted[c1]['offset'], 12.0)
        self.assertNotIn('recorded_at', persisted[c1])
        self.assertNotIn('media_duration_s', persisted[c1])
        self.assertNotIn('source_kind', persisted[c1])
        self.assertEqual(persisted[c2]['recorded_at'], 0.0)

        # P0 E: Stale If-Match -> 409 CAMERAS_CONFLICT with current_etag and ETag header, no overwrite.
        st_c, err_c, hdr_c = self._req_full(
            port, 'POST', '/api/cameras', {}, extra_headers={'If-Match': etag1}
        )
        self.assertEqual(st_c, 409)
        self.assertEqual(err_c['code'], 'CAMERAS_CONFLICT')
        self.assertEqual(err_c['current_etag'], etag2)
        self.assertEqual(hdr_c.get('etag'), etag2)
        self.assertEqual(json.loads((Path(self.data_dir) / 'cameras.json').read_text())[c1]['name'], '新名称')

        # Empty If-Match -> 409 CAMERAS_CONFLICT.
        st_empty, err_empty, _ = self._req_full(
            port, 'POST', '/api/cameras', {}, extra_headers={'If-Match': '""'}
        )
        self.assertEqual(st_empty, 409)
        self.assertEqual(err_empty['code'], 'CAMERAS_CONFLICT')

        # P1 K: Explicit null / empty time strings are normalized (popped, never saved as null).
        clear_time_payload = {
            c1: {'name': '清空时间', 'recorded_at': None, 'offset': '', 'duration': 15, 'media': m1, 'neighbors': []},
        }
        st_clr, _, hdr_clr = self._req_full(
            port, 'POST', '/api/cameras', clear_time_payload, extra_headers={'If-Match': etag2}
        )
        self.assertEqual(st_clr, 200)
        persisted_clr = json.loads((Path(self.data_dir) / 'cameras.json').read_text())
        self.assertNotIn('recorded_at', persisted_clr[c1])
        self.assertNotIn('offset', persisted_clr[c1])

        # Dual-source conflict checked even when media file does not exist.
        missing_media = uuid.uuid4().hex
        st_dual, err_dual = self._req(
            port, 'POST', '/api/cameras',
            {c1: {'name': '双源', 'duration': 10, 'media': missing_media, 'stream': 'rtsp://127.0.0.1:8554/a', 'neighbors': []}},
            extra_headers={'If-Match': hdr_clr['etag']},
        )
        self.assertEqual(st_dual, 422)
        self.assertEqual(err_dual['code'], 'SOURCE_CONFLICT')

    def test_rtsp_intersection_calibration_and_coverage_failures(self):
        import time
        import uuid

        c_rtsp = uuid.uuid4().hex
        c_file = uuid.uuid4().hex
        m_file = uuid.uuid4().hex
        self._path(m_file).write_bytes(b'0123456789')
        recorded = []
        now_ts = 2_000_000_000.0

        def calibrated_record(url, path, duration):
            recorded.append((url, duration))
            path.write_bytes(b'rtsp-mp4-data')
            return {
                'captured_at': now_ts + 2.5,
                'duration': 8.0,
                'time_estimated': True,
                'time_basis': 'rtsp_first_frame_estimated',
            }

        class StatsVision:
            def __init__(self, stats_by_media):
                self.last_scan_stats = None
                self._stats_by_media = stats_by_media

            def feature(self, frame):
                return [1.0]

            def scan(self, source, start, end, reference, media, threshold):
                self.last_scan_stats = self._stats_by_media.get(
                    media, {'frames_read': 5, 'total_grabbed': 5, 'first_at': 0.5, 'last_at': 4.5}
                )
                if self.last_scan_stats['frames_read'] > 0:
                    yield dict(start=1.0, end=2.0, media=media, edge=None, samples=[], boxes=[], score=0.9)

        # 1. P1 I: Window ending at now-30 (previously allowed by 60s grace) and future window starting at now+30
        #    must BOTH be rejected with ZERO recording.
        port = self._start_server(
            vision_factory=lambda: StatsVision({}),
            record_fn=calibrated_record,
            probe_fn=lambda p: (True, 8.0),
            time_fn=lambda: now_ts,
        )
        cfg = {
            c_rtsp: {'name': '实时路', 'duration': 10, 'stream': 'rtsp://127.0.0.1:8554/live', 'neighbors': []},
            c_file: {'name': '离线未知时长', 'recorded_at': now_ts, 'duration': 10, 'media': m_file, 'neighbors': []},
        }
        self.assertEqual(self._req(port, 'POST', '/api/cameras', cfg)[0], 200)

        st_past, err_past = self._req(port, 'POST', '/api/search', {
            'camera': c_rtsp, 'start': now_ts - 60.0, 'end': now_ts - 30.0,
            'threshold': 0.65, 'image': self.sample_image,
        })
        self.assertEqual(st_past, 422)
        self.assertEqual(err_past['code'], 'INVALID_INPUT')
        self.assertEqual(recorded, [])

        st_future, err_future = self._req(port, 'POST', '/api/search', {
            'camera': c_rtsp, 'start': now_ts + 30.0, 'end': now_ts + 60.0,
            'threshold': 0.65, 'image': self.sample_image,
        })
        self.assertEqual(st_future, 422)
        self.assertEqual(err_future['code'], 'INVALID_INPUT')
        self.assertEqual(recorded, [])

        # Intersecting live window uses calibrated first-frame captured_at (now_ts + 2.5) and marks estimated.
        st_live, res_live = self._req(port, 'POST', '/api/search', {
            'camera': c_rtsp, 'start': now_ts, 'end': now_ts + 20.0,
            'threshold': 0.65, 'image': self.sample_image,
        })
        self.assertEqual(st_live, 200)
        for _ in range(50):
            _, snap = self._req(port, 'GET', f"/api/job/{res_live['id']}")
            if snap['status'] in ('done', 'error'):
                break
            time.sleep(0.02)
        self.assertEqual(snap['status'], 'done')
        self.assertEqual(snap['clips'][0]['start'], now_ts + 3.5)
        self.assertEqual(snap['clips'][0]['time_estimated'], True)
        self.assertEqual(snap['clips'][0]['time_basis'], 'rtsp_first_frame_estimated')
        cov_rtsp = snap['coverage'][0]
        self.assertEqual(cov_rtsp['state'], 'scanned')
        self.assertEqual(cov_rtsp['from_s'], now_ts + 3.0)
        self.assertEqual(cov_rtsp['to_s'], now_ts + 7.0)
        self.assertTrue(cov_rtsp.get('time_estimated'))

        # 2. P1 O: Unknown duration early EOF & zero read frames do not fabricate full window;
        #    record_fn / probe_fn exceptions mark coverage state='failed' and scanned_count=0.
        port_eof = self._start_server(
            vision_factory=lambda: StatsVision({
                m_file: {'frames_read': 0, 'total_grabbed': 0, 'first_at': None, 'last_at': None},
            }),
            probe_fn=lambda p: (True, None),
            time_fn=lambda: now_ts,
        )
        self.assertEqual(self._req(port_eof, 'POST', '/api/cameras', {
            c_file: {'name': '空帧录像', 'recorded_at': now_ts, 'duration': 10, 'media': m_file, 'neighbors': []}
        })[0], 200)
        st_zero, res_zero = self._req(port_eof, 'POST', '/api/search', {
            'camera': c_file, 'start': now_ts, 'end': now_ts + 20.0,
            'threshold': 0.65, 'image': self.sample_image,
        })
        self.assertEqual(st_zero, 200)
        for _ in range(50):
            _, snap_zero = self._req(port_eof, 'GET', f"/api/job/{res_zero['id']}")
            if snap_zero['status'] in ('done', 'error'):
                break
            time.sleep(0.02)
        self.assertEqual(snap_zero['status'], 'done')
        self.assertEqual(snap_zero['coverage'][0]['state'], 'failed')
        self.assertIsNone(snap_zero['coverage'][0]['from_s'])
        self.assertIsNone(snap_zero['coverage'][0]['to_s'])
        self.assertEqual(snap_zero['progress']['scanned_count'], 0)

        # record_fn exception marks coverage failed (never stuck at scanning).
        def failing_record(url, path, duration):
            raise ValueError('RTSP 连接中断')

        port_fail = self._start_server(
            vision_factory=lambda: StatsVision({}),
            record_fn=failing_record,
            probe_fn=lambda p: (True, 10.0),
            time_fn=lambda: now_ts,
        )
        self.assertEqual(self._req(port_fail, 'POST', '/api/cameras', {
            c_rtsp: {'name': '故障实时路', 'duration': 10, 'stream': 'rtsp://127.0.0.1:8554/fail', 'neighbors': []}
        })[0], 200)
        _, res_fail = self._req(port_fail, 'POST', '/api/search', {
            'camera': c_rtsp, 'start': now_ts, 'end': now_ts + 15.0,
            'threshold': 0.65, 'image': self.sample_image,
        })
        for _ in range(50):
            _, snap_fail = self._req(port_fail, 'GET', f"/api/job/{res_fail['id']}")
            if snap_fail['status'] in ('done', 'error'):
                break
            time.sleep(0.02)
        self.assertEqual(snap_fail['status'], 'error')
        self.assertEqual(snap_fail['coverage'][0]['state'], 'failed')
        self.assertEqual(snap_fail['progress']['scanned_count'], 0)

    def test_upload_rejects_png_and_shell_mp4_accepts_real_mp4(self):
        import subprocess
        from pathlib import Path
        import cv2
        import numpy as np
        from vision import probe_media

        # Use the real probe_media implementation (P1 P).
        port = self._start_server(probe_fn=probe_media)

        # 1. PNG image must be rejected with 422 and temp file cleaned up.
        img = np.full((32, 32, 3), 120, dtype=np.uint8)
        ok, png_buf = cv2.imencode('.png', img)
        self.assertTrue(ok)
        st_png, err_png = self._req(port, 'POST', '/api/upload', png_buf.tobytes(), 'application/octet-stream')
        self.assertEqual(st_png, 422)
        self.assertEqual(err_png['code'], 'INVALID_INPUT')
        self.assertEqual(list(Path(self.data_dir).glob('.upload-*.tmp')), [])
        self.assertEqual(list(Path(self.data_dir).glob('*.mp4')), [])

        # 2. Shell/empty MP4 container (ftyp box only, no decodable video frames) must be rejected & cleaned up.
        shell_mp4 = b'\x00\x00\x00\x18ftypisom\x00\x00\x02\x00isomiso2'
        st_shell, err_shell = self._req(port, 'POST', '/api/upload', shell_mp4, 'application/octet-stream')
        self.assertEqual(st_shell, 422)
        self.assertEqual(err_shell['code'], 'INVALID_INPUT')
        self.assertEqual(list(Path(self.data_dir).glob('.upload-*.tmp')), [])
        self.assertEqual(list(Path(self.data_dir).glob('*.mp4')), [])

        # 3. Real MP4 with decodable H.264 frames must be accepted with positive duration.
        real_mp4 = Path(self.data_dir) / '_sample_valid.mp4'
        proc = subprocess.run(
            [
                'ffmpeg', '-y', '-loglevel', 'error',
                '-f', 'lavfi', '-i', 'color=c=blue:s=64x64:d=0.5:r=10',
                '-c:v', 'libx264', '-pix_fmt', 'yuv420p', '-movflags', '+faststart',
                str(real_mp4),
            ],
            capture_output=True,
            timeout=15,
        )
        self.assertEqual(proc.returncode, 0, proc.stderr.decode(errors='ignore'))
        mp4_bytes = real_mp4.read_bytes()
        real_mp4.unlink()
        st_ok, body_ok = self._req(port, 'POST', '/api/upload', mp4_bytes, 'application/octet-stream')
        self.assertEqual(st_ok, 200)
        self.assertIn('media', body_ok)
        self.assertIsNotNone(body_ok['media_duration_s'])
        self.assertGreater(body_ok['media_duration_s'], 0.0)
        self.assertEqual(list(Path(self.data_dir).glob('.upload-*.tmp')), [])

    def _path(self, media_id):
        from pathlib import Path
        return Path(self.data_dir) / f'{media_id}.mp4'


class FusionCoreAndFeedbackTests(unittest.TestCase):
    def test_31_sources_never_import_tracking4(self):
        import ast
        from pathlib import Path

        root_31 = Path(__file__).resolve().parents[1]
        for py_file in (root_31 / 'vision.py', root_31 / 'search.py', root_31 / 'server.py'):
            tree = ast.parse(py_file.read_text(encoding='utf-8'), filename=str(py_file))
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        self.assertFalse(
                            alias.name == 'tracking4' or alias.name.startswith('tracking4.'),
                            f'{py_file.name} imported forbidden {alias.name}',
                        )
                elif isinstance(node, ast.ImportFrom) and node.module:
                    self.assertFalse(
                        node.module == 'tracking4' or node.module.startswith('tracking4.'),
                        f'{py_file.name} imported from forbidden {node.module}',
                    )

    def test_person_slot_isolates_coexisting_tracks_and_preserves_m08_occluded_exit(self):
        # 1. Coexisting lookalike pair (distinct person_slot) must NOT be merged by merge_clips.
        target = dict(
            id='0', camera='M05', name='M05', media='m05',
            start=1.0, end=5.0, seek=1.0, score=0.88, edge=None, person_slot=0,
            samples=[], boxes=[[1.0, 0.2, 0.2, 0.3, 0.7, 1], [5.0, 0.3, 0.2, 0.4, 0.7, 1]],
        )
        lookalike = dict(
            id='1', camera='M05', name='M05', media='m05',
            start=2.0, end=6.0, seek=2.0, score=0.72, edge=None, person_slot=1,
            samples=[], boxes=[[2.0, 0.6, 0.2, 0.7, 0.7, 2], [6.0, 0.7, 0.2, 0.8, 0.7, 2]],
        )
        merged = merge_clips([target, lookalike])
        self.assertEqual(len(merged), 2)
        self.assertEqual([c['person_slot'] for c in merged], [0, 1])

        # 2. M08 pillar occlusion: bystander (slot=1) stays visible later, must NOT swallow target (slot=0) occluded exit.
        m08_target = dict(
            start=1.0, end=4.75, media='m08', edge=None, person_slot=0,
            boxes=[
                [3.75, 0.49, 0.37, 0.60, 0.84, 1],
                [4.00, 0.53, 0.37, 0.64, 0.83, 1],
                [4.25, 0.57, 0.36, 0.67, 0.80, 1],
                [4.50, 0.61, 0.36, 0.71, 0.78, 1],
                [4.75, 0.65, 0.35, 0.74, 0.77, 1],
            ],
        )
        m08_bystander = dict(
            start=2.0, end=9.50, media='m08', edge=None, person_slot=1,
            boxes=[
                [2.0, 0.20, 0.30, 0.30, 0.70, 2],
                [9.5, 0.22, 0.30, 0.32, 0.70, 2],
            ],
        )
        infer_occluded_exits([m08_target, m08_bystander], scan_end=10.0)
        self.assertEqual(m08_target['edge'], 4.75)
        self.assertEqual(m08_target.get('edge_kind'), 'occluded')
        self.assertIsNone(m08_bystander['edge'])

        # 3. Single person disappearing & reappearing (same person_slot=0) merges & revokes pseudo-occluded exit.
        seg1 = dict(
            id='a', camera='M04', name='M04', media='m04',
            start=1.0, end=3.0, seek=1.0, score=0.85, edge=3.0, edge_kind='occluded', person_slot=0,
            alerts=[dict(time=3.0, targets=['M07'])], samples=[], boxes=[],
        )
        seg2 = dict(
            id='b', camera='M04', name='M04', media='m04',
            start=4.5, end=6.5, seek=4.5, score=0.80, edge=None, person_slot=0,
            alerts=[], samples=[], boxes=[],
        )
        merged_single = merge_clips([seg1, seg2])
        self.assertEqual(len(merged_single), 1)
        self.assertEqual(merged_single[0]['start'], 1.0)
        self.assertEqual(merged_single[0]['end'], 6.5)
        self.assertIsNone(merged_single[0]['edge'])
        self.assertEqual(merged_single[0]['alerts'], [])

    def test_scan_with_core_c1_post_edge_bgr_sample_and_scan_stats(self):
        import base64
        import cv2
        import numpy as np
        import vision as vision_mod

        # Create frames with a pure RED person (BGR=(0,0,255)) walking toward right edge,
        # dropping to low-conf (0.12 -> C1-only extrap) at t=0.75 right at the edge.
        frames_spec = [
            dict(t=0.00, dets=[([30.0, 20.0, 50.0, 80.0], 0.90)]),
            dict(t=0.25, dets=[([50.0, 20.0, 70.0, 80.0], 0.88)]),
            dict(t=0.50, dets=[([68.0, 20.0, 88.0, 80.0], 0.85)]),
            dict(t=0.75, dets=[([79.0, 20.0, 99.0, 80.0], 0.12)]),
        ]

        class FakeCapture:
            def __init__(self, specs):
                self._specs = specs
                self._idx = -1

            def isOpened(self):
                return True

            def set(self, prop, value):
                return True

            def get(self, prop):
                if prop == vision_mod.cv2.CAP_PROP_FPS:
                    return 4.0
                if prop == vision_mod.cv2.CAP_PROP_POS_MSEC:
                    return self._specs[self._idx]['t'] * 1000.0
                return 0.0

            def grab(self):
                self._idx += 1
                return self._idx < len(self._specs)

            def retrieve(self):
                frame = np.zeros((100, 100, 3), dtype=np.uint8)
                # Pure red in BGR = (0, 0, 255)
                frame[:, :, 2] = 255
                frame[0, 0, 0] = self._idx + 1
                return True, frame

            def release(self):
                pass

        class CoreFakeVision(vision_mod.Vision):
            def __init__(self, specs):
                self._specs = specs
                self.last_scan_stats = None

            def _predict_frame(self, frame):
                idx = int(frame[0, 0, 0]) - 1
                return self._specs[idx]['dets']

            def features_batch(self, rgb_crops, *, batch_size=32):
                out = np.zeros((len(rgb_crops), 4), dtype=np.float64)
                out[:, 0] = 1.0
                return out

        orig_cap = vision_mod.cv2.VideoCapture
        vision_mod.cv2.VideoCapture = lambda *_: FakeCapture(frames_spec)
        try:
            fv = CoreFakeVision(frames_spec)
            clips = fv._scan_with_core('fake.mp4', 0.0, 10.0, np.array([1.0, 0.0, 0.0, 0.0]), 'm', 0.65)
        finally:
            vision_mod.cv2.VideoCapture = orig_cap

        self.assertEqual(fv.last_scan_stats, {
            'frames_read': 4, 'total_grabbed': 4, 'first_at': 0.0, 'last_at': 0.75,
        })
        self.assertEqual(len(clips), 1)
        clip = clips[0]
        # C1 recovered the 0.75s low-conf edge frame, so end=0.75 and edge=0.75.
        self.assertEqual(clip['start'], 0.0)
        self.assertEqual(clip['end'], 0.75)
        self.assertEqual(clip['edge'], 0.75)
        self.assertEqual([b[0] for b in clip['boxes']], [0.0, 0.25, 0.50, 0.75])
        self.assertEqual([b[5] for b in clip['boxes']], [1, 1, 1, None])
        # Decode sample JPEG and verify red > blue (no BGR/RGB swap blue-face bug).
        self.assertGreaterEqual(len(clip['samples']), 1)
        b64 = clip['samples'][0]['image'].split(',', 1)[1]
        decoded = cv2.imdecode(np.frombuffer(base64.b64decode(b64), dtype=np.uint8), cv2.IMREAD_COLOR)
        self.assertIsNotNone(decoded)
        self.assertGreater(float(decoded[:, :, 2].mean()), float(decoded[:, :, 0].mean()) + 100.0)

    def test_osnet_ort_adapter_cosine_parity_cache_and_fallback(self):
        import hashlib
        import tempfile
        from pathlib import Path
        from unittest.mock import patch
        import numpy as np
        import vision as vision_mod

        weights = Path(__file__).resolve().parents[2] / '3.0/app/models/osnet_x0_25_msmt17.pth'
        if not weights.is_file():
            self.skipTest('local OSNet weights not present')

        before_sha = hashlib.sha256(weights.read_bytes()).hexdigest()
        before_mtime = weights.stat().st_mtime_ns

        rng = np.random.default_rng(42)
        crops = [rng.integers(0, 256, size=(180, 90, 3), dtype=np.uint8) for _ in range(9)]

        with tempfile.TemporaryDirectory() as cache_dir:
            ort_enc = vision_mod.OSNetORTAdapter(weights, backend='auto', cache_dir=cache_dir)
            torch_enc = vision_mod.OSNetORTAdapter(weights, backend='torch', cache_dir=cache_dir)

            # Source .pth must remain completely untouched.
            self.assertEqual(hashlib.sha256(weights.read_bytes()).hexdigest(), before_sha)
            self.assertEqual(weights.stat().st_mtime_ns, before_mtime)
            self.assertEqual(ort_enc.version, torch_enc.version)

            if ort_enc.backend == 'onnx':
                self.assertIsNotNone(ort_enc.onnx_path)
                self.assertTrue(Path(ort_enc.onnx_path).is_file())
                # Warm cache reload hits cached .onnx directly.
                warm_enc = vision_mod.OSNetORTAdapter(weights, backend='auto', cache_dir=cache_dir)
                self.assertEqual(warm_enc.backend, 'onnx')
                self.assertEqual(warm_enc.onnx_path, ort_enc.onnx_path)

                v_ort = ort_enc.extract_batch_np(crops, batch_size=4)
                v_torch = torch_enc.extract_batch_np(crops, batch_size=4)
                self.assertEqual(v_ort.shape, (9, 512))
                cosines = np.sum(v_ort * v_torch, axis=1)
                self.assertGreaterEqual(float(cosines.min()), 0.9999)
                self.assertEqual(ort_enc.extract_batch_np([]).shape, (0, 512))

            # Simulated export failure must cleanly fall back to PyTorch CPU (never HSV).
            with tempfile.TemporaryDirectory() as fail_cache, patch.object(
                vision_mod, '_export_osnet_onnx_atomic', side_effect=RuntimeError('forced export fail')
            ):
                fb_enc = vision_mod.OSNetORTAdapter(weights, backend='auto', cache_dir=fail_cache)
                self.assertEqual(fb_enc.backend, 'torch')
                v_fb = np.asarray(fb_enc.extract(crops[0]), dtype=np.float64)
                v_ref = np.asarray(torch_enc.extract(crops[0]), dtype=np.float64)
                self.assertGreaterEqual(float(np.dot(v_fb, v_ref)), 0.999999)

    def test_feedback_rerank_api_seed_exclusion_concurrency_and_full_rollback(self):
        import base64
        import concurrent.futures
        import http.client
        import json
        import tempfile
        import threading
        import time
        import uuid
        from http.server import ThreadingHTTPServer
        from pathlib import Path
        import cv2
        import numpy as np
        from server import create_handler

        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        data_dir = Path(tmp.name)

        c_seed, c_pos, c_target, c_decoy = (uuid.uuid4().hex for _ in range(4))
        m_seed, m_pos, m_target, m_decoy = (uuid.uuid4().hex for _ in range(4))
        for mid in (m_seed, m_pos, m_target, m_decoy):
            (data_dir / f'{mid}.mp4').write_bytes(b'0123456789')

        def unit(vals):
            arr = np.asarray(vals, dtype=np.float64)
            return (arr / np.linalg.norm(arr)).tolist()

        # Query is along axis 0.
        # c_decoy appears earlier (t=20) with slightly higher query score (0.76) than c_target (t=30, score=0.72),
        # but c_pos (confirmed non-seed target) is strongly aligned with c_target along axis 1 while c_decoy is along axis 2.
        q_vec = unit([1.0, 0.0, 0.0, 0.0])
        v_seed = unit([0.99, 0.14, 0.0, 0.0])
        v_pos = unit([0.75, 0.66, 0.0, 0.0])
        v_target = unit([0.72, 0.69, 0.0, 0.0])
        v_decoy = unit([0.76, 0.0, 0.65, 0.0])

        class RepFakeVision:
            def feature(self, frame):
                return np.asarray(q_vec, dtype=np.float64)

            def scan(self, source, start, end, reference, media, threshold):
                if media == m_seed:
                    yield dict(start=1.0, end=4.0, media=media, edge=4.0, samples=[], boxes=[],
                               score=float(np.dot(q_vec, v_seed)), _prototypes=[v_seed], _feature=v_seed)
                elif media == m_pos:
                    yield dict(start=1.0, end=4.0, media=media, edge=4.0, samples=[], boxes=[],
                               score=float(np.dot(q_vec, v_pos)), _prototypes=[v_pos], _feature=v_pos)
                elif media == m_decoy:
                    yield dict(start=1.0, end=4.0, media=media, edge=None, samples=[], boxes=[],
                               score=float(np.dot(q_vec, v_decoy)), _prototypes=[v_decoy], _feature=v_decoy)
                elif media == m_target:
                    yield dict(start=1.0, end=4.0, media=media, edge=None, samples=[], boxes=[],
                               score=float(np.dot(q_vec, v_target)), _prototypes=[v_target], _feature=v_target)

        handler = create_handler(
            data_dir,
            vision_factory=RepFakeVision,
            probe_fn=lambda p: (True, 10.0),
        )
        httpd = ThreadingHTTPServer(('127.0.0.1', 0), handler)
        port = httpd.server_address[1]
        thread = threading.Thread(target=httpd.serve_forever, daemon=True)
        thread.start()
        self.addCleanup(httpd.server_close)
        self.addCleanup(httpd.shutdown)

        def req(method, path, body=None):
            conn = http.client.HTTPConnection('127.0.0.1', port, timeout=10)
            headers = {'Host': f'127.0.0.1:{port}'}
            payload = None
            if body is not None:
                payload = json.dumps(body).encode()
                headers['Content-Type'] = 'application/json'
                headers['Content-Length'] = str(len(payload))
            conn.request(method, path, body=payload, headers=headers)
            resp = conn.getresponse()
            raw = resp.read()
            conn.close()
            return resp.status, json.loads(raw.decode())

        base = 1767232800.0
        cfg = {
            c_seed: {'name': 'M01', 'recorded_at': base, 'duration': 10, 'media': m_seed, 'neighbors': [c_pos]},
            c_pos: {'name': 'M02', 'recorded_at': base + 10, 'duration': 10, 'media': m_pos, 'neighbors': [c_decoy, c_target]},
            c_decoy: {'name': 'M05', 'recorded_at': base + 20, 'duration': 10, 'media': m_decoy, 'neighbors': []},
            c_target: {'name': 'M09', 'recorded_at': base + 30, 'duration': 10, 'media': m_target, 'neighbors': []},
        }
        self.assertEqual(req('POST', '/api/cameras', cfg)[0], 200)

        img = np.full((32, 32, 3), 180, dtype=np.uint8)
        ok, buf = cv2.imencode('.jpg', img)
        self.assertTrue(ok)
        sample_img = 'data:image/jpeg;base64,' + base64.b64encode(buf.tobytes()).decode()

        st, res = req('POST', '/api/search', {
            'camera': c_seed, 'start': base, 'end': base + 50, 'threshold': 0.5, 'image': sample_img,
        })
        self.assertEqual(st, 200)
        jid = res['id']
        for _ in range(50):
            _, snap = req('GET', f'/api/job/{jid}')
            if snap['status'] == 'done':
                break
            time.sleep(0.02)
        self.assertEqual(snap['status'], 'done')
        # Internal vectors must never leak into API responses.
        for c in snap['clips']:
            self.assertNotIn('_prototypes', c)
            self.assertNotIn('_feature', c)

        # Invalid ?rerank value returns 400 + structured {code, error}.
        st_bad, err_bad = req('GET', f'/api/job/{jid}?rerank=bogus')
        self.assertEqual(st_bad, 400)
        self.assertEqual(err_bad['code'], 'INVALID_INPUT')
        self.assertIn('error', err_bad)

        id_by_cam = {c['camera']: c['id'] for c in snap['clips']}
        default_order = [c['id'] for c in snap['clips']]
        default_scores = {c['id']: c['score'] for c in snap['clips']}
        self.assertEqual(snap['rerank_mode'], 'none')
        self.assertFalse(snap['feedback_active'])
        self.assertEqual(snap['pending_order'], default_order)

        # Confirming ONLY the seed camera clip must be excluded from positive feedback -> feedback_active=False.
        st_r, body_r = req('POST', '/api/review', {
            'job': jid, 'clip': id_by_cam[c_seed], 'decision': 'confirmed', 'expected_revision': snap['revision'],
        })
        self.assertEqual(st_r, 200)
        rev = body_r['revision']
        _, fb_seed_only = req('GET', f'/api/job/{jid}?rerank=feedback')
        self.assertEqual(fb_seed_only['rerank_mode'], 'feedback')
        self.assertFalse(fb_seed_only['feedback_active'])
        self.assertEqual(fb_seed_only['pending_order'], [id_by_cam[c_pos], id_by_cam[c_decoy], id_by_cam[c_target]])

        # Confirming non-seed c_pos activates feedback reranking: c_target jumps ahead of c_decoy in pending_order,
        # while clips / nodes / last keep strict chronological order.
        st_r2, body_r2 = req('POST', '/api/review', {
            'job': jid, 'clip': id_by_cam[c_pos], 'decision': 'confirmed', 'expected_revision': rev,
        })
        self.assertEqual(st_r2, 200)
        rev = body_r2['revision']

        _, fb_active = req('GET', f'/api/job/{jid}?rerank=feedback')
        self.assertTrue(fb_active['feedback_active'])
        self.assertEqual([c['id'] for c in fb_active['clips']], default_order)
        self.assertEqual(fb_active['pending_order'], [id_by_cam[c_target], id_by_cam[c_decoy]])
        target_clip_fb = next(c for c in fb_active['clips'] if c['id'] == id_by_cam[c_target])
        self.assertAlmostEqual(target_clip_fb['appearance_score'], default_scores[id_by_cam[c_target]], places=6)
        self.assertGreater(target_clip_fb['feedback_delta'], 0.05)

        # Concurrent GET none vs GET feedback must never pollute each other.
        def check_none():
            st_n, s_n = req('GET', f'/api/job/{jid}')
            self.assertEqual(st_n, 200)
            self.assertFalse(s_n['feedback_active'])
            self.assertEqual(s_n['pending_order'], [id_by_cam[c_decoy], id_by_cam[c_target]])
            tc = next(c for c in s_n['clips'] if c['id'] == id_by_cam[c_target])
            self.assertAlmostEqual(tc['score'], default_scores[id_by_cam[c_target]], places=6)
            self.assertEqual(tc['feedback_delta'], 0.0)

        def check_fb():
            st_f, s_f = req('GET', f'/api/job/{jid}?rerank=feedback')
            self.assertEqual(st_f, 200)
            self.assertTrue(s_f['feedback_active'])
            self.assertEqual(s_f['pending_order'], [id_by_cam[c_target], id_by_cam[c_decoy]])

        with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
            futs = [pool.submit(check_none if i % 2 == 0 else check_fb) for i in range(20)]
            for f in futs:
                f.result()

        # Rolling back c_pos confirmation restores exact default order and original scores (100% reversible).
        st_r3, body_r3 = req('POST', '/api/review', {
            'job': jid, 'clip': id_by_cam[c_pos], 'decision': 'pending', 'expected_revision': rev,
        })
        self.assertEqual(st_r3, 200)
        _, fb_rolled = req('GET', f'/api/job/{jid}?rerank=feedback')
        self.assertFalse(fb_rolled['feedback_active'])
        self.assertEqual(fb_rolled['pending_order'], [id_by_cam[c_pos], id_by_cam[c_decoy], id_by_cam[c_target]])
        for c in fb_rolled['clips']:
            self.assertAlmostEqual(c['score'], default_scores[c['id']], places=6)
            self.assertEqual(c['feedback_delta'], 0.0)


if __name__ == '__main__':
    unittest.main()
