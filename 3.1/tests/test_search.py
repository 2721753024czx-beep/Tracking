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


if __name__ == '__main__':
    unittest.main()
