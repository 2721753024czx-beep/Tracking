import unittest

from search import edge, follow, merge_clips, timeline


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
        self.assertEqual(len(timeline(clips, {})['nodes'][0]['clips']), 3)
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


if __name__ == '__main__':
    unittest.main()
