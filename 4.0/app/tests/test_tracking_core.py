"""Standalone unit tests, isolation checks, and numerical parity tests for tracking_core."""
from __future__ import annotations

import ast
import copy
import dataclasses
import importlib.util
import math
from pathlib import Path
import subprocess
import sys
import unittest

import numpy as np

APP_DIR = Path(__file__).resolve().parents[1]
V4_DIR = APP_DIR.parent
if str(APP_DIR) not in sys.path:
    sys.path.insert(0, str(APP_DIR))

import tracking_core as tc
from tracking_core import (
    AGGREGATION_MAX,
    AGGREGATION_SOFTMAX,
    AGGREGATION_TOP2,
    CAP,
    C1_EXTRAP_REASON,
    C1_INTERP_REASON,
    RERANK_FEEDBACK,
    RERANK_NONE,
    SCALE_S,
    SPATIOTEMPORAL_OFF,
    SPATIOTEMPORAL_SOFT_V1,
    AppearanceTracker,
    BoxQuality,
    Detection,
    FeedbackState,
    FrameKey,
    ObservationSummary,
    PrototypeSet,
    RecoveryConfig,
    ScoreBreakdown,
    SpatialEdge,
    SpatiotemporalDetail,
    TimeEvent,
    TrackerConfig,
    TrackPoint,
    appearance_score,
    apply_low_conf_recovery,
    apply_spatiotemporal_to_breakdowns,
    batch_appearance_scores,
    border_margin_px,
    box_area,
    box_center,
    box_containment_matrix,
    box_iou_matrix,
    box_quality_metrics,
    box_quality_objects,
    box_to_xywh,
    build_prototype_set,
    build_time_event,
    build_time_event_obj,
    clamp_box,
    compile_edges,
    correction,
    correction_detail,
    estimate_velocity,
    frame_quality,
    is_border_touching,
    is_finite_number,
    monitor_seed_ids,
    normalize,
    plan_low_conf_recovery,
    predict_damped_box,
    prototypes,
    rank_observations,
    recover_low_conf_detections,
    rerank_spatiotemporal,
    rerank_with_feedback,
    score_with_feedback,
    select_feedback_observations,
    solve_linear_assignment,
    time_coordinate,
    time_fields,
    validate_box,
    xywh_to_box,
)

# Reference implementations for strict numerical parity verification (< 1e-6).
# Loaded conditionally so public clones (without tracking4/experiments/lap) run all
# pure tracking_core tests cleanly while local environments run all 17 parity tests.
try:
    from tracking4 import features as ref_features
    from tracking4 import feedback_rerank as ref_feedback
    from tracking4 import lowconf_recovery as ref_recovery
    from tracking4 import representation as ref_repr
    from tracking4 import timing as ref_timing
    from tracking4 import tracker as ref_tracker
    HAS_TRACKING4 = True
except ImportError:
    ref_features = None
    ref_feedback = None
    ref_recovery = None
    ref_repr = None
    ref_timing = None
    ref_tracker = None
    HAS_TRACKING4 = False

try:
    HAS_LAP = importlib.util.find_spec('lap') is not None
except (ImportError, ValueError):
    HAS_LAP = False


def _load_p4_reference():
    p4_path = V4_DIR / 'experiments/p4_spatiotemporal/spatiotemporal.py'
    if not p4_path.is_file():
        return None
    spec = importlib.util.spec_from_file_location('ref_p4_spatiotemporal', p4_path)
    if spec is None or spec.loader is None:
        return None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


ref_p4 = _load_p4_reference()


def _unit(vals) -> np.ndarray:
    arr = np.asarray(vals, dtype=np.float64)
    return arr / np.linalg.norm(arr)


def _rand_unit_vecs(rng: np.random.Generator, count: int, dim: int = 512) -> np.ndarray:
    raw = rng.normal(size=(count, dim))
    return raw / np.linalg.norm(raw, axis=1, keepdims=True)


class DependencyRedlineAndIsolationTests(unittest.TestCase):
    EXPECTED_MODULES = {
        '__init__.py',
        'types.py',
        'geometry.py',
        'tracking.py',
        'representation.py',
        'recovery.py',
        'feedback.py',
        'spacetime.py',
    }
    ALLOWED_ROOT_IMPORTS = {
        '__future__',
        'collections',
        'dataclasses',
        'math',
        'typing',
        'numpy',
    }
    FORBIDDEN_MODULES = {
        'torch',
        'ultralytics',
        'onnxruntime',
        'cv2',
        'av',
        'PIL',
        'sqlite3',
        'http',
        'lap',
        'scipy',
        'os',
        'pathlib',
        'io',
        'fcntl',
        'resource',
        'subprocess',
        'socket',
        'tempfile',
        'shutil',
        'urllib',
        'tracking4',
    }

    def test_all_eight_modules_exist_and_ast_imports_only_stdlib_and_numpy(self):
        pkg_dir = APP_DIR / 'tracking_core'
        py_files = {p.name for p in pkg_dir.glob('*.py')}
        self.assertEqual(py_files, self.EXPECTED_MODULES)

        for filename in sorted(self.EXPECTED_MODULES):
            path = pkg_dir / filename
            tree = ast.parse(path.read_text(encoding='utf-8'), filename=str(path))
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        root = alias.name.split('.')[0]
                        self.assertIn(root, self.ALLOWED_ROOT_IMPORTS, f'{filename} imported {alias.name}')
                        self.assertNotIn(root, self.FORBIDDEN_MODULES, f'{filename} imported forbidden {alias.name}')
                elif isinstance(node, ast.ImportFrom):
                    if node.level > 0:
                        # Relative package import within tracking_core
                        continue
                    assert node.module is not None
                    root = node.module.split('.')[0]
                    self.assertIn(root, self.ALLOWED_ROOT_IMPORTS, f'{filename} imported from {node.module}')
                    self.assertNotIn(root, self.FORBIDDEN_MODULES, f'{filename} imported forbidden {node.module}')
                elif isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
                    self.assertNotIn(
                        node.func.id,
                        {'open', 'exec', 'eval', '__import__', 'compile'},
                        f'{filename} calls forbidden builtin {node.func.id}',
                    )

    def test_isolated_subprocess_import_blocking_heavy_and_platform_modules(self):
        script = f"""
import sys
import numpy as np

BLOCKED = {{
    'torch', 'ultralytics', 'onnxruntime', 'cv2', 'av', 'PIL', 'sqlite3',
    'http', 'lap', 'scipy', 'fcntl', 'resource', 'tracking4',
}}

class BlockFinder:
    def find_spec(self, fullname, path, target=None):
        root = fullname.split('.')[0]
        if root in BLOCKED:
            raise ImportError(f'blocked module: {{fullname}}')
        return None

sys.meta_path.insert(0, BlockFinder())
sys.path.insert(0, {str(APP_DIR)!r})

import tracking_core
from tracking_core import types, geometry, tracking, representation, recovery, feedback, spacetime

# Exercise every submodule in the isolated environment.
tracker = tracking.AppearanceTracker()
ids = tracker.update(
    [[10, 10, 60, 110]], [0.9], [np.array([1.0, 0.0, 0.0, 0.0])],
    media_s=0.0, frame_index=0, width=640, height=480,
)
assert ids == [1]
q = geometry.box_quality_metrics([[10, 10, 60, 110]], 640, 480)
protos = representation.prototypes([{{'vector': [1, 0, 0, 0], 'confidence': 0.9, 'quality': q[0]}}], 3)
assert len(protos) == 1
sc = feedback.score_with_feedback([1, 0, 0, 0], [{{'id': 'o1', 'prototypes': protos, 'prototype_aggregation': 'max'}}], [], [])
assert abs(float(sc[0]) - 1.0) < 1e-12
d = spacetime.correction(None, {{'camera_id': 'c2'}}, {{}}, mode='off')
assert d == {{'delta': 0.0, 'reason': 'off'}}
plan = recovery.plan_low_conf_recovery([], [], [], {{}})
assert plan.is_empty
assert tracking_core.__version__ == '0.1.0'
print('ISOLATED_OK')
"""
        proc = subprocess.run(
            [sys.executable, '-c', script],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, msg=f'stdout={proc.stdout}\nstderr={proc.stderr}')
        self.assertIn('ISOLATED_OK', proc.stdout)

    def test_public_exports_complete(self):
        self.assertEqual(tc.__version__, '0.1.0')
        for name in tc.__all__:
            self.assertTrue(hasattr(tc, name), f'missing export: {name}')


class TypesTests(unittest.TestCase):
    def test_immutability_and_validation(self):
        bq = BoxQuality(area_px=12000.0, aspect_ratio=2.4, border_margin_px=15.0)
        with self.assertRaises(dataclasses.FrozenInstanceError):
            bq.area_px = 1.0  # type: ignore[misc]
        self.assertEqual(BoxQuality.from_dict(bq.to_dict()), bq)

        fk = FrameKey(media_id='m1', frame_index=10, media_s=2.0, width=1920, height=1080, pts=60000, time_base=(1, 30000))
        self.assertEqual(fk.pts, 60000)
        with self.assertRaises(ValueError):
            FrameKey(media_id='', frame_index=0, media_s=0.0, width=10, height=10)
        with self.assertRaises(ValueError):
            FrameKey(media_id='m1', frame_index=-1, media_s=0.0, width=10, height=10)
        with self.assertRaises(ValueError):
            FrameKey(media_id='m1', frame_index=0, media_s=0.0, width=0, height=10)

        det = Detection(box=(10, 20, 50, 120), confidence=0.85, raw_index=0)
        self.assertEqual(det.box, (10.0, 20.0, 50.0, 120.0))
        with self.assertRaises(ValueError):
            Detection(box=(50, 20, 10, 120), confidence=0.8)
        with self.assertRaises(ValueError):
            Detection(box=(10, 20, 50, 120), confidence=1.5)
        with self.assertRaises(ValueError):
            Detection(box=(float('nan'), 0, 10, 10), confidence=0.5)

        tp = TrackPoint(frame_index=1, media_s=0.2, box=(1, 2, 11, 22), confidence=0.9, vector=(1.0, 0.0), quality=bq)
        self.assertEqual(tp.to_record_dict()['frame_index'], 1)
        with self.assertRaises(ValueError):
            TrackPoint(frame_index=1, media_s=0.2, box=(1, 2, 11, 22), confidence=0.9, vector=(float('inf'), 0.0))

        ps = PrototypeSet(vectors=((1.0, 0.0), (0.0, 1.0)), aggregation=AGGREGATION_MAX)
        self.assertEqual(ps.as_array().shape, (2, 2))
        with self.assertRaises(ValueError):
            PrototypeSet(vectors=((1.0, 0.0),), aggregation='peak_guard')
        with self.assertRaises(ValueError):
            PrototypeSet(vectors=((1.0, 0.0), (1.0, 0.0, 0.0)), aggregation=AGGREGATION_MAX)

        obs = ObservationSummary(id='o1', start=1.0, end=2.0, feature=(1.0, 0.0), prototypes=ps)
        self.assertEqual(ObservationSummary.from_dict(obs.to_dict()).id, 'o1')
        with self.assertRaises(ValueError):
            ObservationSummary(id='o1', start=3.0, end=2.0)

        fb = FeedbackState(mode='feedback', seed_ids=frozenset({'s1'}), positive_ids=frozenset({'s1', 'p1'}), negative_ids=frozenset({'s1', 'n1'}))
        self.assertEqual(fb.effective_positive_ids, frozenset({'p1'}))
        self.assertEqual(fb.effective_negative_ids, frozenset({'n1'}))
        self.assertTrue(fb.is_active)
        fb_seed_only = FeedbackState(mode='feedback', seed_ids=frozenset({'s1'}), positive_ids=frozenset({'s1'}))
        self.assertFalse(fb_seed_only.is_active)

        with self.assertRaises(ValueError):
            SpatialEdge(source='c1', target='c1')
        edge = SpatialEdge(source='c1', target='c2', min_s=0.0, max_s=5.0, overlap_s=1.0)
        self.assertEqual(edge.to_dict()['from'], 'c1')

        sb = ScoreBreakdown(observation_id='o1', appearance_score=0.7, base_score=0.75, spatiotemporal_delta=0.02)
        self.assertAlmostEqual(sb.score, 0.77, places=12)


class GeometryTests(unittest.TestCase):
    def test_basic_geometry_and_validation(self):
        self.assertTrue(is_finite_number(3.14))
        self.assertFalse(is_finite_number(True))
        self.assertFalse(is_finite_number(float('nan')))
        self.assertFalse(is_finite_number(float('inf')))

        self.assertEqual(validate_box([1, 2, 11, 22]), (1.0, 2.0, 11.0, 22.0))
        with self.assertRaises(ValueError):
            validate_box([10, 2, 10, 22])
        with self.assertRaises(ValueError):
            validate_box([1, 2, 3])

        self.assertEqual(clamp_box([-5, -2, 650, 500], 640, 480), [0.0, 0.0, 640.0, 480.0])
        self.assertIsNone(clamp_box([700, 10, 750, 50], 640, 480))
        self.assertIsNone(clamp_box([10, float('nan'), 50, 60], 640, 480))
        self.assertIsNone(clamp_box([10, 10, 50, 60], 0, 480))

        self.assertEqual(box_center([10, 20, 30, 60]), (20.0, 40.0))
        self.assertEqual(box_area([10, 20, 30, 60]), 800.0)
        xywh = box_to_xywh([10, 20, 30, 60])
        np.testing.assert_allclose(xywh, [20.0, 40.0, 20.0, 40.0])
        self.assertEqual(xywh_to_box(xywh), [10.0, 20.0, 30.0, 60.0])

        self.assertEqual(border_margin_px([1.5, 20, 100, 200], 640, 480), 1.5)
        self.assertTrue(is_border_touching([1.5, 20, 100, 200], 640, 480, margin_px=2.0))
        self.assertFalse(is_border_touching([10, 20, 100, 200], 640, 480, margin_px=2.0))

        vel = estimate_velocity([10, 20, 50, 120], [30, 20, 70, 120], 0.5)
        np.testing.assert_allclose(vel, [40.0, 0.0, 0.0, 0.0])
        pred = predict_damped_box(box_to_xywh([30, 20, 70, 120]), vel, 0.5, tau_s=0.8)
        self.assertGreater(pred[0], 30.0)

        cont = box_containment_matrix([[10, 10, 30, 30]], [[0, 0, 40, 40]])
        self.assertAlmostEqual(float(cont[0, 0]), 1.0, places=12)

    @unittest.skipUnless(HAS_TRACKING4, 'requires private tracking4 reference')
    def test_parity_with_tracking4_features(self):
        rng = np.random.default_rng(42)
        for n_a, n_b in [(0, 3), (3, 0), (1, 1), (12, 9), (25, 25)]:
            x1a = rng.uniform(0, 1600, size=n_a)
            y1a = rng.uniform(0, 800, size=n_a)
            boxes_a = np.column_stack([x1a, y1a, x1a + rng.uniform(20, 200, size=n_a), y1a + rng.uniform(40, 300, size=n_a)]).tolist()
            x1b = rng.uniform(0, 1600, size=n_b)
            y1b = rng.uniform(0, 800, size=n_b)
            boxes_b = np.column_stack([x1b, y1b, x1b + rng.uniform(20, 200, size=n_b), y1b + rng.uniform(40, 300, size=n_b)]).tolist()

            got_iou = box_iou_matrix(boxes_a, boxes_b)
            exp_iou = ref_features.box_iou_matrix(boxes_a, boxes_b)
            np.testing.assert_allclose(got_iou, exp_iou, atol=1e-12, rtol=0.0)

            got_q = box_quality_metrics(boxes_a, 1920, 1080)
            exp_q = ref_features.box_quality_metrics(boxes_a, 1920, 1080)
            self.assertEqual(got_q, exp_q)
            self.assertEqual([o.to_dict() for o in box_quality_objects(boxes_a, 1920, 1080)], exp_q)


class TrackingTests(unittest.TestCase):
    @unittest.skipUnless(HAS_TRACKING4 and HAS_LAP, 'requires private tracking4 and lap reference')
    def test_hungarian_solver_exact_parity_with_lapjv_across_random_and_edge_matrices(self):
        rng = np.random.default_rng(12345)
        cases = [
            (np.zeros((0, 0)), 0.5),
            (np.zeros((0, 4)), 0.5),
            (np.zeros((4, 0)), 0.5),
            (np.full((5, 5), 1e6), 0.55),
            (np.full((4, 6), 0.3), 0.55),  # tied costs
            (np.array([[0.2, 0.2], [0.2, 0.2]]), 0.5),
            (np.array([[0.1, float('nan')], [0.6, 0.2]]), 0.55),
        ]
        for rows, cols in [(1, 1), (3, 7), (7, 3), (10, 10), (18, 12), (25, 25)]:
            for _ in range(15):
                mat = rng.uniform(0.0, 1.2, size=(rows, cols))
                mask = rng.random(size=(rows, cols)) < 0.35
                mat[mask] = ref_tracker.LARGE_COST
                cases.append((mat, float(rng.uniform(0.35, 0.75))))

        for cost, max_cost in cases:
            got = solve_linear_assignment(cost, max_cost=max_cost)
            # Check one-to-one validity and threshold enforcement
            r_seen, c_seen = set(), set()
            for r, c, val in got:
                self.assertNotIn(r, r_seen)
                self.assertNotIn(c, c_seen)
                self.assertLessEqual(val, max_cost)
                r_seen.add(r)
                c_seen.add(c)

            if not np.isfinite(cost).all():
                continue
            exp = ref_tracker._solve_min_cost(cost, max_cost=max_cost)
            pad_val = max_cost + 1e-3
            rows = cost.shape[0]
            got_obj = sum(v for _, _, v in got) + (rows - len(got)) * pad_val
            exp_obj = sum(v for _, _, v in exp) + (rows - len(exp)) * pad_val
            self.assertAlmostEqual(got_obj, exp_obj, places=10)

    def test_crossing_occlusion_relink_stage2_shadow_and_custom_solver_injection(self):
        # 1. Crossing anti-switch
        tracker = AppearanceTracker(TrackerConfig(app_gate_cos=0.60, high_conf_thresh=0.40))
        vec_a = _unit([1.0, 0.0, 0.0, 0.0])
        vec_b = _unit([0.0, 1.0, 0.0, 0.0])
        ids0 = tracker.update([[100, 100, 180, 300], [300, 100, 380, 300]], [0.9, 0.9], [vec_a, vec_b],
                              media_s=0.0, frame_index=0, width=1920, height=1080)
        id_a, id_b = ids0
        ids1 = tracker.update([[205, 100, 285, 300], [200, 100, 280, 300]], [0.85, 0.85], [vec_b, vec_a],
                              media_s=0.33, frame_index=10, width=1920, height=1080)
        self.assertEqual(ids1, [id_b, id_a])

        # 2. Stage 2 low-conf rescue (0.25 <= conf < 0.40)
        ids2 = tracker.update([[202, 100, 282, 300]], [0.28], [vec_a],
                              media_s=0.60, frame_index=18, width=1920, height=1080)
        self.assertEqual(ids2, [id_a])

        # 3. Shadow suppression for overlapping duplicate detection
        ids3 = tracker.update(
            [[204, 100, 284, 300], [206, 102, 282, 298]], [0.90, 0.50], [vec_a, vec_a],
            media_s=0.80, frame_index=24, width=1920, height=1080,
        )
        self.assertEqual(ids3, [id_a, None])

        # 4. Stage 3 multi-second ReID relink after empty frames
        self.assertEqual(tracker.update([], [], [], media_s=2.0, frame_index=60, width=1920, height=1080), [])
        ids4 = tracker.update([[250, 100, 330, 300]], [0.90], [vec_a],
                              media_s=3.5, frame_index=105, width=1920, height=1080)
        self.assertEqual(ids4, [id_a])

        # 5. Custom solver injection hook
        calls = []

        def spy_solver(cost, max_cost):
            calls.append((cost.shape, max_cost))
            return solve_linear_assignment(cost, max_cost=max_cost)

        tracker.update([[255, 100, 335, 300]], [0.90], [vec_a],
                       media_s=3.8, frame_index=114, width=1920, height=1080, solver=spy_solver)
        self.assertTrue(len(calls) >= 1)

        tracker.reset()
        self.assertEqual(tracker.tracks, [])

    @unittest.skipUnless(HAS_TRACKING4 and HAS_LAP, 'requires private tracking4 and lap reference')
    def test_multi_frame_sequence_parity_with_tracking4_appearance_tracker(self):
        rng = np.random.default_rng(2026)
        n_people = 5
        identities = _rand_unit_vecs(rng, n_people, dim=64)
        positions = np.array([
            [100.0, 200.0, 80.0, 200.0],
            [400.0, 210.0, 75.0, 195.0],
            [700.0, 190.0, 82.0, 205.0],
            [1000.0, 220.0, 78.0, 198.0],
            [1300.0, 205.0, 80.0, 202.0],
        ])
        vels = np.array([
            [55.0, 2.0, 0.0, 0.0],
            [-45.0, -1.0, 0.0, 0.0],
            [35.0, 1.5, 0.0, 0.0],
            [-30.0, 0.5, 0.0, 0.0],
            [-40.0, -1.0, 0.0, 0.0],
        ])

        core_tracker = AppearanceTracker(TrackerConfig())
        core_lap_tracker = AppearanceTracker(TrackerConfig(), solver=ref_tracker._solve_min_cost)
        ref_tr = ref_tracker.AppearanceTracker(ref_tracker.TrackerConfig())

        dt = 0.2
        for step in range(40):
            media_s = round(step * dt, 6)
            frame_index = step * 5
            boxes, confs, vecs = [], [], []
            for p in range(n_people):
                # Simulate temporary occlusion gap for person 1 during steps 12..22 (2.2s gap -> Stage 3 relink)
                if p == 1 and 12 <= step <= 22:
                    continue
                xywh = positions[p] + vels[p] * media_s
                box = xywh_to_box(xywh)
                noise = rng.normal(scale=0.03, size=64)
                vec = _unit(identities[p] + noise)
                # Person 2 dips to low-conf in step 10 -> Stage 2 rescue
                conf = 0.28 if (p == 2 and step == 10) else float(rng.uniform(0.65, 0.95))
                boxes.append(box)
                confs.append(conf)
                vecs.append(vec)
            # Add occasional shadow duplicate on step 15
            if step == 15 and boxes:
                b0 = boxes[0]
                boxes.append([b0[0] + 2.0, b0[1] + 2.0, b0[2] - 2.0, b0[3] - 2.0])
                confs.append(0.45)
                vecs.append(vecs[0])

            ids_core = core_tracker.update(boxes, confs, vecs, media_s=media_s, frame_index=frame_index, width=1920, height=1080)
            ids_core_lap = core_lap_tracker.update(boxes, confs, vecs, media_s=media_s, frame_index=frame_index, width=1920, height=1080)
            ids_ref = ref_tr.update(boxes, confs, vecs, media_s=media_s, frame_index=frame_index, width=1920, height=1080)

            self.assertEqual(ids_core, ids_ref, f'ID mismatch at step={step}')
            self.assertEqual(ids_core_lap, ids_ref, f'LAP-adapter ID mismatch at step={step}')

        # Verify internal track states numerically match (< 1e-6)
        self.assertEqual(len(core_tracker.tracks), len(ref_tr.tracks))
        for t_core, t_ref in zip(core_tracker.tracks, ref_tr.tracks):
            self.assertEqual(t_core.track_id, t_ref.track_id)
            np.testing.assert_allclose(t_core.xywh, t_ref.xywh, atol=1e-6)
            np.testing.assert_allclose(t_core.vel, t_ref.vel, atol=1e-6)
            np.testing.assert_allclose(t_core.ema_vec, t_ref.ema_vec, atol=1e-6)


class RepresentationTests(unittest.TestCase):
    def test_zero_k_bias_rejects_unknown_aggregation_and_k_above_3(self):
        q = [1.0, 0.0, 0.0]
        obs_k3 = {
            'id': 'k3',
            'feature': [0.5, 0.5, 0.0],
            'prototypes': [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
            'prototype_aggregation': AGGREGATION_MAX,
        }
        obs_k1 = {
            'id': 'k1',
            'feature': [0.98, 0.199, 0.0],
            'prototypes': [[0.98, 0.199, 0.0]],
            'prototype_aggregation': AGGREGATION_MAX,
        }
        self.assertAlmostEqual(appearance_score(q, obs_k3), 1.0, places=12)
        self.assertGreater(appearance_score(q, obs_k3), appearance_score(q, obs_k1))

        # Reject peak-guard or unknown aggregation
        with self.assertRaises(ValueError):
            appearance_score(q, {**obs_k3, 'prototype_aggregation': 'peak-guard'})
        with self.assertRaises(ValueError):
            build_prototype_set([], aggregation='peak-guard')
        with self.assertRaises(ValueError):
            prototypes([], count=4)
        with self.assertRaises(ValueError):
            prototypes([], count=0)
        with self.assertRaises(ValueError):
            prototypes([], count=True)  # type: ignore[arg-type]

        # Empty records -> empty list
        self.assertEqual(prototypes([], count=3), [])

    @unittest.skipUnless(HAS_TRACKING4, 'requires private tracking4 reference')
    def test_numerical_parity_with_tracking4_representation_and_vectorized_batch(self):
        rng = np.random.default_rng(77)
        dim = 512

        # 1. frame_quality and prototypes parity across K=1, 2, 3
        records = []
        for i in range(25):
            vec = _rand_unit_vecs(rng, 1, dim=dim)[0]
            q = {
                'area_px': float(rng.uniform(500, 25000)),
                'aspect_ratio': float(rng.uniform(0.4, 4.5)),
                'border_margin_px': float(rng.uniform(0.0, 30.0)),
                'max_crowd_iou': float(rng.uniform(0.0, 0.5)),
                'max_crowd_overlap': float(rng.uniform(0.0, 0.6)),
            }
            rec = {'vector': vec.tolist(), 'confidence': float(rng.uniform(0.3, 0.99)), 'quality': q}
            records.append(rec)
            self.assertAlmostEqual(frame_quality(rec), ref_repr.frame_quality(rec), places=12)

        for k in (1, 2, 3):
            got_p = np.asarray(prototypes(records, k), dtype=np.float64)
            exp_p = np.asarray(ref_repr.prototypes(records, k), dtype=np.float64)
            self.assertEqual(got_p.shape, exp_p.shape)
            np.testing.assert_allclose(got_p, exp_p, atol=1e-12, rtol=0.0)

        # 2. appearance_score and vectorized batch_appearance_scores parity across mixed aggregations
        queries = _rand_unit_vecs(rng, 7, dim=dim)
        observations = []
        for j in range(30):
            mode = j % 5
            if mode == 0:
                p = _rand_unit_vecs(rng, 3, dim=dim).tolist()
                observations.append({'id': f'o{j:02d}', 'feature': p[0], 'prototypes': p, 'prototype_aggregation': AGGREGATION_MAX})
            elif mode == 1:
                p = _rand_unit_vecs(rng, 2, dim=dim).tolist()
                observations.append({'id': f'o{j:02d}', 'feature': p[0], 'prototypes': p, 'prototype_aggregation': AGGREGATION_SOFTMAX})
            elif mode == 2:
                p = _rand_unit_vecs(rng, 3, dim=dim).tolist()
                observations.append({'id': f'o{j:02d}', 'feature': p[0], 'prototypes': p, 'prototype_aggregation': AGGREGATION_TOP2})
            elif mode == 3:
                f = _rand_unit_vecs(rng, 1, dim=dim)[0].tolist()
                observations.append({'id': f'o{j:02d}', 'feature': f})
            else:
                observations.append({'id': f'o{j:02d}', 'feature': [0.0] * dim})

        batch_mat = batch_appearance_scores(queries, observations)
        self.assertEqual(batch_mat.shape, (len(queries), len(observations)))

        for qi, qvec in enumerate(queries):
            for oi, obs in enumerate(observations):
                s_core = appearance_score(qvec, obs)
                s_ref = ref_repr.appearance_score(qvec, obs)
                self.assertLess(abs(s_core - s_ref), 1e-12)
                self.assertLess(abs(float(batch_mat[qi, oi]) - s_ref), 1e-12)

        # Also verify ObservationSummary typed input produces identical ranking
        typed_obs = [ObservationSummary.from_dict(o) for o in observations]
        self.assertEqual(rank_observations(queries[0], observations), rank_observations(queries[0], typed_obs))

        # TrackPoint typed input directly to prototypes() & build_prototype_set(), plus K=1 top2 boundary
        tps = [
            TrackPoint(
                frame_index=i,
                media_s=i * 0.2,
                box=(10.0, 10.0, 90.0, 210.0),
                confidence=rec['confidence'],
                vector=tuple(rec['vector']),
                quality=BoxQuality.from_dict(rec['quality']),
            )
            for i, rec in enumerate(records[:6])
        ]
        pset = build_prototype_set(tps, count=3, aggregation=AGGREGATION_MAX, encoder_version='osnet-v1')
        np.testing.assert_allclose(pset.as_array(), np.asarray(ref_repr.prototypes(records[:6], 3)), atol=1e-12)
        single_top2 = {'id': 's1', 'feature': [1.0, 0.0], 'prototypes': [[0.6, 0.8]], 'prototype_aggregation': AGGREGATION_TOP2}
        self.assertAlmostEqual(appearance_score([0.6, 0.8], single_top2), ref_repr.appearance_score([0.6, 0.8], single_top2), places=12)


class RecoveryTests(unittest.TestCase):
    def _build_fixture(self):
        w, h = 640, 480
        # Sampled frames at 5 fps (0.0s .. 1.4s)
        frames = [
            {'frame_index': i * 5, 'media_s': round(i * 0.2, 4), 'width': w, 'height': h, 'detections': []}
            for i in range(8)
        ]
        # Track o1 has high-conf detections on frames 5 (0.2s), 10 (0.4s), 20 (0.8s), 25 (1.0s)
        # Missing: frame 0 (backward extrap, out-of-bounds), frame 15 (internal interp), frame 30 (forward extrap, out-of-bounds)
        main_boxes = {
            5: [10.0, 20.0, 70.0, 140.0],
            10: [20.0, 20.0, 80.0, 140.0],
            20: [40.0, 20.0, 100.0, 140.0],
            25: [50.0, 20.0, 110.0, 140.0],
        }
        v_main = [1.0, 0.0, 0.0, 0.0]
        records = []
        for fi, box in main_boxes.items():
            q = box_quality_metrics([box], w, h)[0]
            f = next(fr for fr in frames if fr['frame_index'] == fi)
            f['detections'].append({
                'observation_id': 'o1',
                'local_track': '1',
                'box': list(box),
                'confidence': 0.90,
                'quality': q,
                'detection_kind': 'tracked',
            })
            records.append({
                'vector': list(v_main),
                'box': list(box),
                'frame_index': fi,
                'media_s': f['media_s'],
                'confidence': 0.90,
                'observation_id': 'o1',
                'local_track': '1',
                'track_key': 'o1',
                'detection_kind': 'tracked',
                'quality': q,
                'crop': 'crops/o1.jpg',
            })

        observations = [{
            'id': 'o1',
            'media_id': 'm1',
            'camera_id': 'cam_a',
            'start': 0.2,
            'end': 1.0,
            'representative': 0.4,
            'feature': list(v_main),
            'prototypes': [list(v_main)],
            'prototype_aggregation': 'max',
            'local_track': '1',
            'crop': 'crops/o1.jpg',
        }]

        # Low-conf candidates:
        # frame 0: backward extrap (negative x1/y1 to test clamp) + far noise
        # frame 15: internal interp + 10 far noise boxes + 1 low-cos impostor overlapping box
        # frame 30: forward extrap (exceeds right/bottom border to test clamp)
        # frame 35: another forward extrap step
        low_conf_by_frame = {
            0: [([-5.0, 18.0, 62.0, 140.0], 0.16), ([500.0, 300.0, 560.0, 420.0], 0.12)],
            15: [
                ([30.0, 20.0, 90.0, 140.0], 0.18),
                ([31.0, 21.0, 91.0, 141.0], 0.15),  # competing low-cos candidate
                *[([520.0, 320.0, 580.0, 440.0], 0.11) for _ in range(10)],
            ],
            30: [([60.0, 20.0, 120.0, 140.0], 0.17)],
            35: [([70.0, 20.0, 130.0, 140.0], 0.14)],
        }

        def extract_vectors(items):
            out = []
            for fi, box in items:
                if fi == 15 and box[0] > 30.5:
                    out.append([0.0, 1.0, 0.0, 0.0])  # orthogonal impostor -> rejected by cos gate
                else:
                    out.append([0.85, 0.5267826876, 0.0, 0.0])  # distinct from main [1,0,0,0], cos=0.85
            return out

        return frames, observations, records, low_conf_by_frame, extract_vectors

    @unittest.skipUnless(HAS_TRACKING4, 'requires private tracking4 reference')
    def test_plan_apply_invariants_and_strict_parity_with_tracking4_lowconf_recovery(self):
        frames, obs, records, low_conf, extract_fn = self._build_fixture()
        orig_frames = copy.deepcopy(frames)
        orig_obs = copy.deepcopy(obs)
        orig_records = copy.deepcopy(records)

        # 1. Plan-only pass selects ONLY geometry-gated crops (not the 11 far-away noise boxes!)
        plan = plan_low_conf_recovery(frames, obs, records, low_conf)
        self.assertFalse(plan.is_empty)
        self.assertEqual(len(plan.ordered_keys), 5)  # frame 0 (1), frame 15 (2), frame 30 (1), frame 35 (1)
        self.assertEqual(len(plan.crop_requests), 5)
        for fi, box in plan.crop_requests:
            self.assertGreaterEqual(box[0], 0.0)
            self.assertGreaterEqual(box[1], 0.0)
            self.assertLessEqual(box[2], 640.0)
            self.assertLessEqual(box[3], 480.0)

        # 2. Apply via split plan/apply vs one-shot wrapper vs tracking4 reference
        vecs = extract_fn(plan.crop_requests)
        split_res = apply_low_conf_recovery(plan, vecs)
        oneshot_res = recover_low_conf_detections(frames, obs, records, low_conf, extract_fn)
        ref_res = ref_recovery.recover_low_conf_detections(
            copy.deepcopy(frames), copy.deepcopy(obs), copy.deepcopy(records), copy.deepcopy(low_conf), extract_fn,
        )

        # Original inputs were never mutated
        self.assertEqual(frames, orig_frames)
        self.assertEqual(obs, orig_obs)
        self.assertEqual(records, orig_records)

        # Exact parity between split, one-shot, and tracking4 reference
        for res in (split_res, oneshot_res):
            upd_frames, upd_obs, added_recs, stats = res
            ref_frames, ref_obs, ref_recs, ref_stats = ref_res
            self.assertEqual(stats, ref_stats)
            self.assertEqual(len(upd_obs), len(ref_obs))
            self.assertEqual(upd_obs[0]['start'], ref_obs[0]['start'])
            self.assertEqual(upd_obs[0]['end'], ref_obs[0]['end'])
            # Verify negative x1 box on frame 0 was explicitly clamped to x1=0.0
            f0 = next(f for f in upd_frames if f['frame_index'] == 0)
            self.assertEqual(f0['detections'][-1]['box'], [0.0, 18.0, 62.0, 140.0])
            self.assertEqual(f0['detections'][-1]['retention_reason'], C1_EXTRAP_REASON)
            f15 = next(f for f in upd_frames if f['frame_index'] == 15)
            self.assertEqual(f15['detections'][-1]['retention_reason'], C1_INTERP_REASON)
            # Prototypes & representative strictly untouched (never included C1 [0.85, 0.5268, 0, 0])
            self.assertEqual(upd_obs[0]['prototypes'], [[1.0, 0.0, 0.0, 0.0]])
            self.assertEqual(upd_obs[0]['representative'], 0.4)
            self.assertEqual(upd_obs[0]['start'], 0.0)
            self.assertEqual(upd_obs[0]['end'], 1.4)

            # Frame detections and added records numerically match (< 1e-6)
            self.assertEqual(len(upd_frames), len(ref_frames))
            for uf, rf in zip(sorted(upd_frames, key=lambda x: x['frame_index']),
                              sorted(ref_frames, key=lambda x: x['frame_index'])):
                self.assertEqual(uf['frame_index'], rf['frame_index'])
                self.assertEqual(uf['detections'], rf['detections'])

            self.assertEqual(len(added_recs), len(ref_recs))
            for ar, rr in zip(added_recs, ref_recs):
                self.assertEqual(ar['frame_index'], rr['frame_index'])
                self.assertEqual(ar['observation_id'], rr['observation_id'])
                np.testing.assert_allclose(ar['box'], rr['box'], atol=1e-12)
                np.testing.assert_allclose(ar['vector'], rr['vector'], atol=1e-12)

    def test_invalid_or_missing_vectors_rejected_cleanly(self):
        box = [1.0, 1.0, 15.0, 25.0]
        frames = [{'frame_index': i, 'media_s': i / 5.0, 'detections': [], 'width': 32, 'height': 32} for i in range(3)]
        records = [{'observation_id': 'x', 'box': box, 'vector': [1.0, 0.0], 'frame_index': i, 'media_s': i / 5.0} for i in (0, 2)]
        obs = [{'id': 'x', 'feature': [1.0, 0.0], 'start': 0.0, 'end': 0.4, 'local_track': '1', 'crop': 'x.jpg'}]
        for bad_vec in (None, [float('nan'), 1.0], [0.0, 0.0]):
            res = recover_low_conf_detections(frames, obs, records, {1: [(box, 0.18)]}, lambda items: [bad_vec])
            self.assertEqual(res[:3], ([], [], []))
            self.assertEqual(res[3]['geom_gated_crops'], 1)
        # Vector count mismatch raises ValueError
        plan = plan_low_conf_recovery(frames, obs, records, {1: [(box, 0.18)]})
        with self.assertRaises(ValueError):
            apply_low_conf_recovery(plan, [])


class FeedbackTests(unittest.TestCase):
    def test_formula_seed_exclusion_rollback_and_immutability(self):
        query = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
        query_snapshot = query.copy()

        seed = {'id': 'seed', 'feature': [1.0, 0.0, 0.0, 0.0], 'prototypes': [[1.0, 0.0, 0.0, 0.0]], 'prototype_aggregation': 'max', 'status': 'confirmed'}
        pos = {'id': 'pos_real', 'feature': [0.0, 1.0, 0.0, 0.0], 'prototypes': [[0.0, 1.0, 0.0, 0.0]], 'prototype_aggregation': 'max', 'status': 'confirmed'}
        neg = {'id': 'neg_obs', 'feature': [0.0, 0.0, 1.0, 0.0], 'prototypes': [[0.0, 0.0, 1.0, 0.0]], 'prototype_aggregation': 'max', 'status': 'rejected'}
        target = {'id': 'target', 'feature': [0.2, 0.9797958971, 0.0, 0.0], 'prototypes': [[0.2, 0.9797958971, 0.0, 0.0]], 'prototype_aggregation': 'max', 'status': 'pending'}
        distractor = {'id': 'distractor', 'feature': [0.6, 0.0, 0.8, 0.0], 'prototypes': [[0.6, 0.0, 0.8, 0.0]], 'prototype_aggregation': 'max', 'status': 'pending'}
        candidates = [target, distractor]
        cand_snapshot = copy.deepcopy(candidates)

        self.assertEqual(monitor_seed_ids({'entry': 'monitor', 'anchor': 'seed'}), {'seed'})
        self.assertEqual(monitor_seed_ids({'entry': 'photo', 'anchor': 'seed'}), set())

        # Pure auto scores
        auto = score_with_feedback(query, candidates, [], [], mode=RERANK_NONE)
        # Seed accidentally passed in pos_observations & neg_observations MUST be excluded by seed_ids!
        seed_only = score_with_feedback(query, candidates, [seed], [seed], seed_ids={'seed'}, mode=RERANK_FEEDBACK)
        np.testing.assert_array_equal(seed_only, auto)

        # Positive + negative feedback with seed passed alongside real pos
        fb = score_with_feedback(query, candidates, [seed, pos], [seed, neg], seed_ids={'seed'}, mode=RERANK_FEEDBACK)
        # target: 0.5 * 0.2 + 0.5 * 0.9797958971 = 0.58989794855
        # distractor: 0.5 * 0.6 + 0.5 * 0.0 - 0.25 * (0.8 - 0.65) = 0.2625
        self.assertAlmostEqual(float(fb[0]), 0.5 * 0.2 + 0.5 * 0.9797958971, places=6)
        self.assertAlmostEqual(float(fb[1]), 0.2625, places=6)

        # Negative-only feedback (s_q - 0.25 * max(0, s_neg - 0.65))
        neg_only = score_with_feedback(query, candidates, [], [neg], mode=RERANK_FEEDBACK)
        self.assertAlmostEqual(float(neg_only[0]), float(auto[0]), places=12)  # s_neg=0 <= 0.65 -> zero penalty
        self.assertAlmostEqual(float(neg_only[1]), float(auto[1]) - 0.25 * (0.8 - 0.65), places=12)

        # Rollback (empty feedback or mode='none') restores exact auto scores
        rolled = score_with_feedback(query, candidates, [], [], mode=RERANK_FEEDBACK)
        np.testing.assert_array_equal(rolled, auto)

        # Stateless immutability check
        np.testing.assert_array_equal(query, query_snapshot)
        self.assertEqual(candidates, cand_snapshot)

        # End-to-end FeedbackState + rerank_with_feedback
        all_pool = [seed, pos, neg, target, distractor]
        state = FeedbackState(
            mode=RERANK_FEEDBACK,
            seed_ids=frozenset({'seed'}),
            positive_ids=frozenset({'seed', 'pos_real'}),
            negative_ids=frozenset({'neg_obs'}),
        )
        ranked = rerank_with_feedback(query, all_pool, feedback_state=state, only_pending=True)
        pending_ids = [b.observation_id for b in ranked if b.status == 'pending']
        self.assertEqual(pending_ids, ['target', 'distractor'])
        # Reviewed items keep pure appearance_score
        by_id = {b.observation_id: b for b in ranked}
        self.assertEqual(by_id['pos_real'].score, by_id['pos_real'].appearance_score)

        # select_feedback_observations excludes seeds and wrong encoder
        p_sel, n_sel = select_feedback_observations(
            all_pool,
            {'seed': 'confirmed', 'pos_real': 'confirmed', 'neg_obs': 'rejected'},
            seed_ids={'seed'},
        )
        self.assertEqual([o['id'] for o in p_sel], ['pos_real'])
        self.assertEqual([o['id'] for o in n_sel], ['neg_obs'])

        with self.assertRaises(ValueError):
            score_with_feedback(query, candidates, [], [], mode='invalid')

        # Edge cases: empty candidates, invalid/zero query, feature-only positive fallback, ObservationSummary input
        self.assertEqual(len(score_with_feedback(query, [], [pos], [neg])), 0)
        np.testing.assert_array_equal(
            score_with_feedback([0.0, 0.0, 0.0, 0.0], candidates, [pos], [neg]),
            np.array([-1.0, -1.0]),
        )
        pos_feat_only = {'id': 'pos_f', 'feature': [0.0, 1.0, 0.0, 0.0]}
        typed_cands = [ObservationSummary.from_dict(c) for c in candidates]
        np.testing.assert_allclose(
            score_with_feedback(query, typed_cands, [pos_feat_only], [neg]),
            score_with_feedback(query, candidates, [pos], [neg]),
            atol=1e-12,
        )

    @unittest.skipUnless(HAS_TRACKING4, 'requires private tracking4 reference')
    def test_numerical_parity_with_tracking4_feedback_rerank(self):
        rng = np.random.default_rng(999)
        dim = 512
        for trial in range(10):
            q = _rand_unit_vecs(rng, 1, dim=dim)[0]
            cands = []
            for j in range(25):
                if j % 3 == 0:
                    p = _rand_unit_vecs(rng, 3, dim=dim).tolist()
                    cands.append({'id': f'c{j}', 'feature': p[0], 'prototypes': p, 'prototype_aggregation': 'max'})
                elif j % 3 == 1:
                    p = _rand_unit_vecs(rng, 2, dim=dim).tolist()
                    cands.append({'id': f'c{j}', 'feature': p[0], 'prototypes': p, 'prototype_aggregation': 'softmax'})
                else:
                    f = _rand_unit_vecs(rng, 1, dim=dim)[0].tolist()
                    cands.append({'id': f'c{j}', 'feature': f})

            n_pos = trial % 4
            n_neg = (trial + 1) % 4
            pos_obs = [
                {'id': f'p{i}', 'feature': (p := _rand_unit_vecs(rng, 2, dim=dim).tolist())[0], 'prototypes': p}
                for i in range(n_pos)
            ]
            neg_obs = [
                {'id': f'n{i}', 'feature': _rand_unit_vecs(rng, 1, dim=dim)[0].tolist()}
                for i in range(n_neg)
            ]
            got = score_with_feedback(q, cands, pos_obs, neg_obs)
            exp = ref_feedback.score_with_feedback(q, cands, pos_obs, neg_obs)
            np.testing.assert_allclose(got, exp, atol=1e-12, rtol=0.0)


class SpacetimeTests(unittest.TestCase):
    def _sample_world(self):
        media = {
            'c1': {'id': 'm1', 'camera_id': 'c1', 'start_epoch': 1767225600.0, 'offset': 0.0, 'uncertainty': 0.5, 'time_evidence': 'ntp'},
            'c2': {'id': 'm2', 'camera_id': 'c2', 'start_epoch': 1767225600.0, 'offset': 1.0, 'uncertainty': 0.5, 'time_evidence': 'ntp'},
            'c3': {'id': 'm3', 'camera_id': 'c3', 'start_epoch': None, 'offset': 0.0, 'uncertainty': None, 'time_evidence': ''},
        }
        edges = [
            SpatialEdge(source='c1', target='c2', min_s=2.0, max_s=10.0, overlap_s=0.0, evidence='corridor'),
            SpatialEdge(source='c2', target='c1', min_s=0.0, max_s=8.0, overlap_s=1.5, evidence='overlap-return'),
            SpatialEdge(source='c1', target='c3'),  # no interval -> neutral no_interval
        ]
        return media, edges

    def test_defaults_degradation_bounds_never_drops_and_breakdown_chaining(self):
        media, edges = self._sample_world()
        graph = compile_edges(edges)
        anchor = build_time_event(media['c1'], {'start': 10.0, 'end': 15.0})
        cand_good = build_time_event(media['c2'], {'start': 19.0, 'end': 22.0})  # common_start=20, gap=5 in [2,10]
        cand_far = build_time_event(media['c2'], {'start': 80.0, 'end': 85.0})   # far outside
        cand_uncal = build_time_event(media['c3'], {'start': 18.0, 'end': 21.0})

        rows = [
            {'id': 'r_good', 'base': 0.70, 'event': cand_good, 'status': 'pending'},
            {'id': 'r_far', 'base': 0.71, 'event': cand_far, 'status': 'pending'},
            {'id': 'r_uncal', 'base': 0.69, 'event': cand_uncal, 'status': 'pending'},
            {'id': 'r_rev', 'base': 0.80, 'event': cand_good, 'status': 'confirmed'},
        ]

        # 1. Default mode is OFF: exact zero delta, preserves all candidates
        off_out = rerank_spatiotemporal(rows, anchor, graph)
        self.assertEqual(len(off_out), len(rows))
        self.assertTrue(all(r['detail']['delta'] == 0.0 for r in off_out))
        self.assertEqual([r['id'] for r in off_out], ['r_rev', 'r_far', 'r_good', 'r_uncal'])

        # 2. soft-v1: boosts r_good, penalizes r_far (within [-CAP, +CAP]), leaves r_uncal & r_rev neutral, never drops
        on_out = rerank_spatiotemporal(rows, anchor, graph, mode=SPATIOTEMPORAL_SOFT_V1)
        self.assertEqual(len(on_out), len(rows))
        by_id = {r['id']: r for r in on_out}
        self.assertGreater(by_id['r_good']['detail']['delta'], 0.0)
        self.assertLessEqual(abs(by_id['r_good']['detail']['delta']), CAP + 1e-12)
        self.assertLess(by_id['r_far']['detail']['delta'], 0.0)
        self.assertLessEqual(abs(by_id['r_far']['detail']['delta']), CAP + 1e-12)
        self.assertEqual(by_id['r_uncal']['detail'], {'delta': 0.0, 'reason': 'uncalibrated'})
        self.assertEqual(by_id['r_rev']['detail'], {'delta': 0.0, 'reason': 'reviewed'})
        # r_good (0.70 + 0.03) now overtakes r_far (0.71 - 0.03)
        self.assertGreater(by_id['r_good']['score'], by_id['r_far']['score'])

        # 3. Exhaustive degradation reasons -> strict 0.0
        self.assertEqual(correction(None, cand_good, graph, mode=SPATIOTEMPORAL_SOFT_V1), {'delta': 0.0, 'reason': 'no_anchor'})
        self.assertEqual(
            correction(anchor, build_time_event({**media['c2'], 'offset_known': False}, {'start': 1, 'end': 2}), graph, mode=SPATIOTEMPORAL_SOFT_V1),
            {'delta': 0.0, 'reason': 'unknown_offset'},
        )
        self.assertEqual(
            correction(anchor, build_time_event({**media['c2'], 'uncertainty': None}, {'start': 1, 'end': 2}), graph, mode=SPATIOTEMPORAL_SOFT_V1),
            {'delta': 0.0, 'reason': 'unknown_error'},
        )
        self.assertEqual(
            correction(anchor, build_time_event(media['c2'], {'start': 5, 'end': 2}), graph, mode=SPATIOTEMPORAL_SOFT_V1),
            {'delta': 0.0, 'reason': 'unknown_event'},
        )
        rel_c2 = {'id': 'm2', 'camera_id': 'c2', 'start_epoch': None, 'reference_group': 'g1', 'relative_start': 0.0, 'offset': 0.0, 'uncertainty': 0.5, 'time_evidence': ''}
        self.assertEqual(
            correction(anchor, build_time_event(rel_c2, {'start': 1, 'end': 2}), graph, mode=SPATIOTEMPORAL_SOFT_V1),
            {'delta': 0.0, 'reason': 'uncalibrated'},
        )
        rel_c2_ev = {**rel_c2, 'time_evidence': 'clap sync'}
        self.assertEqual(
            correction(anchor, build_time_event(rel_c2_ev, {'start': 1, 'end': 2}), graph, mode=SPATIOTEMPORAL_SOFT_V1),
            {'delta': 0.0, 'reason': 'different_domain'},
        )
        # Missing edge vs no_interval
        self.assertEqual(
            correction(anchor, {**cand_good, 'camera_id': 'c99'}, graph, mode=SPATIOTEMPORAL_SOFT_V1),
            {'delta': 0.0, 'reason': 'no_edge'},
        )
        self.assertEqual(
            correction(anchor, {**cand_good, 'camera_id': 'c3'}, graph, mode=SPATIOTEMPORAL_SOFT_V1),
            {'delta': 0.0, 'reason': 'no_interval'},
        )

        # Invalid mode / direction / edges raise ValueError
        with self.assertRaises(ValueError):
            correction(anchor, cand_good, graph, mode='hard-v1')
        with self.assertRaises(ValueError):
            correction(anchor, cand_good, graph, direction='sideways')
        with self.assertRaises(ValueError):
            compile_edges([{'from': 'c1', 'to': 'c2', 'min_s': 2.0, 'max_s': 5.0, 'overlap_s': 1.0}])

        # 4. Chaining with typed ScoreBreakdown and TimeEvent
        bds = [
            ScoreBreakdown(observation_id='r_good', appearance_score=0.68, base_score=0.70, status='pending', feedback_mode='feedback'),
            ScoreBreakdown(observation_id='r_far', appearance_score=0.71, base_score=0.71, status='pending', feedback_mode='feedback'),
        ]
        ev_map = {
            'r_good': build_time_event_obj(media['c2'], {'start': 19.0, 'end': 22.0}),
            'r_far': build_time_event_obj(media['c2'], {'start': 80.0, 'end': 85.0}),
        }
        anchor_obj = build_time_event_obj(media['c1'], {'start': 10.0, 'end': 15.0})
        chained = apply_spatiotemporal_to_breakdowns(bds, ev_map, anchor_obj, graph, mode=SPATIOTEMPORAL_SOFT_V1)
        self.assertEqual([b.observation_id for b in chained], ['r_good', 'r_far'])
        self.assertAlmostEqual(chained[0].score, chained[0].base_score + chained[0].spatiotemporal_delta, places=12)
        self.assertIsInstance(chained[0].spatiotemporal_detail, SpatiotemporalDetail)

    @unittest.skipUnless(HAS_TRACKING4 and ref_p4 is not None, 'requires private tracking4 and p4_spatiotemporal reference')
    def test_strict_numerical_parity_with_p4_spatiotemporal_and_tracking4_timing(self):
        rng = np.random.default_rng(20261223)
        edge_specs = [
            {'from': 'm03', 'to': 'm04', 'min_s': 1.0, 'max_s': 12.0, 'overlap_s': 0.0},
            {'from': 'm04', 'to': 'm03', 'min_s': 0.0, 'max_s': 10.0, 'overlap_s': 2.0},
            {'from': 'm03', 'to': 'm05', 'min_s': 3.0, 'max_s': 20.0, 'overlap_s': 0.0},
            {'from': 'm04', 'to': 'm07', 'min_s': None, 'max_s': None, 'overlap_s': 0},
        ]
        g_core = compile_edges(edge_specs)
        g_ref = ref_p4.compile_edges(edge_specs)
        self.assertEqual(g_core, g_ref)

        medias = {
            'm03': {'id': 'med3', 'camera_id': 'm03', 'start_epoch': 1767225600.0, 'offset': 0.25, 'uncertainty': 0.4, 'time_version': 2, 'time_evidence': 'ntp'},
            'm04': {'id': 'med4', 'camera_id': 'm04', 'start_epoch': 1767225600.0, 'offset': -0.5, 'uncertainty': 0.8, 'time_version': 1, 'time_evidence': 'ntp'},
            'm05': {'id': 'med5', 'camera_id': 'm05', 'start_epoch': None, 'reference_group': 'grpA', 'relative_start': 100.0, 'offset': 0.0, 'uncertainty': 0.6, 'time_version': 1, 'time_evidence': 'visual sync'},
            'm07': {'id': 'med7', 'camera_id': 'm07', 'start_epoch': 1767225600.0, 'offset': 0.0, 'uncertainty': 0.3, 'time_version': 1, 'time_evidence': 'ntp'},
        }

        # Timing coordinate & fields parity with tracking4.timing
        for cam, m in medias.items():
            obs = {'start': 12.5, 'end': 18.25}
            self.assertEqual(time_coordinate(m, obs['start']), ref_timing.coordinate(m, obs['start']))
            self.assertEqual(time_fields(m, obs), ref_timing.fields(m, obs))
            self.assertEqual(build_time_event(m, obs), ref_p4.event(m, obs, ref_timing.fields))

        # Full rerank & correction parity across directions, modes, and 40 synthetic rows
        anchor_obs = {'start': 50.0, 'end': 56.0}
        anchor_core = build_time_event(medias['m03'], anchor_obs)
        anchor_ref = ref_p4.event(medias['m03'], anchor_obs, ref_timing.fields)

        rows_core, rows_ref = [], []
        cams = list(medias.keys())
        for i in range(40):
            cam = cams[i % len(cams)]
            st = float(rng.uniform(30.0, 95.0))
            en = st + float(rng.uniform(0.5, 8.0))
            base = float(rng.uniform(0.45, 0.92))
            status = 'confirmed' if i == 0 else ('rejected' if i == 1 else 'pending')
            rows_core.append({'id': f'obs_{i:02d}', 'base': base, 'status': status, 'event': build_time_event(medias[cam], {'start': st, 'end': en})})
            rows_ref.append({'id': f'obs_{i:02d}', 'base': base, 'status': status, 'event': ref_p4.event(medias[cam], {'start': st, 'end': en}, ref_timing.fields)})

        for mode in (SPATIOTEMPORAL_OFF, SPATIOTEMPORAL_SOFT_V1):
            for direction in ('after', 'before', 'both'):
                out_core = rerank_spatiotemporal(rows_core, anchor_core, g_core, mode=mode, direction=direction)
                out_ref = ref_p4.rerank(rows_ref, anchor_ref, g_ref, mode=mode, direction=direction)
                self.assertEqual([r['id'] for r in out_core], [r['id'] for r in out_ref])
                for rc, rr in zip(out_core, out_ref):
                    self.assertLess(abs(rc['score'] - rr['score']), 1e-12)
                    self.assertEqual(rc['detail']['reason'], rr['detail']['reason'])
                    self.assertLess(abs(rc['detail']['delta'] - rr['detail']['delta']), 1e-12)
                    if rc['detail']['reason'] == 'interval':
                        self.assertEqual(rc['detail']['edge'], rr['detail']['edge'])
                        self.assertLess(abs(rc['detail']['gap_s'] - rr['detail']['gap_s']), 1e-12)
                        self.assertLess(abs(rc['detail']['u_s'] - rr['detail']['u_s']), 1e-12)
                        self.assertLess(abs(rc['detail']['distance_s'] - rr['detail']['distance_s']), 1e-12)
                        self.assertLess(abs(rc['detail']['weight'] - rr['detail']['weight']), 1e-12)

        # Also verify detail helper parity
        d_raw = correction(anchor_core, rows_core[5]['event'], g_core, mode=SPATIOTEMPORAL_SOFT_V1)
        d_obj = correction_detail(anchor_core, rows_core[5]['event'], g_core, mode=SPATIOTEMPORAL_SOFT_V1)
        self.assertEqual(d_obj.to_dict(), d_raw)

        # Co-visibility overlap (negative gap within [-overlap_s, max_s]) & invalid base score rejection
        ev_c2 = build_time_event(medias['m04'], {'start': 50.0, 'end': 55.0})  # common [49.5, 54.5]
        ev_c1_overlap = build_time_event(medias['m03'], {'start': 53.0, 'end': 57.0})  # common [53.25, 57.25], gap=-1.25 in [-2, 10]
        ov_core = correction(ev_c2, ev_c1_overlap, g_core, mode=SPATIOTEMPORAL_SOFT_V1, direction='after')
        ov_ref = ref_p4.correction(ev_c2, ev_c1_overlap, g_ref, mode='soft-v1', direction='after')
        self.assertGreater(ov_core['delta'], 0.0)
        self.assertLess(abs(ov_core['delta'] - ov_ref['delta']), 1e-12)
        with self.assertRaises(ValueError):
            rerank_spatiotemporal([{'id': 'bad', 'base': float('nan'), 'event': ev_c2}], anchor_core, g_core)


if __name__ == '__main__':
    unittest.main()
