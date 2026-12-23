"""C1 continuous-motion low-confidence detection recovery (post-prototype pass).

Split into pure-geometry `plan_low_conf_recovery` -> external on-demand feature extraction
-> `apply_low_conf_recovery`, plus a one-shot `recover_low_conf_detections` wrapper.

Invariants:
  1. Recovered detections NEVER participate in K=3 prototype clustering (prototypes,
     prototype_aggregation, feature, representative, crop remain untouched).
  2. Recovered boxes are clamped to [0, width] x [0, height].
  3. Observation start/end spans are synchronized with attached frames.
  4. Each low-conf box is attached at most once and never creates a new observation ID.
  5. Zero file/video/store I/O: strictly stdlib + NumPy.
"""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
import math
from typing import Any, Callable, Mapping, Sequence

import numpy as np

from .geometry import box_iou_matrix, box_quality_metrics, box_to_xywh, clamp_box, xywh_to_box
from .representation import normalize

C1_MIN_CONF = 0.05
C1_MAX_CONF = 0.25
C1_MAX_INTERP_GAP_S = 2.5
C1_MAX_EXTRAP_S = 1.0
C1_INTERP_MIN_IOU = 0.30
C1_EXTRAP_MIN_IOU = 0.35
C1_INTERP_MIN_COS = 0.45
C1_EXTRAP_MIN_COS = 0.50
C1_EXISTING_DUP_IOU = 0.50
C1_INTERP_REASON = 'c1_interp_lowconf'
C1_EXTRAP_REASON = 'c1_extrap_lowconf'


@dataclass(frozen=True)
class RecoveryConfig:
    """Parameters governing C1 low-confidence detection recovery."""

    min_conf: float = C1_MIN_CONF
    max_conf: float = C1_MAX_CONF
    max_interp_gap_s: float = C1_MAX_INTERP_GAP_S
    max_extrap_s: float = C1_MAX_EXTRAP_S
    interp_min_iou: float = C1_INTERP_MIN_IOU
    extrap_min_iou: float = C1_EXTRAP_MIN_IOU
    interp_min_cos: float = C1_INTERP_MIN_COS
    extrap_min_cos: float = C1_EXTRAP_MIN_COS
    existing_dup_iou: float = C1_EXISTING_DUP_IOU


@dataclass(frozen=True)
class RecoveryCandidateKey:
    """Identifies one geometry-gated low-confidence box requiring on-demand ReID."""

    frame_index: int
    candidate_index: int
    box: tuple[float, float, float, float]


@dataclass(frozen=True)
class RecoveryPlan:
    """Immutable geometric pre-screening plan produced before feature extraction."""

    config: RecoveryConfig
    ordered_keys: tuple[RecoveryCandidateKey, ...]
    _sorted_frames: tuple[dict[str, Any], ...]
    _observations: tuple[dict[str, Any], ...]
    _feature_records: tuple[dict[str, Any], ...]
    _clamped_low: Mapping[int, list[tuple[list[float], float]]]

    @property
    def crop_requests(self) -> list[tuple[int, list[float]]]:
        """Minimal list of (frame_index, clamped_box) requiring on-demand ReID extraction."""
        return [(k.frame_index, list(k.box)) for k in self.ordered_keys]

    @property
    def candidate_indices(self) -> list[tuple[int, int]]:
        """Ordered (frame_index, low_conf_candidate_index) pairs for geometry-gated hits."""
        return [(k.frame_index, k.candidate_index) for k in self.ordered_keys]

    @property
    def is_empty(self) -> bool:
        return len(self.ordered_keys) == 0


def _initial_velocity(anchor: Mapping[str, Any], neighbor: Mapping[str, Any]) -> np.ndarray:
    dt_ref = abs(float(neighbor['media_s']) - float(anchor['media_s']))
    cur_xywh = box_to_xywh(anchor['box'])
    if 0.05 <= dt_ref <= 1.0:
        vel = (cur_xywh - box_to_xywh(neighbor['box'])) / dt_ref
        h_ref = max(20.0, float(cur_xywh[3]))
        speed = float(math.hypot(vel[0], vel[1]))
        if speed > 3.0 * h_ref:
            vel[:2] *= (3.0 * h_ref) / speed
        vel[2:] *= 0.3
        return vel
    return np.zeros(4, dtype=np.float64)


def _geom_candidates_for_frame(
    pred_box: list[float],
    candidates: list[tuple[list[float], float]],
    existing_boxes: list[list[float]],
    used_indices: set[int],
    *,
    min_conf: float,
    max_conf: float,
    min_iou: float,
    existing_dup_iou: float = C1_EXISTING_DUP_IOU,
) -> list[tuple[int, list[float], float, float]]:
    """Return all geometry-gated low-conf candidates on one frame: (cand_idx, box, conf, iou)."""
    out: list[tuple[int, list[float], float, float]] = []
    for idx, (box, conf) in enumerate(candidates):
        if idx in used_indices:
            continue
        if not (min_conf <= conf < max_conf):
            continue
        if existing_boxes and float(box_iou_matrix([box], existing_boxes)[0].max()) >= existing_dup_iou:
            continue
        iou = float(box_iou_matrix([pred_box], [box])[0, 0])
        if iou < min_iou:
            continue
        out.append((idx, box, conf, iou))
    return out


def plan_low_conf_recovery(
    index_frames: Sequence[Mapping[str, Any]],
    observations: Sequence[Mapping[str, Any]],
    feature_records: Sequence[Mapping[str, Any]],
    low_conf_by_frame: Mapping[int, Sequence[tuple[Sequence[float], float]]],
    *,
    config: RecoveryConfig | None = None,
) -> RecoveryPlan:
    """Pass 1: pure-geometry pre-screening returning only needed candidate indices & boxes."""
    cfg = config or RecoveryConfig()
    empty_plan = RecoveryPlan(
        config=cfg,
        ordered_keys=(),
        _sorted_frames=(),
        _observations=(),
        _feature_records=(),
        _clamped_low={},
    )
    if not index_frames or not observations or not feature_records or not low_conf_by_frame:
        return empty_plan

    sorted_frames = tuple(sorted((dict(f) for f in index_frames), key=lambda f: int(f['frame_index'])))
    frame_by_fidx = {int(f['frame_index']): f for f in sorted_frames}
    fidx_list = [int(f['frame_index']) for f in sorted_frames]
    fidx_to_pos = {fi: i for i, fi in enumerate(fidx_list)}

    clamped_low: dict[int, list[tuple[list[float], float]]] = {}
    for fi, raw_cands in low_conf_by_frame.items():
        frame = frame_by_fidx.get(int(fi))
        if frame is None or not raw_cands:
            continue
        w, h = int(frame['width']), int(frame['height'])
        cleaned: list[tuple[list[float], float]] = []
        for box, conf in raw_cands:
            cbox = clamp_box(box, w, h)
            if cbox is not None and cfg.min_conf <= float(conf) < cfg.max_conf:
                cleaned.append((cbox, float(conf)))
        if cleaned:
            clamped_low[int(fi)] = cleaned

    if not clamped_low:
        return empty_plan

    obs_copies = tuple(dict(o) for o in observations)
    rec_copies = tuple(dict(r) for r in feature_records)
    obs_by_id = {o['id']: o for o in obs_copies}
    records_by_obs: dict[str, list[dict[str, Any]]] = defaultdict(list)
    existing_obs_frames: dict[str, set[int]] = defaultdict(set)
    for rec in rec_copies:
        oid = rec['observation_id']
        if oid in obs_by_id:
            records_by_obs[oid].append(rec)
            existing_obs_frames[oid].add(int(rec['frame_index']))

    existing_boxes_by_fidx: dict[int, list[list[float]]] = {
        int(f['frame_index']): [list(map(float, d['box'])) for d in f.get('detections', [])]
        for f in sorted_frames
    }

    needed_keys: dict[tuple[int, int], list[float]] = {}
    track_order = [oid for oid, recs in records_by_obs.items() if len(recs) >= 2]

    for oid in track_order:
        recs_sorted = sorted(records_by_obs[oid], key=lambda r: int(r['frame_index']))
        # 1a. Internal gap linear interpolation
        for r0, r1 in zip(recs_sorted, recs_sorted[1:]):
            dt_gap = float(r1['media_s']) - float(r0['media_s'])
            if dt_gap <= 0.25 or dt_gap > cfg.max_interp_gap_s:
                continue
            p0 = fidx_to_pos.get(int(r0['frame_index']))
            p1 = fidx_to_pos.get(int(r1['frame_index']))
            if p0 is None or p1 is None or p1 - p0 <= 1:
                continue
            xywh0, xywh1 = box_to_xywh(r0['box']), box_to_xywh(r1['box'])
            for pos in range(p0 + 1, p1):
                fi = fidx_list[pos]
                if fi not in clamped_low or fi in existing_obs_frames[oid]:
                    continue
                sec = float(frame_by_fidx[fi]['media_s'])
                alpha = (sec - float(r0['media_s'])) / dt_gap
                pred_box = xywh_to_box((1.0 - alpha) * xywh0 + alpha * xywh1)
                for cidx, cbox, _, _ in _geom_candidates_for_frame(
                    pred_box,
                    clamped_low[fi],
                    existing_boxes_by_fidx[fi],
                    set(),
                    min_conf=cfg.min_conf,
                    max_conf=cfg.max_conf,
                    min_iou=cfg.interp_min_iou,
                    existing_dup_iou=cfg.existing_dup_iou,
                ):
                    needed_keys[(fi, cidx)] = cbox

        # 1b. Short-range damped endpoint extrapolation
        for direction in (-1, +1):
            anchor = recs_sorted[0] if direction == -1 else recs_sorted[-1]
            neighbor = recs_sorted[1] if direction == -1 else recs_sorted[-2]
            start_pos = fidx_to_pos.get(int(anchor['frame_index']))
            if start_pos is None:
                continue
            vel = _initial_velocity(anchor, neighbor)
            cur_xywh = box_to_xywh(anchor['box'])
            cur_sec = float(anchor['media_s'])
            step = 1
            while True:
                nxt_pos = start_pos + direction * step
                if not (0 <= nxt_pos < len(fidx_list)):
                    break
                fi = fidx_list[nxt_pos]
                sec = float(frame_by_fidx[fi]['media_s'])
                if abs(sec - float(anchor['media_s'])) > cfg.max_extrap_s + 1e-6:
                    break
                if fi not in clamped_low or fi in existing_obs_frames[oid]:
                    break
                dt_step = abs(sec - cur_sec)
                eff_dt = 0.8 * (1.0 - math.exp(-dt_step / 0.8))
                pred_xywh = cur_xywh.copy()
                pred_xywh[:2] += vel[:2] * eff_dt
                pred_xywh[2:] = np.maximum(4.0, pred_xywh[2:] + vel[2:] * eff_dt)
                pred_box = xywh_to_box(pred_xywh)
                hits = _geom_candidates_for_frame(
                    pred_box,
                    clamped_low[fi],
                    existing_boxes_by_fidx[fi],
                    set(),
                    min_conf=cfg.min_conf,
                    max_conf=cfg.max_conf,
                    min_iou=cfg.extrap_min_iou,
                    existing_dup_iou=cfg.existing_dup_iou,
                )
                if not hits:
                    break
                for cidx, cbox, _, _ in hits:
                    needed_keys[(fi, cidx)] = cbox
                best_box = max(hits, key=lambda x: x[3])[1]
                new_xywh = box_to_xywh(best_box)
                if dt_step > 0.01:
                    vel = 0.5 * ((new_xywh - cur_xywh) / dt_step) + 0.5 * vel
                cur_xywh = new_xywh
                cur_sec = sec
                step += 1

    ordered = tuple(
        RecoveryCandidateKey(
            frame_index=fi,
            candidate_index=cidx,
            box=tuple(float(v) for v in needed_keys[(fi, cidx)]),  # type: ignore[arg-type]
        )
        for fi, cidx in sorted(needed_keys.keys())
    )
    return RecoveryPlan(
        config=cfg,
        ordered_keys=ordered,
        _sorted_frames=sorted_frames,
        _observations=obs_copies,
        _feature_records=rec_copies,
        _clamped_low=clamped_low,
    )


def apply_low_conf_recovery(
    plan: RecoveryPlan,
    vectors: Sequence[Sequence[float] | np.ndarray | None],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]], dict[str, int]]:
    """Pass 3: apply appearance-gated C1 attachment using externally extracted vectors."""
    stats = {
        'interp_recovered': 0,
        'extrap_recovered': 0,
        'geom_gated_crops': len(plan.ordered_keys),
        'tracks_augmented': 0,
    }
    if plan.is_empty:
        if len(vectors) != 0:
            raise ValueError('vectors must be empty when RecoveryPlan has no candidates')
        return [], [], [], stats

    if len(vectors) != len(plan.ordered_keys):
        raise ValueError('C1 extracted vector count does not match planned crop count')

    cfg = plan.config
    vec_map: dict[tuple[int, int], np.ndarray | None] = {}
    for key, raw_vec in zip(plan.ordered_keys, vectors):
        if raw_vec is None:
            vec_map[(key.frame_index, key.candidate_index)] = None
            continue
        arr = np.asarray(raw_vec, dtype=np.float64)
        if arr.ndim != 1 or arr.size == 0 or not np.isfinite(arr).all():
            vec_map[(key.frame_index, key.candidate_index)] = None
            continue
        norm = float(np.linalg.norm(arr))
        if not math.isfinite(norm) or norm <= 1e-12:
            vec_map[(key.frame_index, key.candidate_index)] = None
            continue
        vec_map[(key.frame_index, key.candidate_index)] = arr / norm

    sorted_frames = plan._sorted_frames
    frame_by_fidx = {int(f['frame_index']): f for f in sorted_frames}
    fidx_list = [int(f['frame_index']) for f in sorted_frames]
    fidx_to_pos = {fi: i for i, fi in enumerate(fidx_list)}
    clamped_low = plan._clamped_low

    obs_by_id = {o['id']: o for o in plan._observations}
    records_by_obs: dict[str, list[dict[str, Any]]] = defaultdict(list)
    existing_obs_frames: dict[str, set[int]] = defaultdict(set)
    for rec in plan._feature_records:
        oid = rec['observation_id']
        if oid in obs_by_id:
            records_by_obs[oid].append(rec)
            existing_obs_frames[oid].add(int(rec['frame_index']))

    existing_boxes_by_fidx: dict[int, list[list[float]]] = {
        int(f['frame_index']): [list(map(float, d['box'])) for d in f.get('detections', [])]
        for f in sorted_frames
    }
    track_order = [oid for oid, recs in records_by_obs.items() if len(recs) >= 2]

    used_indices: dict[int, set[int]] = defaultdict(set)
    modified_frames: dict[int, dict[str, Any]] = {}
    modified_obs: dict[str, dict[str, Any]] = {}
    added_records: list[dict[str, Any]] = []

    def get_mutable_frame(fi: int) -> dict[str, Any]:
        if fi not in modified_frames:
            orig = frame_by_fidx[fi]
            modified_frames[fi] = {**orig, 'detections': list(orig.get('detections', []))}
        return modified_frames[fi]

    def get_mutable_obs(oid: str) -> dict[str, Any]:
        if oid not in modified_obs:
            modified_obs[oid] = dict(obs_by_id[oid])
        return modified_obs[oid]

    def try_match(
        fi: int,
        pred_box: list[float],
        centroid: np.ndarray,
        min_iou: float,
        min_cos: float,
    ) -> tuple[int, list[float], float, np.ndarray] | None:
        cands = clamped_low.get(fi)
        if not cands:
            return None
        geom_hits = _geom_candidates_for_frame(
            pred_box,
            cands,
            existing_boxes_by_fidx[fi],
            used_indices[fi],
            min_conf=cfg.min_conf,
            max_conf=cfg.max_conf,
            min_iou=min_iou,
            existing_dup_iou=cfg.existing_dup_iou,
        )
        best: tuple[int, list[float], float, np.ndarray] | None = None
        best_score = -1.0
        for cidx, cbox, conf, iou in geom_hits:
            vec = vec_map.get((fi, cidx))
            if vec is None or not np.isfinite(vec).all():
                continue
            cos = float(np.dot(vec, centroid))
            if not math.isfinite(cos) or cos < min_cos:
                continue
            score = 0.6 * iou + 0.4 * cos
            if score > best_score:
                best_score = score
                best = (cidx, cbox, conf, vec)
        return best

    def attach(
        oid: str,
        fi: int,
        cidx: int,
        cbox: list[float],
        conf: float,
        vec: np.ndarray,
        reason: str,
    ) -> None:
        used_indices[fi].add(cidx)
        existing_obs_frames[oid].add(fi)
        existing_boxes_by_fidx[fi].append(cbox)

        frame = get_mutable_frame(fi)
        sec = float(frame['media_s'])
        w, h = int(frame['width']), int(frame['height'])
        obs = get_mutable_obs(oid)

        all_boxes = [list(map(float, d['box'])) for d in frame['detections']] + [cbox]
        quality = box_quality_metrics(all_boxes, w, h)[-1]

        frame['detections'].append({
            'observation_id': oid,
            'local_track': obs['local_track'],
            'box': list(cbox),
            'confidence': float(conf),
            'quality': quality,
            'detection_kind': 'tracked',
            'retention_reason': reason,
        })
        # Synchronize obs start/end without touching prototypes, feature, or representative.
        if sec < float(obs['start']):
            obs['start'] = sec
        if sec > float(obs['end']):
            obs['end'] = sec

        rec_vec = vec.astype(float).tolist()
        added_records.append({
            'vector': rec_vec,
            'box': list(cbox),
            'frame_index': fi,
            'media_s': sec,
            'confidence': float(conf),
            'observation_id': oid,
            'local_track': obs['local_track'],
            'track_key': oid,
            'detection_kind': 'tracked',
            'quality': quality,
            'crop': obs.get('crop', ''),
        })

    for oid in track_order:
        recs_sorted = sorted(records_by_obs[oid], key=lambda r: int(r['frame_index']))
        centroid = normalize(np.mean([normalize(r['vector']) for r in recs_sorted], axis=0))
        augmented = False

        # 1. Internal gap linear interpolation
        for r0, r1 in zip(recs_sorted, recs_sorted[1:]):
            dt_gap = float(r1['media_s']) - float(r0['media_s'])
            if dt_gap <= 0.25 or dt_gap > cfg.max_interp_gap_s:
                continue
            p0 = fidx_to_pos.get(int(r0['frame_index']))
            p1 = fidx_to_pos.get(int(r1['frame_index']))
            if p0 is None or p1 is None or p1 - p0 <= 1:
                continue
            xywh0, xywh1 = box_to_xywh(r0['box']), box_to_xywh(r1['box'])
            for pos in range(p0 + 1, p1):
                fi = fidx_list[pos]
                if fi in existing_obs_frames[oid]:
                    continue
                sec = float(frame_by_fidx[fi]['media_s'])
                alpha = (sec - float(r0['media_s'])) / dt_gap
                pred_box = xywh_to_box((1.0 - alpha) * xywh0 + alpha * xywh1)
                hit = try_match(fi, pred_box, centroid, cfg.interp_min_iou, cfg.interp_min_cos)
                if hit is not None:
                    cidx, cbox, conf, vec = hit
                    attach(oid, fi, cidx, cbox, conf, vec, C1_INTERP_REASON)
                    stats['interp_recovered'] += 1
                    augmented = True

        # 2. Short-range damped endpoint extrapolation (backward & forward)
        for direction in (-1, +1):
            anchor = recs_sorted[0] if direction == -1 else recs_sorted[-1]
            neighbor = recs_sorted[1] if direction == -1 else recs_sorted[-2]
            start_pos = fidx_to_pos.get(int(anchor['frame_index']))
            if start_pos is None:
                continue
            vel = _initial_velocity(anchor, neighbor)
            cur_xywh = box_to_xywh(anchor['box'])
            cur_sec = float(anchor['media_s'])
            step = 1
            while True:
                nxt_pos = start_pos + direction * step
                if not (0 <= nxt_pos < len(fidx_list)):
                    break
                fi = fidx_list[nxt_pos]
                sec = float(frame_by_fidx[fi]['media_s'])
                if abs(sec - float(anchor['media_s'])) > cfg.max_extrap_s + 1e-6:
                    break
                if fi in existing_obs_frames[oid]:
                    break
                dt_step = abs(sec - cur_sec)
                eff_dt = 0.8 * (1.0 - math.exp(-dt_step / 0.8))
                pred_xywh = cur_xywh.copy()
                pred_xywh[:2] += vel[:2] * eff_dt
                pred_xywh[2:] = np.maximum(4.0, pred_xywh[2:] + vel[2:] * eff_dt)
                pred_box = xywh_to_box(pred_xywh)
                hit = try_match(fi, pred_box, centroid, cfg.extrap_min_iou, cfg.extrap_min_cos)
                if hit is None:
                    break
                cidx, cbox, conf, vec = hit
                attach(oid, fi, cidx, cbox, conf, vec, C1_EXTRAP_REASON)
                new_xywh = box_to_xywh(cbox)
                if dt_step > 0.01:
                    vel = 0.5 * ((new_xywh - cur_xywh) / dt_step) + 0.5 * vel
                cur_xywh = new_xywh
                cur_sec = sec
                stats['extrap_recovered'] += 1
                augmented = True
                step += 1

        if augmented:
            stats['tracks_augmented'] += 1

    return (
        list(modified_frames.values()),
        list(modified_obs.values()),
        added_records,
        stats,
    )


def recover_low_conf_detections(
    index_frames: Sequence[Mapping[str, Any]],
    observations: Sequence[Mapping[str, Any]],
    feature_records: Sequence[Mapping[str, Any]],
    low_conf_by_frame: Mapping[int, Sequence[tuple[Sequence[float], float]]],
    extract_vectors: Callable[[list[tuple[int, list[float]]]], Sequence[Sequence[float] | np.ndarray | None]],
    *,
    min_conf: float = C1_MIN_CONF,
    max_conf: float = C1_MAX_CONF,
    max_interp_gap_s: float = C1_MAX_INTERP_GAP_S,
    max_extrap_s: float = C1_MAX_EXTRAP_S,
    interp_min_iou: float = C1_INTERP_MIN_IOU,
    extrap_min_iou: float = C1_EXTRAP_MIN_IOU,
    interp_min_cos: float = C1_INTERP_MIN_COS,
    extrap_min_cos: float = C1_EXTRAP_MIN_COS,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]], dict[str, int]]:
    """One-shot wrapper matching tracking4.lowconf_recovery.recover_low_conf_detections."""
    cfg = RecoveryConfig(
        min_conf=min_conf,
        max_conf=max_conf,
        max_interp_gap_s=max_interp_gap_s,
        max_extrap_s=max_extrap_s,
        interp_min_iou=interp_min_iou,
        extrap_min_iou=extrap_min_iou,
        interp_min_cos=interp_min_cos,
        extrap_min_cos=extrap_min_cos,
    )
    plan = plan_low_conf_recovery(index_frames, observations, feature_records, low_conf_by_frame, config=cfg)
    if plan.is_empty:
        return apply_low_conf_recovery(plan, [])
    raw_vectors = extract_vectors(plan.crop_requests)
    return apply_low_conf_recovery(plan, raw_vectors)
