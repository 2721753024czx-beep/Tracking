"""Cross-platform, sample-rate-adaptive appearance-gated online tracker.

Ported from tracking4.tracker without any dependency on lap, scipy, torch, or OpenCV.
Supports injecting an external linear assignment solver (e.g., lap.lapjv adapter) while
providing an exact deterministic NumPy/Python Kuhn-Munkres (Hungarian) fallback.
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
import math
from typing import Callable, Mapping, Sequence

import numpy as np

from .geometry import (
    box_iou_matrix,
    box_quality_metrics,
    box_to_xywh,
    predict_damped_box,
)

LARGE_COST = 1e6

LinearAssignmentSolver = Callable[[np.ndarray, float], list[tuple[int, int, float]]]


def _normalize(vec: Sequence[float] | np.ndarray) -> np.ndarray:
    v = np.asarray(vec, dtype=np.float64)
    n = float(np.linalg.norm(v))
    return (v / n) if n > 1e-12 else v.copy()


def _hungarian_square(matrix: np.ndarray) -> np.ndarray:
    """Exact minimum-weight perfect assignment for square cost matrix (N, N).

    Uses the 1-indexed Kuhn-Munkres potential algorithm in float64.
    Returns row_to_col of shape (N,) where row i is assigned to column row_to_col[i].
    """
    n = int(matrix.shape[0])
    if n == 0:
        return np.empty((0,), dtype=np.int64)

    u = np.zeros(n + 1, dtype=np.float64)
    v = np.zeros(n + 1, dtype=np.float64)
    p = np.zeros(n + 1, dtype=np.int64)
    way = np.zeros(n + 1, dtype=np.int64)

    for i in range(1, n + 1):
        p[0] = i
        j0 = 0
        minv = np.full(n + 1, math.inf, dtype=np.float64)
        used = np.zeros(n + 1, dtype=bool)
        while True:
            used[j0] = True
            i0 = int(p[j0])
            free_cols = ~used[1:]
            cur = matrix[i0 - 1] - u[i0] - v[1:]
            improve = free_cols & (cur < minv[1:])
            if np.any(improve):
                minv_slice = minv[1:]
                way_slice = way[1:]
                minv_slice[improve] = cur[improve]
                way_slice[improve] = j0

            masked_minv = np.where(free_cols, minv[1:], math.inf)
            j1 = int(np.argmin(masked_minv)) + 1
            delta = float(minv[j1])

            u[p[used]] += delta
            v[used] -= delta
            minv[~used] -= delta

            j0 = j1
            if p[j0] == 0:
                break

        while True:
            j1 = int(way[j0])
            p[j0] = p[j1]
            j0 = j1
            if j0 == 0:
                break

    row_to_col = np.empty(n, dtype=np.int64)
    for j in range(1, n + 1):
        row = int(p[j])
        if row > 0:
            row_to_col[row - 1] = j - 1
    return row_to_col


def solve_linear_assignment(
    cost: np.ndarray,
    max_cost: float = 0.9999,
) -> list[tuple[int, int, float]]:
    """Optimal one-to-one matching rejecting entries > max_cost.

    Uses the same (rows + cols) x (rows + cols) square padding semantics as
    tracking4.tracker._solve_min_cost so unmatched rows/cols pay (max_cost + 1e-3).
    """
    cost_arr = np.asarray(cost, dtype=np.float64)
    if cost_arr.size == 0:
        return []
    if cost_arr.ndim != 2:
        raise ValueError('cost matrix must be 2D')
    rows, cols = cost_arr.shape
    sanitized = np.where(np.isfinite(cost_arr), np.minimum(cost_arr, LARGE_COST), LARGE_COST)
    if not np.any(sanitized <= max_cost):
        return []

    size = rows + cols
    padded = np.full((size, size), float(max_cost) + 1e-3, dtype=np.float64)
    padded[:rows, :cols] = sanitized
    row_to_col = _hungarian_square(padded)

    matches: list[tuple[int, int, float]] = []
    for r in range(rows):
        c = int(row_to_col[r])
        if 0 <= c < cols and sanitized[r, c] <= max_cost:
            matches.append((r, c, float(sanitized[r, c])))
    return matches


@dataclass
class TrackerConfig:
    high_conf_thresh: float = 0.32
    low_conf_thresh: float = 0.25
    # Time windows in seconds (rate-agnostic)
    max_lost_s: float = 6.0
    vel_decay_tau_s: float = 0.8
    vel_alpha: float = 0.55
    # Occlusion thresholds for clean appearance updates
    clean_crowd_iou: float = 0.22
    clean_crowd_overlap: float = 0.32
    clean_border_margin_px: float = 2.0
    # Time-based EMA & time-spaced gallery
    ema_tau_s: float = 1.6
    ema_alpha_min: float = 0.08
    ema_alpha_max: float = 0.35
    gallery_size: int = 8
    gallery_min_interval_s: float = 0.35
    # Prevent duplicate/overlapping detections on the same person from spawning shadow tracks
    spawn_suppress_iou: float = 0.45
    spawn_suppress_overlap: float = 0.65
    # Stage 1 (active/recent tracks vs high-conf detections)
    motion_weight: float = 0.40
    app_gate_cos: float = 0.58
    occluded_app_gate_cos: float = 0.48
    occluded_high_iou: float = 0.55
    max_speed_h_per_s: float = 4.5
    spatial_base_h: float = 1.15
    stage1_max_cost: float = 0.55
    # Stage 2 (active tracks vs low-conf detections)
    stage2_max_lost_s: float = 0.8
    stage2_min_iou: float = 0.30
    stage2_min_cos: float = 0.58
    # Stage 3 (lost tracks vs remaining high-conf detections: ReID recovery)
    relink_min_cos: float = 0.70
    relink_max_speed_h_per_s: float = 3.5
    relink_base_h: float = 1.6
    relink_scale_ratio_min: float = 0.50
    relink_scale_ratio_max: float = 2.00


@dataclass
class _Track:
    track_id: int
    xywh: np.ndarray
    vel: np.ndarray
    last_s: float
    last_frame: int
    ema_vec: np.ndarray
    gallery: deque = field(default_factory=lambda: deque(maxlen=8))
    last_gallery_s: float = -1e9
    hits: int = 1
    clean_hits: int = 0
    lost_since_s: float | None = None

    def predict_box(self, now_s: float, tau_s: float) -> list[float]:
        return predict_damped_box(
            self.xywh,
            self.vel,
            max(0.0, now_s - self.last_s),
            tau_s=tau_s,
            size_scale=0.3,
            min_size=4.0,
        )

    def similarity(self, vec: np.ndarray) -> float:
        cos_ema = float(np.clip(np.dot(vec, self.ema_vec), -1.0, 1.0))
        if not self.gallery:
            return cos_ema
        g_mat = np.asarray(self.gallery, dtype=np.float64)
        cos_max = float(np.clip(np.max(g_mat @ vec), -1.0, 1.0))
        return 0.5 * cos_ema + 0.5 * cos_max

    def update(
        self,
        box: Sequence[float],
        vec: np.ndarray,
        quality: Mapping[str, float],
        now_s: float,
        frame_index: int,
        cfg: TrackerConfig,
    ) -> None:
        new_xywh = box_to_xywh(box)
        dt = max(0.0, now_s - self.last_s)
        if 0.01 <= dt <= 1.2:
            inst_vel = (new_xywh - self.xywh) / dt
            self.vel = cfg.vel_alpha * inst_vel + (1.0 - cfg.vel_alpha) * self.vel
        elif dt > 1.2:
            self.vel = np.zeros(4, dtype=np.float64)
        self.xywh = new_xywh
        self.last_s = now_s
        self.last_frame = frame_index
        self.hits += 1
        self.lost_since_s = None

        is_clean = (
            quality.get('max_crowd_iou', 0.0) < cfg.clean_crowd_iou
            and quality.get('max_crowd_overlap', 0.0) < cfg.clean_crowd_overlap
            and quality.get('border_margin_px', 10.0) >= cfg.clean_border_margin_px
        )
        if is_clean:
            if self.clean_hits == 0:
                self.ema_vec = vec.copy()
            else:
                alpha = 1.0 - math.exp(-max(dt, 0.05) / max(cfg.ema_tau_s, 1e-3))
                alpha = min(cfg.ema_alpha_max, max(cfg.ema_alpha_min, alpha))
                self.ema_vec = _normalize((1.0 - alpha) * self.ema_vec + alpha * vec)
            if (now_s - self.last_gallery_s) >= cfg.gallery_min_interval_s or len(self.gallery) == 0:
                self.gallery.append(vec.copy())
                self.last_gallery_s = now_s
            self.clean_hits += 1
        elif self.clean_hits == 0 and self.hits <= 3:
            # Soft fallback only if track has never seen a clean frame yet
            self.ema_vec = _normalize(0.8 * self.ema_vec + 0.2 * vec)


class AppearanceTracker:
    """Online motion + appearance-gated tracker for arbitrary sample fps."""

    def __init__(
        self,
        config: TrackerConfig | None = None,
        *,
        solver: LinearAssignmentSolver | None = None,
    ):
        self.cfg = config or TrackerConfig()
        self._solver: LinearAssignmentSolver = solver or solve_linear_assignment
        self.tracks: list[_Track] = []
        self._next_id = 1

    def reset(self) -> None:
        """Clear all per-media track state."""
        self.tracks.clear()
        self._next_id = 1

    def _new_track(
        self,
        box: Sequence[float],
        vec: np.ndarray,
        quality: Mapping[str, float],
        now_s: float,
        frame_index: int,
    ) -> _Track:
        tid = self._next_id
        self._next_id += 1
        is_clean = (
            quality.get('max_crowd_iou', 0.0) < self.cfg.clean_crowd_iou
            and quality.get('max_crowd_overlap', 0.0) < self.cfg.clean_crowd_overlap
            and quality.get('border_margin_px', 10.0) >= self.cfg.clean_border_margin_px
        )
        g = deque(maxlen=self.cfg.gallery_size)
        if is_clean:
            g.append(vec.copy())
        tr = _Track(
            track_id=tid,
            xywh=box_to_xywh(box),
            vel=np.zeros(4, dtype=np.float64),
            last_s=now_s,
            last_frame=frame_index,
            ema_vec=vec.copy(),
            gallery=g,
            last_gallery_s=now_s if is_clean else -1e9,
            hits=1,
            clean_hits=1 if is_clean else 0,
            lost_since_s=None,
        )
        self.tracks.append(tr)
        return tr

    def update(
        self,
        boxes: Sequence[Sequence[float]],
        confidences: Sequence[float],
        vectors: Sequence[Sequence[float]] | np.ndarray,
        *,
        media_s: float,
        frame_index: int,
        width: int,
        height: int,
        qualities: Sequence[Mapping[str, float]] | None = None,
        solver: LinearAssignmentSolver | None = None,
    ) -> list[int | None]:
        """Assign track IDs to detections in the current sampled frame.

        Returns a list of track IDs (int or None for unassociated low-conf or
        shadow-suppressed detections) aligned with `boxes`.
        """
        cfg = self.cfg
        active_solver = solver or self._solver
        n_det = len(boxes)
        if len(confidences) != n_det or len(vectors) != n_det:
            raise ValueError('boxes, confidences, and vectors must have the same length')
        if qualities is not None and len(qualities) != n_det:
            raise ValueError('qualities length must match boxes length')

        q_list: Sequence[Mapping[str, float]] = (
            box_quality_metrics(boxes, width, height) if qualities is None else qualities
        )

        # Prune tracks expired past max_lost_s
        self.tracks = [t for t in self.tracks if (media_s - t.last_s) <= cfg.max_lost_s + 1e-6]
        if n_det == 0:
            for t in self.tracks:
                if t.lost_since_s is None:
                    t.lost_since_s = media_s
            return []

        vecs = [_normalize(v) for v in vectors]
        high_idx = [i for i, c in enumerate(confidences) if c >= cfg.high_conf_thresh]
        low_idx = [i for i, c in enumerate(confidences) if cfg.low_conf_thresh <= c < cfg.high_conf_thresh]

        assigned: list[int | None] = [None] * n_det
        matched_tracks: set[int] = set()
        matched_dets: set[int] = set()

        # --- Stage 1: Active & recently lost tracks (dt <= 1.5s) vs high-conf detections ---
        s1_tracks = [ti for ti, t in enumerate(self.tracks) if (media_s - t.last_s) <= 1.5 + 1e-6]
        if s1_tracks and high_idx:
            pred_boxes = [self.tracks[ti].predict_box(media_s, cfg.vel_decay_tau_s) for ti in s1_tracks]
            det_boxes = [boxes[di] for di in high_idx]
            iou_mat = box_iou_matrix(pred_boxes, det_boxes)
            cost = np.full((len(s1_tracks), len(high_idx)), LARGE_COST, dtype=np.float64)

            for r, ti in enumerate(s1_tracks):
                tr = self.tracks[ti]
                dt = max(0.0, media_s - tr.last_s)
                p_xywh = box_to_xywh(pred_boxes[r])
                h_ref = max(20.0, float(tr.xywh[3]))
                max_dist = (cfg.spatial_base_h + cfg.max_speed_h_per_s * dt) * h_ref

                for c, di in enumerate(high_idx):
                    d_xywh = box_to_xywh(boxes[di])
                    dist = float(math.hypot(d_xywh[0] - p_xywh[0], d_xywh[1] - p_xywh[1]))
                    if dist > max_dist:
                        continue
                    scale_ratio = float(d_xywh[3]) / h_ref
                    if not (0.42 <= scale_ratio <= 2.35):
                        continue

                    sim = tr.similarity(vecs[di])
                    ov = float(iou_mat[r, c])
                    q = q_list[di]
                    det_occluded = (
                        q.get('max_crowd_iou', 0.0) >= cfg.clean_crowd_iou
                        or q.get('max_crowd_overlap', 0.0) >= cfg.clean_crowd_overlap
                    )
                    gate = (
                        cfg.occluded_app_gate_cos
                        if (det_occluded and ov >= cfg.occluded_high_iou)
                        else cfg.app_gate_cos
                    )
                    if sim < gate:
                        continue

                    d_app = 1.0 - sim
                    d_dist = min(1.0, dist / max_dist)
                    d_motion = 0.7 * (1.0 - ov) + 0.3 * d_dist
                    cost[r, c] = cfg.motion_weight * d_motion + (1.0 - cfg.motion_weight) * d_app

            for r, c, _ in active_solver(cost, cfg.stage1_max_cost):
                ti, di = s1_tracks[r], high_idx[c]
                self.tracks[ti].update(boxes[di], vecs[di], q_list[di], media_s, frame_index, cfg)
                assigned[di] = self.tracks[ti].track_id
                matched_tracks.add(ti)
                matched_dets.add(di)

        # --- Stage 2: Unmatched active tracks vs low-conf detections (appearance-gated rescue) ---
        s2_tracks = [
            ti for ti, t in enumerate(self.tracks)
            if ti not in matched_tracks and (media_s - t.last_s) <= cfg.stage2_max_lost_s + 1e-6
        ]
        if s2_tracks and low_idx:
            pred_boxes = [self.tracks[ti].predict_box(media_s, cfg.vel_decay_tau_s) for ti in s2_tracks]
            det_boxes = [boxes[di] for di in low_idx]
            iou_mat = box_iou_matrix(pred_boxes, det_boxes)
            cost = np.full((len(s2_tracks), len(low_idx)), LARGE_COST, dtype=np.float64)
            for r, ti in enumerate(s2_tracks):
                tr = self.tracks[ti]
                for c, di in enumerate(low_idx):
                    ov = float(iou_mat[r, c])
                    if ov < cfg.stage2_min_iou:
                        continue
                    sim = tr.similarity(vecs[di])
                    if sim < cfg.stage2_min_cos:
                        continue
                    cost[r, c] = 0.5 * (1.0 - ov) + 0.5 * (1.0 - sim)
            for r, c, _ in active_solver(cost, 0.50):
                ti, di = s2_tracks[r], low_idx[c]
                self.tracks[ti].update(boxes[di], vecs[di], q_list[di], media_s, frame_index, cfg)
                assigned[di] = self.tracks[ti].track_id
                matched_tracks.add(ti)
                matched_dets.add(di)

        # --- Stage 3: Longer-lost tracks vs remaining high-conf detections (ReID re-linking) ---
        rem_high = [di for di in high_idx if di not in matched_dets]
        s3_tracks = [ti for ti in range(len(self.tracks)) if ti not in matched_tracks]
        if s3_tracks and rem_high:
            cost = np.full((len(s3_tracks), len(rem_high)), LARGE_COST, dtype=np.float64)
            for r, ti in enumerate(s3_tracks):
                tr = self.tracks[ti]
                dt = max(0.0, media_s - tr.last_s)
                h_ref = max(20.0, float(tr.xywh[3]))
                max_dist = (cfg.relink_base_h + cfg.relink_max_speed_h_per_s * dt) * h_ref
                for c, di in enumerate(rem_high):
                    d_xywh = box_to_xywh(boxes[di])
                    dist = float(math.hypot(d_xywh[0] - tr.xywh[0], d_xywh[1] - tr.xywh[1]))
                    if dist > max_dist:
                        continue
                    scale_ratio = float(d_xywh[3]) / h_ref
                    if not (cfg.relink_scale_ratio_min <= scale_ratio <= cfg.relink_scale_ratio_max):
                        continue
                    sim = tr.similarity(vecs[di])
                    if sim < cfg.relink_min_cos:
                        continue
                    cost[r, c] = 0.75 * (1.0 - sim) + 0.25 * min(1.0, dist / max_dist)
            for r, c, _ in active_solver(cost, 0.35):
                ti, di = s3_tracks[r], rem_high[c]
                self.tracks[ti].update(boxes[di], vecs[di], q_list[di], media_s, frame_index, cfg)
                assigned[di] = self.tracks[ti].track_id
                matched_tracks.add(ti)
                matched_dets.add(di)

        # Mark remaining tracks as lost
        for ti, tr in enumerate(self.tracks):
            if ti not in matched_tracks and tr.lost_since_s is None:
                tr.lost_since_s = media_s

        # Spawn new tracks for unmatched high-conf detections, suppressing shadow boxes
        matched_boxes = [boxes[di] for di in matched_dets]
        matched_vecs = [vecs[di] for di in matched_dets]
        unmatched_high = sorted(
            (di for di in high_idx if di not in matched_dets),
            key=lambda di: -confidences[di],
        )
        for di in unmatched_high:
            is_shadow = False
            if matched_boxes:
                b = boxes[di]
                area_b = max(1.0, (float(b[2]) - float(b[0])) * (float(b[3]) - float(b[1])))
                ious = box_iou_matrix([b], matched_boxes)[0]
                for mi, mb in enumerate(matched_boxes):
                    ix1, iy1 = max(float(b[0]), float(mb[0])), max(float(b[1]), float(mb[1]))
                    ix2, iy2 = min(float(b[2]), float(mb[2])), min(float(b[3]), float(mb[3]))
                    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
                    containment = inter / area_b
                    if ious[mi] >= cfg.spawn_suppress_iou or (
                        containment >= cfg.spawn_suppress_overlap
                        and float(np.dot(vecs[di], matched_vecs[mi])) >= 0.65
                    ):
                        is_shadow = True
                        break
            if is_shadow:
                continue
            tr = self._new_track(boxes[di], vecs[di], q_list[di], media_s, frame_index)
            assigned[di] = tr.track_id
            matched_boxes.append(boxes[di])
            matched_vecs.append(vecs[di])

        return assigned
