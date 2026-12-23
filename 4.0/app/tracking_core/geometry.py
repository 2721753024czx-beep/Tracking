"""Pure geometry, clamping, velocity, border-contact and occlusion helpers.

Strictly depends only on Python standard library and NumPy.
"""
from __future__ import annotations

import math
from typing import Any, Sequence

import numpy as np

from .types import BoxQuality


def is_finite_number(value: Any) -> bool:
    """Return True if value is a real finite number (excluding bool)."""
    if isinstance(value, bool):
        return False
    if not isinstance(value, (int, float, np.integer, np.floating)):
        return False
    return math.isfinite(float(value))


def validate_box(box: Sequence[float]) -> tuple[float, float, float, float]:
    """Validate [x1, y1, x2, y2] ensuring finite values and positive width/height."""
    if box is None or len(box) != 4:
        raise ValueError('box must contain 4 numbers [x1, y1, x2, y2]')
    vals = [float(v) if is_finite_number(v) else math.nan for v in box]
    if not all(math.isfinite(v) for v in vals):
        raise ValueError('box coordinates must be finite numbers')
    x1, y1, x2, y2 = vals
    if x2 <= x1 or y2 <= y1:
        raise ValueError('box must satisfy x1 < x2 and y1 < y2')
    return (x1, y1, x2, y2)


def clamp_box(box: Sequence[float] | None, width: int | float, height: int | float) -> list[float] | None:
    """Clamp [x1, y1, x2, y2] to [0, width] x [0, height]; return None if degenerate or invalid."""
    if not box or len(box) != 4:
        return None
    if not is_finite_number(width) or not is_finite_number(height) or width <= 0 or height <= 0:
        return None
    vals: list[float] = []
    for v in box:
        if not is_finite_number(v):
            return None
        vals.append(float(v))
    w, h = float(width), float(height)
    x1 = max(0.0, min(w, vals[0]))
    y1 = max(0.0, min(h, vals[1]))
    x2 = max(0.0, min(w, vals[2]))
    y2 = max(0.0, min(h, vals[3]))
    if x2 <= x1 or y2 <= y1:
        return None
    return [x1, y1, x2, y2]


def box_to_xywh(box: Sequence[float]) -> np.ndarray:
    """Convert [x1, y1, x2, y2] to center-format [cx, cy, w, h] with min side 1.0."""
    x1, y1, x2, y2 = box
    w = max(1.0, float(x2) - float(x1))
    h = max(1.0, float(y2) - float(y1))
    return np.array([float(x1) + 0.5 * w, float(y1) + 0.5 * h, w, h], dtype=np.float64)


def xywh_to_box(xywh: Sequence[float] | np.ndarray) -> list[float]:
    """Convert center-format [cx, cy, w, h] back to [x1, y1, x2, y2]."""
    cx, cy, w, h = xywh
    w = max(1.0, float(w))
    h = max(1.0, float(h))
    return [float(cx - 0.5 * w), float(cy - 0.5 * h), float(cx + 0.5 * w), float(cy + 0.5 * h)]


def box_center(box: Sequence[float]) -> tuple[float, float]:
    """Return (cx, cy) center of [x1, y1, x2, y2]."""
    return (0.5 * (float(box[0]) + float(box[2])), 0.5 * (float(box[1]) + float(box[3])))


def box_area(box: Sequence[float]) -> float:
    """Return non-negative pixel area of [x1, y1, x2, y2]."""
    return max(0.0, float(box[2]) - float(box[0])) * max(0.0, float(box[3]) - float(box[1]))


def box_iou_matrix(boxes_a: Sequence[Sequence[float]] | np.ndarray,
                   boxes_b: Sequence[Sequence[float]] | np.ndarray) -> np.ndarray:
    """Compute pairwise IoU matrix of shape (len(a), len(b)) for [x1, y1, x2, y2] boxes."""
    a = np.asarray(boxes_a, dtype=np.float64).reshape(-1, 4)
    b = np.asarray(boxes_b, dtype=np.float64).reshape(-1, 4)
    if not len(a) or not len(b):
        return np.zeros((len(a), len(b)), dtype=np.float64)
    ix1 = np.maximum(a[:, None, 0], b[None, :, 0])
    iy1 = np.maximum(a[:, None, 1], b[None, :, 1])
    ix2 = np.minimum(a[:, None, 2], b[None, :, 2])
    iy2 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.maximum(0.0, ix2 - ix1) * np.maximum(0.0, iy2 - iy1)
    area_a = np.maximum(0.0, a[:, 2] - a[:, 0]) * np.maximum(0.0, a[:, 3] - a[:, 1])
    area_b = np.maximum(0.0, b[:, 2] - b[:, 0]) * np.maximum(0.0, b[:, 3] - b[:, 1])
    union = area_a[:, None] + area_b[None, :] - inter
    return np.where(union > 0.0, inter / union, 0.0)


def box_containment_matrix(boxes_a: Sequence[Sequence[float]] | np.ndarray,
                           boxes_b: Sequence[Sequence[float]] | np.ndarray) -> np.ndarray:
    """Compute pairwise intersection(a, b) / area(a) matrix of shape (len(a), len(b))."""
    a = np.asarray(boxes_a, dtype=np.float64).reshape(-1, 4)
    b = np.asarray(boxes_b, dtype=np.float64).reshape(-1, 4)
    if not len(a) or not len(b):
        return np.zeros((len(a), len(b)), dtype=np.float64)
    ix1 = np.maximum(a[:, None, 0], b[None, :, 0])
    iy1 = np.maximum(a[:, None, 1], b[None, :, 1])
    ix2 = np.minimum(a[:, None, 2], b[None, :, 2])
    iy2 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.maximum(0.0, ix2 - ix1) * np.maximum(0.0, iy2 - iy1)
    area_a = np.maximum(0.0, a[:, 2] - a[:, 0]) * np.maximum(0.0, a[:, 3] - a[:, 1])
    return np.where(area_a[:, None] > 0.0, inter / np.maximum(area_a[:, None], 1e-6), 0.0)


def border_margin_px(box: Sequence[float], width: int | float, height: int | float) -> float:
    """Minimum distance in pixels from box to any frame edge (clamped >= 0)."""
    return max(0.0, min(
        float(box[0]),
        float(box[1]),
        float(width) - float(box[2]),
        float(height) - float(box[3]),
    ))


def is_border_touching(box: Sequence[float], width: int | float, height: int | float,
                       *, margin_px: float = 2.0) -> bool:
    """Return True when the box touches or comes within margin_px of the frame boundary."""
    return border_margin_px(box, width, height) <= float(margin_px)


def estimate_velocity(
    prev_box: Sequence[float],
    curr_box: Sequence[float],
    dt_s: float,
    *,
    prev_vel: np.ndarray | None = None,
    alpha: float = 1.0,
    min_dt_s: float = 0.01,
    max_dt_s: float = 1.2,
    max_speed_h_per_s: float | None = None,
    size_damping: float = 1.0,
) -> np.ndarray:
    """Estimate xywh velocity (px/s) between two boxes separated by dt_s seconds."""
    dt = float(dt_s)
    prev_xywh = box_to_xywh(prev_box)
    curr_xywh = box_to_xywh(curr_box)
    if dt > max_dt_s:
        return np.zeros(4, dtype=np.float64)
    if dt < min_dt_s:
        if prev_vel is not None:
            return np.asarray(prev_vel, dtype=np.float64).copy()
        return np.zeros(4, dtype=np.float64)

    inst = (curr_xywh - prev_xywh) / dt
    if max_speed_h_per_s is not None:
        h_ref = max(20.0, float(curr_xywh[3]))
        speed = float(math.hypot(inst[0], inst[1]))
        limit = float(max_speed_h_per_s) * h_ref
        if speed > limit and speed > 1e-12:
            inst[:2] *= limit / speed
    inst[2:] *= float(size_damping)
    if prev_vel is not None and alpha < 1.0:
        return float(alpha) * inst + (1.0 - float(alpha)) * np.asarray(prev_vel, dtype=np.float64)
    return inst


def predict_damped_box(
    xywh: Sequence[float] | np.ndarray,
    vel: Sequence[float] | np.ndarray,
    dt_s: float,
    *,
    tau_s: float = 0.8,
    size_scale: float = 0.3,
    min_size: float = 4.0,
) -> list[float]:
    """Predict future [x1, y1, x2, y2] using exponentially damped velocity integral."""
    state = np.asarray(xywh, dtype=np.float64)
    dt = max(0.0, float(dt_s))
    if dt <= 1e-6:
        return xywh_to_box(state)
    velocity = np.asarray(vel, dtype=np.float64)
    eff_dt = tau_s * (1.0 - math.exp(-dt / max(tau_s, 1e-3)))
    pred = state.copy()
    pred[:2] += velocity[:2] * eff_dt
    pred[2:] = np.maximum(float(min_size), pred[2:] + velocity[2:] * (float(size_scale) * eff_dt))
    return xywh_to_box(pred)


def box_quality_metrics(
    boxes: Sequence[Sequence[float]] | np.ndarray,
    width: int | float,
    height: int | float,
) -> list[dict[str, float]]:
    """Compute per-box geometric and crowd-occlusion quality indicators.

    Numerically matches tracking4.features.box_quality_metrics.
    """
    arr = np.asarray(boxes, dtype=np.float64).reshape(-1, 4)
    n = len(arr)
    if n == 0:
        return []
    w = np.maximum(0.0, arr[:, 2] - arr[:, 0])
    h = np.maximum(0.0, arr[:, 3] - arr[:, 1])
    areas = w * h
    ratios = np.where(w > 1e-6, h / np.maximum(w, 1e-6), 0.0)
    margins = np.minimum.reduce([
        arr[:, 0],
        arr[:, 1],
        float(width) - arr[:, 2],
        float(height) - arr[:, 3],
    ])
    margins = np.maximum(0.0, margins)

    if n > 1:
        ix1 = np.maximum(arr[:, None, 0], arr[None, :, 0])
        iy1 = np.maximum(arr[:, None, 1], arr[None, :, 1])
        ix2 = np.minimum(arr[:, None, 2], arr[None, :, 2])
        iy2 = np.minimum(arr[:, None, 3], arr[None, :, 3])
        inter = np.maximum(0.0, ix2 - ix1) * np.maximum(0.0, iy2 - iy1)
        np.fill_diagonal(inter, 0.0)
        union = areas[:, None] + areas[None, :] - inter
        iou = np.where(union > 0.0, inter / union, 0.0)
        overlap = np.where(areas[:, None] > 0.0, inter / np.maximum(areas[:, None], 1e-6), 0.0)
        max_iou = iou.max(axis=1)
        max_overlap = overlap.max(axis=1)
    else:
        max_iou = np.zeros(n, dtype=np.float64)
        max_overlap = np.zeros(n, dtype=np.float64)

    result: list[dict[str, float]] = []
    for i in range(n):
        result.append({
            'area_px': round(float(areas[i]), 2),
            'aspect_ratio': round(float(ratios[i]), 4),
            'border_margin_px': round(float(margins[i]), 2),
            'max_crowd_iou': round(float(max_iou[i]), 4),
            'max_crowd_overlap': round(float(max_overlap[i]), 4),
        })
    return result


def box_quality_objects(
    boxes: Sequence[Sequence[float]] | np.ndarray,
    width: int | float,
    height: int | float,
) -> list[BoxQuality]:
    """Typed BoxQuality variant of box_quality_metrics."""
    return [BoxQuality.from_dict(item) for item in box_quality_metrics(boxes, width, height)]
