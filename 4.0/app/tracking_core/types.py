"""Immutable lightweight data structures for tracking_core.

Strictly depends only on Python standard library and NumPy.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import Any, Mapping, Sequence

import numpy as np

AGGREGATION_MAX = 'max'
AGGREGATION_SOFTMAX = 'softmax'
AGGREGATION_TOP2 = 'top2'
VALID_AGGREGATIONS = (AGGREGATION_MAX, AGGREGATION_SOFTMAX, AGGREGATION_TOP2)


def _finite_float(value: Any, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float, np.integer, np.floating)):
        raise ValueError(f'{name} must be a finite number')
    out = float(value)
    if not math.isfinite(out):
        raise ValueError(f'{name} must be finite')
    return out


def _as_box_tuple(box: Sequence[float]) -> tuple[float, float, float, float]:
    if len(box) != 4:
        raise ValueError('box must have 4 coordinates [x1, y1, x2, y2]')
    x1 = _finite_float(box[0], 'x1')
    y1 = _finite_float(box[1], 'y1')
    x2 = _finite_float(box[2], 'x2')
    y2 = _finite_float(box[3], 'y2')
    if x2 <= x1 or y2 <= y1:
        raise ValueError('box must satisfy x1 < x2 and y1 < y2')
    return (x1, y1, x2, y2)


@dataclass(frozen=True)
class BoxQuality:
    """Geometric and crowd-occlusion quality metrics for a single bounding box."""

    area_px: float
    aspect_ratio: float
    border_margin_px: float
    max_crowd_iou: float = 0.0
    max_crowd_overlap: float = 0.0

    def __post_init__(self) -> None:
        _finite_float(self.area_px, 'area_px')
        _finite_float(self.aspect_ratio, 'aspect_ratio')
        _finite_float(self.border_margin_px, 'border_margin_px')
        _finite_float(self.max_crowd_iou, 'max_crowd_iou')
        _finite_float(self.max_crowd_overlap, 'max_crowd_overlap')

    def to_dict(self) -> dict[str, float]:
        return {
            'area_px': float(self.area_px),
            'aspect_ratio': float(self.aspect_ratio),
            'border_margin_px': float(self.border_margin_px),
            'max_crowd_iou': float(self.max_crowd_iou),
            'max_crowd_overlap': float(self.max_crowd_overlap),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> BoxQuality:
        return cls(
            area_px=float(data['area_px']),
            aspect_ratio=float(data['aspect_ratio']),
            border_margin_px=float(data['border_margin_px']),
            max_crowd_iou=float(data.get('max_crowd_iou', 0.0)),
            max_crowd_overlap=float(data.get('max_crowd_overlap', 0.0)),
        )


@dataclass(frozen=True)
class FrameKey:
    """Stable frame identity decoupled from file paths and wall clocks."""

    media_id: str
    frame_index: int
    media_s: float
    width: int
    height: int
    media_version: str = ''
    pts: int | None = None
    time_base: tuple[int, int] | None = None

    def __post_init__(self) -> None:
        if not self.media_id:
            raise ValueError('media_id must be non-empty')
        if self.frame_index < 0:
            raise ValueError('frame_index must be >= 0')
        _finite_float(self.media_s, 'media_s')
        if self.width <= 0 or self.height <= 0:
            raise ValueError('width and height must be positive')
        if self.time_base is not None:
            if len(self.time_base) != 2 or self.time_base[0] <= 0 or self.time_base[1] <= 0:
                raise ValueError('time_base must be a pair of positive integers (num, den)')


@dataclass(frozen=True)
class Detection:
    """Single person detection on a sampled video frame."""

    box: tuple[float, float, float, float]
    confidence: float
    raw_index: int | None = None
    class_id: int = 0
    detection_kind: str = 'raw'
    retention_reason: str | None = None
    quality: BoxQuality | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, 'box', _as_box_tuple(self.box))
        conf = _finite_float(self.confidence, 'confidence')
        if conf < 0.0 or conf > 1.0:
            raise ValueError('confidence must be within [0, 1]')
        object.__setattr__(self, 'confidence', conf)


@dataclass(frozen=True)
class TrackPoint:
    """Single frame-level observation point attached to a track."""

    frame_index: int
    media_s: float
    box: tuple[float, float, float, float]
    confidence: float
    observation_id: str = ''
    local_track: str = ''
    vector: tuple[float, ...] | None = None
    quality: BoxQuality | None = None
    detection_kind: str = 'tracked'
    retention_reason: str | None = None

    def __post_init__(self) -> None:
        if self.frame_index < 0:
            raise ValueError('frame_index must be >= 0')
        object.__setattr__(self, 'media_s', _finite_float(self.media_s, 'media_s'))
        object.__setattr__(self, 'box', _as_box_tuple(self.box))
        object.__setattr__(self, 'confidence', _finite_float(self.confidence, 'confidence'))
        if self.vector is not None:
            arr = np.asarray(self.vector, dtype=np.float64)
            if arr.ndim != 1 or arr.size == 0 or not np.isfinite(arr).all():
                raise ValueError('vector must be a non-empty finite 1D sequence')
            object.__setattr__(self, 'vector', tuple(float(x) for x in arr))

    def to_record_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            'frame_index': self.frame_index,
            'media_s': self.media_s,
            'box': list(self.box),
            'confidence': self.confidence,
            'observation_id': self.observation_id,
            'local_track': self.local_track,
            'detection_kind': self.detection_kind,
        }
        if self.vector is not None:
            out['vector'] = list(self.vector)
        if self.quality is not None:
            out['quality'] = self.quality.to_dict()
        if self.retention_reason is not None:
            out['retention_reason'] = self.retention_reason
        return out


@dataclass(frozen=True)
class PrototypeSet:
    """Immutable K<=3 appearance prototype set for an observation."""

    vectors: tuple[tuple[float, ...], ...]
    aggregation: str = AGGREGATION_MAX
    encoder_version: str = ''

    def __post_init__(self) -> None:
        if self.aggregation not in VALID_AGGREGATIONS:
            raise ValueError(f'unsupported prototype aggregation: {self.aggregation!r}')
        normalized_rows = []
        dim: int | None = None
        for row in self.vectors:
            arr = np.asarray(row, dtype=np.float64)
            if arr.ndim != 1 or arr.size == 0 or not np.isfinite(arr).all():
                raise ValueError('each prototype must be a non-empty finite 1D vector')
            if dim is None:
                dim = int(arr.size)
            elif int(arr.size) != dim:
                raise ValueError('all prototypes must share the same dimension')
            normalized_rows.append(tuple(float(x) for x in arr))
        object.__setattr__(self, 'vectors', tuple(normalized_rows))

    def as_array(self) -> np.ndarray:
        if not self.vectors:
            return np.zeros((0, 0), dtype=np.float64)
        return np.asarray(self.vectors, dtype=np.float64)

    def to_list(self) -> list[list[float]]:
        return [list(v) for v in self.vectors]


@dataclass(frozen=True)
class ObservationSummary:
    """Immutable retrieval-facing summary of a tracked observation."""

    id: str
    camera_id: str = ''
    media_id: str = ''
    start: float = 0.0
    end: float = 0.0
    representative: float | None = None
    feature: tuple[float, ...] | None = None
    prototypes: PrototypeSet | None = None
    local_track: str = ''
    encoder_version: str = ''
    status: str = 'pending'
    confidence: float = 0.0

    def __post_init__(self) -> None:
        if not self.id:
            raise ValueError('observation id must be non-empty')
        start = _finite_float(self.start, 'start')
        end = _finite_float(self.end, 'end')
        if end < start:
            raise ValueError('observation end must be >= start')
        object.__setattr__(self, 'start', start)
        object.__setattr__(self, 'end', end)
        if self.feature is not None:
            arr = np.asarray(self.feature, dtype=np.float64)
            if arr.ndim != 1 or arr.size == 0 or not np.isfinite(arr).all():
                raise ValueError('feature must be a non-empty finite 1D vector')
            object.__setattr__(self, 'feature', tuple(float(x) for x in arr))

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            'id': self.id,
            'camera_id': self.camera_id,
            'media_id': self.media_id,
            'start': self.start,
            'end': self.end,
            'representative': self.representative,
            'local_track': self.local_track,
            'encoder': self.encoder_version,
            'status': self.status,
            'confidence': self.confidence,
        }
        if self.feature is not None:
            out['feature'] = list(self.feature)
        if self.prototypes is not None:
            out['prototypes'] = self.prototypes.to_list()
            out['prototype_aggregation'] = self.prototypes.aggregation
        return out

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> ObservationSummary:
        raw_protos = data.get('prototypes')
        proto_set = None
        if raw_protos:
            proto_set = PrototypeSet(
                vectors=tuple(tuple(float(x) for x in v) for v in raw_protos),
                aggregation=str(data.get('prototype_aggregation', AGGREGATION_MAX)),
                encoder_version=str(data.get('encoder', '')),
            )
        raw_feat = data.get('feature')
        feat_tuple = tuple(float(x) for x in raw_feat) if raw_feat is not None and len(raw_feat) > 0 else None
        return cls(
            id=str(data['id']),
            camera_id=str(data.get('camera_id', '')),
            media_id=str(data.get('media_id', '')),
            start=float(data.get('start', 0.0)),
            end=float(data.get('end', 0.0)),
            representative=float(data['representative']) if data.get('representative') is not None else None,
            feature=feat_tuple,
            prototypes=proto_set,
            local_track=str(data.get('local_track', '')),
            encoder_version=str(data.get('encoder', '')),
            status=str(data.get('status', 'pending')),
            confidence=float(data.get('confidence', 0.0)),
        )


@dataclass(frozen=True)
class FeedbackState:
    """Stateless snapshot of human-in-the-loop review decisions for reranking."""

    mode: str = 'none'
    seed_ids: frozenset[str] = field(default_factory=frozenset)
    positive_ids: frozenset[str] = field(default_factory=frozenset)
    negative_ids: frozenset[str] = field(default_factory=frozenset)

    def __post_init__(self) -> None:
        if self.mode not in ('none', 'feedback'):
            raise ValueError(f'unsupported feedback mode: {self.mode!r}')
        object.__setattr__(self, 'seed_ids', frozenset(self.seed_ids))
        object.__setattr__(self, 'positive_ids', frozenset(self.positive_ids))
        object.__setattr__(self, 'negative_ids', frozenset(self.negative_ids))

    @property
    def effective_positive_ids(self) -> frozenset[str]:
        return self.positive_ids - self.seed_ids

    @property
    def effective_negative_ids(self) -> frozenset[str]:
        return self.negative_ids - self.seed_ids

    @property
    def is_active(self) -> bool:
        return self.mode == 'feedback' and bool(self.effective_positive_ids or self.effective_negative_ids)


@dataclass(frozen=True)
class SpatialEdge:
    """Directed camera transition prior with optional transit window and overlap."""

    source: str
    target: str
    min_s: float | None = None
    max_s: float | None = None
    overlap_s: float = 0.0
    evidence: str = ''

    def __post_init__(self) -> None:
        if not self.source or not self.target or self.source == self.target:
            raise ValueError('SpatialEdge requires distinct non-empty source and target')

    def to_dict(self) -> dict[str, Any]:
        return {
            'from': self.source,
            'to': self.target,
            'min_s': self.min_s,
            'max_s': self.max_s,
            'overlap_s': self.overlap_s,
            'evidence': self.evidence,
        }


@dataclass(frozen=True)
class TimeEvent:
    """Observation timing coordinates in a comparable time domain."""

    camera_id: str
    time_domain: tuple[str, str] | None = None
    common_start: float | None = None
    common_end: float | None = None
    time_uncertainty: float | None = None
    time_evidence: str = ''
    time_version: int = 1
    unknown: str | None = None

    def to_dict(self) -> dict[str, Any]:
        if self.unknown is not None:
            return {'camera_id': self.camera_id, 'unknown': self.unknown}
        return {
            'camera_id': self.camera_id,
            'time_domain': list(self.time_domain) if self.time_domain is not None else None,
            'common_start': self.common_start,
            'common_end': self.common_end,
            'time_uncertainty': self.time_uncertainty,
            'time_version': self.time_version,
            'time_evidence': self.time_evidence,
        }


@dataclass(frozen=True)
class SpatiotemporalDetail:
    """Explainable per-candidate soft spatiotemporal score adjustment."""

    delta: float
    reason: str
    edge: tuple[str, str] | None = None
    gap_s: float | None = None
    u_s: float | None = None
    interval_s: tuple[float, float] | None = None
    distance_s: float | None = None
    weight: float | None = None

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {'delta': float(self.delta), 'reason': self.reason}
        if self.edge is not None:
            out['edge'] = list(self.edge)
        if self.gap_s is not None:
            out['gap_s'] = float(self.gap_s)
        if self.u_s is not None:
            out['u_s'] = float(self.u_s)
        if self.interval_s is not None:
            out['interval_s'] = list(self.interval_s)
        if self.distance_s is not None:
            out['distance_s'] = float(self.distance_s)
        if self.weight is not None:
            out['weight'] = float(self.weight)
        return out


@dataclass(frozen=True)
class ScoreBreakdown:
    """Full auditable score decomposition for one candidate observation."""

    observation_id: str
    appearance_score: float
    base_score: float
    spatiotemporal_delta: float = 0.0
    score: float | None = None
    status: str = 'pending'
    feedback_mode: str = 'none'
    spatiotemporal_mode: str = 'off'
    spatiotemporal_detail: SpatiotemporalDetail | None = None

    def __post_init__(self) -> None:
        app = _finite_float(self.appearance_score, 'appearance_score')
        base = _finite_float(self.base_score, 'base_score')
        delta = _finite_float(self.spatiotemporal_delta, 'spatiotemporal_delta')
        final = base + delta if self.score is None else _finite_float(self.score, 'score')
        object.__setattr__(self, 'appearance_score', app)
        object.__setattr__(self, 'base_score', base)
        object.__setattr__(self, 'spatiotemporal_delta', delta)
        object.__setattr__(self, 'score', final)
