"""Quality-weighted K<=3 appearance prototypes, pure k3-max aggregation, and vectorized scoring.

Strictly enforces zero K-bias (no peak-guard, no K penalty under max aggregation) and
numerical equivalence with tracking4.representation.
"""
from __future__ import annotations

from typing import Any, Mapping, Sequence

import numpy as np

from .types import (
    AGGREGATION_MAX,
    AGGREGATION_SOFTMAX,
    AGGREGATION_TOP2,
    VALID_AGGREGATIONS,
    BoxQuality,
    ObservationSummary,
    PrototypeSet,
    TrackPoint,
)

DEFAULT_PROTOTYPE_COUNT = 3
MAX_PROTOTYPE_COUNT = 3
DEFAULT_AGGREGATION = AGGREGATION_MAX


def _extract_quality_and_conf(record: TrackPoint | Mapping[str, Any]) -> tuple[Mapping[str, Any], float]:
    if isinstance(record, TrackPoint):
        if record.quality is None:
            raise ValueError('TrackPoint missing quality metrics')
        return record.quality.to_dict(), float(record.confidence)
    q = record['quality']
    if isinstance(q, BoxQuality):
        q = q.to_dict()
    return q, float(record['confidence'])


def _extract_vector(record: TrackPoint | Mapping[str, Any]) -> Any:
    if isinstance(record, TrackPoint):
        if record.vector is None:
            raise ValueError('TrackPoint missing feature vector')
        return record.vector
    return record['vector']


def frame_quality(record: TrackPoint | Mapping[str, Any]) -> float:
    """Compute scalar frame quality weight matching tracking4.representation.frame_quality."""
    quality, confidence = _extract_quality_and_conf(record)
    ratio = max(float(quality['aspect_ratio']), 0.1)
    size = min(1.0, (float(quality['area_px']) / 12000.0) ** 0.5)
    shape = min(1.0, ratio / 1.6, 4.0 / ratio)
    border = 0.25 if float(quality['border_margin_px']) <= 2.0 else 1.0
    overlap = max(float(quality['max_crowd_iou']), float(quality.get('max_crowd_overlap', 0.0)))
    return max(0.001, confidence * size * shape * border * (1.0 - overlap) ** 2)


def normalize(vectors: Sequence[Any] | np.ndarray) -> np.ndarray:
    """L2-normalize vectors along the last axis in float64 without mutating input."""
    values = np.asarray(vectors, dtype=np.float64)
    return values / np.maximum(np.linalg.norm(values, axis=-1, keepdims=True), 1e-12)


def prototypes(
    records: Sequence[TrackPoint | Mapping[str, Any]],
    count: int = DEFAULT_PROTOTYPE_COUNT,
) -> list[list[float]]:
    """Quality-weighted K<=3 appearance prototype clustering.

    Numerically matches tracking4.representation.prototypes.
    Enforces 1 <= count <= 3 to prevent uncontrolled prototype expansion.
    """
    if isinstance(count, bool) or not isinstance(count, int) or count < 1 or count > MAX_PROTOTYPE_COUNT:
        raise ValueError(f'prototype count must be an integer in [1, {MAX_PROTOTYPE_COUNT}]')
    if not records:
        return []

    weights = np.array([frame_quality(row) for row in records], dtype=np.float64)
    vectors = normalize([_extract_vector(row) for row in records])
    keep = weights >= 0.35 * weights.max()
    weights, vectors = weights[keep], vectors[keep]
    if count == 1:
        return normalize(weights @ vectors)[None, :].tolist()

    centers = [vectors[int(weights.argmax())]]
    for _ in range(1, min(count, len(vectors))):
        distance = np.maximum(0.0, 1.0 - (vectors @ np.asarray(centers, dtype=np.float64).T).max(axis=1))
        index = int((distance * weights).argmax())
        if distance[index] < 1e-8:
            break
        centers.append(vectors[index])
    for _ in range(5):
        labels = (vectors @ np.asarray(centers, dtype=np.float64).T).argmax(axis=1)
        centers = [
            normalize(weights[labels == i] @ vectors[labels == i])
            for i in range(len(centers))
            if (labels == i).any()
        ]
    return np.asarray(centers, dtype=np.float64).tolist()


def build_prototype_set(
    records: Sequence[TrackPoint | Mapping[str, Any]],
    *,
    count: int = DEFAULT_PROTOTYPE_COUNT,
    aggregation: str = DEFAULT_AGGREGATION,
    encoder_version: str = '',
) -> PrototypeSet:
    """Build a typed immutable PrototypeSet from track records."""
    if aggregation not in VALID_AGGREGATIONS:
        raise ValueError(f'unsupported prototype aggregation: {aggregation!r}')
    vecs = prototypes(records, count=count)
    return PrototypeSet(
        vectors=tuple(tuple(float(x) for x in v) for v in vecs),
        aggregation=aggregation,
        encoder_version=encoder_version,
    )


def _unpack_observation(
    observation: ObservationSummary | Mapping[str, Any],
    default_aggregation: str,
) -> tuple[np.ndarray | None, np.ndarray | None, str]:
    """Return (proto_mat_or_None, feature_vec_or_None, aggregation)."""
    if isinstance(observation, ObservationSummary):
        if observation.prototypes is not None and observation.prototypes.vectors:
            return observation.prototypes.as_array(), None, observation.prototypes.aggregation
        feat = np.asarray(observation.feature, dtype=np.float64) if observation.feature is not None else None
        return None, feat, default_aggregation

    raw_protos = observation.get('prototypes')
    if raw_protos is not None and len(raw_protos) > 0:
        agg = observation.get('prototype_aggregation', default_aggregation)
        if agg not in VALID_AGGREGATIONS:
            raise ValueError(f'unsupported prototype aggregation: {agg!r}')
        return np.asarray(raw_protos, dtype=np.float64), None, str(agg)

    raw_feat = observation.get('feature')
    if raw_feat is None or len(raw_feat) == 0:
        return None, None, default_aggregation
    return None, np.asarray(raw_feat, dtype=np.float64), default_aggregation


def appearance_score(
    query: Sequence[float] | np.ndarray,
    observation: ObservationSummary | Mapping[str, Any],
    *,
    default_aggregation: str = DEFAULT_AGGREGATION,
) -> float:
    """Score one query vector against one observation (pure k3-max by default, zero K-bias)."""
    if default_aggregation not in VALID_AGGREGATIONS:
        raise ValueError(f'unsupported prototype aggregation: {default_aggregation!r}')
    q = normalize(query)
    proto_mat, feat, agg = _unpack_observation(observation, default_aggregation)
    if proto_mat is None:
        if feat is None or feat.size == 0:
            return -1.0
        unit_feat = normalize(feat)
        return float(q @ unit_feat) if unit_feat.any() else -1.0

    scores = normalize(proto_mat) @ q
    best = float(scores.max())
    if agg == AGGREGATION_SOFTMAX:
        return best + float(np.log(np.exp(12.0 * (scores - best)).mean())) / 12.0
    if agg == AGGREGATION_TOP2:
        return 0.8 * best + 0.2 * float(np.sort(scores)[-2:].mean())
    return best


def batch_appearance_scores(
    queries: Sequence[Sequence[float]] | np.ndarray,
    observations: Sequence[ObservationSummary | Mapping[str, Any]],
    *,
    default_aggregation: str = DEFAULT_AGGREGATION,
) -> np.ndarray:
    """Vectorized (Q, N) appearance similarity matrix matching appearance_score semantics.

    Packs single-vector and max-aggregated prototype candidates into contiguous matrix
    multiplications while preserving exact semantics for softmax, top2, and zero vectors.
    """
    if default_aggregation not in VALID_AGGREGATIONS:
        raise ValueError(f'unsupported prototype aggregation: {default_aggregation!r}')
    q_arr = np.asarray(queries, dtype=np.float64)
    if q_arr.ndim == 1:
        q_arr = q_arr[None, :]
    if q_arr.ndim != 2:
        raise ValueError('queries must be 1D or 2D')
    q_count = q_arr.shape[0]
    n_obs = len(observations)
    if q_count == 0 or n_obs == 0:
        return np.zeros((q_count, n_obs), dtype=np.float64)

    q_unit = normalize(q_arr)
    out = np.full((q_count, n_obs), -1.0, dtype=np.float64)

    single_cols: list[int] = []
    single_vecs: list[np.ndarray] = []

    max_cols: list[int] = []
    max_chunks: list[np.ndarray] = []
    max_starts: list[int] = []
    max_offset = 0

    special_entries: list[tuple[int, np.ndarray, str]] = []

    for j, obs in enumerate(observations):
        proto_mat, feat, agg = _unpack_observation(obs, default_aggregation)
        if proto_mat is None:
            if feat is None or feat.size == 0:
                continue
            norm = float(np.linalg.norm(feat))
            if not np.isfinite(norm) or norm <= 1e-12:
                continue
            single_cols.append(j)
            single_vecs.append(feat / norm)
            continue

        pmat = normalize(proto_mat)
        if agg == AGGREGATION_MAX:
            max_cols.append(j)
            max_chunks.append(pmat)
            max_starts.append(max_offset)
            max_offset += int(pmat.shape[0])
        else:
            special_entries.append((j, pmat, agg))

    if single_vecs:
        smat = np.asarray(single_vecs, dtype=np.float64)
        out[:, single_cols] = q_unit @ smat.T

    if max_chunks:
        stacked = np.vstack(max_chunks)
        dots = q_unit @ stacked.T
        reduced = np.maximum.reduceat(dots, np.asarray(max_starts, dtype=np.int64), axis=1)
        out[:, max_cols] = reduced

    for j, pmat, agg in special_entries:
        dots = q_unit @ pmat.T
        best = dots.max(axis=1)
        if agg == AGGREGATION_SOFTMAX:
            out[:, j] = best + np.log(np.exp(12.0 * (dots - best[:, None])).mean(axis=1)) / 12.0
        elif agg == AGGREGATION_TOP2:
            s = np.sort(dots, axis=1)
            out[:, j] = 0.8 * best + 0.2 * s[:, -2:].mean(axis=1)

    return out


def rank_observations(
    query: Sequence[float] | np.ndarray,
    observations: Sequence[ObservationSummary | Mapping[str, Any]],
    *,
    default_aggregation: str = DEFAULT_AGGREGATION,
) -> list[tuple[str, float]]:
    """Score and sort observations by unrounded (-score, id)."""
    if not observations:
        return []
    scores = batch_appearance_scores(query, observations, default_aggregation=default_aggregation)[0]
    pairs = []
    for obs, score in zip(observations, scores):
        oid = obs.id if isinstance(obs, ObservationSummary) else str(obs['id'])
        pairs.append((oid, float(score)))
    pairs.sort(key=lambda item: (-item[1], item[0]))
    return pairs
