"""Stateless, reversible human-in-the-loop positive/negative feedback reranking (P3.3).

Implements weighted-max-neg-bal:
    base(o)  = 0.5 * s_q(o) + 0.5 * s_pos(o)   if effective positive feedback exists
             = s_q(o)                           otherwise
    score(o) = base(o) - 0.25 * max(0.0, s_neg(o) - 0.65)  if effective negative feedback exists
             = base(o)                                      otherwise

Guarantees:
  - Enforced seed_ids exclusion prevents monitor auto-confirmed seed from polluting s_pos/s_neg.
  - Empty/rolled-back feedback or mode='none' restores exact pure automatic scores.
  - Strictly stateless: never mutates query vectors, candidate vectors, or prototypes.
"""
from __future__ import annotations

from typing import Any, Collection, Mapping, Sequence

import numpy as np

from .representation import batch_appearance_scores
from .types import FeedbackState, ObservationSummary, ScoreBreakdown

RERANK_NONE = 'none'
RERANK_FEEDBACK = 'feedback'
VALID_RERANK_MODES = (RERANK_NONE, RERANK_FEEDBACK)

QUERY_WEIGHT = 0.5
POS_WEIGHT = 0.5
NEG_WEIGHT = 0.25
NEG_MARGIN = 0.65


def monitor_seed_ids(task: Mapping[str, Any]) -> set[str]:
    """Return auto-confirmed query seed observation IDs for monitor-entry tasks."""
    if task.get('entry') == 'monitor' and task.get('anchor'):
        return {str(task['anchor'])}
    return set()


def _obs_id(obs: ObservationSummary | Mapping[str, Any]) -> str | None:
    if isinstance(obs, ObservationSummary):
        return obs.id
    oid = obs.get('id')
    return str(oid) if oid is not None else None


def _obs_encoder(obs: ObservationSummary | Mapping[str, Any]) -> str | None:
    if isinstance(obs, ObservationSummary):
        return obs.encoder_version or None
    enc = obs.get('encoder')
    return str(enc) if enc is not None else None


def _obs_status(obs: ObservationSummary | Mapping[str, Any]) -> str:
    if isinstance(obs, ObservationSummary):
        return obs.status
    return str(obs.get('status', 'pending'))


def _unit_vec(vec: Any) -> np.ndarray | None:
    if vec is None:
        return None
    arr = np.asarray(vec, dtype=np.float64)
    if arr.ndim != 1 or not arr.size:
        return None
    norm = float(np.linalg.norm(arr))
    if not np.isfinite(norm) or norm <= 1e-12:
        return None
    return arr / norm


def _obs_prototypes(obs: ObservationSummary | Mapping[str, Any]) -> list[np.ndarray]:
    if isinstance(obs, ObservationSummary):
        if obs.prototypes is not None and obs.prototypes.vectors:
            out = [u for p in obs.prototypes.vectors if (u := _unit_vec(p)) is not None]
            if out:
                return out
        u = _unit_vec(obs.feature)
        return [u] if u is not None else []

    protos = obs.get('prototypes')
    if protos:
        out = [u for p in protos if (u := _unit_vec(p)) is not None]
        if out:
            return out
    u = _unit_vec(obs.get('feature', []))
    return [u] if u is not None else []


def _obs_feature(obs: ObservationSummary | Mapping[str, Any]) -> np.ndarray | None:
    if isinstance(obs, ObservationSummary):
        return _unit_vec(obs.feature)
    return _unit_vec(obs.get('feature', []))


def _filter_seeds(
    observations: Sequence[ObservationSummary | Mapping[str, Any]],
    excluded_ids: Collection[str],
) -> list[ObservationSummary | Mapping[str, Any]]:
    if not excluded_ids:
        return list(observations)
    excluded = set(excluded_ids)
    return [o for o in observations if _obs_id(o) not in excluded]


def select_feedback_observations(
    observations: Sequence[ObservationSummary | Mapping[str, Any]],
    decisions: Mapping[str, str],
    *,
    seed_ids: Collection[str] = (),
    superseded_ids: Collection[str] = (),
    encoder_version: str | None = None,
) -> tuple[list[ObservationSummary | Mapping[str, Any]], list[ObservationSummary | Mapping[str, Any]]]:
    """Extract effective positive and negative feedback observations, excluding seeds."""
    excluded = set(seed_ids) | set(superseded_ids)
    by_id = {oid: obs for obs in observations if (oid := _obs_id(obs)) is not None}
    pos_obs: list[ObservationSummary | Mapping[str, Any]] = []
    neg_obs: list[ObservationSummary | Mapping[str, Any]] = []
    for oid, status in decisions.items():
        if oid in excluded or oid not in by_id:
            continue
        obs = by_id[oid]
        if encoder_version is not None and _obs_encoder(obs) != encoder_version:
            continue
        if status == 'confirmed':
            pos_obs.append(obs)
        elif status == 'rejected':
            neg_obs.append(obs)
    return pos_obs, neg_obs


def score_with_feedback(
    query_vec: Sequence[float] | np.ndarray,
    candidates: Sequence[ObservationSummary | Mapping[str, Any]],
    pos_observations: Sequence[ObservationSummary | Mapping[str, Any]],
    neg_observations: Sequence[ObservationSummary | Mapping[str, Any]],
    *,
    seed_ids: Collection[str] = (),
    mode: str = RERANK_FEEDBACK,
) -> np.ndarray:
    """Stateless vectorized scoring with weighted-max-neg-bal and enforced seed exclusion."""
    if mode not in VALID_RERANK_MODES:
        raise ValueError(f'unsupported rerank mode: {mode!r}')
    if not candidates:
        return np.zeros((0,), dtype=np.float64)
    q_unit = _unit_vec(query_vec)
    if q_unit is None:
        return np.full((len(candidates),), -1.0, dtype=np.float64)

    s_q = batch_appearance_scores(q_unit[None, :], candidates)[0]
    if mode == RERANK_NONE:
        return s_q

    eff_pos = _filter_seeds(pos_observations, seed_ids)
    eff_neg = _filter_seeds(neg_observations, seed_ids)

    pos_vecs = [v for o in eff_pos for v in _obs_prototypes(o)]
    if pos_vecs:
        pos_mat = np.asarray(pos_vecs, dtype=np.float64)
        s_pos = batch_appearance_scores(pos_mat, candidates).max(axis=0)
        base = QUERY_WEIGHT * s_q + POS_WEIGHT * s_pos
    else:
        base = s_q

    neg_vecs = [u for o in eff_neg if (u := _obs_feature(o)) is not None]
    if not neg_vecs:
        return base
    neg_mat = np.asarray(neg_vecs, dtype=np.float64)
    s_neg = batch_appearance_scores(neg_mat, candidates).max(axis=0)
    penalty = NEG_WEIGHT * np.maximum(0.0, s_neg - NEG_MARGIN)
    return base - penalty


def rerank_with_feedback(
    query_vec: Sequence[float] | np.ndarray,
    candidates: Sequence[ObservationSummary | Mapping[str, Any]],
    *,
    pos_observations: Sequence[ObservationSummary | Mapping[str, Any]] = (),
    neg_observations: Sequence[ObservationSummary | Mapping[str, Any]] = (),
    feedback_state: FeedbackState | None = None,
    seed_ids: Collection[str] = (),
    mode: str | None = None,
    only_pending: bool = True,
) -> list[ScoreBreakdown]:
    """Score and rank candidates returning full ScoreBreakdown records.

    When `feedback_state` is supplied without explicit `pos_observations`/`neg_observations`,
    positive and negative feedback observations are resolved from `candidates` by ID with
    `feedback_state.seed_ids` strictly excluded.
    """
    effective_mode = mode if mode is not None else (feedback_state.mode if feedback_state is not None else RERANK_NONE)
    if effective_mode not in VALID_RERANK_MODES:
        raise ValueError(f'unsupported rerank mode: {effective_mode!r}')
    if not candidates:
        return []

    combined_seeds = set(seed_ids)
    if feedback_state is not None:
        combined_seeds |= set(feedback_state.seed_ids)

    by_id = {oid: obs for obs in candidates if (oid := _obs_id(obs)) is not None}
    resolved_pos = list(pos_observations)
    resolved_neg = list(neg_observations)
    if feedback_state is not None and not resolved_pos and not resolved_neg:
        resolved_pos = [by_id[oid] for oid in feedback_state.effective_positive_ids if oid in by_id]
        resolved_neg = [by_id[oid] for oid in feedback_state.effective_negative_ids if oid in by_id]

    q_unit = _unit_vec(query_vec)
    if q_unit is None:
        auto_scores = np.full((len(candidates),), -1.0, dtype=np.float64)
    else:
        auto_scores = batch_appearance_scores(q_unit[None, :], candidates)[0]

    if effective_mode == RERANK_FEEDBACK:
        fb_scores = score_with_feedback(
            query_vec,
            candidates,
            resolved_pos,
            resolved_neg,
            seed_ids=combined_seeds,
            mode=RERANK_FEEDBACK,
        )
    else:
        fb_scores = auto_scores

    breakdowns: list[ScoreBreakdown] = []
    for idx, obs in enumerate(candidates):
        oid = _obs_id(obs) or f'idx_{idx}'
        status = _obs_status(obs)
        app_score = float(auto_scores[idx])
        use_fb = effective_mode == RERANK_FEEDBACK and (not only_pending or status == 'pending')
        base_score = float(fb_scores[idx]) if use_fb else app_score
        breakdowns.append(
            ScoreBreakdown(
                observation_id=oid,
                appearance_score=app_score,
                base_score=base_score,
                spatiotemporal_delta=0.0,
                score=base_score,
                status=status,
                feedback_mode=effective_mode if use_fb else RERANK_NONE,
                spatiotemporal_mode='off',
                spatiotemporal_detail=None,
            )
        )

    breakdowns.sort(key=lambda item: (-item.score, item.observation_id))
    return breakdowns
