"""P4 soft spatiotemporal post-appearance scoring (offline-ready, default OFF).

Ported from 4.0/experiments/p4_spatiotemporal/spatiotemporal.py.

Safety invariants:
  1. Default mode is 'off' (returns exact delta=0.0 and original scores/ordering).
  2. Unknown clocks, uncalibrated domains, missing uncertainty/evidence/edges/intervals,
     or cross-domain comparisons strictly degrade to delta=0.0 with explicit reason.
  3. Never hard-deletes candidates: output length always equals input length.
  4. Bounded additive adjustment: delta in [-cap, +cap], applied once from base_score.
"""
from __future__ import annotations

from typing import Any, Callable, Mapping, Sequence

from .geometry import is_finite_number
from .types import ScoreBreakdown, SpatialEdge, SpatiotemporalDetail, TimeEvent

SPATIOTEMPORAL_OFF = 'off'
SPATIOTEMPORAL_SOFT_V1 = 'soft-v1'
VALID_SPATIOTEMPORAL_MODES = (SPATIOTEMPORAL_OFF, SPATIOTEMPORAL_SOFT_V1)
VALID_DIRECTIONS = ('after', 'before', 'both')

CAP = 0.045
SCALE_S = 2.0


def _finite(x: Any) -> bool:
    return is_finite_number(x)


def time_coordinate(media: Mapping[str, Any], second: float) -> tuple[tuple[str, str], float]:
    """Compute comparable time domain and coordinate matching tracking4.timing.coordinate."""
    offset = media.get('offset', 0)
    if media.get('start_epoch') is not None:
        return ('absolute', 'UTC'), float(media['start_epoch']) + float(offset) + float(second)
    if media.get('reference_group') and media.get('relative_start') is not None:
        return ('relative', str(media['reference_group'])), float(media['relative_start']) + float(offset) + float(second)
    return ('file', str(media['id'])), float(second)


def time_fields(media: Mapping[str, Any], observation: Mapping[str, Any]) -> dict[str, Any]:
    """Build timing fields dict matching tracking4.timing.fields."""
    domain, start = time_coordinate(media, float(observation['start']))
    _, end = time_coordinate(media, float(observation['end']))
    return {
        'time_domain': list(domain),
        'common_start': start,
        'common_end': end,
        'time_uncertainty': media.get('uncertainty'),
        'time_version': media.get('time_version', 1),
        'time_evidence': media.get('time_evidence', ''),
    }


def build_time_event(
    media: Mapping[str, Any],
    observation: Mapping[str, Any],
    *,
    fields_fn: Callable[[Mapping[str, Any], Mapping[str, Any]], Mapping[str, Any]] | None = None,
) -> dict[str, Any]:
    """Construct a comparable timing event dict (matches spatiotemporal.event).

    An absent or explicitly unknown offset cannot establish comparability.
    """
    if media.get('offset_known') is False or not _finite(media.get('offset')):
        return {'camera_id': media['camera_id'], 'unknown': 'unknown_offset'}
    if (
        not all(_finite(observation.get(k)) for k in ('start', 'end'))
        or float(observation['end']) < float(observation['start'])
    ):
        return {'camera_id': media['camera_id'], 'unknown': 'unknown_event'}
    fn = fields_fn or time_fields
    return {'camera_id': media['camera_id'], **fn(media, observation)}


def build_time_event_obj(media: Mapping[str, Any], observation: Mapping[str, Any]) -> TimeEvent:
    """Typed TimeEvent variant of build_time_event."""
    raw = build_time_event(media, observation)
    if raw.get('unknown'):
        return TimeEvent(camera_id=str(raw['camera_id']), unknown=str(raw['unknown']))
    domain = raw.get('time_domain')
    return TimeEvent(
        camera_id=str(raw['camera_id']),
        time_domain=(str(domain[0]), str(domain[1])) if domain else None,
        common_start=raw.get('common_start'),
        common_end=raw.get('common_end'),
        time_uncertainty=raw.get('time_uncertainty'),
        time_evidence=str(raw.get('time_evidence') or ''),
        time_version=int(raw.get('time_version', 1)),
        unknown=None,
    )


def compile_edges(
    edges: Sequence[SpatialEdge | Mapping[str, Any]],
) -> dict[tuple[str, str], tuple[float, float] | None]:
    """Validate and compile directed camera edges into (from, to) -> (lo, hi) | None."""
    result: dict[tuple[str, str], tuple[float, float] | None] = {}
    for edge in edges:
        if isinstance(edge, SpatialEdge):
            src, dst = edge.source, edge.target
            lo, hi, overlap = edge.min_s, edge.max_s, edge.overlap_s
        else:
            src = edge.get('from', edge.get('source'))
            dst = edge.get('to', edge.get('target'))
            lo, hi = edge.get('min_s'), edge.get('max_s')
            overlap = edge.get('overlap_s', 0)
        pair = (src, dst)
        if not src or not dst or pair[0] == pair[1] or pair in result:
            raise ValueError('invalid directed pair')
        if lo is None and hi is None and not overlap:
            result[pair] = None
            continue
        if not (
            all(_finite(v) for v in (lo, hi, overlap))
            and 0 <= lo <= hi
            and overlap >= 0
            and (not overlap or lo == 0)
        ):
            raise ValueError('invalid transit interval')
        result[pair] = (float(lo) - float(overlap), float(hi))
    return result


def _as_event_dict(ev: TimeEvent | Mapping[str, Any] | None) -> Mapping[str, Any] | None:
    if ev is None:
        return None
    if isinstance(ev, TimeEvent):
        return ev.to_dict()
    return ev


def correction(
    anchor: TimeEvent | Mapping[str, Any] | None,
    candidate: TimeEvent | Mapping[str, Any],
    graph: Mapping[tuple[str, str], tuple[float, float] | None],
    *,
    mode: str = SPATIOTEMPORAL_OFF,
    direction: str = 'both',
    cap: float = CAP,
    scale_s: float = SCALE_S,
) -> dict[str, Any]:
    """Compute bounded soft spatiotemporal score delta and explainable reason."""
    if mode not in VALID_SPATIOTEMPORAL_MODES or direction not in VALID_DIRECTIONS:
        raise ValueError('unsupported mode or direction')

    def neutral(reason: str) -> dict[str, Any]:
        return {'delta': 0.0, 'reason': reason}

    anchor_d = _as_event_dict(anchor)
    cand_d = _as_event_dict(candidate)

    if mode == SPATIOTEMPORAL_OFF or not anchor_d:
        return neutral('off' if mode == SPATIOTEMPORAL_OFF else 'no_anchor')
    if not cand_d:
        return neutral('unknown_event')

    for x in (anchor_d, cand_d):
        if x.get('unknown'):
            return neutral(str(x['unknown']))
        domain = x.get('time_domain')
        if not domain or len(domain) != 2 or not (
            tuple(domain) == ('absolute', 'UTC')
            or (domain[0] == 'relative' and domain[1] and str(x.get('time_evidence') or '').strip())
        ):
            return neutral('uncalibrated')
        if not _finite(x.get('time_uncertainty')) or float(x['time_uncertainty']) < 0:
            return neutral('unknown_error')
        if (
            not all(_finite(x.get(k)) for k in ('common_start', 'common_end'))
            or float(x['common_start']) > float(x['common_end'])
        ):
            return neutral('unknown_event')

    if tuple(anchor_d['time_domain']) != tuple(cand_d['time_domain']):
        return neutral('different_domain')

    u = float(anchor_d['time_uncertainty']) + float(cand_d['time_uncertainty'])
    options: list[dict[str, Any]] = []
    missing = 'no_edge'
    for way, src, dst in [('after', anchor_d, cand_d), ('before', cand_d, anchor_d)]:
        pair = (src['camera_id'], dst['camera_id'])
        if direction not in (way, 'both') or pair not in graph:
            continue
        interval = graph[pair]
        if interval is None:
            missing = 'no_interval'
            continue
        lo, hi = float(interval[0]), float(interval[1])
        gap = float(dst['common_start']) - float(src['common_end'])
        if not _finite(gap) or not _finite(u):
            return neutral('nonfinite')
        distance = max(lo - gap - u, gap - hi - u, 0.0)
        width = max(scale_s, (hi - lo) / 4.0)
        weight = scale_s / (scale_s + u)
        delta = cap * weight * (1.0 - 2.0 * min(distance / width, 1.0))
        options.append({
            'delta': delta,
            'reason': 'interval',
            'edge': list(pair),
            'gap_s': gap,
            'u_s': u,
            'interval_s': [lo, hi],
            'distance_s': distance,
            'weight': weight,
        })
    return max(options, key=lambda o: o['delta']) if options else neutral(missing)


def correction_detail(
    anchor: TimeEvent | Mapping[str, Any] | None,
    candidate: TimeEvent | Mapping[str, Any],
    graph: Mapping[tuple[str, str], tuple[float, float] | None],
    *,
    mode: str = SPATIOTEMPORAL_OFF,
    direction: str = 'both',
    cap: float = CAP,
    scale_s: float = SCALE_S,
) -> SpatiotemporalDetail:
    """Typed SpatiotemporalDetail variant of correction()."""
    raw = correction(anchor, candidate, graph, mode=mode, direction=direction, cap=cap, scale_s=scale_s)
    edge = raw.get('edge')
    interval = raw.get('interval_s')
    return SpatiotemporalDetail(
        delta=float(raw['delta']),
        reason=str(raw['reason']),
        edge=(str(edge[0]), str(edge[1])) if edge is not None else None,
        gap_s=raw.get('gap_s'),
        u_s=raw.get('u_s'),
        interval_s=(float(interval[0]), float(interval[1])) if interval is not None else None,
        distance_s=raw.get('distance_s'),
        weight=raw.get('weight'),
    )


def rerank_spatiotemporal(
    rows: Sequence[Mapping[str, Any]],
    anchor: TimeEvent | Mapping[str, Any] | None,
    graph: Mapping[tuple[str, str], tuple[float, float] | None],
    *,
    mode: str = SPATIOTEMPORAL_OFF,
    direction: str = 'both',
    cap: float = CAP,
    scale_s: float = SCALE_S,
) -> list[dict[str, Any]]:
    """Apply soft spatiotemporal adjustment to pending rows without ever dropping candidates."""
    if mode not in VALID_SPATIOTEMPORAL_MODES or direction not in VALID_DIRECTIONS:
        raise ValueError('unsupported mode or direction')
    output: list[dict[str, Any]] = []
    for row in rows:
        if not _finite(row['base']):
            raise ValueError('invalid base score')
        detail = (
            correction(anchor, row['event'], graph, mode=mode, direction=direction, cap=cap, scale_s=scale_s)
            if row.get('status', 'pending') == 'pending'
            else {'delta': 0.0, 'reason': 'reviewed'}
        )
        base_val = float(row['base'])
        score = base_val + detail['delta'] if detail['delta'] else base_val
        output.append({**row, 'score': score, 'detail': detail})
    return sorted(output, key=lambda r: (-r['score'], r['id']))


def apply_spatiotemporal_to_breakdowns(
    breakdowns: Sequence[ScoreBreakdown],
    events_by_id: Mapping[str, TimeEvent | Mapping[str, Any]],
    anchor: TimeEvent | Mapping[str, Any] | None,
    graph: Mapping[tuple[str, str], tuple[float, float] | None],
    *,
    mode: str = SPATIOTEMPORAL_OFF,
    direction: str = 'both',
    cap: float = CAP,
    scale_s: float = SCALE_S,
) -> list[ScoreBreakdown]:
    """Apply P4 soft spatiotemporal adjustment once onto ScoreBreakdown.base_score."""
    if mode not in VALID_SPATIOTEMPORAL_MODES or direction not in VALID_DIRECTIONS:
        raise ValueError('unsupported mode or direction')
    updated: list[ScoreBreakdown] = []
    for item in breakdowns:
        if item.status != 'pending':
            detail = SpatiotemporalDetail(delta=0.0, reason='reviewed')
        else:
            ev = events_by_id.get(item.observation_id)
            detail = correction_detail(anchor, ev, graph, mode=mode, direction=direction, cap=cap, scale_s=scale_s)
        delta = detail.delta
        final_score = item.base_score + delta if delta else item.base_score
        updated.append(
            ScoreBreakdown(
                observation_id=item.observation_id,
                appearance_score=item.appearance_score,
                base_score=item.base_score,
                spatiotemporal_delta=delta,
                score=final_score,
                status=item.status,
                feedback_mode=item.feedback_mode,
                spatiotemporal_mode=mode,
                spatiotemporal_detail=detail,
            )
        )
    updated.sort(key=lambda b: (-b.score, b.observation_id))
    return updated
