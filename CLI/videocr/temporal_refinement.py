"""Recover subtitle identities and visible boundaries without running OCR again."""
from __future__ import annotations

import json
import os
import unicodedata
from bisect import bisect_left, bisect_right
from dataclasses import asdict, dataclass, field
from difflib import SequenceMatcher
from time import perf_counter
from typing import TYPE_CHECKING, Any

import av
import numpy as np

from . import utils
from .models import PredictedFrames, PredictedSubtitle
from .observations import PipelineObservations, ZoneObservations
from .refinement_frames import WindowFrames, matching_zones
from .stroke_template import Rect, StrokeResponse, StrokeTemplate, build_template, distinct_strokes, independent_levels
from .visibility import (
    TrackVisibilityProfile,
    build_track_profiles,
    parse_visibility_config,
    review_one_frame_boundaries,
    review_slow_fade_edges,
    trim_zero_visibility_tail_plateau,
)

if TYPE_CHECKING:
    from .video import Video

INITIAL_MS = 450
LIMIT_MS = 1500
WEAK_MS = 78


@dataclass
class Anchor:
    source: int
    rects: tuple[Rect, ...]
    sources: tuple[int, ...]
    members: tuple[int, ...]


@dataclass
class Track:
    subtitle: PredictedSubtitle
    original: tuple[int, int]
    start: int
    end: int
    baseline_text: str
    opening: Edge | None = None
    closing: Edge | None = None
    verified: bool = False
    switch_group: int | None = None
    short_review: str | None = None
    votes: list[PredictedFrames] = field(default_factory=list)
    absorbed: list[dict[str, Any]] = field(default_factory=list)
    preliminary: tuple[int, int] | None = None
    visibility_profile: TrackVisibilityProfile | None = None


@dataclass
class Edge:
    original: tuple[int, int]
    zone: int
    opening: bool
    base: int
    anchor: Anchor
    lo: int
    hi: int
    near: tuple[int, ...]
    outer: tuple[int, ...]
    internal: bool = False
    far_limit: int | None = None
    shifts: dict[int, tuple[int, int]] = field(default_factory=dict)
    template: StrokeTemplate | None = None
    responses: dict[int, StrokeResponse] = field(default_factory=dict)
    accepted: set[int] = field(default_factory=set)
    competition: dict[int, dict[str, Any]] = field(default_factory=dict)
    boundary: int | None = None
    uncertain: bool = False
    reason: str = 'insufficient_stroke_evidence'
    seed: int | None = None
    interior: set[int] = field(default_factory=set)
    rejected: int | None = None
    aligned: bool = True
    visual_only: bool = False
    anchor_diag: dict[str, Any] = field(default_factory=dict)
    scan_diag: dict[str, Any] = field(default_factory=dict)
    scan_accepted: set[int] = field(default_factory=set)
    overridden: dict[int, str] = field(default_factory=dict)
    seam: dict[str, Any] | None = None
    retry: dict[str, Any] = field(default_factory=dict)


@dataclass
class _DistinctEvidence:
    scores: dict[int, tuple[float, float]]
    crossfade_ok: bool


_VISUAL_EQUIV = str.maketrans('へべぺ', 'ヘベペ')
_KANA_SMALL_EQUIV = str.maketrans(
    'ぁぃぅぇぉっゃゅょゎァィゥェォッャュョヮヵヶ',
    'あいうえおつやゆよわアイウエオツヤユヨワカケ',
)
_KANA_SMALL_FOLD_MIN_LEN = 4


def identity(text: str) -> str:
    return ''.join(char for char in unicodedata.normalize('NFKC', text).casefold() if char.isalnum())


def _visual_identity(text: str) -> str:
    """Auxiliary matching key folding near-identical kana glyphs without altering output text."""
    base = identity(text).translate(_VISUAL_EQUIV)
    if len(base) >= _KANA_SMALL_FOLD_MIN_LEN:
        return base.translate(_KANA_SMALL_EQUIV)
    return base


def _geometry(frame: PredictedFrames, spec: dict[str, Any]) -> tuple[Rect, ...]:
    width, height = spec['w'], spec['h']
    sx, sy = width / spec['ocr_w'], height / spec['ocr_h']
    rects = []
    for line in frame.lines:
        points = [p for word in line if word.text.strip() for p in word.bounding_box]
        if not points or not np.isfinite(points).all():
            continue
        x, y = zip(*points)
        rect: Rect = (max(0, int(min(x) * sx)), max(0, int(min(y) * sy)),
                      min(width, int(np.ceil(max(x) * sx))), min(height, int(np.ceil(max(y) * sy))))
        if rect[2] - rect[0] >= 5 and rect[3] - rect[1] >= 5:
            rects.append(rect)
    return tuple(rects)


def _looks_alike(a: tuple[Rect, ...], b: tuple[Rect, ...]) -> bool:
    if len(a) != len(b):
        return False
    return all(
        abs((p[1] + p[3]) - (q[1] + q[3])) <= max(5, (p[3] - p[1]) * .65)
        and abs((p[0] + p[2]) - (q[0] + q[2])) <= max(10, (p[2] - p[0]) * .22)
        and .72 <= (q[2] - q[0]) / (p[2] - p[0]) <= 1.38
        for p, q in zip(a, b)
    )


def _choose_clear_text(subtitle: PredictedSubtitle, zone: ZoneObservations, threshold: float,
                       paddle: bool, post_processing: bool) -> None:
    if not paddle:
        return
    by_source: dict[int, PredictedFrames] = {}
    for frame in subtitle.frames:
        event = zone.recognition.get(frame.start_index)
        if (event is not None and event.status == 'recognized' and frame.confidence is not None and frame.confidence >= max(.88, threshold)
                and any(char.isalpha() for char in identity(frame.text))):
            by_source[event.source] = frame
    if by_source:
        subtitle.finalize_text(post_processing, evidence_frames=list(by_source.values()))


def _anchor(subtitle: PredictedSubtitle, zone: ZoneObservations, timestamps: list[float],
            opening: bool, spec: dict[str, Any], paddle: bool, threshold: float,
            anchor_diag: dict[str, Any] | None = None) -> Anchor | None:
    canonical = identity(subtitle.text)
    if not any(char.isalpha() for char in canonical):
        if anchor_diag is not None:
            anchor_diag.update(selected=False, reason='no_alpha_in_canonical', canonical=canonical)
        return None
    reviewed = set()
    picks: dict[int, tuple[int, float, tuple[Rect, ...]]] = {}
    for frame in subtitle.frames:
        event = zone.recognition.get(frame.start_index)
        if event is None or event.status != 'recognized' or identity(frame.text) != canonical:
            continue
        geometry = _geometry(frame, spec)
        if geometry:
            if getattr(event, 'review', None):
                reviewed.add(event.source)
            picks[event.source] = event.start, frame.confidence or 0., geometry
    if not picks:
        if anchor_diag is not None:
            anchor_diag.update(selected=False, reason='no_matching_recognized_geometry', canonical=canonical, frame_count=len(subtitle.frames))
        return None
    edge = timestamps[subtitle.index_start if opening else subtitle.index_end]
    cap = min(abs(timestamps[src] - edge) for src in picks) + 360
    candidates = [i for i in picks if abs(timestamps[i] - edge) <= cap]
    # Favor a clear sample shortly inside the event. The nearest OCR picture
    # often still belongs to the transition, particularly on direct switches.
    candidates.sort(key=lambda i: (
        (picks[i][1] if paddle else 1.)
        - min(.30, abs(timestamps[i] - edge - (165 if opening else -165)) / 1300)
    ), reverse=True)
    rejected_candidates: list[dict[str, Any]] = []
    for source in candidates:
        start, confidence, rects = picks[source]
        independent = tuple(sorted(i for i, (_, score, geometry) in picks.items()
                                   if (not paddle or score >= threshold or i in reviewed) and _looks_alike(rects, geometry)))
        required = max(threshold, .87 if len(canonical) <= 2 else .90)
        if paddle and source not in reviewed and confidence < required and (confidence < threshold or len(independent) < 2):
            rejected_candidates.append(dict(source=source, reason='paddle_confidence_or_independent', confidence=confidence, required=required, independent_count=len(independent)))
            continue
        visual = any(w.get('passed') and 'line' in w for w in zone.recognition[start].words)
        if not paddle and len(independent) < 2 and not visual:
            rejected_candidates.append(dict(source=source, reason='hayai_single_unconfirmed', independent_count=len(independent)))
            continue
        if len(canonical) == 1 and len(independent) < 2 and not visual:
            rejected_candidates.append(dict(source=source, reason='single_char_uncorroborated', independent_count=len(independent)))
            continue
        if anchor_diag is not None:
            anchor_diag.update(
                selected=True, source=source, start=start, confidence=confidence,
                independent_sources=list(independent), visual=visual,
                candidates_considered=len(candidates), rejected_candidates=rejected_candidates,
            )
        return Anchor(source, rects, independent, zone.recognition[start].members)
    if anchor_diag is not None:
        anchor_diag.update(selected=False, reason='all_candidates_rejected', candidates_considered=len(candidates), rejected_candidates=rejected_candidates)
    return None


def _spread(indices: list[int], limit: int) -> list[int]:
    if len(indices) <= limit:
        return indices
    return [indices[round(i * (len(indices) - 1) / (limit - 1))] for i in range(limit)]


def _edge(track: Track, opening: bool, anchor: Anchor, stamps: list[float]) -> Edge:
    base = track.start if opening else track.end - 1
    t = stamps[base]
    low = t - (INITIAL_MS if opening else 250)
    high = t + (250 if opening else INITIAL_MS)
    lo = min(bisect_left(stamps, low), anchor.source)
    hi = max(bisect_right(stamps, high), anchor.source + 1)
    source_time = stamps[anchor.source]
    close = [i for i in set(anchor.members + anchor.sources) if i != anchor.source
             and abs(stamps[i] - source_time) <= 165]
    close.sort(key=lambda i: abs(stamps[i] - source_time))
    near = tuple(dict.fromkeys(close[:3] + [anchor.source + i for i in (-3, 3, -1, 1, -2, 2)]))[:6]
    candidates = [i for i in range(bisect_left(stamps, low), bisect_right(stamps, high))
                  if (stamps[i] - t) * (1 if opening else -1) < -165]
    if track.end - track.start < 12:
        other = track.end if opening else track.start - 1
        direction = 1 if opening else -1
        candidates = sorted(set(candidates + [other + direction * i for i in (0, 2, 4)
                                              if 0 <= other + direction * i < len(stamps)]))
    return Edge(track.original, track.subtitle.zone_index, opening, base, anchor, lo, hi,
                tuple(i for i in near if 0 <= i < len(stamps)),
                tuple(sorted(_spread(candidates, 8), reverse=not opening)))


def _edge_indices(edge: Edge, stamps: list[float]) -> set[int]:
    t = stamps[edge.base]
    if edge.opening:
        return set(range(edge.lo, bisect_right(stamps, t + 250))) | {edge.anchor.source, *edge.near, *edge.outer}
    return set(range(bisect_left(stamps, t - 250), edge.hi)) | {edge.anchor.source, *edge.near, *edge.outer}


def _observed_shifts(edge: Edge, observations: ZoneObservations, spec: dict[str, Any],
                     indices: set[int]) -> dict[int, tuple[int, int]]:
    frame = observations.frames.get(edge.anchor.source)
    if frame is None or not frame.detection:
        return {}
    reference = np.asarray(utils.get_line_rects([item['poly'] for item in frame.detection]))
    if reference.size == 0:
        return {}
    widths = reference[:, 2] - reference[:, 0]
    heights = reference[:, 3] - reference[:, 1]
    if np.min(widths) <= 0 or np.min(heights) <= 0:
        return {}
    shifts = {}
    for i in indices:
        sample = observations.frames.get(i)
        if i == edge.anchor.source or sample is None or not sample.detection:
            continue
        if len(sample.detection) != len(frame.detection):
            continue
        boxes = np.asarray(utils.get_line_rects([item['poly'] for item in sample.detection]))
        if boxes.shape != reference.shape:
            continue
        delta = (boxes - reference).reshape(-1, 2, 2)
        center_shift = np.mean(delta, axis=1)
        typical = np.median(center_shift, axis=0)
        if (np.max(np.abs(center_shift - typical)) > 2
                or np.max(np.abs(typical)) > max(2, np.median(heights) * .19)
                or np.any(np.abs(delta[:, 0] - delta[:, 1]) > (reference[:, 2:] - reference[:, :2]) * .15)):
            continue
        dx = round(typical[0] * spec['w'] / spec['ocr_w'])
        dy = round(typical[1] * spec['h'] / spec['ocr_h'])
        if dx or dy:
            shifts[i] = dx, dy
    return shifts


def _evaluate(edge: Edge, images: dict[tuple[int, int], np.ndarray], indices: set[int]) -> None:
    template = edge.template
    if template is None:
        return
    for i in sorted(indices.difference(edge.responses)):
        image = images.get((edge.zone, i))
        if image is not None:
            response = template.response(*template.project(image))
            if response.level < 2 and i in edge.shifts:
                shifted = template.project_shifted(image, *edge.shifts[i])
                if shifted is not None and shifted.level == 2 and shifted.value >= max(.22, response.value + .13):
                    response = shifted
            edge.responses[i] = response

def _is_hard_cut_exterior_subplateau(
    edge: Edge,
    i: int,
    direction: int,
    previous: float,
    score: StrokeResponse,
) -> bool:
    """Detect a hard-cut cliff into a bounded dead-flat exterior sub-plateau that ends in background.

    Distinguishes static dimmed/color-shifted exterior states (sharp 1-frame drop from high
    interior amplitude into 3..12 flat frames followed by level-0 background) from:
    - genuine monotonic fades (non-flat ramp),
    - OCR late detections (exterior stays near full plateau without cliff drop), and
    - calibrated brightness changes extending across the full window (no level-0 termination).
    """
    if score.level < 1:
        return False
    high_cliff = previous >= .85 and score.value <= .86 and (previous - score.value) >= .14
    mid_cliff = score.value < .78 and (previous - score.value) >= .12
    if not (high_cliff or mid_cliff):
        return False

    base_val = score.value
    plateau_len = 0
    max_scan = 12
    while plateau_len < max_scan:
        r = edge.responses.get(i + direction * plateau_len)
        if r is None or r.level < 1 or abs(r.value - base_val) > .015:
            break
        plateau_len += 1

    min_len = 3 if high_cliff else 4
    if plateau_len < min_len:
        return False

    after = edge.responses.get(i + direction * plateau_len)
    return after is not None and after.level == 0


def _scan(edge: Edge, stamps: list[float], terminal: float, weak_ms: float = WEAK_MS) -> None:
    direction = -1 if edge.opening else 1
    lo, hi = edge.lo, edge.hi
    edge.seed = edge.rejected = None
    edge.interior.clear()
    seed = edge.anchor.source
    strong = [i for i, response in edge.responses.items() if response.level == 2
              and min(edge.original[0], seed) <= i <= max(edge.original[1] - 1, seed)]
    if not strong:
        return
    # A distant representative can certify the text. Require local support
    # before moving an endpoint with an unexamined interior.
    if abs(stamps[seed] - stamps[edge.base]) > 250:
        near = [i for i in strong if abs(stamps[i] - stamps[edge.base]) <= 250]
        if not near:
            edge.reason = 'anchor_outside_local_window'
            return
        seed = min(near, key=lambda i: abs(i - edge.base))
    if seed not in edge.responses or edge.responses[seed].level != 2:
        seed = min(strong, key=lambda i: abs(i - seed))
        if abs(stamps[seed] - stamps[edge.base]) > 250:
            return
    edge.seed = seed
    if edge.aligned and (seed - edge.anchor.source) * direction > 0:
        segment = range(edge.anchor.source, seed + direction, direction)
        if all(i in edge.responses and edge.responses[i].level == 2 for i in segment):
            edge.interior.update(segment)
    accepted = {seed}
    last_strong = seed
    previous = edge.responses[seed].value
    stop = 'visible_strokes_then_background'
    for i in range(seed + direction, lo - 1 if edge.opening else hi, direction):
        score = edge.responses.get(i)
        if score is None:
            stop = 'missing_frame'
            break
        in_exterior = i < edge.original[0] if edge.opening else i >= edge.original[1]
        if (in_exterior and edge.template is not None and edge.template.background_count == 0
                and score.value < .78 and previous > score.value + .06):
            window = [edge.responses.get(i + direction * j) for j in range(4)]
            if (all(r is not None and r.value < .78 for r in window)
                    and np.ptp([r.value for r in window]) < .02):
                stop = 'uncalibrated_background_plateau'
                break
        if in_exterior and _is_hard_cut_exterior_subplateau(edge, i, direction, previous, score):
            stop = 'hard_cut_exterior_cliff'
            break
        if edge.visual_only and score.support < .65 and previous > score.value+.08:
            # A static background can excite half the blocks across an entire real gap.
            # Require a stationary exterior plateau, not simply one weak frame.
            window = [edge.responses.get(i+direction*j) for j in range(4)]
            if (all(r is not None and r.support < .65 for r in window)
                    and np.ptp([r.value for r in window]) < .02):
                stop = 'stationary_partial_support'
                break
        if not score.level:
            # One noisy picture inside the inherited run can still be
            # bracketed by strong strokes of the same identity.
            beyond = edge.responses.get(i + direction)
            inner_time = abs(stamps[i] - stamps[i - direction])
            if (edge.original[0] < i < edge.original[1] - 1
                    and last_strong == i - direction and beyond is not None
                    and beyond.level == 2 and beyond.value >= .42 and previous >= .42
                    and score.value >= .02 and inner_time <= 55):
                accepted.add(i)
                continue
            break
        if score.level == 2:
            last_strong = i
        else:
            begin = stamps[i if edge.opening else last_strong + 1]
            end_index = last_strong if edge.opening else i + 1
            end = stamps[end_index] if end_index < len(stamps) else terminal
            # One displayed frame still qualifies at low frame rates.
            budget = max(weak_ms, (end - begin) if abs(last_strong - i) == 1 else 0)
            if end - begin > budget + .001:
                stop = 'weak_support_time_budget'
                break
            if score.value > previous + .02:
                stop = 'weak_response_trend_reversed'
                break
        accepted.add(i)
        previous = score.value

    boundary_frame = min(accepted) if edge.opening else max(accepted)
    edge.boundary = boundary_frame if edge.opening else boundary_frame + 1
    if lo <= boundary_frame + direction < hi:
        edge.rejected = boundary_frame + direction
    edge.accepted = accepted
    edge.uncertain = boundary_frame == (lo if edge.opening else hi - 1)
    edge.reason = 'video_or_window_limit' if edge.uncertain else stop


def _fine_onset(images, zone, rect, references, frames):
    """Distinguish a passing contour from a synchronized fade across a short line."""
    x, y, right, bottom = rect
    r = max(1, min(3, round((bottom-y)/18)))
    if right-x < 16+2*r or bottom-y < 8+2*r:
        return None

    def signal(index):
        a = images[zone, index][y:bottom, x:right].astype(np.float32)
        return a[r:-r, r:-r] - .25 * (a[r:-r, 2*r:] + a[r:-r, :-2*r]
                                       + a[2*r:, r:-r] + a[:-2*r, r:-r])

    proposals = []
    for ref in references:
        anchor = signal(ref)
        energy = (anchor * anchor).sum(-1)
        mask = energy > max(100, np.quantile(energy, .78))
        strips = np.array_split(np.arange(mask.shape[1]), 4)
        if any(mask[:, cols].sum() < 12 for cols in strips):
            return None
        scores = []
        for i in frames:
            ratios = (signal(i) * anchor).sum(-1) / np.maximum(1, energy)
            # The second weakest strip ignores one occlusion and requires three
            # spatially distinct regions to fade in together.
            scores.append(sorted(float(np.median(ratios[:, c][mask[:, c]])) for c in strips)[1])
        first = next((j for j, v in enumerate(scores) if v >= .012), None)
        if (first is None or first < 2 or first+1 >= len(scores)
                or max(scores[:first]) > .006 or scores[first+1] < scores[first]+.025):
            return None
        proposals.append(frames[first])
    return proposals[0] if len(set(proposals)) == 1 else None


def _review_partial_onset(edge, stamps, images, reader):
    start = edge.boundary
    if (not edge.visual_only or not edge.opening or start is None or edge.uncertain
            or len(edge.anchor.rects) != 1 or start + 3 >= edge.base):
        edge.scan_diag['partial_onset'] = dict(triggered=False, reason='precondition_not_met')
        return
    first = edge.responses[start]
    if len(first.blocks) > 4 or first.support > .7 or min(first.blocks) > .01:
        edge.scan_diag['partial_onset'] = dict(triggered=False, reason='first_frame_not_partial', blocks=len(first.blocks), support=first.support)
        return
    frames = list(range(start, min(start+5, edge.base+1)))
    if any(i not in edge.accepted or edge.responses[i].offset != (0, 0) for i in frames):
        edge.scan_diag['partial_onset'] = dict(triggered=False, reason='missing_or_shifted_frames')
        return
    references = []
    for i in range(edge.base, edge.hi):
        v = edge.responses.get(i)
        if v is None or v.level != 2 or v.offset != (0, 0) or stamps[i]-stamps[edge.base] > 250:
            break
        if i > frames[-1] and v.support >= .75 and v.value >= .55:
            references.append(i)
    if len(references) < 2:
        edge.scan_diag['partial_onset'] = dict(triggered=False, reason='insufficient_references', ref_count=len(references))
        return
    refs = (references[0], references[-1])
    needed = set(frames).union(refs)
    if not all((edge.zone, i) in images for i in needed):
        images = reader.read(needed, {edge.zone})
        if not all((edge.zone, i) in images for i in needed):
            edge.scan_diag['partial_onset'] = dict(triggered=False, reason='missing_images')
            return
    new = _fine_onset(images, edge.zone, edge.anchor.rects[0], refs, frames)
    if new is None or stamps[new]-stamps[start] > 105:
        edge.scan_diag['partial_onset'] = dict(triggered=True, applied=False, reason='fine_onset_rejected_or_over_105ms', proposed=new)
        return
    edge.retry['partial_onset'] = dict(before=start, after=new, references=refs)
    edge.scan_diag['partial_onset'] = dict(triggered=True, applied=True, before=start, after=new, references=refs)
    for overridden_f in range(start, new):
        edge.overridden[overridden_f] = 'partial_onset_review'
    edge.boundary = new
    edge.rejected = new-1
    edge.accepted.difference_update(range(start, new))
    edge.reason = 'synchronized_fine_strokes'


def _process_edges(reader: WindowFrames, edges: list[Edge], stamps: list[float], terminal: float,
                   rivals: dict[int, Edge], options: str, weak_ms: float = WEAK_MS,
                   progress_callback: Any = None) -> dict[tuple[int, int], _DistinctEvidence | None]:
    batch: list[Edge] = []
    wanted: set[int] = set()
    zones: set[int] = set()
    measured: dict[tuple[int, int], _DistinctEvidence | None] = {}
    by_id = {id(edge): edge for edge in edges}
    preceding = {id(right): by_id[left_id] for left_id, right in rivals.items()}
    capacity = max(8, min(125, 22 * 1024 * 1024 // max(1, reader.estimated_bytes_per_frame)))
    processed_edges = 0
    total_edges = len(edges)

    def process() -> None:
        images = reader.read(wanted, zones) if len(wanted) <= capacity else {}
        for edge in batch:
            anchor_ids = {edge.anchor.source, *edge.near, *edge.outer}
            local = images or reader.read(anchor_ids, {edge.zone})
            source = local.get((edge.zone, edge.anchor.source))
            if source is None:
                continue
            nearby = [local[edge.zone, i] for i in edge.near if (edge.zone, i) in local]
            outside = [local[edge.zone, i] for i in edge.outer if (edge.zone, i) in local]
            edge.template = build_template(source, nearby, outside, edge.anchor.rects)
            if edge.template is None:
                edge.scan_diag['template_status'] = 'build_template_failed'
                continue
            indices = _edge_indices(edge, stamps)
            if images:
                _evaluate(edge, images, indices)
            else:
                _evaluate_chunks(edge, reader, indices, capacity)
            reproduced = sum(r.level == 2 and r.support >= .67 and r.value >= .23 for r in edge.responses.values())
            if edge.template.clear_count < 2 and reproduced < (2 if len(edge.anchor.sources) >= 2 else 3):
                edge.scan_diag['template_status'] = 'insufficient_reproduced_strokes'
                edge.scan_diag['reproduced_count'] = reproduced
                edge.scan_diag['clear_count'] = edge.template.clear_count
                edge.responses.clear()
                edge.template = None
                continue
            edge.scan_diag['template_status'] = 'ok'
            edge.scan_diag['initial_clear_count'] = edge.template.clear_count
            edge.scan_diag['initial_background_count'] = edge.template.background_count
            _scan(edge, stamps, terminal, weak_ms)
            edge.scan_diag['initial_scan_boundary'] = edge.boundary
            edge.scan_diag['initial_scan_reason'] = edge.reason
            # If the outer samples look like a ramp themselves, seek a few
            # farther calibration points only when there is credible recovery
            # and the search does not cross into an adjacent subtitle.
            if edge.boundary is not None:
                last = min(len(stamps) - 1, edge.boundary)
                noise = np.median(edge.template.noise / np.maximum(.25, edge.template.clear - edge.template.background))
                has_competition = id(edge) in rivals or id(edge) in preceding
                if (not has_competition and not edge.internal and abs(stamps[last] - stamps[edge.base]) > 140
                        and (edge.template.background_count < 4 or noise > .035)):
                    direction = -1 if edge.opening else 1
                    far = {bisect_left(stamps, stamps[edge.base] + direction * offset)
                           for offset in (560, 700, 880, 1080, 1260, 1430, 1490)}
                    far = {
                        i for i in far
                        if 0 <= i < len(stamps) and i not in indices
                        and (edge.far_limit is None or (i >= edge.far_limit if edge.opening else i < edge.far_limit))
                    }
                    edge.scan_diag['far_recalibration_candidates'] = sorted(far)
                    if len(far) >= 2:
                        extra = reader.read(far, {edge.zone})
                        additional = [extra[edge.zone, i] for i in sorted(far, reverse=not edge.opening) if (edge.zone, i) in extra]
                        improved = build_template(source, nearby, additional + outside, edge.anchor.rects)
                        if improved is not None and improved.background_count >= 2:
                            edge.outer = tuple(sorted(set(edge.outer) | far))
                            edge.template = improved
                            edge.responses.clear()
                            edge.boundary = None
                            edge.accepted.clear()
                            edge.uncertain = False
                            if images:
                                _evaluate(edge, images, indices)
                            else:
                                _evaluate_chunks(edge, reader, indices, capacity)
                            _scan(edge, stamps, terminal, weak_ms)
                            edge.scan_diag['far_recalibration_applied'] = True
                            edge.scan_diag['far_background_count'] = improved.background_count

        for edge in batch:
            t = stamps[edge.base]
            limit = bisect_left(stamps, t - LIMIT_MS) if edge.opening else bisect_right(stamps, t + LIMIT_MS)
            rival = preceding.get(id(edge)) if edge.opening else rivals.get(id(edge))
            if rival is not None:
                limit = max(limit, rival.anchor.source + 1) if edge.opening else min(limit, rival.anchor.source)
            window_exts = 0
            while edge.uncertain and edge.boundary is not None:
                if edge.opening and edge.lo > limit:
                    new = max(limit, edge.lo - min(capacity, 20))
                    indices = set(range(new, edge.lo))
                    edge.lo = new
                elif not edge.opening and edge.hi < limit:
                    new = min(limit, edge.hi + min(capacity, 20))
                    indices = set(range(edge.hi, new))
                    edge.hi = new
                else:
                    break
                window_exts += 1
                _evaluate(edge, reader.read(indices, {edge.zone}), indices)
                _scan(edge, stamps, terminal, weak_ms)
            if window_exts:
                edge.scan_diag['window_extensions'] = window_exts

        for edge in batch:
            if id(edge) not in preceding and not edge.internal and 'H' in options:
                _review_partial_onset(edge, stamps, images, reader)
            edge.scan_accepted = set(edge.accepted)
            rival = rivals.get(id(edge))
            if rival is None or rival.boundary is None or rival.template is None or edge.template is None or edge.boundary is None:
                continue
            lo, hi = rival.boundary, edge.boundary
            if lo < hi and all((edge.zone, i) in images for i in (edge.anchor.source, rival.anchor.source, *range(lo, hi))):
                measured[id(edge), id(rival)] = _distinct_evidence(reader, edge, rival, list(range(lo, hi)), images)

    for edge in sorted(edges, key=lambda e: stamps[e.base]):
        indices = _edge_indices(edge, stamps)
        if batch and (len(wanted | indices) > capacity or min(indices) > max(wanted) + 2):
            process()
            processed_edges += len(batch)
            if progress_callback is not None:
                progress_callback(processed_edges, total_edges)
            batch, wanted, zones = [], set(), set()
        batch.append(edge)
        wanted.update(indices)
        zones.add(edge.zone)
    if batch:
        process()
        processed_edges += len(batch)
        if progress_callback is not None:
            progress_callback(processed_edges, total_edges)
    return measured


def _evaluate_chunks(edge: Edge, reader: WindowFrames, indices: set[int], capacity: int) -> None:
    ordered = sorted(indices)
    for start in range(0, len(ordered), capacity):
        chunk = set(ordered[start:start + capacity])
        _evaluate(edge, reader.read(chunk, {edge.zone}), chunk)


def _distinct_evidence(reader: WindowFrames, a: Edge, b: Edge, ids: list[int],
                       images: dict[tuple[int, int], np.ndarray] | None = None) -> _DistinctEvidence | None:
    assert a.template is not None and b.template is not None
    width = reader.zones[a.zone]['w']
    x = distinct_strokes(a.template, b.template, width)
    y = distinct_strokes(b.template, a.template, width)
    if x is None or y is None:
        return None
    left, right = a.anchor.source, b.anchor.source
    if images is None:
        images = reader.read({left, right, *ids}, {a.zone})
    if (a.zone, left) not in images or (a.zone, right) not in images:
        return None
    im_a, im_b = images[a.zone, left], images[a.zone, right]
    xa, xb, ya, yb = x.score(im_a), x.score(im_b), y.score(im_a), y.score(im_b)
    # Fit the simultaneous response of both identities. Rival strokes can
    # project negatively, so subtracting the rival's full-strength response
    # would make its gradual disappearance look like the other line arriving.
    determinant = xa * yb - xb * ya
    if xa <= .15 or yb <= .15 or determinant < .20 * xa * yb:
        return None
    # Both distinct masks must genuinely attenuate on the competing anchor;
    # one-sided drop with the rival still near full strength indicates background motion.
    if xb > .72 * xa or ya > .72 * yb:
        return None

    # Check cross-frame stability on already-loaded clear interior neighbors when available.
    a_near = [images[a.zone, i] for i in a.near
              if (a.zone, i) in images and i < b.original[0]
              and i in a.responses and a.responses[i].level == 2]
    b_near = [images[b.zone, i] for i in b.near
              if (b.zone, i) in images and i >= b.original[0]
              and i in b.responses and b.responses[i].level == 2]
    ya_near = float(np.median([y.score(im) for im in a_near])) if len(a_near) >= 2 else ya
    xb_near = float(np.median([x.score(im) for im in b_near])) if len(b_near) >= 2 else xb
    if xb_near > .72 * xa or ya_near > .72 * yb:
        return None

    crossfade_ok = (
        a.template.background_count >= 1 and b.template.background_count >= 1
        and x.count >= 2 and y.count >= 2
        and x.block_fraction >= .25 and y.block_fraction >= .25
        and xb <= .68 * xa and ya <= .68 * yb
        and xb_near <= .68 * xa and ya_near <= .68 * yb
    )
    scores = {}
    for i in ids:
        image = images.get((a.zone, i))
        if image is not None:
            vx, vy = x.score(image), y.score(image)
            scores[i] = (yb * vx - xb * vy) / determinant, (xa * vy - ya * vx) / determinant
    return _DistinctEvidence(scores, crossfade_ok)


def _ordered_boundary(scores: list[tuple[float, float]]) -> tuple[int, int]:
    """Maximize support for A*, blank*, B* in one prefix scan."""
    left = np.r_[0., np.cumsum([a for a, _ in scores])]
    right = np.r_[0., np.cumsum([b for _, b in reversed(scores)])][::-1]
    best = (-np.inf, 0, 0)
    prefix = 0
    for j in range(len(right)):
        if left[j] > left[prefix]:
            prefix = j
        candidate = float(left[prefix] + right[j]), prefix, j
        if candidate > best:
            best = candidate
    return best[1], best[2]


def _vote(response: StrokeResponse | None, allowed: bool) -> float:
    if response is None or not allowed or response.level == 0:
        return -.11
    return min(.7, response.value - .40 * response.control) - response.weak + .012


def _edge_supported(edge: Edge, index: int) -> bool:
    """Distinguish scanned-and-rejected frames from unscanned interior frames past the anchor."""
    if index in edge.interior:
        return True
    if index in edge.accepted:
        return True
    if edge.aligned and edge.seed is not None and (index - edge.seed) * (-1 if edge.opening else 1) >= 0:
        return False
    in_interior = index > edge.anchor.source if edge.opening else index < edge.anchor.source
    if not in_interior:
        return False
    response = edge.responses.get(index)
    return response is not None and response.level > 0


def _review_touching(reader: WindowFrames, a: Track, b: Track, diag_logger: Any = None) -> None:
    cut = b.start
    left, right = a.closing, b.opening

    def _log_seam(status: str, reason: str, **extra: Any) -> None:
        if diag_logger is not None and diag_logger.enabled and abs(a.end - cut) <= 2:
            diag_logger.log_candidate_record(
                'seam_decision',
                zone=left.zone if left else a.subtitle.zone_index,
                left_track_id=diag_logger.get_track_id(a),
                right_track_id=diag_logger.get_track_id(b),
                left_text=a.subtitle.text,
                right_text=b.subtitle.text,
                cut=cut,
                left_end=a.end,
                right_start=b.start,
                status=status,
                reason=reason,
                **extra,
            )

    if (a.end != cut or not a.verified or not b.verified or min(cut - a.start, b.end - cut) < 3
            or left is None or right is None or left.template is None or right.template is None
            or left.zone != right.zone):
        _log_seam(
            'skipped',
            'not_touching' if a.end != cut else (
                'unverified' if (not a.verified or not b.verified) else (
                    'track_too_short' if min(cut - a.start, b.end - cut) < 3 else 'missing_edge_or_template'
                )
            ),
        )
        return
    first, second = _visual_identity(a.subtitle.text), _visual_identity(b.subtitle.text)
    sim = SequenceMatcher(None, first, second).ratio() if (first and second) else None
    if not first or not second or (sim is not None and sim >= .85):
        _log_seam('skipped', 'empty_or_high_similarity', similarity=sim)
        return
    ids = range(cut - 3, cut + 3)
    images = reader.read(set(ids), {left.zone})
    if any((left.zone, i) not in images for i in ids):
        _log_seam('skipped', 'missing_frames')
        return
    frames = [images[left.zone, i] for i in ids]
    x = independent_levels(left.anchor.rects, frames)
    y = independent_levels(right.anchor.rects, frames[::-1])
    review: dict[str, Any] = dict(cut=cut, previous=x, following=y[::-1] if y else None, shift=0)
    left.seam = right.seam = review
    if x is None or y is None:
        _log_seam('rejected', 'independent_levels_unavailable', similarity=sim, previous=x, following=y[::-1] if y else None)
        return
    # Only transfer a weak, isolated onset/tail backed by a clear
    # same-identity neighbor. Blank, mixed and hard switches stay put.
    for shift, owner, rival in ((-1, y, x), (1, x, y)):
        if (.70 <= owner[0] <= 1.25 and .075 <= owner[1] <= .65
                and max(abs(v) for v in rival) <= .035):
            if shift == -1 and left and cut - 1 in getattr(left, 'scan_accepted', ()):
                left.overridden[cut - 1] = 'touching_seam'
            elif shift == 1 and right and cut in getattr(right, 'scan_accepted', ()):
                right.overridden[cut] = 'touching_seam'
            a.end = b.start = cut + shift
            review['shift'] = shift
            _log_seam('applied', 'weak_isolated_seam_shifted', shift=shift, similarity=sim, previous=x, following=y[::-1])
            return
    _log_seam('rejected', 'thresholds_not_met', shift=0, similarity=sim, previous=x, following=y[::-1])


def _resolve_pair(reader: WindowFrames, a: Track, b: Track,
                  measured: dict[tuple[int, int], _DistinctEvidence | None],
                  *, allow_unverified_clip: bool = True, diag_logger: Any = None) -> None:
    if a.end <= b.start:
        return
    left, right = a.closing, b.opening
    prev_a_end, prev_b_start = a.end, b.start

    def _mark_overridden() -> None:
        if left is not None:
            for f in range(a.end, prev_a_end):
                if f in getattr(left, 'scan_accepted', ()):
                    left.overridden[f] = 'pair_competition'
        if right is not None:
            for f in range(prev_b_start, b.start):
                if f in getattr(right, 'scan_accepted', ()):
                    right.overridden[f] = 'pair_competition'

    if left is None or right is None or left.template is None or right.template is None:
        if not allow_unverified_clip:
            return
        # Keep the protected part of the track without a supported proposal.
        if right is None or right.boundary is None:
            a.end = min(a.end, b.original[0])
        if left is None or left.boundary is None:
            b.start = max(b.start, a.original[1])
        _mark_overridden()
        if diag_logger is not None and diag_logger.enabled:
            diag_logger.log_candidate_record(
                'pair_competition',
                zone=a.subtitle.zone_index,
                left_track_id=diag_logger.get_track_id(a),
                right_track_id=diag_logger.get_track_id(b),
                before=[prev_a_end, prev_b_start],
                after=[a.end, b.start],
                status='unverified_clip',
            )
        return

    lo = max(a.start + 1, b.start)
    hi = min(b.end - 1, a.end)
    if hi <= lo:
        return
    ids = list(range(lo, hi))
    missing_left = {i for i in ids if i < left.anchor.source and i not in left.responses}
    missing_right = {i for i in ids if i > right.anchor.source and i not in right.responses}
    if missing_left or missing_right:
        extra = reader.read(missing_left | missing_right, {left.zone})
        if missing_left:
            _evaluate(left, extra, missing_left)
        if missing_right:
            _evaluate(right, extra, missing_right)

    different = _visual_identity(a.subtitle.text) != _visual_identity(b.subtitle.text)
    distinct: _DistinctEvidence | None = None
    if different:
        key = id(left), id(right)
        cached = measured.get(key)
        if key in measured and (cached is None or all(i in cached.scores for i in ids)):
            distinct = cached
        else:
            distinct = _distinct_evidence(reader, left, right, ids)
    if different and distinct is None:
        if a.end > b.start:
            cut = min(hi, max(lo, b.original[0]))
            a.end, b.start = cut, cut
            left.uncertain = right.uncertain = True
            left.reason = right.reason = 'ambiguous_shared_strokes'
            _mark_overridden()
            if diag_logger is not None and diag_logger.enabled:
                diag_logger.log_candidate_record(
                    'pair_competition',
                    zone=left.zone,
                    left_track_id=diag_logger.get_track_id(a),
                    right_track_id=diag_logger.get_track_id(b),
                    range=[lo, hi],
                    before=[prev_a_end, prev_b_start],
                    after=[a.end, b.start],
                    different_text=True,
                    distinct_found=False,
                    reason='ambiguous_shared_strokes',
                )
        return

    scores = []
    overlap = []
    for i in ids:
        left_ok = _edge_supported(left, i)
        right_ok = _edge_supported(right, i)
        x = _vote(left.responses.get(i), left_ok)
        y = _vote(right.responses.get(i), right_ok)
        separate = distinct.scores.get(i) if distinct else None
        if separate is not None:
            dx, dy = separate
            dx, dy = float(dx), float(dy)
            if left_ok:
                x = min(x, dx - .055)
            if right_ok:
                y = min(y, dy - .055)
            if distinct.crossfade_ok and left_ok and right_ok and min(dx, dy) >= .21 and min(x, y) >= .04:
                overlap.append(i)
        # A small prior holds the original switch when the margin is negligible.
        x += .015 if i < a.original[1] else -.015
        y += .015 if i >= b.original[0] else -.015
        scores.append((x, y))
        detail = dict(previous=x, following=y, blank=0., distinct=separate)
        left.competition[i] = right.competition[i] = detail
    i, j = _ordered_boundary(scores)
    a.end, b.start = lo + i, lo + j
    if different and distinct is not None and distinct.crossfade_ok and len(overlap) >= 2 and overlap[-1] - overlap[0] + 1 == len(overlap):
        a.end, b.start = max(a.end, overlap[-1] + 1), min(b.start, overlap[0])
        left.reason = right.reason = 'independent_crossfade'
    else:
        left.reason = right.reason = 'adjacent_track_competition'
    _mark_overridden()
    if diag_logger is not None and diag_logger.enabled:
        diag_logger.log_candidate_record(
            'pair_competition',
            zone=left.zone,
            left_track_id=diag_logger.get_track_id(a),
            right_track_id=diag_logger.get_track_id(b),
            range=[lo, hi],
            before=[prev_a_end, prev_b_start],
            after=[a.end, b.start],
            different_text=different,
            distinct_found=distinct is not None,
            crossfade_ok=distinct.crossfade_ok if distinct else False,
            overlap=overlap,
            reason=left.reason,
            votes={str(idx): left.competition[idx] for idx in ids} if diag_logger.is_enhanced else None,
        )

def _partial_at_edge(zone, track, edge, i, stamps):
    from .hayai import partial_support

    step = 1 if edge.opening else -1
    main = []
    partial = []
    for j in range(i + step, edge.anchor.source + step, step):
        if abs(stamps[j] - stamps[i]) > 200 or not _edge_supported(edge, j):
            break
        event = zone.recognition.get(j)
        if not event:
            continue
        if event.filtered_text and identity(event.filtered_text) != identity(track.subtitle.text):
            break
        for word in event.words:
            row = word.get('line')
            if row and row.get('accepted') and identity(word['text']) == identity(track.subtitle.text):
                main.append(row)
            elif row and not event.filtered_text:
                partial.append(row)
    return any(partial_support(p, m) for p in partial for m in main)


def _diagnose_blank(reader, a, b, zone=None, stamps=None):
    left, right = a.closing, b.opening
    if not (left and right and 1 <= b.start - a.end <= 2 and left.competition):
        return
    for i in range(a.end, b.start):
        vote = left.competition.get(i)
        if not vote or not vote["distinct"] or vote is not right.competition.get(i):
            continue
        side = 0 if vote["previous"] > vote["following"] else 1
        edge = (left, right)[side]
        inner = i + (-1 if side == 0 else 1)
        here = vote["distinct"][side]
        nxt = left.competition.get(inner, {}).get("distinct")
        veto = []
        if not _edge_supported(edge, i) or not edge.responses[i].level:
            veto.append("blank_or_rejected")
        if here < 0.025 or here - vote["distinct"][1 - side] <= 0.03:
            veto.append("no_separation")
        if not nxt or nxt[side] <= here + 0.04:
            veto.append("no_interior_rise")
        if not veto:
            frames = reader.read({inner, i}, {edge.zone})
            if len(frames) != 2 or np.mean(abs(frames[edge.zone, i].astype("f") - frames[edge.zone, inner])) > 42:
                veto.append("cut_or_missing")
        vote["blank_review"] = dict(
            suggest=None if veto else ("previous", "following")[side],
            veto=veto,
            required_margin=-max(vote["previous"], vote["following"]),
        )
        # Reconsider only a single contested frame, never a free-standing gap.
        if (veto or zone is None or b.start - a.end != 1 or not edge.visual_only
                or not edge.template or edge.template.background_count < 2
                or edge.responses[i].support < .8 or edge.responses[i].level != 2
                or abs(stamps[inner] - stamps[i]) > 55):
            continue
        partial = _partial_at_edge(zone, (a, b)[side], edge, i, stamps)
        if here >= (.04 if partial else .055):
            vote["blank_review"]["applied"] = "partial" if partial else "strong_strokes"
            if side:
                b.start = i
            else:
                a.end = i + 1


def _retry_switch(reader, a, b, stamps, apply):
    """Retain the first scan. Require agreement of two deeper, independent fits."""
    left, right = a.closing, b.opening
    if not (
        left
        and right
        and left.template
        and right.template
        and left.boundary
        and right.boundary
        and 0 <= b.start - a.end <= 2
        and identity(a.subtitle.text) != identity(b.subtitle.text)
        and left.reason != "independent_crossfade"
    ):
        return
    if not (
        left.reason == "ambiguous_shared_strokes"
        or left.template.background_count < 2
        or left.original[1] - left.original[0] <= 2
    ):
        return
    if (
        b.start - a.start < 10
        or b.end - b.start < 10
        or left.reason != "ambiguous_shared_strokes"
        and a.end == b.start
    ):
        return
    idx = b.start
    ids = list(range(idx - 3, idx + 3))
    pairs = [(bisect_left(stamps, stamps[idx] - d), bisect_left(stamps, stamps[idx] + d)) for d in (220, 385)]
    if len(set(pairs)) < 2 or any(i <= a.start or j >= b.end - 1 for i, j in pairs):
        return
    z = left.zone
    needed = set(ids)
    for pair in pairs:
        for i in pair:
            needed.update((i - 1, i, i + 1))
    images = reader.read(needed, {z})
    if len(images) != len(needed):
        return
    proposals = []
    left.retry = dict(before=[a.end, b.start], fits=[], status="review")
    for prev, nxt in pairs:
        twins = []
        for edge, k, outer in ((left, prev, nxt), (right, nxt, prev)):
            anchors = Anchor(k, edge.anchor.rects, (k,), (k,))
            alt = _edge(a if edge is left else b, edge.opening, anchors, stamps)
            outside = [
                images[z, o]
                for o in (outer - 1, outer, outer + 1)
                if edge.template.clear_count < 2
                or edge.reason == "ambiguous_shared_strokes"
                or not edge.template.response(*edge.template.project(images[z, o])).level
            ]
            if len(outside) < 2:
                return
            alt.template = build_template(
                images[z, k], [images[z, k - 1], images[z, k + 1]], outside, anchors.rects
            )
            if alt.template is None or alt.template.clear_count < 2:
                return
            _evaluate(alt, images, set(ids))
            twins.append(alt)
        fit = _distinct_evidence(reader, *twins, ids, images)
        if not fit:
            return
        left.retry["fits"].append(dict(sources=[prev, nxt], scores=fit.scores))
        choices = []
        for k in ids[1:-1]:
            x, y = fit.scores[k]
            px, py = fit.scores[k - 1]
            fx, fy = fit.scores[k + 1]
            if (
                k - 2 in fit.scores
                and px > 0.025
                and px > py + 0.015
                and y > 0.04
                and y > x + 0.015
                and fy > y + 0.035
                and y > py + 0.03
                and fit.scores[k - 2][0] > px + 0.025
            ):
                choices.append(k)
        if len(choices) != 1:
            return
        proposals.append(choices[0])
    cut = proposals[0]
    if len(set(proposals)) == 1 and max(abs(cut - a.end), abs(cut - b.start)) <= 2:
        left.retry.update(status="applied" if apply else "suggest", cut=cut)
        if apply:
            a.end = b.start = cut


def visual_key(text):
    """Keep punctuation positions. This key is never used as display text."""
    return unicodedata.normalize("NFKC", text).casefold().replace(" ", "")


def _variant_ranges(one, two):
    a, b = visual_key(one), visual_key(two)
    variants = "ゃや ゅゆ ょよ っつ ぁあ ぃい ぅう ぇえ ぉお ー一".split()
    if a.endswith("\n") or a.count("\n") != b.count("\n"):
        return None
    diff = []
    for line, (x, y) in enumerate(zip(a.split("\n"), b.split("\n"))):
        for tag, i, j, k, l in SequenceMatcher(None, x, y, autojunk=False).get_opcodes():
            if tag == "equal":
                continue
            if (identity(x[i:j]) or identity(y[k:l])) and not any(
                x[i:j] + y[k:l] in (pair, pair[::-1]) for pair in variants
            ):
                return None
            diff.append((line, i, j, len(x), k, l, len(y)))
    return diff


def _local_stability(reader, left, right, diff):
    # Compare corresponding glyph positions, not unrelated minima on two long lines.
    from .line_crops import _ink, _agreement

    if not diff or len(diff) > 4 or len(left.anchor.rects) != len(right.anchor.rects):
        return False
    z = left.zone
    a, b = left.anchor.source, right.anchor.source
    ids = {a, b, a + 1, b - 1}
    if a + 1 >= b - 1:
        return False
    frames = reader.read(ids, {z})
    if len(frames) != len(ids):
        return False
    for line, i, j, n, k, l, m in diff:
        if line >= len(left.anchor.rects) or min(n, m) == 0:
            return False
        intervals = []
        for box, x, y, size in ((left.anchor.rects[line], i, j, n), (right.anchor.rects[line], k, l, m)):
            u, t, v, d = box
            intervals.append((u + (v - u) * x / size, u + (v - u) * y / size, t, d))
        x0 = max(0, int(min(q[0] for q in intervals)) - 3)
        x1 = int(max(q[1] for q in intervals)) + 4
        y0 = min(q[2] for q in intervals)
        y1 = max(q[3] for q in intervals)
        ink = {f: _ink(frames[z, f][y0:y1, x0:x1]) for f in ids}
        if min(_agreement(ink[p], ink[q]) for p, q in ((a, b), (a + 1, b - 1))) < 0.80:
            return False
    return True


def _log_track_merge(
    diag_logger: Any,
    stage: str,
    zone: int,
    left: Track,
    right: Track,
    accepted: bool,
    reason: str,
    **measurements: Any,
) -> None:
    if diag_logger is None or not diag_logger.enabled:
        return
    diag_logger.log_subtitle_record(
        'merge_decision',
        stage=stage,
        zone=zone,
        left_id=diag_logger.get_track_id(left) or diag_logger.get_subtitle_id(left.subtitle),
        right_id=diag_logger.get_track_id(right) or diag_logger.get_subtitle_id(right.subtitle),
        accepted=accepted,
        reason=reason,
        measurements={
            'left_original': list(left.original),
            'right_original': list(right.original),
            'left_range': [left.start, left.end],
            'right_range': [right.start, right.end],
            'left_text': left.subtitle.text,
            'right_text': right.subtitle.text,
            'left_identity': identity(left.subtitle.text),
            'right_identity': identity(right.subtitle.text),
            'left_visual_identity': _visual_identity(left.subtitle.text),
            'right_visual_identity': _visual_identity(right.subtitle.text),
            'left_verified': left.verified,
            'right_verified': right.verified,
            **measurements,
        },
    )


def _merge_variants(reader, items, zone, threshold, paddle, post_processing, diag_logger: Any = None):
    result = []
    for item in items:
        if result:
            host = result[-1]
            left, right = host.closing, item.opening
            diff = _variant_ranges(host.subtitle.text, item.subtitle.text)
            if (
                diff is not None
                and left
                and right
                and host.verified
                and item.verified
                and host.end >= item.start
                and abs(host.original[1] - item.original[0]) < 24
                and (
                    (diff and _local_stability(reader, left, right, diff))
                    or (
                        not diff
                        and _looks_alike(left.anchor.rects, right.anchor.rects)
                        and item.original[0] in left.accepted
                        and host.original[1] - 1 in right.accepted
                    )
                )
            ):
                _log_track_merge(
                    diag_logger, 'merge_variants', host.subtitle.zone_index, host, item,
                    True, 'variant_or_punct_stability_matched', diff_count=len(diff),
                )
                _merge_track_pair(host, item, zone, threshold, paddle, post_processing)
                sources = {
                    zone.recognition[f.start_index].source: f
                    for f in host.subtitle.frames
                    if f.start_index in zone.recognition
                }
                if sources:
                    host.subtitle.finalize_text(post_processing, evidence_frames=list(sources.values()))
                continue
            elif diff is not None:
                _log_track_merge(
                    diag_logger, 'merge_variants', host.subtitle.zone_index, host, item,
                    False, 'variant_stability_or_overlap_failed', diff_count=len(diff), gap_frames=item.start - host.end,
                )
        result.append(item)
    return result


def _inspect_short(reader, item, zone, spec, stamps):
    """Conservative motion check for an unanchored one-frame reading."""
    from .line_crops import _ink, _agreement

    if item.verified or item.original[1] - item.original[0] != 1:
        return None
    event = zone.recognition.get(item.original[0])
    boxes = _track_geometry(item, spec)
    if not boxes or event is None:
        return "unverified"
    if any(t <= 1 or b >= spec["h"] - 1 for _, t, _, b in boxes):
        return "roi_clipped"
    if _has_independent_text_evidence(reader, item, zone, spec, stamps):
        return "independent"
    z = item.subtitle.zone_index
    i = event.source
    if i < 1 or i + 1 >= len(stamps):
        return "unknown"
    frames = reader.read({i - 1, i, i + 1}, {z})
    if len(frames) != 3:
        return "unknown"
    for x, y, r, b in boxes:
        h = b - y
        pad = min(10, max(3, h // 2))
        l, t = max(0, x - pad), max(0, y - pad)
        images = [_ink(frames[z, k][t : b + pad, l : r + pad]) for k in (i - 1, i, i + 1)]
        mask = np.zeros(images[1].shape[:2], dtype=bool)
        mask[y - t : b - t, x - l : r - l] = True
        matches = 0
        for other in (images[0], images[2]):
            best = max(
                (_agreement(images[1][~mask], np.roll(other, (dy, dx), (0, 1))[~mask]), dy, dx)
                for dy in range(-pad, pad + 1, 2)
                for dx in range(-pad, pad + 1, 2)
            )
            score, dy, dx = best
            shifted = np.roll(other, (dy, dx), (0, 1))
            still = _agreement(images[1][mask], other[mask])
            if score > 0.52 and _agreement(images[1][mask], shifted[mask]) > max(0.58, still + 0.28):
                matches += 1
        if matches != 2:
            return "review"
    return "background_motion"


def _intersects(a: Rect, b: Rect) -> bool:
    dx = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    dy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    return dx * dy >= (a[2] - a[0]) * (a[3] - a[1]) * .32


def _fragment_compatible(fragment: Track, anchor: Track, zone: ZoneObservations, duration: float,
                         spec: dict[str, Any]) -> bool:
    if duration > 300.001 or not anchor.verified or fragment is anchor:
        return False
    left, right = max(fragment.original[0], anchor.start), min(fragment.original[1], anchor.end)
    if right <= left or (right - left) / (fragment.original[1] - fragment.original[0]) < .66:
        return False
    text, full = identity(fragment.subtitle.text), identity(anchor.subtitle.text)
    if not full or text == full:
        return False
    if text.isdigit() and len(text)>1 and text not in full:
        return False
    match = SequenceMatcher(None, text, full, autojunk=False)
    aligned = bool(text) and (text in full or match.ratio() >= .62)
    for frame in fragment.subtitle.frames:
        event = zone.recognition.get(frame.start_index)
        if event is None:
            return False
        edges = [e for e in (anchor.opening, anchor.closing) if e and event.source in e.accepted]
        geometry = _geometry(frame, spec)
        if not edges or not geometry:
            return False
        for edge in edges:
            response = edge.responses[event.source]
            matched = all(any(_intersects(rect, box) for box in edge.anchor.rects) for rect in geometry)
            if not matched:
                continue
            if aligned:
                if text in full and len(text) * 1.6 < len(full) and len(geometry) == len(edge.anchor.rects) == 1:
                    start = full.find(text)
                    fraction = (start + len(text) / 2) / len(full)
                    x0, _, x1, _ = edge.anchor.rects[0]
                    px = ((geometry[0][0] + geometry[0][2]) / 2 - x0) / max(1, x1 - x0)
                    if abs(px - fraction) > .42 and abs(px - (1 - fraction)) > .42:
                        continue
                break
            if (duration <= 115 and len(text) <= max(2, len(full) // 2)
                    and response.support >= .64
                    and (response.level == 2 or text.isdigit() or not text)):
                break
            if duration <= 65 and response.level == 2 and response.support >= .80 and frame.confidence is not None and frame.confidence < .95:
                break
        else:
            return False
    return True


def _boundary_time(index: int, stamps: list[float], terminal: float) -> float:
    return stamps[index] if index < len(stamps) else terminal


def _track_geometry(track: Track, spec: dict[str, Any]) -> tuple[Rect, ...]:
    if track.opening and track.opening.anchor.rects:
        return track.opening.anchor.rects
    if track.closing and track.closing.anchor.rects:
        return track.closing.anchor.rects
    rects: list[Rect] = []
    for frame in track.subtitle.frames:
        rects.extend(_geometry(frame, spec))
    return tuple(rects)


def _boxes_intersect(a: tuple[Rect, ...], b: tuple[Rect, ...]) -> bool:
    return any(_intersects(p, q) or _intersects(q, p) for p in a for q in b)


def _has_independent_text_evidence(reader: WindowFrames, track: Track, zone: ZoneObservations,
                                   spec: dict[str, Any], stamps: list[float]) -> bool:
    """Check whether an unverified track shows reproducible, background-contrasted text strokes."""
    best: tuple[float, int, tuple[Rect, ...]] | None = None
    for frame in track.subtitle.frames:
        event = zone.recognition.get(frame.start_index)
        if event is None:
            continue
        geometry = _geometry(frame, spec)
        if not geometry:
            continue
        if best is None or (frame.confidence or 0.) > best[0]:
            best = frame.confidence or 0., event.source, geometry
    if best is None:
        return False
    _, source, rects = best
    zone_index = track.subtitle.zone_index
    orig0, orig1 = track.original
    near_ids = [i for i in (source - 2, source - 1, source + 1, source + 2) if 0 <= i < len(stamps)]
    outer_before = [i for i in range(max(0, orig0 - 6), max(0, orig0 - 1)) if i < orig0]
    outer_after = [i for i in range(min(len(stamps), orig1 + 1), min(len(stamps), orig1 + 6)) if i >= orig1]
    outer_ids = _spread(outer_before, 4) + _spread(outer_after, 4)
    eval_ids = set(range(max(0, orig0 - 1), min(len(stamps), orig1 + 1))) | {source}
    needed = eval_ids | set(near_ids) | set(outer_ids)
    images = reader.read(needed, {zone_index})
    src_im = images.get((zone_index, source))
    if src_im is None:
        return False
    nearby = [images[zone_index, i] for i in near_ids if (zone_index, i) in images]
    outside = [images[zone_index, i] for i in outer_ids if (zone_index, i) in images]
    tpl = build_template(src_im, nearby, outside, rects)
    if tpl is None or tpl.background_count < 2:
        return False
    reproduced = 0
    for i in sorted(eval_ids):
        im = images.get((zone_index, i))
        if im is None:
            continue
        resp = tpl.response(*tpl.project(im))
        if resp.level == 2 and resp.support >= .67 and resp.value >= .23:
            reproduced += 1
    return reproduced >= 2


def _rects_total_area(rects: tuple[Rect, ...]) -> int:
    return sum(max(0, r[2] - r[0]) * max(0, r[3] - r[1]) for r in rects)


def _visual_key_folded(text: str) -> str:
    """Punctuation-preserving visual key with safe small-kana folding for >= 4-char bodies."""
    key = visual_key(text).translate(_VISUAL_EQUIV)
    if len(identity(text)) >= _KANA_SMALL_FOLD_MIN_LEN:
        return key.translate(_KANA_SMALL_EQUIV)
    return key


def _same_line_fade_box_overlap(a: Track, b: Track) -> tuple[bool, dict[str, Any]]:
    """Fallback spatial+temporal check for identical-text tracks whose DET box shrank during fade."""
    # Preserve punctuation-variant rules (300ms cap, punctuation text selection, hard-switch guard)
    # by requiring identical punctuation-preserving text (or small-kana-only variant on >=4-char text).
    if _visual_key_folded(a.subtitle.text) != _visual_key_folded(b.subtitle.text):
        return False, {'reason': 'punctuation_differs_defer_to_short_punct'}
    left, right = a.closing, b.opening
    if not (left and right and left.anchor.rects and right.anchor.rects):
        return False, {'reason': 'missing_anchor_rects'}
    rects_l, rects_r = left.anchor.rects, right.anchor.rects
    if len(rects_l) != len(rects_r):
        return False, {'reason': 'line_count_mismatch'}

    overlap = min(a.end, b.end) - max(a.start, b.start)
    len_a = max(1, a.end - a.start)
    len_b = max(1, b.end - b.start)
    min_len = min(len_a, len_b)
    overlap_ratio = overlap / min_len if overlap > 0 else 0.0
    orig_min_len = min(max(1, a.original[1] - a.original[0]), max(1, b.original[1] - b.original[0]))

    # Require genuine mutual temporal bridging across the raw OCR seam (no real blank gap)
    # and high post-scan overlap (or short <=3f raw fragment heavily overlapped by its twin).
    mutual_bridge = (a.end >= b.original[0]) and (b.start <= a.original[1])
    high_overlap = (overlap_ratio >= 0.70 and overlap >= 2) or (
        orig_min_len <= 3 and overlap >= 2 and overlap_ratio >= 0.50
    )
    metrics: dict[str, Any] = {
        'overlap_frames': overlap,
        'overlap_ratio': round(overlap_ratio, 4),
        'orig_min_len': orig_min_len,
        'mutual_bridge': mutual_bridge,
    }
    if not (mutual_bridge and high_overlap):
        metrics['reason'] = 'insufficient_overlap_or_gap'
        return False, metrics

    for p, q in zip(rects_l, rects_r):
        x1, y1, r1, b1 = p
        x2, y2, r2, b2 = q
        w1, h1 = max(1, r1 - x1), max(1, b1 - y1)
        w2, h2 = max(1, r2 - x2), max(1, b2 - y2)
        h_max, h_min = max(h1, h2), min(h1, h2)
        w_min = min(w1, w2)
        v_center_diff = abs((y1 + b1) * 0.5 - (y2 + b2) * 0.5)
        v_overlap = max(0, min(b1, b2) - max(y1, y2))
        h_overlap = max(0, min(r1, r2) - max(x1, x2))
        if v_center_diff > max(12.0, 0.55 * h_max):
            metrics['reason'] = 'vertical_center_mismatch'
            return False, metrics
        if v_overlap < 0.35 * h_min:
            metrics['reason'] = 'vertical_overlap_insufficient'
            return False, metrics
        if h_min / h_max < 0.45:
            metrics['reason'] = 'height_ratio_too_small'
            return False, metrics
        if h_overlap < 0.45 * w_min:
            metrics['reason'] = 'horizontal_overlap_insufficient'
            return False, metrics

    metrics['reason'] = 'ok'
    return True, metrics


def _merge_track_pair(target: Track, later: Track, zone: ZoneObservations, threshold: float,
                      paddle: bool, post_processing: bool, *, prefer_wider_opening: bool = False) -> None:
    """Merge a following continuous track into target, preferring outer locally calibrated edges."""
    if target.opening is None or target.opening.boundary is None:
        if later.opening is not None and later.opening.boundary is not None:
            target.start = min(target.original[0], later.start)
            target.opening = later.opening
        else:
            target.start = min(target.start, later.start)
    elif (
        prefer_wider_opening
        and later.opening is not None
        and later.opening.boundary is not None
        and later.opening.template is not None
        and (
            later.start < target.start
            or (
                later.start <= target.start
                and _rects_total_area(later.opening.anchor.rects) >= 1.25 * max(1, _rects_total_area(target.opening.anchor.rects))
                and (
                    target.opening.template is None
                    or later.opening.template.background_count >= min(2, target.opening.template.background_count)
                )
            )
        )
    ):
        target.start = later.start
        target.opening = later.opening
    elif (
        target.original[1] - target.original[0] <= 4
        and (target.opening.template is None or target.opening.template.background_count < 2 or target.opening.uncertain)
        and later.opening is not None
        and later.opening.boundary is not None
        and later.opening.template is not None
        and later.opening.template.background_count >= 2
        and not later.opening.uncertain
        and later.start <= target.original[0]
    ):
        target.start = later.start
        target.opening = later.opening
    # A short final crop may contain mostly background. Keep the main mask
    # for competition with the next line only if it covers the entire tail.
    covered_tail = (
        later.original[1] - later.original[0] <= 4
        and later.closing is not None
        and (later.closing.template is None or later.closing.template.background_count < 2 or later.closing.uncertain)
        and target.closing is not None and target.closing.template is not None
        and target.closing.template.background_count >= 2 and not target.closing.uncertain
        and target.closing.boundary is not None and target.end >= later.original[1]
        and all(i in target.closing.accepted for i in range(*later.original))
    )
    if not covered_tail and later.closing is not None and later.closing.boundary is not None:
        # Use the later, locally calibrated endpoint for the
        # joined track. Its evidence supersedes the older tail.
        target.end = later.end
        target.closing = later.closing
    elif target.closing is not None and target.closing.boundary is not None:
        target.end = max(target.end, later.original[1])
    else:
        target.end = max(target.end, later.end)
    target.original = min(target.original[0], later.original[0]), max(target.original[1], later.original[1])
    target.absorbed.extend(later.absorbed)
    target.votes.extend(later.votes)

    different_text = identity(target.subtitle.text) != identity(later.subtitle.text)
    seen = {f.start_index: f for f in target.subtitle.frames}
    for f in later.subtitle.frames:
        seen.setdefault(f.start_index, f)
    target.subtitle.frames = [seen[k] for k in sorted(seen)]
    if different_text:
        _choose_clear_text(target.subtitle, zone, threshold, paddle, post_processing)
        if not paddle:
            target.subtitle.finalize_text(post_processing)
        target.baseline_text = target.subtitle.text


def _reconcile_tentative_splits(reader: WindowFrames, tracks: list[Track], zone: ZoneObservations,
                                threshold: float, paddle: bool, post_processing: bool,
                                measured: dict[tuple[int, int], _DistinctEvidence | None],
                                diag_logger: Any = None) -> list[Track]:
    """Revert candidate close-text splits when stroke templates show no real visual switch."""
    result: list[Track] = []
    for track in tracks:
        if (result and track.switch_group is not None and result[-1].switch_group == track.switch_group
                and result[-1].verified and track.verified
                and result[-1].closing and track.opening
                and result[-1].closing.template is not None and track.opening.template is not None
                and _looks_alike(result[-1].closing.anchor.rects, track.opening.anchor.rects)):
            last = result[-1]
            left, right = last.closing, track.opening
            assert left is not None and right is not None
            split_end = track.original[0]
            split_start = last.original[1] - 1
            if (split_end in left.accepted and split_start in right.accepted
                    and left.responses[split_end].level == 2 and right.responses[split_start].level == 2):
                lo = max(last.start + 1, track.start)
                hi = min(track.end - 1, last.end)
                ids = list(range(lo, hi)) if hi > lo else [split_start, split_end]
                key = id(left), id(right)
                if key in measured and (measured[key] is None or all(i in measured[key].scores for i in ids)):
                    distinct = measured[key]
                else:
                    distinct = _distinct_evidence(reader, left, right, ids)
                    measured[key] = distinct
                if distinct is None:
                    # A single-character switch in a long line can change fewer than
                    # 32 pixels yet still cause a sharp mutual drop in the changed block.
                    a_src, b_src = left.anchor.source, right.anchor.source
                    miss_l = {b_src} - set(left.responses)
                    miss_r = {a_src} - set(right.responses)
                    if miss_l or miss_r:
                        extra = reader.read(miss_l | miss_r, {left.zone})
                        if miss_l:
                            _evaluate(left, extra, miss_l)
                        if miss_r:
                            _evaluate(right, extra, miss_r)
                    r_a_on_b = left.responses.get(b_src)
                    r_b_on_a = right.responses.get(a_src)
                    local_switch = (
                        r_a_on_b is not None and r_b_on_a is not None
                        and r_a_on_b.blocks.size > 0 and r_b_on_a.blocks.size > 0
                        and float(np.min(r_a_on_b.blocks)) <= .58
                        and float(np.min(r_b_on_a.blocks)) <= .58
                    )
                    if not local_switch:
                        _log_track_merge(
                            diag_logger, 'reconcile_tentative_splits', left.zone, last, track,
                            True, 'no_visual_switch_reverted_split', switch_group=track.switch_group,
                        )
                        _merge_track_pair(last, track, zone, threshold, paddle, post_processing)
                        continue
                    _log_track_merge(
                        diag_logger, 'reconcile_tentative_splits', left.zone, last, track,
                        False, 'local_block_switch_confirmed', switch_group=track.switch_group,
                    )
                else:
                    _log_track_merge(
                        diag_logger, 'reconcile_tentative_splits', left.zone, last, track,
                        False, 'distinct_strokes_switch_confirmed', switch_group=track.switch_group,
                    )
            else:
                _log_track_merge(
                    diag_logger, 'reconcile_tentative_splits', left.zone, last, track,
                    False, 'split_seam_not_level2_accepted', switch_group=track.switch_group,
                )
        result.append(track)
    return result


def _continuous_partial_line(a: Track, b: Track) -> bool:
    """A cropped punctuation margin can shorten one DET box while both readings stay identical."""
    left, right = a.closing, b.opening
    if not (left and right and left.visual_only and right.visual_only
            and identity(a.subtitle.text) and len(left.anchor.rects) == len(right.anchor.rects) == 1):
        return False
    if visual_key(a.subtitle.text) != visual_key(b.subtitle.text):
        # A lone punctuation variant at the tail must end with the main mask.
        if (b.original[1] - b.original[0] != 1 or a.original[1] != b.original[0]
                or a.end != b.end or identity(a.subtitle.text) != identity(b.subtitle.text)):
            return False
    (x, y, r, t), (l, u, v, w) = left.anchor.rects[0], right.anchor.rects[0]
    h = max(t-y, w-u)
    if (abs(t-w) + abs(y-u) > .42*h or min(abs(x-l), abs(r-v)) > .32*h
            or min(r,v)-max(x,l) < .5*max(r-x,v-l) or max(abs(x-l),abs(r-v)) > 1.5*h):
        return False
    # Require both templates on every frame of the gap, including the two seam frames.
    return all(i in edge.accepted and edge.responses[i].level == 2 and edge.responses[i].support >= .8
               for edge in (left,right) for i in range(a.original[1]-1,b.original[0]+1))


def _coalesce_tracks(tracks: list[Track], zone: ZoneObservations, threshold: float,
                     paddle: bool, post_processing: bool, diag_logger: Any = None, pass_name: str = 'coalesce_tracks') -> list[Track]:
    result: list[Track] = []
    for track in tracks:
        if result and _visual_identity(result[-1].subtitle.text) == _visual_identity(track.subtitle.text):
            last = result[-1]
            z = last.subtitle.zone_index
            has_edges = bool(last.closing and track.opening and last.verified and track.verified)
            overlap_or_touch = has_edges and (
                last.end > track.start or (
                    last.end == track.start and track.start in last.closing.accepted
                    and track.start - 1 in track.opening.accepted
                )
            )
            alike = bool(last.closing and track.opening and _looks_alike(last.closing.anchor.rects, track.opening.anchor.rects))
            partial_cont = _continuous_partial_line(last, track) if has_edges else False
            fade_overlap, fade_overlap_metrics = (
                _same_line_fade_box_overlap(last, track)
                if (has_edges and overlap_or_touch and not alike and not partial_cont)
                else (False, None)
            )
            if has_edges and overlap_or_touch and (alike or partial_cont or fade_overlap):
                merge_reason = (
                    'looks_alike_overlap' if alike
                    else ('continuous_partial_line' if partial_cont else 'same_text_high_overlap_fallback')
                )
                _log_track_merge(
                    diag_logger, pass_name, z, last, track, True,
                    merge_reason,
                    overlap_frames=last.end - track.start, rect_alike=alike,
                    partial_continuous=partial_cont, fade_box_overlap=fade_overlap,
                    fade_box_metrics=fade_overlap_metrics,
                )
                _merge_track_pair(
                    last, track, zone, threshold, paddle, post_processing,
                    prefer_wider_opening=fade_overlap,
                )
                continue
            if (not last.verified and track.opening and track.verified
                    and all(i in track.opening.accepted for i in range(*last.original))):
                _log_track_merge(
                    diag_logger, pass_name, z, last, track, True, 'leading_fragment_absorbed',
                    covered_frames=list(range(*last.original)),
                )
                _absorb(track, last, 'leading_fragment')
                result[-1] = track
                continue
            if (last.verified and last.closing and not track.verified
                    and all(i in last.closing.accepted for i in range(*track.original))):
                _log_track_merge(
                    diag_logger, pass_name, z, last, track, True, 'trailing_fragment_absorbed',
                    covered_frames=list(range(*track.original)),
                )
                _absorb(last, track, 'trailing_fragment')
                continue
            rej_reason = 'unverified_track' if not has_edges else (
                'gap_without_mutual_seam_support' if not overlap_or_touch else 'rect_geometry_mismatch'
            )
            _log_track_merge(
                diag_logger, pass_name, z, last, track, False, rej_reason,
                gap_frames=track.start - last.end, rect_alike=alike, partial_continuous=partial_cont,
                missing_in_opening=[i for i in range(*last.original) if not (track.opening and i in track.opening.accepted)] if not last.verified else None,
            )
        elif result and track.start - result[-1].end <= 2:
            # Also log close non-identical pairs when stripped visual identity differs (e.g. small char/kana diffs)
            last = result[-1]
            if identity(last.subtitle.text) == identity(track.subtitle.text) or (
                _visual_identity(last.subtitle.text) in _visual_identity(track.subtitle.text)
                or _visual_identity(track.subtitle.text) in _visual_identity(last.subtitle.text)
            ):
                _log_track_merge(
                    diag_logger, pass_name, last.subtitle.zone_index, last, track, False,
                    'visual_identity_mismatch_but_related', gap_frames=track.start - last.end,
                )
        result.append(track)
    return result


def _absorb(host: Track, fragment: Track, reason: str) -> None:
    host.absorbed.append(
        dict(
            start=fragment.original[0],
            end_exclusive=fragment.original[1],
            text=fragment.subtitle.text,
            reason=reason,
            evidence=[f.start_index for f in fragment.subtitle.frames],
        )
    )
    host.absorbed.extend(fragment.absorbed)
    host.votes.extend(fragment.subtitle.frames)
    host.votes.extend(fragment.votes)


def _assign_fragments(items, zone, spec, stamps, terminal, diag_logger: Any = None):
    """Build the whole graph before choosing surviving hosts. Never target a discarded item."""
    choices = {}
    for i, track in enumerate(items):
        duration = _boundary_time(track.original[1], stamps, terminal) - stamps[track.original[0]]
        if duration <= 300:
            compat = []
            for j in range(max(0, i - 4), min(len(items), i + 5)):
                if items[j] is track:
                    continue
                ok = _fragment_compatible(track, items[j], zone, duration, spec)
                if ok:
                    compat.append(j)
                elif diag_logger is not None and diag_logger.enabled and items[j].verified and (
                    identity(track.subtitle.text) in identity(items[j].subtitle.text)
                    or identity(items[j].subtitle.text) in identity(track.subtitle.text)
                    or (track.original[1] >= items[j].start - 2 and track.original[0] <= items[j].end + 2)
                ):
                    left_ov, right_ov = max(track.original[0], items[j].start), min(track.original[1], items[j].end)
                    ov_ratio = (right_ov - left_ov) / max(1, track.original[1] - track.original[0]) if right_ov > left_ov else 0.0
                    _log_track_merge(
                        diag_logger, 'assign_fragments', getattr(track.subtitle, 'zone_index', 0), track, items[j],
                        False, 'fragment_incompatible', duration_ms=round(duration, 2), overlap_ratio=round(ov_ratio, 3),
                    )
            choices[i] = compat
        else:
            choices[i] = []
    # Keep mutually compatible readings for the subsequent stroke-based merge.
    outgoing = {i: [j for j in js if i not in choices[j]] for i, js in choices.items()}
    alive = {i for i in outgoing if not outgoing[i]}
    pending = set(outgoing) - alive
    assigned = {}
    while pending:
        for i in sorted(pending):
            host = next((j for j in outgoing[i] if j in alive), None)
            if host is not None:
                assigned[i] = host
                pending.remove(i)
        sinks = {i for i in pending if not pending.intersection(outgoing[i])}
        if pending and not sinks:
            sinks.add(
                max(pending, key=lambda i: (len(items[i].subtitle.frames), items[i].end - items[i].start, -i))
            )
        alive.update(sinks)
        pending -= sinks
    for i, j in assigned.items():
        if diag_logger is not None and diag_logger.enabled:
            _log_track_merge(
                diag_logger, 'assign_fragments', getattr(items[i].subtitle, 'zone_index', 0), items[i], items[j],
                True, 'fragment_absorbed',
            )
        _absorb(items[j], items[i], "fragment")
    return [items[i] for i in sorted(alive)]


def _residual_switch(reader, edge, rects, interval):
    """Check independent strokes after masking pixels explained by the host."""
    if edge.template is None or not rects:
        return True
    start, end = interval
    indices = set(range(start, end)) | {edge.anchor.source}
    indices.update(i for i in (start - 1, end) if i in edge.accepted)
    images = reader.read(indices, {edge.zone})
    if any((edge.zone, i) not in images for i in indices):
        return True
    ref = images[edge.zone, edge.anchor.source]
    source = images[edge.zone, (start + end - 1) // 2]
    template = build_template(source, [], [], rects)
    if template is None:
        return True
    residual = distinct_strokes(template, edge.template, ref.shape[1])
    if residual is None:
        return False
    main = residual.score(ref)
    values = {i: residual.score(images[edge.zone, i]) for i in indices}
    interior = float(np.median([values[i] for i in range(start, end)]))
    exterior = [values[i] for i in (start - 1, end) if i in values]
    return interior > 0.45 and main < 0.38 * interior and (not exterior or min(exterior) < 0.55 * interior)


def _covered_fragments(reader, items, zone, spec, stamps, terminal, paddle, diag_logger: Any = None):
    owners = {}
    for i, fragment in enumerate(items):
        start, end = fragment.original
        if fragment.verified or _boundary_time(end, stamps, terminal) - stamps[start] > 300.001:
            continue
        key = _visual_identity(fragment.subtitle.text)
        rects = _track_geometry(fragment, spec)
        if not key or not rects:
            continue
        for host in items[max(0, i - 4) : i + 5]:
            if not host.verified or not host.start <= start < end <= host.end:
                continue
            full = _visual_identity(host.subtitle.text)
            for edge in (host.opening, host.closing):
                if not edge or not all(
                    k in edge.accepted and edge.responses[k].level == 2 and edge.responses[k].support >= 0.80
                    for k in range(start, end)
                ):
                    continue
                boxes = edge.anchor.rects
                same = key == full and len(key) >= 2 and _looks_alike(rects, boxes)
                event = zone.recognition.get(start)
                numeric = (
                    paddle
                    and key.isdigit()
                    and event
                    and len(full) >= 3
                    and any(
                        (w["confidence"] or 0) >= 0.70 and _visual_identity(w["text"] or "") == full
                        for w in event.words
                    )
                    and all(
                        any(x <= l < r <= X and y <= t < b <= Y for x, y, X, Y in boxes) for l, t, r, b in rects
                    )
                )
                if (same or numeric):
                    if not _residual_switch(reader, edge, rects, fragment.original):
                        owners[i] = host
                        _log_track_merge(
                            diag_logger, 'covered_fragments', fragment.subtitle.zone_index, fragment, host,
                            True, 'strong_full_coverage', same_identity=same, numeric_artifact=numeric,
                        )
                        break
                    else:
                        _log_track_merge(
                            diag_logger, 'covered_fragments', fragment.subtitle.zone_index, fragment, host,
                            False, 'residual_switch_detected',
                        )
            if i in owners:
                break
    for i, host in owners.items():
        _absorb(host, items[i], "strong_full_coverage")
    return [item for i, item in enumerate(items) if i not in owners]


def _vote_covered_text(track, zone):
    # Vote on observed display forms only. Keep the aligned body intact.
    hayai = any(
        f.confidence is None
        and zone.recognition.get(f.start_index)
        and zone.recognition[f.start_index].boxes_source == "first_pass"
        for f in track.subtitle.frames
    )
    if not hayai and not track.votes and "V" not in os.environ.get("VIDEOCR_REFINEMENT", "").upper():
        return
    original = track.subtitle.text
    by_source = {}
    for frame in track.subtitle.frames + track.votes:
        event = zone.recognition.get(frame.start_index)
        if event and identity(frame.text) == identity(original) and not getattr(event, "review", None):
            by_source[event.source] = frame
    if not by_source:
        return
    import collections

    forms = collections.Counter(f.text for f in by_source.values())
    # Corroboration may be split across typed punctuation widths.
    best = max(forms, key=lambda t: (forms[t], len(t), t == original))
    if hayai and forms[best] >= 2 and forms[best] > forms[original]:
        if any(a.get('reason') == 'short_punctuation_merge' for a in track.absorbed):
            return
        track.subtitle.text = best
        return
    prefixes = [t for t in forms if len(t) > len(original) and t.endswith(original) and forms[t] >= 2]
    if (
        prefixes
        and "V" in os.environ.get("VIDEOCR_REFINEMENT", "").upper()
        and max(forms[t] for t in prefixes) * 2 >= forms[original]
    ):
        best = max(prefixes, key=forms.get)
    if forms[best] >= 2 and len(best) > len(original) and best.endswith(original):
        track.subtitle.text = best


def _select_merged_punctuation_text(
    frames: list[PredictedFrames],
    zone: ZoneObservations | None,
    threshold: float,
    paddle: bool,
    post_processing: bool,
    *,
    language_model: Any = None,
    lang: str = '',
    body: str = '',
) -> tuple[str, dict[str, Any]]:
    """Select the best observed display text for a punctuation-merged subtitle without synthesizing new text."""
    seen_sources: dict[tuple[int, str], tuple[PredictedFrames, bool, int, float]] = {}
    for frame in frames:
        if body and utils.punctuation_stripped_body(frame.text) != body:
            continue
        event = zone.recognition.get(frame.start_index) if zone is not None else None
        source_id = event.source if event is not None else frame.start_index
        span = len(event.members) if (event is not None and event.members) else max(1, frame.end_index - frame.start_index + 1)
        if paddle:
            conf = float(frame.confidence or 0.0)
            reliable = (
                (event is None or event.status == 'recognized')
                and frame.confidence is not None
                and conf >= max(0.88, threshold)
            )
            quality = conf
        else:
            reliable = event is None or event.status == 'recognized'
            quality = 1.0
            if event is not None and event.words:
                strengths = [
                    float(w['line'].get('strength', 0.0))
                    for w in event.words
                    if w.get('passed') and isinstance(w.get('line'), dict)
                ]
                if strengths:
                    quality = sum(strengths) / len(strengths)
        key = (source_id, frame.text)
        if key not in seen_sources or (reliable and not seen_sources[key][1]):
            seen_sources[key] = (frame, reliable, span, quality)

    stats: dict[str, dict[str, Any]] = {}
    for frame, reliable, span, quality in seen_sources.values():
        entry = stats.setdefault(
            frame.text,
            {
                'reliable_sources': 0,
                'reliable_span': 0,
                'total_sources': 0,
                'total_span': 0,
                'qualities': [],
                'first_index': frame.start_index,
            },
        )
        entry['total_sources'] += 1
        entry['total_span'] += span
        entry['qualities'].append(quality)
        entry['first_index'] = min(entry['first_index'], frame.start_index)
        if reliable:
            entry['reliable_sources'] += 1
            entry['reliable_span'] += span

    if not stats:
        fallback = frames[0].text if frames else ''
        return fallback, {'method': 'fallback_empty_stats', 'candidates': []}

    body_len = len(body.replace('\n', ''))
    scored: list[dict[str, Any]] = []
    for text, entry in stats.items():
        norm = unicodedata.normalize('NFKC', text).strip()
        punct_count = sum(1 for ch in norm if utils._is_ignorable_punct_or_space(ch) and not ch.isspace())
        has_punct = len(norm) > body_len and punct_count > 0
        evidence_score = (
            entry['reliable_span'] + 2 * entry['reliable_sources']
            if entry['reliable_sources'] > 0
            else entry['total_span'] + 2 * entry['total_sources']
        )
        mean_q = sum(entry['qualities']) / max(1, len(entry['qualities']))
        scored.append(
            {
                'text': text,
                'reliable_sources': entry['reliable_sources'],
                'reliable_span': entry['reliable_span'],
                'total_sources': entry['total_sources'],
                'total_span': entry['total_span'],
                'evidence_score': evidence_score,
                'mean_quality': round(mean_q, 4),
                'has_punct': has_punct,
                'punct_count': punct_count,
                'first_index': entry['first_index'],
            }
        )

    any_reliable = any(c['reliable_sources'] > 0 for c in scored)
    pool = [c for c in scored if c['reliable_sources'] > 0] if any_reliable else scored
    max_ev = max(c['evidence_score'] for c in pool)
    close_margin = max(2, int(round(max_ev * 0.25)))
    close_reliable = [
        c for c in pool
        if c['reliable_sources'] > 0 and max_ev - c['evidence_score'] <= close_margin
    ]

    if any_reliable and len(close_reliable) > 1 and any(c['has_punct'] for c in close_reliable):
        chosen = max(
            close_reliable,
            key=lambda c: (
                c['has_punct'],
                c['evidence_score'],
                c['reliable_sources'],
                c['mean_quality'],
                min(c['punct_count'], 4),
                -c['first_index'],
            ),
        )
        method = 'reliable_close_evidence_prefer_punctuated'
    else:
        chosen = max(
            pool,
            key=lambda c: (
                c['evidence_score'],
                c['reliable_sources'],
                c['total_span'],
                c['mean_quality'],
                c['has_punct'],
                -c['first_index'],
            ),
        )
        method = 'stable_reliable_evidence' if any_reliable else 'fallback_unconfirmed_evidence'

    final_text = str(chosen['text'])
    if post_processing:
        if language_model is not None and lang in ('en', 'fr', 'german', 'it', 'es', 'pt'):
            final_text = language_model.rejoin(final_text)
        elif lang == 'ch':
            import wordninja_enhanced as wordninja
            segments = utils.extract_non_chinese_segments(final_text)
            final_text = ''.join(
                wordninja.rejoin(seg) if typ == 'non_chinese' else seg
                for typ, seg in segments
            )

    return final_text, {
        'method': method,
        'selected': chosen,
        'candidates': sorted(scored, key=lambda c: (-c['evidence_score'], c['first_index'])),
    }


def _adopt_punctuation_edge(
    reader: WindowFrames | None,
    edge: Edge | None,
    new_boundary: int,
    old_boundary: int,
    total_frames: int,
    *,
    opening: bool,
) -> None:
    """Extend a main track's clean edge across a merged punctuation fragment's outer span."""
    if edge is None:
        return
    edge.internal = False
    if opening:
        if new_boundary < old_boundary:
            eval_ids = set(range(max(0, new_boundary - 3), old_boundary))
            if reader is not None and edge.template is not None:
                missing = eval_ids - set(edge.responses)
                if missing:
                    _evaluate(edge, reader.read(missing, {edge.zone}), missing)
            for idx in range(new_boundary, old_boundary):
                edge.accepted.add(idx)
                edge.scan_accepted.add(idx)
            edge.lo = min(edge.lo, max(0, new_boundary - 3))
            edge.rejected = new_boundary - 1 if new_boundary > 0 else None
        edge.boundary = new_boundary
    else:
        if new_boundary > old_boundary:
            eval_ids = set(range(old_boundary, min(total_frames, new_boundary + 3)))
            if reader is not None and edge.template is not None:
                missing = eval_ids - set(edge.responses)
                if missing:
                    _evaluate(edge, reader.read(missing, {edge.zone}), missing)
            for idx in range(old_boundary, new_boundary):
                edge.accepted.add(idx)
                edge.scan_accepted.add(idx)
            edge.hi = max(edge.hi, min(total_frames, new_boundary + 3))
            edge.rejected = new_boundary if new_boundary < total_frames else None
        edge.boundary = new_boundary


def _merge_short_punctuation_pair(
    reader: WindowFrames | None,
    target: Track,
    later: Track,
    zone: ZoneObservations | None,
    total_frames: int,
    threshold: float,
    paddle: bool,
    post_processing: bool,
    *,
    main_side: str,
    body: str,
) -> dict[str, Any]:
    """Merge target and later when at least one side is <= 300 ms and punctuation-stripped body matches."""
    new_start = min(target.start, later.start)
    new_end = max(target.end, later.end)

    if main_side == 'right':
        chosen_open = later.opening if (later.opening is not None and later.opening.template is not None) else target.opening
        if chosen_open is later.opening and chosen_open is not None:
            _adopt_punctuation_edge(reader, chosen_open, new_start, later.start, total_frames, opening=True)
            if target.opening is not None and not target.opening.uncertain and new_start <= target.start:
                chosen_open.uncertain = False
                if chosen_open.reason == 'video_or_window_limit':
                    chosen_open.reason = target.opening.reason
        elif chosen_open is not None:
            _adopt_punctuation_edge(reader, chosen_open, new_start, target.start, total_frames, opening=True)
        chosen_close = later.closing if (later.closing is not None and later.closing.template is not None) else target.closing
        if chosen_close is not None:
            old_end = later.end if chosen_close is later.closing else target.end
            _adopt_punctuation_edge(reader, chosen_close, new_end, old_end, total_frames, opening=False)
    else:
        chosen_open = target.opening if (target.opening is not None and target.opening.template is not None) else later.opening
        if chosen_open is not None:
            old_start = target.start if chosen_open is target.opening else later.start
            _adopt_punctuation_edge(reader, chosen_open, new_start, old_start, total_frames, opening=True)
        chosen_close = target.closing if (target.closing is not None and target.closing.template is not None) else later.closing
        if chosen_close is target.closing and chosen_close is not None:
            _adopt_punctuation_edge(reader, chosen_close, new_end, target.end, total_frames, opening=False)
            if later.closing is not None and not later.closing.uncertain and new_end >= later.end:
                chosen_close.uncertain = False
                if chosen_close.reason == 'video_or_window_limit':
                    chosen_close.reason = later.closing.reason
        elif chosen_close is not None:
            _adopt_punctuation_edge(reader, chosen_close, new_end, later.end, total_frames, opening=False)

    target.opening = chosen_open
    target.closing = chosen_close
    target.start = new_start
    target.end = new_end
    target.verified = target.verified or later.verified
    target.original = min(target.original[0], later.original[0]), max(target.original[1], later.original[1])

    short_side = target if main_side == 'right' else later
    target.absorbed.append(
        dict(
            start=short_side.original[0],
            end_exclusive=short_side.original[1],
            text=short_side.subtitle.text,
            reason='short_punctuation_merge',
            evidence=[f.start_index for f in short_side.subtitle.frames],
        )
    )
    target.absorbed.extend(later.absorbed)
    target.votes.extend(later.votes)

    seen = {f.start_index: f for f in target.subtitle.frames}
    for f in later.subtitle.frames:
        seen.setdefault(f.start_index, f)
    target.subtitle.frames = [seen[k] for k in sorted(seen)]

    chosen_text, selection_basis = _select_merged_punctuation_text(
        target.subtitle.frames + target.votes,
        zone,
        threshold,
        paddle,
        post_processing,
        language_model=target.subtitle._language_model,
        lang=target.subtitle.lang,
        body=body,
    )
    target.subtitle.text = chosen_text
    target.baseline_text = chosen_text
    return selection_basis


def _coalesce_short_punctuation_tracks(
    reader: WindowFrames | None,
    tracks: list[Track],
    zone: ZoneObservations | None,
    spec: dict[str, Any],
    stamps: list[float],
    terminal: float,
    threshold: float,
    paddle: bool,
    post_processing: bool,
    *,
    diag_logger: Any = None,
    pass_name: str = 'short_punctuation_merge',
) -> list[Track]:
    """Merge adjacent same-body tracks with punctuation differences when one side is <= 300 ms."""
    result: list[Track] = []
    for track in tracks:
        if not result:
            result.append(track)
            continue

        last = result[-1]
        z = last.subtitle.zone_index
        if z != track.subtitle.zone_index:
            result.append(track)
            continue

        body_l = utils.punctuation_stripped_body(last.subtitle.text)
        body_r = utils.punctuation_stripped_body(track.subtitle.text)

        last_pts = [round(stamps[last.start], 3), round(_boundary_time(last.end, stamps, terminal), 3)]
        track_pts = [round(stamps[track.start], 3), round(_boundary_time(track.end, stamps, terminal), 3)]
        dur_l_ms = _boundary_time(last.end, stamps, terminal) - stamps[last.start]
        dur_r_ms = _boundary_time(track.end, stamps, terminal) - stamps[track.start]
        orig_dur_l_ms = _boundary_time(last.original[1], stamps, terminal) - stamps[last.original[0]]
        orig_dur_r_ms = _boundary_time(track.original[1], stamps, terminal) - stamps[track.original[0]]
        eff_end_l = min(last.end, track.original[0]) if last.end > track.original[0] > last.start else last.end
        eff_start_r = max(track.start, last.original[1]) if track.start < last.original[1] < track.end else track.start
        eff_dur_l_ms = _boundary_time(eff_end_l, stamps, terminal) - stamps[last.start]
        eff_dur_r_ms = _boundary_time(track.end, stamps, terminal) - stamps[eff_start_r]

        gap_frames = track.start - last.end
        gap_ms = stamps[track.start] - _boundary_time(last.end, stamps, terminal)

        if not body_l or not body_r:
            if not body_l and not body_r and last.subtitle.text.strip() and track.subtitle.text.strip() and gap_frames <= 2:
                _log_track_merge(
                    diag_logger, pass_name, z, last, track, False, 'pure_punctuation_protected',
                    left_cue_id=diag_logger.get_subtitle_id(last.subtitle) if diag_logger else None,
                    right_cue_id=diag_logger.get_subtitle_id(track.subtitle) if diag_logger else None,
                    left_pts_ms=last_pts, right_pts_ms=track_pts,
                    left_duration_ms=round(dur_l_ms, 3), right_duration_ms=round(dur_r_ms, 3),
                    normalized_body='', punctuation_diff=utils.describe_punctuation_diff(last.subtitle.text, track.subtitle.text),
                    short_threshold_ms=utils.SHORT_PUNCT_MERGE_MAX_MS, short_threshold_passed=False,
                    gap_frames=gap_frames, gap_ms=round(gap_ms, 3),
                )
            result.append(track)
            continue

        if body_l != body_r:
            result.append(track)
            continue

        short_l = eff_dur_l_ms <= utils.SHORT_PUNCT_MERGE_MAX_MS + 1e-4
        short_r = eff_dur_r_ms <= utils.SHORT_PUNCT_MERGE_MAX_MS + 1e-4
        short_passed = short_l or short_r
        if short_l and short_r:
            short_side_label = 'both'
        elif short_l:
            short_side_label = 'left'
        elif short_r:
            short_side_label = 'right'
        else:
            short_side_label = 'none'

        punct_diff = utils.describe_punctuation_diff(last.subtitle.text, track.subtitle.text)
        rects_l = last.closing.anchor.rects if (last.closing is not None and last.closing.anchor.rects) else _track_geometry(last, spec)
        rects_r = track.opening.anchor.rects if (track.opening is not None and track.opening.anchor.rects) else _track_geometry(track, spec)
        spatial_ok, spatial_metrics = utils.punctuation_rects_compatible(rects_l, rects_r)

        common_diag: dict[str, Any] = {
            'left_cue_id': diag_logger.get_subtitle_id(last.subtitle) if diag_logger else None,
            'right_cue_id': diag_logger.get_subtitle_id(track.subtitle) if diag_logger else None,
            'left_pts_ms': last_pts,
            'right_pts_ms': track_pts,
            'left_duration_ms': round(dur_l_ms, 3),
            'right_duration_ms': round(dur_r_ms, 3),
            'left_effective_duration_ms': round(eff_dur_l_ms, 3),
            'right_effective_duration_ms': round(eff_dur_r_ms, 3),
            'left_original_duration_ms': round(orig_dur_l_ms, 3),
            'right_original_duration_ms': round(orig_dur_r_ms, 3),
            'normalized_body': body_l,
            'punctuation_diff': punct_diff,
            'short_threshold_ms': utils.SHORT_PUNCT_MERGE_MAX_MS,
            'short_threshold_passed': short_passed,
            'short_side': short_side_label,
            'temporal_continuous': last.end >= track.start,
            'gap_frames': gap_frames,
            'gap_ms': round(gap_ms, 3),
            'spatial_compatible': spatial_ok,
            'spatial_metrics': spatial_metrics,
        }

        if not short_passed:
            _log_track_merge(diag_logger, pass_name, z, last, track, False, 'both_tracks_exceed_300ms', **common_diag)
            result.append(track)
            continue

        if last.end < track.start:
            _log_track_merge(diag_logger, pass_name, z, last, track, False, 'temporal_gap_between_tracks', **common_diag)
            result.append(track)
            continue

        if not spatial_ok:
            _log_track_merge(diag_logger, pass_name, z, last, track, False, 'spatial_geometry_mismatch', **common_diag)
            result.append(track)
            continue

        # Evaluate visual continuity and protect genuine full-brightness punctuation switches.
        visual_ev: dict[str, Any] = {
            'left_verified': last.verified,
            'right_verified': track.verified,
            'left_has_closing_template': bool(last.closing and last.closing.template),
            'right_has_opening_template': bool(track.opening and track.opening.template),
        }

        if last.verified != track.verified:
            main_side = 'left' if last.verified else 'right'
        elif abs(eff_dur_r_ms - eff_dur_l_ms) > 1.0:
            main_side = 'left' if eff_dur_l_ms > eff_dur_r_ms else 'right'
        else:
            main_side = 'left' if (last.original[1] - last.original[0]) >= (track.original[1] - track.original[0]) else 'right'

        seam_lo = max(0, min(last.original[1] - 1, track.original[0]))
        seam_hi = min(len(stamps) - 1, max(last.original[1] - 1, track.original[0]))
        seam_ids = list(range(seam_lo, seam_hi + 1))

        if last.verified and track.verified and last.closing and track.opening and last.closing.template and track.opening.template:
            if reader is not None and seam_ids:
                miss_l = {idx for idx in seam_ids if idx not in last.closing.responses}
                miss_r = {idx for idx in seam_ids if idx not in track.opening.responses}
                if miss_l or miss_r:
                    extra = reader.read(miss_l | miss_r, {z})
                    if miss_l:
                        _evaluate(last.closing, extra, miss_l)
                    if miss_r:
                        _evaluate(track.opening, extra, miss_r)
            seam_supported = all(
                (idx in last.closing.responses and last.closing.responses[idx].level >= 1)
                or (idx in track.opening.responses and track.opening.responses[idx].level >= 1)
                for idx in seam_ids
            )
            visual_ev['seam_ids'] = seam_ids
            visual_ev['seam_supported'] = seam_supported
            if not seam_supported:
                _log_track_merge(
                    diag_logger, pass_name, z, last, track, False, 'seam_stroke_continuity_failed',
                    visual_evidence=visual_ev, **common_diag,
                )
                result.append(track)
                continue

            # Guard against genuine full-brightness punctuation changes (e.g., hard switch from "え？" to "え！").
            if reader is not None and seam_ids:
                main_edge = track.opening if main_side == 'right' else last.closing
                short_edge = last.closing if main_side == 'right' else track.opening
                short_anchor = short_edge.anchor.source
                if short_anchor not in main_edge.responses:
                    _evaluate(main_edge, reader.read({short_anchor}, {z}), {short_anchor})
                main_on_short = main_edge.responses.get(short_anchor)
                short_strength = main_on_short.value if main_on_short is not None else 0.0
                distinct = _distinct_evidence(reader, last.closing, track.opening, seam_ids)
                visual_ev['main_response_on_short_anchor'] = round(float(short_strength), 4)
                visual_ev['distinct_punctuation_found'] = distinct is not None
                visual_ev['distinct_crossfade_ok'] = bool(distinct.crossfade_ok) if distinct else False
                if distinct is not None and (distinct.crossfade_ok or short_strength >= 0.68):
                    _log_track_merge(
                        diag_logger, pass_name, z, last, track, False, 'distinct_punctuation_change_detected',
                        visual_evidence=visual_ev, **common_diag,
                    )
                    result.append(track)
                    continue
        elif last.verified != track.verified:
            verified_track = last if last.verified else track
            unverified_track = track if last.verified else last
            v_edge = verified_track.closing if last.verified else verified_track.opening
            direct_adjacent = last.original[1] == track.original[0]
            probe_idx = unverified_track.original[1] - 1 if last.verified is False else unverified_track.original[0]
            seam_ok = direct_adjacent
            if v_edge is not None and v_edge.template is not None and 0 <= probe_idx < len(stamps):
                if probe_idx not in v_edge.responses and reader is not None:
                    _evaluate(v_edge, reader.read({probe_idx}, {z}), {probe_idx})
                resp = v_edge.responses.get(probe_idx)
                resp_ok = resp is not None and resp.level >= 1
                visual_ev['verified_edge_probe_frame'] = probe_idx
                visual_ev['verified_edge_probe_level'] = resp.level if resp is not None else None
                seam_ok = seam_ok or resp_ok
            visual_ev['direct_adjacent_ocr'] = direct_adjacent
            if not seam_ok:
                _log_track_merge(
                    diag_logger, pass_name, z, last, track, False, 'unverified_fragment_no_stroke_support',
                    visual_evidence=visual_ev, **common_diag,
                )
                result.append(track)
                continue
        else:
            direct_adjacent = last.original[1] == track.original[0]
            visual_ev['direct_adjacent_ocr'] = direct_adjacent
            if not direct_adjacent:
                _log_track_merge(
                    diag_logger, pass_name, z, last, track, False, 'both_unverified_non_adjacent',
                    visual_evidence=visual_ev, **common_diag,
                )
                result.append(track)
                continue

        selection_basis = _merge_short_punctuation_pair(
            reader, last, track, zone, len(stamps), threshold, paddle, post_processing,
            main_side=main_side, body=body_l,
        )
        merged_pts = [round(stamps[last.start], 3), round(_boundary_time(last.end, stamps, terminal), 3)]
        _log_track_merge(
            diag_logger, pass_name, z, last, track, True, 'short_punctuation_variant_merged',
            main_side=main_side,
            visual_evidence=visual_ev,
            merged_text=last.subtitle.text,
            text_selection_basis=selection_basis,
            merged_range=[last.start, last.end],
            merged_pts_ms=merged_pts,
            **common_diag,
        )
    return result


def _overlap_text_equivalent(text_a: str, text_b: str) -> tuple[bool, str]:
    """Conservative text equivalence check for heavily overlapping same-zone tracks."""
    import unicodedata

    raw_a = text_a.strip()
    raw_b = text_b.strip()
    if not raw_a or not raw_b:
        return False, ''
    if raw_a == raw_b:
        return True, 'exact'
    body_a = utils.punctuation_stripped_body(raw_a)
    body_b = utils.punctuation_stripped_body(raw_b)
    if body_a and body_b:
        if body_a == body_b:
            return True, 'stripped_body'
        # Strip Unicode combining marks (e.g. combining dakuten U+3099 in 'え゙' vs 'え...').
        # Only used when tracks are already spatially compatible and heavily overlapping / <=3f adjacent.
        base_a = ''.join(ch for ch in unicodedata.normalize('NFD', body_a) if unicodedata.category(ch) != 'Mn')
        base_b = ''.join(ch for ch in unicodedata.normalize('NFD', body_b) if unicodedata.category(ch) != 'Mn')
        if base_a and base_a == base_b:
            return True, 'combining_mark_stripped'
        if len(body_a) >= 2 and len(body_b) >= 2:
            if SequenceMatcher(None, body_a, body_b).ratio() >= 0.85:
                return True, 'high_similarity'
    return False, ''


def _dedupe_overlapping_duplicate_tracks(
    reader: WindowFrames | None,
    tracks: list[Track],
    zone: ZoneObservations | None,
    spec: dict[str, Any],
    stamps: list[float],
    terminal: float,
    threshold: float,
    paddle: bool,
    post_processing: bool,
    coexisting: set[tuple[int, int]] | None = None,
    *,
    diag_logger: Any = None,
    pass_name: str = 'overlapping_duplicate_merge',
) -> list[Track]:
    """Merge heavily overlapping duplicate tracks in the same zone while protecting coexisting lines."""
    if len(tracks) < 2:
        return tracks
    coex = coexisting or set()
    kept: list[Track] = []
    for track in tracks:
        merged_into = False
        z = track.subtitle.zone_index
        len_r = max(1, track.end - track.start)
        for existing in reversed(kept):
            if existing.subtitle.zone_index != z:
                continue
            if (id(existing), id(track)) in coex or (id(track), id(existing)) in coex:
                continue
            # Only check tracks that overlap or directly touch (for <=3f fragments)
            overlap = min(existing.end, track.end) - max(existing.start, track.start)
            gap = max(track.start - existing.end, existing.start - track.end)
            len_l = max(1, existing.end - existing.start)
            min_len = min(len_l, len_r)
            overlap_ratio = (overlap / min_len) if overlap > 0 else 0.0
            tiny_adjacent = (overlap == 0 and gap == 0 and min_len <= 3)
            if overlap_ratio < 0.70 and not tiny_adjacent:
                continue

            text_ok, text_reason = _overlap_text_equivalent(existing.subtitle.text, track.subtitle.text)
            if not text_ok:
                continue

            rects_l = (
                existing.closing.anchor.rects
                if (existing.closing is not None and existing.closing.anchor.rects)
                else (_geometry(existing.subtitle.frames[-1], spec) if existing.subtitle.frames else [])
            )
            rects_r = (
                track.opening.anchor.rects
                if (track.opening is not None and track.opening.anchor.rects)
                else (_geometry(track.subtitle.frames[0], spec) if track.subtitle.frames else [])
            )
            spatial_ok, spatial_metrics = utils.punctuation_rects_compatible(rects_l, rects_r)
            if not spatial_ok:
                _log_track_merge(
                    diag_logger, pass_name, z, existing, track, False, 'spatial_geometry_mismatch',
                    overlap_frames=overlap, overlap_ratio=round(overlap_ratio, 4),
                    text_match_reason=text_reason, spatial_compatible=False, spatial_metrics=spatial_metrics,
                )
                continue

            # Choose stronger track as main side
            main_side = 'right' if (
                (track.verified and not existing.verified)
                or (track.verified == existing.verified and len_r > len_l)
            ) else 'left'
            body = utils.punctuation_stripped_body(existing.subtitle.text) or utils.punctuation_stripped_body(track.subtitle.text)
            selection_basis = _merge_short_punctuation_pair(
                reader, existing, track, zone, len(stamps), threshold, paddle, post_processing,
                main_side=main_side, body=body,
            )
            _log_track_merge(
                diag_logger, pass_name, z, existing, track, True, 'overlapping_duplicate_merged',
                main_side=main_side, overlap_frames=overlap, overlap_ratio=round(overlap_ratio, 4),
                tiny_adjacent=tiny_adjacent, text_match_reason=text_reason,
                spatial_compatible=True, spatial_metrics=spatial_metrics,
                merged_text=existing.subtitle.text, text_selection_basis=selection_basis,
                merged_range=[existing.start, existing.end],
            )
            merged_into = True
            break
        if not merged_into:
            kept.append(track)
    return kept


def _bridge_anomalous_fragments(reader: WindowFrames, tracks: list[Track], zone: ZoneObservations,
                                spec: dict[str, Any], stamps: list[float], terminal: float,
                                threshold: float, paddle: bool, post_processing: bool,
                                measured: dict[tuple[int, int], _DistinctEvidence | None],
                                diag_logger: Any = None
                                ) -> tuple[list[Track], set[tuple[int, int]]]:
    """Bridge verified continuous tracks across short anomalous fragments without blind deletion."""
    coexisting: set[tuple[int, int]] = set()
    items = list(tracks)
    i = 0
    while i < len(items):
        left_track = items[i]
        if not left_track.verified or left_track.closing is None or left_track.closing.template is None:
            i += 1
            continue
        bridged = False
        for j in range(i + 2, min(len(items), i + 5)):
            right_track = items[j]
            if not right_track.verified or right_track.opening is None or right_track.opening.template is None:
                continue
            span_start, span_end = left_track.original[1], right_track.original[0]
            if span_end <= span_start:
                continue
            span_ms = _boundary_time(span_end, stamps, terminal) - stamps[span_start]
            if span_ms > 300:
                break
            same_text = _visual_identity(left_track.subtitle.text) == _visual_identity(right_track.subtitle.text)
            same_group = (left_track.switch_group is not None
                          and left_track.switch_group == right_track.switch_group)
            if not (same_text or same_group):
                continue
            if not _looks_alike(left_track.closing.anchor.rects, right_track.opening.anchor.rects):
                continue
            middle = items[i + 1:j]
            if any((_boundary_time(m.original[1], stamps, terminal) - stamps[m.original[0]]) > 300 for m in middle):
                continue
            # Do not bridge over a verified track that occupies the same text area.
            if any(m.verified and _boxes_intersect(_track_geometry(m, spec), left_track.closing.anchor.rects)
                   for m in middle):
                continue

            span = list(range(span_start, span_end))
            miss_l = {idx for idx in span if idx not in left_track.closing.responses}
            miss_r = {idx for idx in span if idx not in right_track.opening.responses}
            if miss_l or miss_r:
                extra = reader.read(miss_l | miss_r, {left_track.closing.zone})
                if miss_l:
                    _evaluate(left_track.closing, extra, miss_l)
                if miss_r:
                    _evaluate(right_track.opening, extra, miss_r)

            continuous = all(
                idx in left_track.closing.accepted and idx in right_track.opening.accepted
                and (
                    max(left_track.closing.responses[idx].level, right_track.opening.responses[idx].level) == 2
                    or (min(left_track.closing.responses[idx].support, right_track.opening.responses[idx].support) >= .64)
                )
                for idx in span
            )
            if not continuous:
                continue
            if not same_text:
                if _distinct_evidence(reader, left_track.closing, right_track.opening, span) is not None:
                    continue

            # Confirmed continuous main subtitle across middle; evaluate each middle track independently.
            anchor_rects = left_track.closing.anchor.rects + right_track.opening.anchor.rects
            _log_track_merge(
                diag_logger, 'bridge_anomalous_fragments', left_track.subtitle.zone_index,
                left_track, right_track, True, 'bridged_continuous_main_subtitle',
                middle_count=len(middle), span=list(span),
            )
            _merge_track_pair(left_track, right_track, zone, threshold, paddle, post_processing)
            kept_middle: list[Track] = []
            for m in middle:
                m_rects = _track_geometry(m, spec)
                if m_rects and _boxes_intersect(m_rects, anchor_rects):
                    left_track.absorbed.append(dict(start=m.original[0], end_exclusive=m.original[1],
                                                    text=m.subtitle.text, reason='corrupted_reading_bridged'))
                elif m.verified or _has_independent_text_evidence(reader, m, zone, spec, stamps):
                    coexisting.add((id(left_track), id(m)))
                    coexisting.add((id(m), id(left_track)))
                    kept_middle.append(m)
                else:
                    left_track.absorbed.append(dict(start=m.original[0], end_exclusive=m.original[1],
                                                    text=m.subtitle.text, reason='background_misrecognition_bridged'))
            items[i + 1:j + 1] = kept_middle
            bridged = True
            break
        if not bridged:
            i += 1

    # Also prevent short unverified background hits completely covered by an adjacent
    # verified track's strong strokes from truncating that verified track.
    cleaned: list[Track] = []
    for idx, track in enumerate(items):
        if not track.verified:
            dur = _boundary_time(track.original[1], stamps, terminal) - stamps[track.original[0]]
            if dur <= 150:
                neighbors = []
                if cleaned and cleaned[-1].verified and cleaned[-1].closing and cleaned[-1].closing.template is not None:
                    neighbors.append((cleaned[-1], cleaned[-1].closing))
                if idx + 1 < len(items) and items[idx + 1].verified and items[idx + 1].opening and items[idx + 1].opening.template is not None:
                    neighbors.append((items[idx + 1], items[idx + 1].opening))
                covered_by = None
                for host, edge in neighbors:
                    if all(f in edge.accepted and edge.responses[f].level == 2 and edge.responses[f].support >= .64
                           for f in range(*track.original)):
                        covered_by = host
                        break
                if covered_by is not None and not _has_independent_text_evidence(reader, track, zone, spec, stamps):
                    _log_track_merge(
                        diag_logger, 'bridge_anomalous_fragments', track.subtitle.zone_index,
                        covered_by, track, True, 'unverified_outlier_covered', duration_ms=round(dur, 2),
                    )
                    covered_by.absorbed.append(dict(start=track.original[0], end_exclusive=track.original[1],
                                                    text=track.subtitle.text, reason='unverified_outlier_covered'))
                    continue
        cleaned.append(track)
    return cleaned, coexisting


def _classify_candidate_frame(
    f: int,
    edge: Edge,
    track: Track,
    extra_rejected: dict[int, tuple[str, str]],
) -> tuple[str, str | None, str | None]:
    """Classify a candidate frame into one of the 5 explicit diagnostic states."""
    if f in edge.overridden:
        return 'accepted_then_overridden', edge.overridden[f], None
    in_final = track.start <= f < track.end
    if f in edge.accepted and in_final:
        return 'accepted', None, None
    if f in edge.scan_accepted and not in_final:
        return 'accepted_then_overridden', 'post_scan_clip_or_review', None
    if f not in edge.responses:
        return 'uncomputed', None, None
    if f in extra_rejected:
        stage, reason = extra_rejected[f]
        return 'rejected', None, f'{stage}:{reason}'
    if f == edge.rejected or f in edge.competition:
        return 'rejected', None, edge.reason
    direction = -1 if edge.opening else 1
    if edge.seed is not None and (f - edge.seed) * direction > 0 and f not in edge.accepted:
        return 'rejected', None, edge.reason
    return 'computed_unused', None, None


def _emit_refinement_diagnostics(
    diag_logger: Any,
    video: Video,
    observations: PipelineObservations,
    tracks: list[list[Track]],
    survived_ids: set[int],
    drop_reasons: dict[int, str],
    track_stages: dict[int, dict[str, Any]],
    slow_diag: dict[tuple[int, bool], dict[str, Any]],
    one_diag: dict[tuple[int, bool], dict[str, Any]],
    stats: dict[str, Any],
) -> None:
    if diag_logger is None or not diag_logger.enabled:
        return
    stamps = video.frame_timestamps
    for z, items in enumerate(tracks):
        for track in items:
            tid = diag_logger.get_track_id(track)
            if tid is not None:
                diag_logger.bind_subtitle_id(track.subtitle, f'z{z}-sub')
            survived = id(track) in survived_ids
            stages = track_stages.get(id(track), {})
            prof = track.visibility_profile

            def _edge_summary(edge: Edge | None, is_open: bool) -> dict[str, Any] | None:
                if edge is None:
                    return None
                s_note = slow_diag.get((id(track), is_open))
                o_note = one_diag.get((id(track), is_open))
                rev = (prof.opening_review if is_open else prof.closing_review) if prof is not None else None
                return {
                    'opening': is_open,
                    'base_frame': edge.base,
                    'anchor_source': edge.anchor.source,
                    'anchor_sources': list(edge.anchor.sources),
                    'anchor_diag': edge.anchor_diag,
                    'seed': edge.seed,
                    'boundary': edge.boundary,
                    'reason': edge.reason,
                    'uncertain': edge.uncertain,
                    'rejected_frame': edge.rejected,
                    'template_clear_count': edge.template.clear_count if edge.template else 0,
                    'template_background_count': edge.template.background_count if edge.template else 0,
                    'scan_diag': edge.scan_diag,
                    'seam': edge.seam,
                    'retry': edge.retry or None,
                    'slow_fade_review': s_note,
                    'one_frame_review': o_note,
                    'visibility_review': asdict(rev) if rev is not None else None,
                }

            diag_logger.log_subtitle_record(
                'track_lifecycle',
                track_id=tid,
                subtitle_obj_id=diag_logger.get_subtitle_id(track.subtitle),
                parent_cue_id=stages.get('parent_cue_id'),
                zone=z,
                survived=survived,
                drop_reason=None if survived else drop_reasons.get(id(track), 'absorbed_or_merged'),
                verified=track.verified,
                switch_group=track.switch_group,
                short_review=track.short_review,
                timeline=stages,
                final_range=[track.start, track.end],
                text_evolution={
                    'initial': stages.get('initial_text', track.baseline_text),
                    'after_clear_vote': stages.get('after_clear_text', track.baseline_text),
                    'final': track.subtitle.text,
                },
                absorbed=track.absorbed,
                opening=_edge_summary(track.opening, True),
                closing=_edge_summary(track.closing, False),
                fade_in=asdict(track.subtitle.fade_in) if track.subtitle.fade_in else None,
                fade_out=asdict(track.subtitle.fade_out) if track.subtitle.fade_out else None,
                review_flag=bool(getattr(track.subtitle, 'review_flag', False)),
                review_reasons=list(getattr(track.subtitle, 'review_reasons', ()) or ()),
                review_score=round(float(getattr(track.subtitle, 'review_score', 0.0)), 4),
            )

            for is_open, edge in ((True, track.opening), (False, track.closing)):
                if edge is None:
                    continue
                s_note = slow_diag.get((id(track), is_open))
                o_note = one_diag.get((id(track), is_open))
                extra_rejected: dict[int, tuple[str, str]] = {}
                if o_note and not o_note.get('applied') and isinstance(o_note.get('candidate_frame'), int):
                    extra_rejected[int(o_note['candidate_frame'])] = ('one_frame_review', str(o_note.get('reason', 'rejected')))
                if s_note and not s_note.get('applied'):
                    detail = s_note.get('walk_stop_detail') or {}
                    if isinstance(detail.get('frame'), int):
                        extra_rejected[int(detail['frame'])] = ('slow_fade_review', str(s_note.get('reason', 'rejected')))

                diag_logger.log_candidate_record(
                    'edge_decision',
                    track_id=tid,
                    zone=z,
                    opening=is_open,
                    survived=survived,
                    original_edge=edge.base,
                    search_window=[edge.lo, edge.hi],
                    anchor_source=edge.anchor.source,
                    seed=edge.seed,
                    preliminary_boundary=stages.get('preliminary', [track.start, track.end])[0 if is_open else 1],
                    final_boundary=track.start if is_open else track.end,
                    reason=edge.reason,
                    uncertain=edge.uncertain,
                    rejected_frame=edge.rejected,
                    slow_fade_review=s_note,
                    one_frame_review=o_note,
                    seam=edge.seam,
                    retry=edge.retry or None,
                )

                # Key frames for basic; full candidate window for enhanced.
                if diag_logger.is_enhanced:
                    cand_ids = sorted(set(range(edge.lo, edge.hi)) | set(edge.responses.keys()) | set(extra_rejected.keys()))
                    if s_note and isinstance(s_note.get('scanned_frames'), list):
                        cand_ids = sorted(set(cand_ids) | {int(x) for x in s_note['scanned_frames']})
                else:
                    key_set = {edge.base, edge.anchor.source}
                    if edge.seed is not None:
                        key_set.add(edge.seed)
                    if edge.rejected is not None:
                        key_set.add(edge.rejected)
                    key_set.add(track.start if is_open else max(0, track.end - 1))
                    key_set.update(edge.overridden.keys())
                    key_set.update(edge.competition.keys())
                    key_set.update(extra_rejected.keys())
                    cand_ids = sorted(i for i in key_set if 0 <= i < len(stamps))

                vis_map: dict[int, Any] = {}
                if prof is not None:
                    fv_list = prof.opening_frames if is_open else prof.closing_frames
                    vis_map = {fv.frame: fv for fv in fv_list}

                for f in cand_ids:
                    c_state, overridden_by, reject_reason = _classify_candidate_frame(f, edge, track, extra_rejected)
                    resp = edge.responses.get(f)
                    fv = vis_map.get(f)
                    diag_logger.log_candidate_record(
                        'candidate_frame',
                        track_id=tid,
                        zone=z,
                        opening=is_open,
                        frame=f,
                        display_index=f + observations.display_origin,
                        pts_ms=stamps.get(f),
                        candidate_state=c_state,
                        overridden_by=overridden_by,
                        reject_reason=reject_reason,
                        response={
                            'value': round(float(resp.value), 5),
                            'support': round(float(resp.support), 4),
                            'control': round(float(resp.control), 5),
                            'noise': round(float(resp.noise), 5),
                            'strong': round(float(resp.strong), 5),
                            'weak': round(float(resp.weak), 5),
                            'level': resp.level,
                            'offset': list(resp.offset),
                        } if resp is not None else None,
                        visibility=asdict(fv) if fv is not None else None,
                        competition=edge.competition.get(f),
                    )
    diag_logger.update_performance({
        'refinement_anchors_ms': round(stats.get('anchors_ms', 0.0), 3),
        'refinement_matching_ms': round(stats.get('matching_ms', 0.0), 3),
        'refinement_visibility_ms': round(stats.get('visibility_ms', 0.0), 3),
        'fade_estimation_ms': round(stats.get('fade_estimation_ms', 0.0), 3),
        'refinement_total_ms': round(stats.get('total_ms', 0.0), 3),
        'extra_decoded_frames': stats.get('extra_decoded_frames'),
        'converted_zone_frames': stats.get('converted_zone_frames'),
        'peak_cached_rgb_bytes': stats.get('peak_cached_rgb_bytes'),
    })


def refine_tracks(video: Video, candidates: list[list[PredictedSubtitle]], observations: PipelineObservations,
                  min_duration: float, estimate_animation: bool, debug_path: str | None,
                  *, post_processing: bool = False, diag_logger: Any = None,
                  ml_refiner: Any = None, ml_packet_callback: Any = None) -> list[list[PredictedSubtitle] | None] | None:
    started = perf_counter()
    last_progress_stage: str | None = None
    last_progress_pct = -1.0

    def _emit_progress(stage: str, pct: float) -> None:
        nonlocal last_progress_stage, last_progress_pct
        clamped = max(0.0, min(100.0, pct))
        if stage != last_progress_stage or clamped - last_progress_pct >= 2.0 or (clamped >= 100.0 and last_progress_pct < 100.0):
            print(f"Refining subtitles ({stage}): {clamped:.1f}%", flush=True)
            last_progress_stage = stage
            last_progress_pct = clamped

    stamps = list(video.frame_timestamps.values())
    if not stamps or any(a > b for a, b in zip(stamps, stamps[1:])):
        if debug_path is not None:
            _write_debug(debug_path, video, observations, [], {'reason': 'empty_or_unordered_pts'}, [])
        if diag_logger is not None and diag_logger.enabled:
            diag_logger.log_event('temporal_refinement', 'skipped', reason='empty_or_unordered_pts')
        return None
    terminal = observations.terminal_ms
    if terminal is None or terminal < stamps[-1]:
        terminal = stamps[-1] + video.avg_frame_duration_ms
    if observations.range_end_ms is not None:
        terminal = min(terminal, observations.range_end_ms)

    default_options = 'ABHP' if observations.engine == 'hayai' else 'AB'
    options = os.environ.get('VIDEOCR_REFINEMENT', default_options).upper()
    vis_cfg = parse_visibility_config()
    active_weak = vis_cfg.weak_ms_override if vis_cfg.weak_ms_override is not None else WEAK_MS
    tracks = [[Track(s, (s.index_start, s.index_end + 1), s.index_start, s.index_end + 1, s.text,
                     switch_group=getattr(s, '_switch_group', None))
               for s in zone] for zone in candidates]
    track_stages: dict[int, dict[str, Any]] = {}
    if diag_logger is not None and diag_logger.enabled:
        diag_logger.summary['effective_config']['refinement_options'] = options
        diag_logger.summary['effective_config']['visibility_config'] = asdict(vis_cfg)
        for z, items in enumerate(tracks):
            for track in items:
                diag_logger.bind_track_id(track, z)
                track_stages[id(track)] = {
                    'parent_cue_id': diag_logger.get_subtitle_id(track.subtitle),
                    'initial_text': track.baseline_text,
                    'original': [track.original[0], track.original[1]],
                }
    _emit_progress("anchors", 0.0)
    edges = []
    zones = matching_zones(video.validated_zones)
    for z, items in enumerate(tracks):
        spec = zones[z]
        for track in items:
            _choose_clear_text(track.subtitle, observations.zones[z], observations.confidence_threshold,
                               observations.engine == 'paddleocr', post_processing)
            if id(track) in track_stages:
                track_stages[id(track)]['after_clear_text'] = track.subtitle.text
            for opening in (True, False):
                a_diag: dict[str, Any] | None = {} if (diag_logger is not None and diag_logger.enabled) else None
                anchor = _anchor(track.subtitle, observations.zones[z], stamps, opening, spec,
                                 observations.engine == 'paddleocr', observations.confidence_threshold,
                                 anchor_diag=a_diag)
                if anchor is not None:
                    edge = _edge(track, opening, anchor, stamps)
                    edge.visual_only = observations.engine == "hayai"
                    edge.aligned = "A" in options
                    edge.shifts = _observed_shifts(edge, observations.zones[z], spec, _edge_indices(edge, stamps))
                    if a_diag is not None:
                        edge.anchor_diag = a_diag
                    if opening:
                        track.opening = edge
                    else:
                        track.closing = edge
                    edges.append(edge)
                elif a_diag is not None and diag_logger is not None and diag_logger.enabled:
                    diag_logger.log_candidate_record(
                        'anchor_rejected',
                        track_id=diag_logger.get_track_id(track),
                        zone=z,
                        opening=opening,
                        original=list(track.original),
                        text=track.subtitle.text,
                        **a_diag,
                    )

        # Constrain far background recalibration so internal edges never search past
        # sibling sub-tracks and outer edges never sample across neighboring subtitles.
        def _is_short_fragment_of(cand: Track, host: Track) -> bool:
            dur = _boundary_time(cand.original[1], stamps, terminal) - stamps[cand.original[0]]
            if dur > 300:
                return False
            a, b = _visual_identity(cand.subtitle.text), _visual_identity(host.subtitle.text)
            if not a or not b:
                return True
            return a in b or SequenceMatcher(None, a, b, autojunk=False).ratio() >= .62

        for idx, track in enumerate(items):
            if track.opening is not None:
                if idx > 0:
                    prev = items[idx - 1]
                    same_run = (
                        prev.original[1] == track.original[0]
                        and (
                            (track.switch_group is not None and prev.switch_group == track.switch_group)
                            or _visual_identity(prev.subtitle.text) == _visual_identity(track.subtitle.text)
                        )
                    )
                    if same_run:
                        track.opening.internal = True
                for prev in reversed(items[:idx]):
                    if not _is_short_fragment_of(prev, track):
                        track.opening.far_limit = prev.original[1]
                        break
            if track.closing is not None:
                if idx + 1 < len(items):
                    nxt = items[idx + 1]
                    same_run = (
                        track.original[1] == nxt.original[0]
                        and (
                            (track.switch_group is not None and nxt.switch_group == track.switch_group)
                            or _visual_identity(track.subtitle.text) == _visual_identity(nxt.subtitle.text)
                        )
                    )
                    if same_run:
                        track.closing.internal = True
                for nxt in items[idx + 1:]:
                    if not _is_short_fragment_of(nxt, track):
                        track.closing.far_limit = nxt.original[0]
                        break
    anchors_ms = (perf_counter() - started) * 1000
    results: list[list[PredictedSubtitle] | None] = []
    if not edges:
        if debug_path is not None:
            _write_debug(debug_path, video, observations, tracks, dict(anchors_ms=anchors_ms), edges)
        if diag_logger is not None and diag_logger.enabled:
            diag_logger.log_event('temporal_refinement', 'no_anchors', anchors_ms=round(anchors_ms, 3))
        return None

    survived_ids: set[int] = set()
    drop_reasons: dict[int, str] = {}
    slow_diag: dict[tuple[int, bool], dict[str, Any]] = {}
    one_diag: dict[tuple[int, bool], dict[str, Any]] = {}
    want_diag_extras = (debug_path is not None) or (diag_logger is not None and diag_logger.is_enhanced)
    try:
        animation_ms = 0.
        visibility_ms = 0.
        rivals = {}
        for items in tracks:
            anchored = [item for item in items if item.opening or item.closing]
            for a, b in zip(anchored, anchored[1:]):
                if (a.closing and b.opening and abs(stamps[b.start] - stamps[a.end - 1]) < INITIAL_MS
                        and _visual_identity(a.subtitle.text) != _visual_identity(b.subtitle.text)):
                    rivals[id(a.closing)] = b.opening
        with WindowFrames(video.path, observations, zones) as reader:
            _emit_progress("scanning", 5.0)
            measured = _process_edges(
                reader, edges, stamps, terminal, rivals, options, active_weak,
                progress_callback=lambda done, total: _emit_progress("scanning", 5.0 + 55.0 * (done / max(1, total))),
            )
            matching_ms = (perf_counter() - started) * 1000 - anchors_ms
            total_zones = max(1, len(tracks))
            for z, items in enumerate(tracks):
                zone_span = 1.0 / total_zones
                zone_base = z * zone_span
                _emit_progress("merging", 60.0 + 15.0 * zone_base)
                for item in items:
                    if item.opening and item.opening.boundary is not None:
                        item.start = item.opening.boundary
                        item.verified = True
                    if item.closing and item.closing.boundary is not None:
                        item.end = item.closing.boundary
                        item.verified = True
                    if item.start >= item.end:
                        item.start, item.end = item.original
                        item.verified = False
                    if id(item) in track_stages:
                        track_stages[id(item)]['after_initial_scan'] = [item.start, item.end]

                for item in items:
                    if not item.verified:
                        item.subtitle.text = item.baseline_text
                if not any(item.verified for item in items):
                    for item in items:
                        drop_reasons[id(item)] = 'no_verified_tracks_in_zone'
                    results.append(None)
                    _emit_progress("exporting", 90.0 + 10.0 * ((z + 1) / total_zones))
                    continue

                kept = []
                z_observations = observations.zones[z]
                spec = zones[z]
                paddle = observations.engine == 'paddleocr'
                if 'B' in options:
                    kept = _assign_fragments(items, z_observations, spec, stamps, terminal, diag_logger=diag_logger)
                else:
                    for i, item in enumerate(items):
                        duration = _boundary_time(item.original[1], stamps, terminal) - stamps[item.original[0]]
                        attached = False
                        if duration <= 300:
                            for other in items[max(0, i - 4):i] + items[i + 1:i + 5]:
                                if _fragment_compatible(item, other, z_observations, duration, spec):
                                    other.absorbed.append(dict(start=item.original[0], end_exclusive=item.original[1],
                                                               text=item.subtitle.text))
                                    _log_track_merge(diag_logger, 'assign_fragments_legacy', z, item, other, True, 'fragment_absorbed')
                                    attached = True
                                    break
                        if not attached:
                            kept.append(item)
                kept = _reconcile_tentative_splits(reader, kept, z_observations, observations.confidence_threshold,
                                                   paddle, post_processing, measured, diag_logger=diag_logger)
                kept = _coalesce_tracks(kept, z_observations, observations.confidence_threshold,
                                        paddle, post_processing, diag_logger=diag_logger, pass_name='coalesce_pre_bridge')
                kept = _coalesce_short_punctuation_tracks(
                    reader, kept, z_observations, spec, stamps, terminal,
                    observations.confidence_threshold, paddle, post_processing,
                    diag_logger=diag_logger, pass_name='short_punctuation_merge_pre_bridge',
                )
                if 'B' in options:
                    kept = _covered_fragments(reader, kept, z_observations, spec, stamps, terminal, paddle, diag_logger=diag_logger)
                kept, coexisting = _bridge_anomalous_fragments(
                    reader, kept, z_observations, spec, stamps, terminal,
                    observations.confidence_threshold, paddle, post_processing, measured, diag_logger=diag_logger,
                )
                kept = _coalesce_tracks(kept, z_observations, observations.confidence_threshold,
                                        paddle, post_processing, diag_logger=diag_logger, pass_name='coalesce_post_bridge')
                kept = _coalesce_short_punctuation_tracks(
                    reader, kept, z_observations, spec, stamps, terminal,
                    observations.confidence_threshold, paddle, post_processing,
                    diag_logger=diag_logger, pass_name='short_punctuation_merge_post_bridge',
                )

                if 'V' in options:
                    kept = _merge_variants(reader,kept,z_observations,observations.confidence_threshold,
                                           paddle,post_processing, diag_logger=diag_logger)
                if want_diag_extras or 'M' in options:
                    for item in kept:
                        item.short_review=_inspect_short(reader,item,z_observations,spec,stamps)
                    if 'M' in options:
                        for item in kept:
                            if item.short_review == 'background_motion':
                                drop_reasons[id(item)] = 'background_motion'
                                if diag_logger is not None and diag_logger.enabled:
                                    diag_logger.log_subtitle_record(
                                        'deleted_event', stage='short_motion_filter', zone=z,
                                        track_id=diag_logger.get_track_id(item),
                                        start=item.start, end_exclusive=item.end, text=item.subtitle.text,
                                        reason='background_motion',
                                    )
                        kept=[item for item in kept if item.short_review!='background_motion']
                for item in kept:
                    if id(item) in track_stages:
                        track_stages[id(item)]['after_merge'] = [item.start, item.end]
                active_prior: Track | None = None
                for last, nxt in zip(kept, kept[1:]):
                    if (id(last), id(nxt)) in coexisting:
                        active_prior = last
                        continue
                    if active_prior is not None and (id(active_prior), id(nxt)) not in coexisting:
                        if active_prior.end > nxt.start:
                            _resolve_pair(reader, active_prior, nxt, measured, diag_logger=diag_logger)
                        active_prior = None
                    _resolve_pair(reader, last, nxt, measured, diag_logger=diag_logger)
                    if 'P' in options and not paddle:
                        _diagnose_blank(reader, last, nxt, z_observations, stamps)
                    elif want_diag_extras:
                        _diagnose_blank(reader,last,nxt)
                    if 'T' in options or want_diag_extras:
                        _retry_switch(reader,last,nxt,stamps,'T' in options)

                    _review_touching(reader, last, nxt, diag_logger=diag_logger)
                kept = _dedupe_overlapping_duplicate_tracks(
                    reader, kept, z_observations, spec, stamps, terminal,
                    observations.confidence_threshold, paddle, post_processing,
                    coexisting=coexisting, diag_logger=diag_logger,
                    pass_name='overlapping_duplicate_merge_post_pair',
                )
                for last, nxt in zip(kept, kept[1:]):
                    if last.end > nxt.start and (id(last), id(nxt)) not in coexisting:
                        _resolve_pair(reader, last, nxt, measured, diag_logger=diag_logger)
                for item in kept:
                    item.preliminary = (item.start, item.end)
                    if id(item) in track_stages:
                        track_stages[id(item)]['preliminary'] = [item.start, item.end]
                ml_zone_records: list[dict[str, Any]] = []
                active_refiner_used: Any = None
                _emit_progress("visibility", 75.0 + 15.0 * zone_base)
                if vis_cfg.enabled and '0' not in options:
                    vis_started = perf_counter()
                    if not vis_cfg.bypass_only:
                        slow_notes = review_slow_fade_edges(
                            reader, kept, stamps, terminal, vis_cfg,
                            slow_diag=slow_diag if (diag_logger is not None and diag_logger.enabled) else None,
                        )
                        for item in kept:
                            if id(item) in track_stages:
                                track_stages[id(item)]['after_slow_fade'] = [item.start, item.end]
                        one_notes = review_one_frame_boundaries(
                            reader, kept, stamps, slow_notes, vis_cfg,
                            one_diag=one_diag if (diag_logger is not None and diag_logger.enabled) else None,
                        )
                        for item in kept:
                            if id(item) in track_stages:
                                track_stages[id(item)]['after_one_frame'] = [item.start, item.end]
                    else:
                        slow_notes, one_notes = {}, {}
                    if ml_refiner is not None or ml_packet_callback is not None:
                        active_refiner = ml_refiner
                        if active_refiner is None:
                            from .ml_boundary import MLBoundaryRefiner
                            active_refiner = MLBoundaryRefiner(mode='shadow', packet_callback=ml_packet_callback)
                        active_refiner_used = active_refiner
                        ml_zone_records = active_refiner.refine_zone(
                            reader,
                            stamps,
                            len(stamps),
                            kept,
                            coexisting=coexisting,
                            diag_logger=diag_logger,
                            packet_callback=ml_packet_callback,
                            defer_logging=True,
                        )
                        if getattr(active_refiner, 'mode', 'off') == 'active':
                            for item in kept:
                                if id(item) in track_stages:
                                    track_stages[id(item)]['after_ml_refinement'] = [item.start, item.end]
                    profiles = build_track_profiles(
                        reader, kept, stamps, observations.display_origin, active_weak, slow_notes, one_notes
                    )
                    if not vis_cfg.bypass_only:
                        trim_zero_visibility_tail_plateau(kept, profiles, vis_cfg, one_notes=one_notes)
                        for item in kept:
                            if id(item) in track_stages:
                                track_stages[id(item)]['after_tail_trim'] = [item.start, item.end]
                    visibility_ms += (perf_counter() - vis_started) * 1000
                elif ml_refiner is not None or ml_packet_callback is not None:
                    active_refiner = ml_refiner
                    if active_refiner is None:
                        from .ml_boundary import MLBoundaryRefiner
                        active_refiner = MLBoundaryRefiner(mode='shadow', packet_callback=ml_packet_callback)
                    active_refiner_used = active_refiner
                    ml_zone_records = active_refiner.refine_zone(
                        reader,
                        stamps,
                        len(stamps),
                        kept,
                        coexisting=coexisting,
                        diag_logger=diag_logger,
                        packet_callback=ml_packet_callback,
                        defer_logging=True,
                    )
                _emit_progress("exporting", 90.0 + 10.0 * zone_base)
                output = []
                for item in kept:
                    if 'B' in options or 'V' in options:
                        _vote_covered_text(item, z_observations)
                    if item.start >= item.end:
                        item.start, item.end = item.original
                        item.verified = False
                    if id(item) in track_stages:
                        track_stages[id(item)]['final'] = [item.start, item.end]
                    start, end = stamps[item.start], _boundary_time(item.end, stamps, terminal)
                    if end <= start or end - start + .00001 < min_duration * 1000:
                        drop_reasons[id(item)] = 'below_min_duration' if end > start else 'non_positive_duration'
                        if diag_logger is not None and diag_logger.enabled:
                            diag_logger.log_subtitle_record(
                                'deleted_event', stage='refinement_min_duration', zone=z,
                                track_id=diag_logger.get_track_id(item),
                                start=item.start, end_exclusive=item.end,
                                duration_ms=round(end - start, 3), min_duration_sec=min_duration,
                                text=item.subtitle.text, reason=drop_reasons[id(item)],
                            )
                        continue
                    survived_ids.add(id(item))
                    sub = item.subtitle
                    if not item.verified:
                        sub.text = item.baseline_text
                    sub.visible_indices = item.start, item.end
                    sub.visible_start = start - video.start_time_offset_ms
                    sub.visible_end_exclusive = end - video.start_time_offset_ms
                    sub.review_flag, sub.review_reasons, sub.review_score = _assess_track_review_risk(
                        item, end - start, len(stamps)
                    )
                    if estimate_animation:
                        time_before = perf_counter()
                        if item.visibility_profile is not None:
                            from .fade_estimation import estimate_track_fades
                            sub.fade_in, sub.fade_out = estimate_track_fades(
                                item.visibility_profile, video.frame_timestamps, len(stamps),
                                start, end, video.start_time_offset_ms,
                                ml_alpha_opening=getattr(item, 'ml_alpha_opening', None),
                                ml_alpha_closing=getattr(item, 'ml_alpha_closing', None),
                            )
                        else:
                            _estimate(item, video.frame_timestamps, sub, start, end)
                        animation_ms += (perf_counter() - time_before) * 1000
                    output.append(sub)
                if ml_zone_records and diag_logger is not None and diag_logger.enabled:
                    is_enhanced = bool(getattr(diag_logger, 'is_enhanced', False))
                    ml_summary_acc = getattr(diag_logger, '_ml_zone_summary', None)
                    if ml_summary_acc is None:
                        ml_summary_acc = {
                            'mode': getattr(active_refiner_used, 'mode', 'off'),
                            'model_path': str(active_refiner_used.weights_path) if getattr(active_refiner_used, 'weights_path', None) else None,
                            'model_sha256': getattr(active_refiner_used, 'model_sha256', None),
                            'endpoints_evaluated': 0,
                            'endpoints_applied': 0,
                            'fallback_counts': {},
                        }
                        setattr(diag_logger, '_ml_zone_summary', ml_summary_acc)
                    for rec in ml_zone_records:
                        t_idx = rec.get('track_index')
                        trk = kept[t_idx] if isinstance(t_idx, int) and 0 <= t_idx < len(kept) else None
                        if trk is not None:
                            rec.setdefault('final_boundary', trk.start if rec.get('is_opening') else max(0, trk.end - 1))
                            rec['review_flagged'] = bool(getattr(trk.subtitle, 'review_flag', False))
                            rec['review_reasons'] = list(getattr(trk.subtitle, 'review_reasons', ()) or ())
                            rec['review_score'] = round(float(getattr(trk.subtitle, 'review_score', 0.0)), 4)
                        ml_summary_acc['endpoints_evaluated'] += 1
                        if rec.get('applied'):
                            ml_summary_acc['endpoints_applied'] += 1
                        fb = rec.get('fallback_reason')
                        if fb:
                            fb_counts = ml_summary_acc['fallback_counts']
                            fb_counts[fb] = fb_counts.get(fb, 0) + 1
                        emit_rec = rec if is_enhanced else {k: v for k, v in rec.items() if k != 'ml_alpha_curve'}
                        if hasattr(diag_logger, 'log_ml_endpoint_packet'):
                            diag_logger.log_ml_endpoint_packet(emit_rec)
                    if hasattr(diag_logger, 'set_ml_boundary_summary'):
                        diag_logger.set_ml_boundary_summary(ml_summary_acc)
                results.append(output)
            stop_reasons: dict[str, int] = {}
            for edge in edges:
                stop_reasons[edge.reason] = stop_reasons.get(edge.reason, 0) + 1
            stats = dict(anchors_ms=anchors_ms, matching_ms=matching_ms, visibility_ms=visibility_ms,
                         fade_estimation_ms=animation_ms,
                         total_ms=(perf_counter() - started) * 1000,
                         extra_decoded_frames=reader.decoded, converted_zone_frames=reader.converted,
                         peak_cached_rgb_bytes=reader.peak_cache_bytes, matching_transforms=zones,
                         weak_budget_ms=active_weak, preliminary_stop_reasons=stop_reasons)
    except (OSError, av.error.FFmpegError) as error:
        print(f'Subtitle boundary recovery could not read the source video: {error}', flush=True)
        if debug_path is not None:
            _write_debug(debug_path, video, observations, tracks, dict(error=str(error)), edges)
        if diag_logger is not None and diag_logger.enabled:
            diag_logger.log_event('temporal_refinement', 'read_error', error=str(error))
        return None

    if debug_path is not None:
        _write_debug(debug_path, video, observations, tracks, stats, edges, survived_ids)
    if diag_logger is not None and diag_logger.enabled:
        _emit_refinement_diagnostics(
            diag_logger, video, observations, tracks, survived_ids, drop_reasons,
            track_stages, slow_diag, one_diag, stats,
        )
    _emit_progress("exporting", 100.0)
    return results


def _assess_track_review_risk(
    track: Track,
    duration_ms: float,
    total_frames: int,
) -> tuple[bool, tuple[str, ...], float]:
    """Fuse rule-layer, short-fragment, and active-ML signals into a timeline review flag.

    Note: ``track.ml_endpoint_records`` is attached ONLY in ``active`` mode, guaranteeing
    ``shadow`` and ``off`` modes produce identical review decisions and byte-identical ASS output.
    """
    reasons: list[str] = []
    score = 0.0

    def _add(tag: str, weight: float) -> None:
        nonlocal score
        if tag not in reasons:
            reasons.append(tag)
        score += weight

    frame_span = max(0, track.end - track.start)
    open_e = track.opening
    close_e = track.closing
    open_missing = open_e is None or open_e.template is None or open_e.reason == 'insufficient_stroke_evidence'
    close_missing = close_e is None or close_e.template is None or close_e.reason == 'insufficient_stroke_evidence'
    open_bg0 = bool(open_e is not None and open_e.template is not None and open_e.template.background_count == 0)
    close_bg0 = bool(close_e is not None and close_e.template is not None and close_e.template.background_count == 0)

    # 1. Ultra-short residual fragment (e.g. 1-2 frame faint cue like 05f #25)
    if (frame_span <= 2 or duration_ms <= 85.0) and (
        not track.verified or open_missing or close_missing or open_bg0 or close_bg0
    ):
        _add('short_residual_fragment', 1.0)

    ml_meta: dict[str, dict[str, Any]] = getattr(track, 'ml_endpoint_records', None) or {}
    prof = track.visibility_profile

    for opening, side_key, edge in ((True, 'open', open_e), (False, 'close', close_e)):
        prefix = 'open' if opening else 'close'
        final_f = track.start if opening else max(0, track.end - 1)
        orig_f = track.original[0] if opening else max(0, track.original[1] - 1)
        if edge is not None and edge.boundary is not None:
            rule_f = edge.boundary if opening else max(0, edge.boundary - 1)
            rule_shift_f = abs(rule_f - edge.base)
        else:
            rule_shift_f = abs(final_f - orig_f)

        bg_cnt = edge.template.background_count if (edge is not None and edge.template is not None) else 0
        reason = edge.reason if edge is not None else 'no_edge'
        at_clip_edge = (final_f <= 1) if opening else (final_f >= total_frames - 2)

        ml_rec = ml_meta.get(side_key)
        ml_applied = bool(ml_rec and ml_rec.get('applied'))
        ml_fb = ml_rec.get('fallback_reason') if ml_rec else None
        ml_risk = ml_rec.get('ml_risk_score') if ml_rec else None
        ml_llr = ml_rec.get('ml_shift_llr') if ml_rec else None
        ml_raw = ml_rec.get('ml_raw_boundary') if ml_rec else None
        ml_rule_b = ml_rec.get('rule_boundary') if ml_rec else None
        ml_final_b = ml_rec.get('final_boundary', ml_rule_b) if ml_rec else None

        ml_confident_fix = (
            ml_applied
            and ml_fb is None
            and ml_risk is not None and float(ml_risk) < 0.35
            and ml_llr is not None and float(ml_llr) >= 5.0
        )
        ml_confirmed_rule = (
            ml_rec is not None
            and not ml_applied
            and ml_fb is None
            and ml_raw is not None and ml_rule_b is not None
            and abs(int(ml_raw) - int(ml_rule_b)) <= 1
            and ml_risk is not None and float(ml_risk) < 0.45
        )
        max_vis_risk = 0.0
        if prof is not None:
            rev = prof.opening_review if opening else prof.closing_review
            max_vis_risk = max(float(rev.miss_score), float(rev.overextend_score))

        # R1: Hard search window limit reached inside the video
        if edge is not None and (edge.uncertain or reason == 'video_or_window_limit') and not at_clip_edge:
            _add(f'{prefix}:video_or_window_limit', 1.0)

        # R2: Stationary partial support / uncalibrated plateau with sizable shift (>= 5f)
        # Distinguish genuine partial-support/uncalibrated stops from clean 0.0 background stops.
        rej_resp = edge.responses.get(edge.rejected) if (edge is not None and edge.rejected is not None) else None
        rejected_non_bg = bool(
            rej_resp is not None and (rej_resp.level >= 1 or rej_resp.value >= 0.05)
        )
        if (reason in ('stationary_partial_support', 'uncalibrated_background_plateau')
                and rule_shift_f >= 5
                and (rejected_non_bg or reason == 'uncalibrated_background_plateau' or rule_shift_f >= 10)
                and not ml_confident_fix and not ml_confirmed_rule):
            _add(f'{prefix}:stationary_partial_shift', 0.90)

        # R3: Suspicious large rule boundary shift (exempt normal calibrated fades & ML-confirmed edges)
        if not ml_confident_fix and not ml_confirmed_rule and reason != 'hard_cut_exterior_cliff':
            if rule_shift_f >= 22 or (
                rule_shift_f >= 10 and (
                    bg_cnt <= 2
                    or reason in ('uncalibrated_background_plateau', 'video_or_window_limit')
                    or max_vis_risk >= 0.65
                )
            ):
                _add(f'{prefix}:large_rule_shift', 0.85)

        # R4: Zero-background template under adjacent competition / ambiguity
        if (edge is not None and edge.template is not None and bg_cnt == 0
                and reason in ('ambiguous_shared_strokes', 'adjacent_track_competition', 'uncalibrated_background_plateau')
                and not ml_confident_fix):
            _add(f'{prefix}:zero_bg_contested', 0.80)

        # R5: Rule-layer visibility profile high risk
        if prof is not None and not ml_confident_fix and not ml_confirmed_rule:
            if max_vis_risk >= 0.85:
                _add(f'{prefix}:visibility_high_risk', 0.80)
            elif max_vis_risk >= 0.72:
                _add(f'{prefix}:visibility_moderate_risk', 0.45)

        # Active-ML signals (never present in off / shadow modes)
        if ml_rec is not None:
            from .ml_boundary import ML_GUARDRAIL_VETO_REASONS

            ml_div = abs(int(ml_raw) - int(ml_final_b)) if (ml_raw is not None and ml_final_b is not None) else 0
            ml_rule_div = abs(int(ml_raw) - int(ml_rule_b)) if (ml_raw is not None and ml_rule_b is not None) else 0

            # M1: Guardrail vetoed a sizable ML shift (>= 3f)
            if ml_fb in ML_GUARDRAIL_VETO_REASONS and ml_div >= 3:
                _add(f'{prefix}:ml_guardrail_veto({ml_fb})', 0.85)

            # M2: Substantial ML vs rule divergence blocked by LLR gate
            if (ml_fb == 'below_llr_threshold'
                    and ml_rule_div >= 4
                    and ml_llr is not None and float(ml_llr) >= 1.2):
                _add(f'{prefix}:ml_llr_blocked_divergence', 0.80)

            # M3: High ML risk score with boundary movement/uncertainty
            if ml_risk is not None:
                r_val = float(ml_risk)
                if r_val >= 0.78 and (ml_rule_div >= 2 or rule_shift_f >= 3 or bg_cnt < 2):
                    _add(f'{prefix}:ml_high_risk', 0.80)
                elif r_val >= 0.65 and ml_rule_div >= 2:
                    _add(f'{prefix}:ml_moderate_risk', 0.45)

            # M4: Large applied ML shift on an uncertain / low-background edge
            if (ml_applied and ml_rule_b is not None and ml_final_b is not None
                    and abs(int(ml_final_b) - int(ml_rule_b)) >= 6
                    and ((ml_risk is not None and float(ml_risk) >= 0.45) or bg_cnt < 2)):
                _add(f'{prefix}:ml_large_shift_uncertain', 0.80)

    flagged = score >= 0.80
    return flagged, tuple(reasons), round(score, 4)


def _estimate(track: Track, stamps: dict[int, float], sub: PredictedSubtitle, start: float, end: float) -> None:
    from .fade_estimation import FadeEstimate, estimate_fade

    for opening, edge, boundary in ((True, track.opening, start), (False, track.closing, end)):
        response = FadeEstimate()
        if edge is not None and edge.template is not None:
            response = estimate_fade(edge.responses, stamps, track.start, track.end - 1, boundary,
                                     opening=opening, uncertain=edge.uncertain)
        if response.transition_ms is not None:
            assert sub.visible_start is not None
            response.transition_ms -= start - sub.visible_start
        if opening:
            sub.fade_in = response
        else:
            sub.fade_out = response


def _write_debug(path: str, video: Video, pipeline: PipelineObservations, tracks: list[list[Track]],
                 stats: dict[str, Any], edges: list[Edge], survived_ids: set[int] | None = None) -> None:
    # Each record is written independently so large inputs can be streamed.
    with open(path, 'w', encoding='utf-8', newline='\n') as output:
        def record(**data: Any) -> None:
            output.write(json.dumps(data, ensure_ascii=False, default=lambda obj: obj.tolist()) + '\n')

        record(type='run', time_base=pipeline.time_base, range_display_origin=pipeline.display_origin,
               container_offset_ms=video.start_time_offset_ms, transforms=video.validated_zones,
               range_end_ms=pipeline.range_end_ms, terminal_ms=pipeline.terminal_ms,
               engine=pipeline.engine, ocr_ms=video._ocr_elapsed_ms, ocr_calls=pipeline.pass_calls,
               detection_images=pipeline.detection_images, recognition_images=pipeline.recognition_images,
               extra_ocr_calls=max(0,pipeline.pass_calls-2), **stats)
        for zone, obs in enumerate(pipeline.zones):
            for i, timestamp in video.frame_timestamps.items():
                sample = obs.frames.get(i)
                record(type='frame', zone=zone, index=i, display_index=i + pipeline.display_origin,
                       pts=pipeline.source_pts.get(i), pts_ms=timestamp, sampled=sample is not None,
                       observation=asdict(sample) if sample else None, state=sample.state if sample else 'unsampled')
            for event in obs.recognition.values():
                record(type='recognition', zone=zone, **asdict(event))
        for zone, items in enumerate(tracks):
            for track in items:
                prof = track.visibility_profile
                vis_summary = (
                    dict(
                        plateau_level=prof.plateau_level,
                        plateau_samples=prof.plateau_samples,
                        first_visible=prof.first_visible,
                        first_stable=prof.first_stable,
                        last_stable=prof.last_stable,
                        last_visible=prof.last_visible,
                        has_interior_plateau=prof.has_interior_plateau,
                    )
                    if prof is not None else None
                )
                sec_review = (
                    dict(opening=asdict(prof.opening_review), closing=asdict(prof.closing_review))
                    if prof is not None else None
                )
                risk_assess = (
                    dict(
                        opening=dict(
                            miss_risk=prof.opening_review.miss_risk,
                            miss_score=prof.opening_review.miss_score,
                            overextend_risk=prof.opening_review.overextend_risk,
                            overextend_score=prof.opening_review.overextend_score,
                            adjacent_misattribution_risk=prof.opening_review.adjacent_misattribution_risk,
                        ),
                        closing=dict(
                            miss_risk=prof.closing_review.miss_risk,
                            miss_score=prof.closing_review.miss_score,
                            overextend_risk=prof.closing_review.overextend_risk,
                            overextend_score=prof.closing_review.overextend_score,
                            adjacent_misattribution_risk=prof.closing_review.adjacent_misattribution_risk,
                        ),
                    )
                    if prof is not None else None
                )
                record(type='track', zone=zone, original=track.original,
                       preliminary=track.preliminary, start=track.start, end_exclusive=track.end,
                       survived=(id(track) in survived_ids) if survived_ids is not None else True,
                       verified=track.verified, text=track.subtitle.text, absorbed=track.absorbed, short_review=track.short_review,
                       visibility_summary=vis_summary, secondary_review=sec_review, risk_assessment=risk_assess,
                       fade_in=asdict(track.subtitle.fade_in) if track.subtitle.fade_in else None,
                       fade_out=asdict(track.subtitle.fade_out) if track.subtitle.fade_out else None)
                if prof is not None and (survived_ids is None or id(track) in survived_ids):
                    for side_name, fv_list in (('opening', prof.opening_frames), ('closing', prof.closing_frames)):
                        for fv in fv_list:
                            record(type='visibility', zone=zone, track_index=prof.track_index,
                                   side=side_name, **asdict(fv))
        for edge in edges:
            record(type='boundary', zone=edge.zone, original=edge.base, proposed=edge.boundary,
                   opening=edge.opening, anchor=asdict(edge.anchor), reason=edge.reason, uncertain=edge.uncertain,
                   seed=edge.seed, rejected=edge.rejected, measured=sorted(edge.responses), outer=edge.outer,
                   background_count=edge.template.background_count if edge.template else 0, retry=edge.retry, seam=edge.seam)
            for i, r in edge.responses.items():
                state = 'visible' if i in edge.accepted else 'unsupported'
                if r.level == 0 and r.value <= r.weak:
                    state = 'background_supported' if r.support < .30 and not edge.competition.get(i) else 'unsupported'
                if i in edge.interior and i not in edge.accepted:
                    state = 'continuous_interior'
                elif i == edge.rejected:
                    state = 'rejected'
                elif i not in edge.accepted and state == 'unsupported':
                    state = 'measured_only'
                record(type='response', zone=edge.zone, boundary=edge.base, opening=edge.opening, index=i,
                       pts_ms=video.frame_timestamps[i], state=state, competition=edge.competition.get(i), **asdict(r))

def partition_candidates(subtitles: list[PredictedSubtitle], video: Video, *, diag_logger: Any = None) -> list[PredictedSubtitle]:
    """Expose gaps and persistent close-text switches before the legacy cleanup."""
    result = []
    assert video.observations is not None
    stamps = video.frame_timestamps
    group_counter = 0
    for sub in subtitles:
        events = video.observations.zones[sub.zone_index].recognition
        repeat_gap = {i for i in range(1, len(sub.frames))
                      if sub.frames[i].start_index > sub.frames[i - 1].end_index + 1}
        switch = set()
        for i in range(1, len(sub.frames)):
            left, right = sub.frames[i - 1:i + 1]
            a, b = _visual_identity(left.text), _visual_identity(right.text)
            if a == b or min(len(a), len(b)) < 3 or a in b or b in a:
                continue
            if video.observations.engine != 'paddleocr' or min(left.confidence or 0., right.confidence or 0.) < .91:
                continue
            stable_left = i >= 2 and _visual_identity(sub.frames[i - 2].text) == a
            stable_right = i + 1 < len(sub.frames) and _visual_identity(sub.frames[i + 1].text) == b
            sustained_left = stamps[left.end_index] - stamps[left.start_index] >= 100
            sustained_right = stamps[right.end_index] - stamps[right.start_index] >= 100
            if stable_left and stable_right or (
                (stable_left or sustained_left) and (stable_right or sustained_right)
                and min(left.confidence, right.confidence) >= .97
            ):
                if left.start_index in events and right.start_index in events:
                    switch.add(i)

        cuts = [0, *sorted(repeat_gap | switch), len(sub.frames)]
        if len(cuts) == 2:
            result.append(sub)
        else:
            # Split contiguous switch-only segments into the same tentative switch group so
            # refine_tracks can visually confirm or revert close-text OCR jitter.
            parent_id = diag_logger.get_subtitle_id(sub) if (diag_logger is not None and diag_logger.enabled) else None
            child_ids: list[str] = []
            current_group = group_counter
            group_counter += 1
            for a_idx, b_idx in zip(cuts, cuts[1:]):
                if a_idx in repeat_gap:
                    current_group = group_counter
                    group_counter += 1
                piece = PredictedSubtitle(sub.frames[a_idx:b_idx], sub.zone_index, sub.sim_threshold, sub.lang, sub._language_model)
                if a_idx in switch or b_idx in switch:
                    setattr(piece, '_switch_group', current_group)
                if diag_logger is not None and diag_logger.enabled:
                    cid = diag_logger.bind_subtitle_id(piece, f'z{sub.zone_index}-cue')
                    child_ids.append(cid)
                result.append(piece)
            if diag_logger is not None and diag_logger.enabled:
                diag_logger.log_subtitle_record(
                    'split_event',
                    stage='partition_candidates',
                    zone=sub.zone_index,
                    parent_cue_id=parent_id,
                    child_cue_ids=child_ids,
                    repeat_gap_frame_indices=[sub.frames[idx].start_index for idx in sorted(repeat_gap)],
                    switch_frame_indices=[sub.frames[idx].start_index for idx in sorted(switch)],
                )
    return result
