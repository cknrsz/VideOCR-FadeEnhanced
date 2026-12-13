"""Estimate transition timing using unified per-frame visibility or trajectory responses."""
from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np

from .stroke_template import StrokeResponse

if TYPE_CHECKING:
    from .visibility import EndpointReview, FrameVisibility, TrackVisibilityProfile


@dataclass
class FadeEstimate:
    status: str = 'unknown'
    duration_ms: float | None = None
    transition_ms: float | None = None
    confidence: float | None = None
    kind: str = 'unknown'
    frame_count: int = 0
    first_visible_frame: int | None = None
    stable_frame: int | None = None
    last_visible_frame: int | None = None
    initial_visibility: float | None = None
    midpoint_visibility: float | None = None
    midpoint_ms: float | None = None
    frame_visibilities: tuple[tuple[int, float, float], ...] = ()


def estimate_fade(samples: dict[int, StrokeResponse], stamps: dict[int, float], first: int, last: int,
                  visible_boundary_ms: float, *, opening: bool, uncertain: bool) -> FadeEstimate:
    if uncertain:
        return FadeEstimate()

    edge = first if opening else last
    step = 1 if opening else -1
    inside = []
    for frame in range(edge, (last + 1 if opening else first - 1), step):
        response = samples.get(frame)
        if response is None or response.level == 0:
            break
        inside.append((frame, response))
    outside = samples.get(edge - step)
    if len(inside) < 3 or outside is None or outside.level == 2:
        return FadeEstimate()

    values = np.asarray([response.value for _, response in inside])
    noise = np.asarray([response.noise for _, response in inside])
    if not np.all(np.isfinite(values)):
        return FadeEstimate()
    smoothed = values.copy()
    smoothed[1:-1] = np.median(np.stack((values[:-2], values[1:-1], values[2:])), axis=0)

    # Locate a flat multi-frame region and estimate its response and normal
    # fluctuation. A locally steady response need not represent full opacity.
    top_count = min(7, max(3, len(values) // 6))
    plateau = float(np.median(np.partition(smoothed, -top_count)[-top_count:]))
    if plateau < .50:
        return FadeEstimate()
    for i in range(len(values) - 2):
        block = values[i:i + 3]
        center = float(np.median(block))
        jitter = min(.14, max(.040, float(np.median(noise[i:i + 3])) * .36, abs(center) * .055))
        if center < plateau - jitter or np.max(np.abs(block - center)) > jitter:
            continue
        if np.count_nonzero(smoothed[i:] > center + jitter) > 1:
            continue
        pre = smoothed[:i]
        if values[0] >= center - jitter and outside.level == 0 and outside.value < max(outside.weak, center * .20):
            return FadeEstimate('hard_cut', 0., visible_boundary_ms, .85, kind='hard_cut')
        if i < 2 or outside.value > values[0] + max(.03, outside.noise * .24):
            continue
        rise = np.diff(np.append(pre, center))
        span = center - float(values[0])
        reliable = (span >= max(center * .24, 2.5 * jitter)
                    and np.count_nonzero(pre < center - jitter) >= 2
                    and np.count_nonzero(rise < -jitter) <= 1
                    and np.sum(np.maximum(0, -rise)) < span * .33
                    and np.count_nonzero(rise > min(jitter * .45, span * .20)) >= 2)
        if reliable:
            transition = stamps[inside[i][0]]
            duration = abs(transition - visible_boundary_ms)
            if duration > 0:
                confidence = min(.98, .60 + .23 * span / center + .03 * min(i, 5))
                return FadeEstimate('estimated', duration, transition, confidence, kind='linear', frame_count=i)
    return FadeEstimate()


def _estimate_side_from_profile(
    fvs: list[FrameVisibility],
    review: EndpointReview,
    first: int,
    last: int,
    visible_boundary_ms: float,
    offset_ms: float,
    total_frames: int,
    *,
    opening: bool,
) -> FadeEstimate:
    edge_f = first if opening else last
    step = 1 if opening else -1
    # Never fabricate animations at clip edges without an observed exterior reference frame.
    if (opening and edge_f <= 0) or (not opening and edge_f >= total_frames - 1):
        return FadeEstimate()
    track_len = last - first + 1
    if track_len < 3:
        return FadeEstimate()

    by_f = {fv.frame: fv for fv in fvs}
    edge_fv = by_f.get(edge_f)
    out_fv = by_f.get(edge_f - step)
    if edge_fv is None or out_fv is None:
        return FadeEstimate()
    if edge_fv.reliability < 0.42 or out_fv.visibility > max(0.08, edge_fv.visibility + 0.03):
        return FadeEstimate()

    trend = review.trend
    vis_boundary_out = visible_boundary_ms - offset_ms

    # 1. Hard cut: visible edge frame already at stable plateau, exterior has no own strokes.
    if (
        trend.kind == 'hard_cut'
        and edge_fv.visibility >= 0.84
        and out_fv.visibility <= 0.08
    ):
        return FadeEstimate(
            status='hard_cut',
            duration_ms=0.0,
            transition_ms=vis_boundary_out,
            confidence=round(min(0.96, 0.70 + 0.25 * edge_fv.reliability), 3),
            kind='hard_cut',
            frame_count=0,
            first_visible_frame=first if opening else None,
            stable_frame=edge_f,
            last_visible_frame=last if not opening else None,
            initial_visibility=round(float(min(1.0, edge_fv.visibility)), 4),
        )

    # 2. Single-frame fade in or fade out: 0% -> 15% -> 100% -> 100% (or symmetric tail)
    next_fv = by_f.get(edge_f + step)
    if (
        trend.kind == 'single_frame'
        and next_fv is not None
        and out_fv.visibility <= 0.05
        and 0.04 <= edge_fv.visibility <= 0.78
        and edge_fv.reliability >= 0.55
        and next_fv.visibility >= 0.84
        and next_fv.visibility - edge_fv.visibility >= 0.16
    ):
        trans_ms = next_fv.pts_ms - offset_ms
        dur_ms = abs(trans_ms - vis_boundary_out)
        if dur_ms > 0:
            kind = 'crossfade' if edge_fv.state == 'crossfade' else 'single_frame'
            conf = min(0.95, 0.58 + 0.35 * edge_fv.reliability)
            return FadeEstimate(
                status='estimated',
                duration_ms=dur_ms,
                transition_ms=trans_ms,
                confidence=round(conf, 3),
                kind=kind,
                frame_count=1,
                first_visible_frame=first if opening else None,
                stable_frame=next_fv.frame,
                last_visible_frame=last if not opening else None,
                initial_visibility=round(float(max(0.03, min(0.85, edge_fv.visibility))), 4),
                frame_visibilities=((edge_fv.frame, edge_fv.pts_ms - offset_ms, round(float(edge_fv.visibility), 4)),),
            )

    # 3. Multi-frame fade (linear, slow_linear, nonlinear, or crossfade)
    if (
        trend.kind in ('linear', 'slow_linear', 'nonlinear')
        and trend.stable_frame is not None
        and trend.reliability >= 0.55
    ):
        stable_f = trend.stable_frame
        stable_fv = by_f.get(stable_f)
        if stable_fv is None:
            return FadeEstimate()
        ramp_ids = list(range(edge_f, stable_f, step))
        ramp = [by_f[k] for k in ramp_ids if k in by_f]
        if len(ramp) < 2:
            return FadeEstimate()
        trans_ms = stable_fv.pts_ms - offset_ms
        dur_ms = abs(trans_ms - vis_boundary_out)
        if dur_ms <= 0:
            return FadeEstimate()
        span = float(stable_fv.visibility - edge_fv.visibility)
        if span < 0.16:
            return FadeEstimate()
        has_crossfade = any(fv.state == 'crossfade' for fv in ramp)
        kind = 'crossfade' if has_crossfade else trend.kind
        mid_fv = ramp[len(ramp) // 2] if kind == 'nonlinear' and len(ramp) >= 4 else None
        conf = min(0.98, 0.50 + 0.35 * trend.reliability + 0.10 * min(1.0, span))
        return FadeEstimate(
            status='estimated',
            duration_ms=dur_ms,
            transition_ms=trans_ms,
            confidence=round(conf, 3),
            kind=kind,
            frame_count=abs(stable_f - edge_f),
            first_visible_frame=first if opening else None,
            stable_frame=stable_f,
            last_visible_frame=last if not opening else None,
            initial_visibility=round(float(max(0.0, min(0.95, edge_fv.visibility))), 4),
            midpoint_visibility=round(float(max(0.02, min(0.98, mid_fv.visibility))), 4) if mid_fv else None,
            midpoint_ms=(mid_fv.pts_ms - offset_ms) if mid_fv else None,
            frame_visibilities=tuple(
                (fv.frame, fv.pts_ms - offset_ms, round(float(max(0.0, min(1.0, fv.visibility))), 4))
                for fv in ramp
            ),
        )

    return FadeEstimate()


def estimate_track_fades(
    profile: TrackVisibilityProfile,
    stamps: dict[int, float],
    total_frames: int,
    start_ms: float,
    end_ms: float,
    offset_ms: float,
) -> tuple[FadeEstimate, FadeEstimate]:
    """Estimate opening and closing FadeEstimate from unified TrackVisibilityProfile."""
    first, last = profile.first_visible, profile.last_visible
    fade_in = _estimate_side_from_profile(
        profile.opening_frames, profile.opening_review, first, last, start_ms, offset_ms, total_frames, opening=True
    )
    fade_out = _estimate_side_from_profile(
        profile.closing_frames, profile.closing_review, first, last, end_ms, offset_ms, total_frames, opening=False
    )

    # Handle short no-plateau cues with a clear single interior peak (len >= 5 frames)
    if (
        fade_in.status == 'unknown'
        and fade_out.status == 'unknown'
        and first > 0
        and last < total_frames - 1
        and last - first + 1 >= 5
    ):
        in_map = {fv.frame: fv for fv in profile.opening_frames if first <= fv.frame <= last}
        cl_map = {fv.frame: fv for fv in profile.closing_frames if first <= fv.frame <= last}
        merged = {k: (in_map[k] if k in in_map else cl_map[k]) for k in range(first, last + 1) if k in in_map or k in cl_map}
        if len(merged) == last - first + 1:
            seq = [merged[k] for k in range(first, last + 1)]
            peak_idx = int(np.argmax([fv.visibility for fv in seq]))
            peak_fv = seq[peak_idx]
            if (
                2 <= peak_idx <= len(seq) - 3
                and peak_fv.visibility >= 0.65
                and peak_fv.block_support >= 0.80
                and seq[0].visibility <= peak_fv.visibility * 0.65
                and seq[-1].visibility <= peak_fv.visibility * 0.65
            ):
                left_diffs = np.diff([fv.visibility for fv in seq[:peak_idx + 1]])
                right_diffs = np.diff([fv.visibility for fv in seq[peak_idx:]])
                if np.all(left_diffs >= -0.04) and np.all(right_diffs <= 0.04):
                    peak_ms = peak_fv.pts_ms - offset_ms
                    fade_in = FadeEstimate(
                        status='estimated',
                        duration_ms=max(1.0, peak_ms - (start_ms - offset_ms)),
                        transition_ms=peak_ms,
                        confidence=0.72,
                        kind='no_plateau',
                        frame_count=peak_idx,
                        first_visible_frame=first,
                        stable_frame=peak_fv.frame,
                        initial_visibility=round(float(max(0.0, min(0.9, seq[0].visibility))), 4),
                        frame_visibilities=tuple(
                            (fv.frame, fv.pts_ms - offset_ms, round(float(max(0.0, min(1.0, fv.visibility))), 4))
                            for fv in seq[:peak_idx]
                        ),
                    )
                    fade_out = FadeEstimate(
                        status='estimated',
                        duration_ms=max(1.0, (end_ms - offset_ms) - peak_ms),
                        transition_ms=peak_ms,
                        confidence=0.72,
                        kind='no_plateau',
                        frame_count=len(seq) - 1 - peak_idx,
                        stable_frame=peak_fv.frame,
                        last_visible_frame=last,
                        initial_visibility=round(float(max(0.0, min(0.9, seq[-1].visibility))), 4),
                        frame_visibilities=tuple(
                            (fv.frame, fv.pts_ms - offset_ms, round(float(max(0.0, min(1.0, fv.visibility))), 4))
                            for fv in seq[peak_idx + 1:]
                        ),
                    )
    return fade_in, fade_out
