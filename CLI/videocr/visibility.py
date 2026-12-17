"""Unified per-frame subtitle visibility measurement, trend analysis, and conservative boundary review."""
from __future__ import annotations

import csv
import html
import json
import os
from bisect import bisect_left, bisect_right
from dataclasses import asdict, dataclass, field
from difflib import SequenceMatcher
from pathlib import Path
from typing import TYPE_CHECKING, Any, Sequence

import numpy as np

from .ml_boundary import (
    MAX_SEQ_LEN,
    META_DIM,
    PATCH_FRAMES,
    PATCH_HEIGHT,
    PATCH_WIDTH,
    SEQ_CHANNELS,
    EndpointFeaturePacket,
)
from .refinement_frames import WindowFrames
from .stroke_template import Rect, StrokeResponse, StrokeTemplate, _highpass, _mad, build_template

if TYPE_CHECKING:
    from .temporal_refinement import Edge, Track, _DistinctEvidence


@dataclass
class FrameVisibility:
    frame: int
    display_index: int
    pts_ms: float
    visibility: float
    raw_response: float
    calibrated_response: float
    background_baseline: float
    background_noise: float
    control_response: float
    block_support: float
    positive_block_fraction: float
    spatial_consistency: float
    template_agreement: float | None
    prev_interference: float
    next_interference: float
    reliability: float
    state: str


@dataclass
class TrendFit:
    kind: str = 'unknown'
    slope_per_frame: float = 0.0
    slope_per_ms: float = 0.0
    intercept_vis: float = 0.0
    predicted_outer_vis: float | None = None
    monotonicity: float = 0.0
    fit_rmse: float = 0.0
    nonlinear_model: str | None = None
    reliability: float = 0.0
    plateau_level: float = 1.0
    stable_frame: int | None = None
    transition_frames: int = 0


@dataclass
class EndpointReview:
    preliminary_frame: int
    final_frame: int
    shift_frames: int = 0
    applied: bool = False
    reason: str = 'kept_preliminary'
    unmodified_reason: str | None = None
    outer_rejected_frame: int | None = None
    outer_rejected_visibility: float | None = None
    weak_budget_ms: float = 78.0
    miss_risk: str = 'low'
    miss_score: float = 0.0
    overextend_risk: str = 'low'
    overextend_score: float = 0.0
    adjacent_misattribution_risk: str = 'low'
    trend: TrendFit = field(default_factory=TrendFit)


@dataclass
class TrackVisibilityProfile:
    zone: int
    track_index: int
    original: tuple[int, int]
    preliminary: tuple[int, int]
    final: tuple[int, int]
    plateau_level: float
    plateau_samples: int
    opening_frames: list[FrameVisibility]
    closing_frames: list[FrameVisibility]
    opening_review: EndpointReview
    closing_review: EndpointReview
    first_visible: int
    first_stable: int | None
    last_stable: int | None
    last_visible: int
    has_interior_plateau: bool


@dataclass
class VisibilityConfig:
    enabled: bool = True
    bypass_only: bool = False
    slow_fade: bool = True
    one_frame: bool = True
    weak_ms_override: float | None = None


def parse_visibility_config() -> VisibilityConfig:
    raw = os.environ.get('VIDEOCR_VISIBILITY', '').strip().upper()
    if raw == '0':
        return VisibilityConfig(enabled=False, bypass_only=False, slow_fade=False, one_frame=False)
    if not raw or raw == 'DEFAULT':
        return VisibilityConfig()
    tokens = [t.strip() for t in raw.split(',') if t.strip()]
    cfg = VisibilityConfig()
    for token in tokens:
        if token == 'BYPASS':
            cfg.bypass_only = True
        elif token == 'NO_SLOW_FADE':
            cfg.slow_fade = False
        elif token == 'NO_ONE_FRAME':
            cfg.one_frame = False
        elif token.startswith('WEAK_MS='):
            try:
                cfg.weak_ms_override = float(token.split('=', 1)[1])
            except ValueError:
                pass
    return cfg


def _visual_identity(text: str) -> str:
    import unicodedata
    norm = ''.join(ch for ch in unicodedata.normalize('NFKC', text).casefold() if ch.isalnum())
    return norm.translate(str.maketrans('へべぺ', 'ヘベペ'))


def _frame_l1_diff(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.mean(np.abs(a.astype(np.float32) - b.astype(np.float32))))


def _safe_interior_plateau(
    edge: Edge | None,
    track_start: int,
    track_end: int,
) -> tuple[float, int, list[int]]:
    """Estimate robust plateau scale from high-support interior frames."""
    if edge is None or edge.template is None:
        return 1.0, 0, []
    candidates: list[tuple[int, float]] = []
    lo = max(track_start, edge.anchor.source - 10)
    hi = min(track_end, edge.anchor.source + 11)
    for idx in range(track_start, track_end):
        resp = edge.responses.get(idx)
        if resp is None:
            continue
        if resp.level == 2 and resp.support >= 0.75 and resp.value >= 0.45:
            candidates.append((idx, resp.value))
    if not candidates:
        for idx in range(lo, hi):
            resp = edge.responses.get(idx)
            if resp is not None and resp.level == 2 and resp.support >= 0.60:
                candidates.append((idx, resp.value))
    if not candidates:
        return 1.0, 0, []
    # Select up to 7 well-spaced frames near the upper steady region to avoid fade shoulders.
    vals = np.asarray([v for _, v in candidates], dtype=np.float64)
    if len(vals) >= 4:
        hi_q = float(np.quantile(vals, 0.70))
        steady = [(idx, v) for idx, v in candidates if v >= hi_q * 0.85]
        if len(steady) >= 2:
            candidates = steady
    if len(candidates) > 7:
        step = (len(candidates) - 1) / 6.0
        picked = [candidates[round(k * step)] for k in range(7)]
    else:
        picked = candidates
    level = float(np.median([v for _, v in picked]))
    return max(0.35, level), len(picked), [idx for idx, _ in picked]


def _measure_independent_sequence(
    own_rects: tuple[Rect, ...],
    own_clear_frames: list[np.ndarray],
    rival_clear_frames: list[np.ndarray],
    target_frames: list[np.ndarray],
) -> list[float] | None:
    """Measure independent visibility on target frames using two clear own and rival frames."""
    if len(own_clear_frames) < 2 or len(rival_clear_frames) < 2 or not target_frames:
        return None
    template = build_template(own_clear_frames[0], own_clear_frames[1:], [], own_rects)
    if template is None:
        return None
    all_ims = own_clear_frames[:2] + rival_clear_frames[:2] + target_frames
    features = np.stack([_highpass(im, template.x, template.y, template.radius) for im in all_ims])
    ref = features[:2].mean(axis=0)
    strength = np.linalg.norm(ref, axis=1)
    keep = (
        template.valid[template.block]
        & (strength >= 30)
        & (np.linalg.norm(features[0] - features[1], axis=1) < 0.15 * strength)
        & (np.linalg.norm(features[2:4], axis=2).max(axis=0) < 0.12 * strength)
    )
    blocks = template.block[keep]
    counts = np.bincount(blocks, minlength=len(template.valid))
    valid = counts >= 10
    if int(valid.sum()) < max(3, int(0.25 * template.valid.sum())):
        return None
    scale = np.bincount(blocks, weights=strength[keep] ** 2, minlength=len(template.valid))[valid]
    levels: list[float] = []
    for frame in features[4:]:
        dot = np.sum(frame[keep] * ref[keep], axis=1)
        votes = np.bincount(blocks, weights=dot, minlength=len(template.valid))[valid] / scale
        levels.append(float(np.median(votes)))
    return levels


def _template_agreement_score(
    edge: Edge,
    reader: WindowFrames,
    plateau_ids: list[int],
    check_ids: list[int],
) -> dict[int, float]:
    """Compare raw projection correlation across two separated clear interior frames."""
    if edge.template is None or len(plateau_ids) < 2 or not check_ids:
        return {}
    ref_a, ref_b = plateau_ids[0], plateau_ids[-1]
    if abs(ref_b - ref_a) < 2:
        return {}
    needed = {ref_a, ref_b, *check_ids}
    ims = reader.read(needed, {edge.zone})
    if (edge.zone, ref_a) not in ims or (edge.zone, ref_b) not in ims:
        return {}
    tpl = edge.template
    fa = _highpass(ims[edge.zone, ref_a], tpl.x, tpl.y, tpl.radius)
    fb = _highpass(ims[edge.zone, ref_b], tpl.x, tpl.y, tpl.radius)
    valid_px = tpl.valid[tpl.block]
    if not np.any(valid_px):
        return {}
    va = fa[valid_px]
    vb = fb[valid_px]
    na = float(np.linalg.norm(va))
    nb = float(np.linalg.norm(vb))
    if na < 1e-3 or nb < 1e-3:
        return {}
    ref_cos = float(np.sum(va * vb) / (na * nb))
    if ref_cos < 0.65:
        return {}
    out: dict[int, float] = {}
    for k in check_ids:
        im = ims.get((edge.zone, k))
        if im is None:
            continue
        fk = _highpass(im, tpl.x, tpl.y, tpl.radius)[valid_px]
        da = float(np.sum(fk * va) / (na * na))
        db = float(np.sum(fk * vb) / (nb * nb))
        denom = max(0.05, abs(da), abs(db))
        out[k] = float(max(0.0, min(1.0, 1.0 - abs(da - db) / denom)))
    return out


def _quiet_exterior_calibration(
    edge: Edge,
    reader: WindowFrames,
    stamps: list[float],
    exterior_ids: list[int],
    opening: bool,
) -> tuple[np.ndarray | None, np.ndarray | None, float, float, int]:
    """Compute decontaminated quiet exterior block median and block MAD on pure background frames."""
    tpl = edge.template
    if tpl is None or not exterior_ids:
        return None, None, 0.0, 0.0, 0
    ims = reader.read(set(exterior_ids), {edge.zone})
    valid = tpl.valid
    scale = np.maximum(0.25, tpl.clear - tpl.background)
    rows: list[np.ndarray] = []
    ordered = sorted(exterior_ids, reverse=opening)  # closest to edge first
    kept_ids: list[int] = []
    for k in ordered:
        im = ims.get((edge.zone, k))
        if im is None:
            continue
        main, _ = tpl.project(im)
        blocks = (main - tpl.background) / scale
        rows.append(blocks)
        kept_ids.append(k)
    if not rows:
        return None, None, 0.0, 0.0, 0
    arr = np.stack(rows)  # shape (N, num_blocks), ordered closest -> farthest
    meds = np.median(arr[:, valid], axis=1)
    # Exclude any frame near the boundary that looks contaminated by a tail or another subtitle.
    quiet_mask = np.abs(meds) <= max(0.030, float(np.min(np.abs(meds))) + 0.022)
    if np.count_nonzero(quiet_mask) >= 2:
        arr_q = arr[quiet_mask]
    else:
        arr_q = arr
    q_block_med = np.median(arr_q, axis=0)
    q_block_mad = _mad(arr_q, axis=0)
    q_med = float(np.median(q_block_med[valid]))
    # Temporal frame-to-frame noise estimate on quiet frames
    q_frame_meds = np.median(arr_q[:, valid], axis=1)
    q_mad = float(_mad(q_frame_meds)) if len(q_frame_meds) >= 2 else float(np.median(q_block_mad[valid]))
    return q_block_med, q_block_mad, q_med, q_mad, len(arr_q)


def _theil_sen_slope(xs: np.ndarray, ys: np.ndarray) -> tuple[float, float]:
    """Return (slope, intercept) using median pairwise slope."""
    n = len(xs)
    if n < 2:
        return 0.0, float(ys[0]) if n == 1 else 0.0
    slopes: list[float] = []
    for i in range(n):
        for j in range(i + 1, n):
            dx = float(xs[j] - xs[i])
            if abs(dx) > 1e-9:
                slopes.append(float((ys[j] - ys[i]) / dx))
    if not slopes:
        return 0.0, float(np.median(ys))
    slope = float(np.median(slopes))
    intercept = float(np.median(ys - slope * xs))
    return slope, intercept


def analyze_discrete_trend(
    frames: list[int],
    stamps_ms: list[float],
    visibilities: list[float],
    *,
    opening: bool,
    plateau_level: float = 1.0,
    noise_floor: float = 0.025,
) -> TrendFit:
    """Analyze discrete frame-by-frame visibility sequence without erasing single-frame endpoints."""
    if not frames or len(frames) != len(visibilities):
        return TrendFit()

    # Order from outer edge inward toward plateau: index 0 = edge frame, increasing toward interior.
    seq_f = list(frames) if opening else list(reversed(frames))
    seq_t = list(stamps_ms) if opening else list(reversed(stamps_ms))
    seq_v = [float(v) for v in (visibilities if opening else reversed(visibilities))]

    v_arr = np.asarray(seq_v, dtype=np.float64)
    # Protect endpoints seq_v[0] and seq_v[-1]; only clean isolated single-frame spikes inside >=4 samples.
    cleaned = v_arr.copy()
    jitter = max(0.035, noise_floor * 0.5, 0.045)
    if len(cleaned) >= 4:
        for k in range(1, len(cleaned) - 1):
            lo, hi = min(cleaned[k - 1], cleaned[k + 1]), max(cleaned[k - 1], cleaned[k + 1])
            if (cleaned[k] < lo - 2.5 * jitter or cleaned[k] > hi + 2.5 * jitter) and cleaned[k + 1] >= cleaned[k - 1] - jitter:
                cleaned[k] = 0.5 * (cleaned[k - 1] + cleaned[k + 1])

    # Locate steady plateau onset from inward sequence
    stable_idx: int | None = None
    for idx in range(len(cleaned)):
        if cleaned[idx] >= 0.84:
            # Confirm either sustained high values or single frame followed by high plateau
            tail = cleaned[idx:min(len(cleaned), idx + 3)]
            if len(tail) >= 2 and float(np.min(tail)) >= 0.78:
                stable_idx = idx
                break
            if len(tail) == 1 and cleaned[idx] >= 0.88:
                stable_idx = idx
                break

    # A high sample on a rising ramp isn't necessarily the plateau. Keep the
    # original hard-cut and single-frame tests, and require measured growth.
    if stable_idx is not None and stable_idx >= 2:
        while stable_idx + 1 < len(cleaned) and cleaned[stable_idx] < 0.98:
            ahead = cleaned[stable_idx + 1:stable_idx + 3]
            if np.median(ahead) - cleaned[stable_idx] < 0.015 or ahead[0] < cleaned[stable_idx]:
                break
            stable_idx += 1

    if stable_idx == 0:
        return TrendFit(
            kind='hard_cut',
            slope_per_frame=0.0,
            slope_per_ms=0.0,
            intercept_vis=float(cleaned[0]),
            predicted_outer_vis=0.0,
            monotonicity=1.0,
            fit_rmse=0.0,
            reliability=0.90,
            plateau_level=plateau_level,
            stable_frame=seq_f[0],
            transition_frames=0,
        )

    if stable_idx == 1 and cleaned[0] <= 0.78 and cleaned[1] >= 0.84:
        return TrendFit(
            kind='single_frame',
            slope_per_frame=float(cleaned[1] - cleaned[0]),
            slope_per_ms=float((cleaned[1] - cleaned[0]) / max(1.0, abs(seq_t[1] - seq_t[0]))),
            intercept_vis=float(cleaned[0]),
            predicted_outer_vis=0.0,
            monotonicity=1.0,
            fit_rmse=0.0,
            reliability=0.80,
            plateau_level=plateau_level,
            stable_frame=seq_f[1],
            transition_frames=1,
        )

    end_slice = (stable_idx + 1) if stable_idx is not None else len(cleaned)
    ramp_v = cleaned[:end_slice]
    ramp_f = np.asarray(seq_f[:end_slice], dtype=np.float64)
    ramp_t = np.asarray(seq_t[:end_slice], dtype=np.float64)

    if len(ramp_v) < 2:
        return TrendFit(kind='unknown', plateau_level=plateau_level)

    # Coordinate along fade direction (0 at edge frame, increasing inward)
    x_idx = np.abs(ramp_f - ramp_f[0])
    dt = np.abs(ramp_t - ramp_t[0])
    slope_f, inter_f = _theil_sen_slope(x_idx, ramp_v)
    slope_ms, _ = _theil_sen_slope(dt, ramp_v)
    diffs = np.diff(ramp_v)
    mono = float(np.mean(diffs >= -max(0.015, jitter * 0.4))) if len(diffs) else 0.0
    pred_lin = inter_f + slope_f * x_idx
    lin_rmse = float(np.sqrt(np.mean((ramp_v - pred_lin) ** 2)))
    pred_outer = float(inter_f - slope_f)

    nonlinear_model: str | None = None
    kind = 'unknown'
    if stable_idx is None:
        if mono >= 0.70 and slope_f > 0.006:
            kind = 'no_plateau'
    else:
        trans_frames = stable_idx
        kind = 'slow_linear' if trans_frames >= 8 else 'linear'
        if trans_frames >= 4 and dt[-1] > 1.0:
            u = dt / dt[-1]
            v0 = float(ramp_v[0])
            span = max(0.15, float(ramp_v[-1] - v0))
            models = {
                'ease_in': v0 + span * (u ** 1.85),
                'ease_out': v0 + span * (1.0 - (1.0 - u) ** 1.85),
                'smoothstep': v0 + span * (3.0 * u ** 2 - 2.0 * u ** 3),
            }
            best_name, best_rmse = min(
                ((name, float(np.sqrt(np.mean((ramp_v - curve) ** 2)))) for name, curve in models.items()),
                key=lambda item: item[1],
            )
            mid_idx = len(ramp_v) // 2
            mid_dev = abs(float(ramp_v[mid_idx] - pred_lin[mid_idx]))
            if mid_dev >= 0.11 and best_rmse <= 0.085 and best_rmse < lin_rmse * 0.65:
                kind = 'nonlinear'
                nonlinear_model = best_name

    rel = 0.0
    if kind in ('linear', 'slow_linear', 'nonlinear'):
        rel = max(0.0, min(0.98, 0.50 + 0.30 * mono + 0.18 * max(0.0, 1.0 - lin_rmse / 0.12)))
    elif kind == 'no_plateau':
        rel = max(0.0, min(0.75, 0.35 + 0.30 * mono))

    return TrendFit(
        kind=kind,
        slope_per_frame=float(slope_f),
        slope_per_ms=float(slope_ms),
        intercept_vis=float(inter_f),
        predicted_outer_vis=pred_outer,
        monotonicity=mono,
        fit_rmse=lin_rmse,
        nonlinear_model=nonlinear_model,
        reliability=rel,
        plateau_level=plateau_level,
        stable_frame=seq_f[stable_idx] if stable_idx is not None else None,
        transition_frames=int(x_idx[-1]) if stable_idx is not None else len(ramp_v),
    )


def _edge_gap_bounds(items: list[Track], idx: int, total_frames: int) -> tuple[int, int]:
    """Return safe inclusive outer limits (min_frame, max_frame_excl) leaving >= 2 buffer frames from neighbors."""
    min_f = 0
    max_f = total_frames
    if idx > 0:
        min_f = max(min_f, items[idx - 1].end + 2)
    if idx + 1 < len(items):
        max_f = min(max_f, items[idx + 1].start - 2)
    return min_f, max_f


def _falling_quiet_tail(values: list[float]) -> bool:
    """A biased template can report negative values while strokes still fade."""
    steps = np.diff(values)
    return bool(values[0] - values[-1] > 0.030 and np.median(steps) < -0.005
                and np.all(steps <= 0.005))


def review_slow_fade_edges(
    reader: WindowFrames,
    items: list[Track],
    stamps: list[float],
    terminal: float,
    cfg: VisibilityConfig,
    *,
    slow_diag: dict[tuple[int, bool], dict[str, Any]] | None = None,
) -> dict[tuple[int, bool], dict[str, Any]]:
    """Stage 2A: Adaptively extend slow linear/smooth fades past WEAK_MS=78ms when evidence is clear."""
    notes: dict[tuple[int, bool], dict[str, Any]] = {}
    if not cfg.slow_fade:
        return notes

    def _rec_slow(tid: int, is_open: bool, **info: Any) -> None:
        if slow_diag is not None:
            slow_diag[(tid, is_open)] = info

    total_frames = len(stamps)
    for idx, track in enumerate(items):
        if not track.verified:
            continue
        min_safe, max_safe = _edge_gap_bounds(items, idx, total_frames)
        for opening, edge in ((True, track.opening), (False, track.closing)):
            if edge is None or edge.template is None or edge.boundary is None or edge.internal:
                continue
            if edge.reason == 'synchronized_fine_strokes':
                _rec_slow(id(track), opening, applied=False, reason='synchronized_fine_strokes')
                continue
            # Only apply to free boundaries (not touching/near-touching competition)
            gap = (track.start - items[idx - 1].end) if (opening and idx > 0) else (
                (items[idx + 1].start - track.end) if (not opening and idx + 1 < len(items)) else 999
            )
            if gap < 4:
                _rec_slow(id(track), opening, applied=False, reason='gap_below_4', gap=gap)
                continue

            triggered = (
                edge.reason in ('weak_support_time_budget', 'video_or_window_limit', 'uncalibrated_background_plateau')
                or edge.uncertain
                or edge.template.background_count < 3
            )
            if not triggered:
                _rec_slow(id(track), opening, applied=False, reason='not_triggered', edge_reason=edge.reason, bg_count=edge.template.background_count)
                continue

            cur_edge = track.start if opening else (track.end - 1)
            step = 1 if opening else -1
            # Inspect up to 8 frames inward from cur_edge to check for genuine slow monotone ramp.
            inner_vals: list[float] = []
            inner_sups: list[float] = []
            inner_t: list[float] = []
            for k in range(8):
                f = cur_edge + k * step
                if f < track.start or f >= track.end:
                    break
                r = edge.responses.get(f)
                if r is None:
                    break
                inner_vals.append(r.value)
                inner_sups.append(r.support)
                inner_t.append(stamps[f])
            if len(inner_vals) < 4:
                _rec_slow(id(track), opening, applied=False, reason='too_few_inner_samples', inner_count=len(inner_vals))
                continue
            diffs = np.diff(inner_vals)
            mono = float(np.mean(diffs >= -0.015))
            med_step = float(np.median(diffs))
            med_sup = float(np.median(inner_sups))
            if mono < 0.80 or not (0.005 <= med_step <= 0.11) or med_sup < 0.70 or inner_vals[0] >= 0.45:
                _rec_slow(
                    id(track), opening, applied=False, reason='inner_ramp_gate_failed',
                    mono=round(mono, 4), med_step=round(med_step, 4), med_sup=round(med_sup, 4), edge_val=round(inner_vals[0], 4),
                )
                continue

            dt_ms = float(np.median(np.abs(np.diff(inner_t)))) if len(inner_t) >= 2 else 33.33
            slope_ms = med_step / max(1.0, dt_ms)
            adaptive_budget = float(np.clip(0.105 / max(1e-5, slope_ms), 95.0, 360.0))

            # Stream outward up to 2800ms or neighbor buffer to find quiet plateau and real strokes.
            max_limit = min_safe if opening else (max_safe - 1)
            t_cur = stamps[cur_edge]
            if opening:
                search_lo = max(max_limit, bisect_left(stamps, t_cur - 2800.0))
                out_ids = list(range(cur_edge - 1, search_lo - 1, -1))
            else:
                search_hi = min(max_limit, bisect_right(stamps, t_cur + 2800.0) - 1)
                out_ids = list(range(cur_edge + 1, search_hi + 1))

            if len(out_ids) < 3:
                _rec_slow(id(track), opening, applied=False, reason='outer_window_too_short', out_count=len(out_ids))
                continue

            # Evaluate in 24-frame chunks until 6 consecutive background frames are seen.
            tpl = edge.template
            scale = np.maximum(0.25, tpl.clear - tpl.background)
            scanned_rows: list[tuple[int, float, StrokeResponse, np.ndarray]] = []
            quiet_streak = 0
            chunk_size = 24
            prev_im: np.ndarray | None = reader.read({cur_edge}, {edge.zone}).get((edge.zone, cur_edge))
            for start_c in range(0, len(out_ids), chunk_size):
                chunk_ids = out_ids[start_c:start_c + chunk_size]
                ims = reader.read(set(chunk_ids), {edge.zone})
                interrupted = False
                for f in chunk_ids:
                    im = ims.get((edge.zone, f))
                    if im is None or (prev_im is not None and _frame_l1_diff(im, prev_im) > 38.0):
                        interrupted = True
                        break
                    prev_im = im
                    main, neg = tpl.project(im)
                    resp = tpl.response(main, neg)
                    blocks = (main - tpl.background) / scale
                    edge.responses[f] = resp
                    scanned_rows.append((f, stamps[f], resp, blocks))
                    if resp.value <= 0.030 and resp.support < 0.35:
                        quiet_streak += 1
                        if quiet_streak >= 6:
                            if _falling_quiet_tail([row[2].value for row in scanned_rows[-6:]]):
                                quiet_streak = 5
                                continue
                            break
                    else:
                        quiet_streak = 0
                if interrupted or quiet_streak >= 6:
                    break

            if quiet_streak < 3 or len(scanned_rows) < 4:
                _rec_slow(
                    id(track), opening, applied=False, reason='no_quiet_tail_found',
                    quiet_streak=quiet_streak, scanned_count=len(scanned_rows), adaptive_budget_ms=round(adaptive_budget, 1),
                )
                continue
            if quiet_streak < 6 and _falling_quiet_tail([row[2].value for row in scanned_rows[-quiet_streak:]]):
                _rec_slow(
                    id(track), opening, applied=False, reason='quiet_tail_still_falling',
                    quiet_streak=quiet_streak, scanned_count=len(scanned_rows), adaptive_budget_ms=round(adaptive_budget, 1),
                )
                continue

            # Recalibrate local quiet baseline from the quiet tail of scanned_rows
            quiet_blocks = np.stack([row[3] for row in scanned_rows[-quiet_streak:]])
            q_med_blk = np.median(quiet_blocks, axis=0)
            q_mad_blk = _mad(quiet_blocks, axis=0)
            valid = tpl.valid
            q_med = float(np.median(q_med_blk[valid]))
            q_mad = float(_mad(np.median(quiet_blocks[:, valid], axis=1)))
            local_weak = max(0.018, 2.8 * q_mad)

            # Walk outward from cur_edge - step while evidence holds within adaptive_budget
            cur_im = reader.read({cur_edge}, {edge.zone}).get((edge.zone, cur_edge))
            if cur_im is not None:
                cur_main, _ = tpl.project(cur_im)
                cur_blocks = (cur_main - tpl.background) / scale
                prev_val = float(np.median((cur_blocks - q_med_blk)[valid]))
            else:
                prev_val = inner_vals[0] - q_med
            weak_start_ms: float | None = None
            new_edge = cur_edge
            extended = 0
            walk_stop_reason = 'end_of_scan'
            walk_stop_detail: dict[str, Any] = {}
            for f, t_f, resp, blocks in scanned_rows:
                v_local = float(np.median((blocks - q_med_blk)[valid]))
                blk_local = (blocks - q_med_blk)[valid]
                pos_frac = float(np.mean(blk_local > np.maximum(0.015, 2.2 * q_mad_blk[valid])))
                spatial_ok = tpl.line[-1] == 0 or np.unique(tpl.line[valid][blk_local > 0.015]).size == tpl.line[-1] + 1
                ctrl_ok = v_local - 0.60 * resp.control >= 0.012
                if not (spatial_ok and ctrl_ok and v_local >= local_weak and pos_frac >= 0.60):
                    walk_stop_reason = 'below_local_threshold'
                    walk_stop_detail = {
                        'frame': f, 'v_local': round(v_local, 4), 'local_weak': round(local_weak, 4),
                        'pos_frac': round(pos_frac, 3), 'spatial_ok': bool(spatial_ok), 'ctrl_ok': bool(ctrl_ok),
                    }
                    break
                if v_local > prev_val + max(0.020, 2.5 * q_mad):
                    walk_stop_reason = 'local_trend_reversed'
                    walk_stop_detail = {'frame': f, 'v_local': round(v_local, 4), 'prev_val': round(prev_val, 4)}
                    break
                if v_local < 0.10:
                    if weak_start_ms is None:
                        weak_start_ms = t_f
                    if abs(t_f - weak_start_ms) > adaptive_budget:
                        walk_stop_reason = 'adaptive_budget_exceeded'
                        walk_stop_detail = {'frame': f, 'weak_span_ms': round(abs(t_f - weak_start_ms), 2), 'adaptive_budget_ms': round(adaptive_budget, 1)}
                        break
                else:
                    weak_start_ms = None
                edge.accepted.add(f)
                new_edge = f
                prev_val = v_local
                extended += 1

            if extended > 0:
                if opening:
                    track.start = new_edge
                    edge.boundary = new_edge
                    edge.rejected = new_edge - 1 if new_edge > 0 else None
                else:
                    track.end = new_edge + 1
                    edge.boundary = new_edge + 1
                    edge.rejected = new_edge + 1 if new_edge + 1 < total_frames else None
                edge.uncertain = False
                edge.reason = 'adaptive_slow_fade_recovered'
                note = dict(
                    applied=True,
                    extended=extended,
                    adaptive_budget_ms=round(adaptive_budget, 1),
                    quiet_baseline=q_med,
                    quiet_noise=q_mad,
                    quiet_count=quiet_streak,
                    from_frame=cur_edge,
                    to_frame=new_edge,
                    scanned_frames=[row[0] for row in scanned_rows],
                    walk_stop_reason=walk_stop_reason,
                    walk_stop_detail=walk_stop_detail,
                )
                notes[(id(track), opening)] = note
                _rec_slow(id(track), opening, **note)
            else:
                _rec_slow(
                    id(track), opening, applied=False, reason=walk_stop_reason,
                    adaptive_budget_ms=round(adaptive_budget, 1), quiet_baseline=q_med,
                    quiet_noise=q_mad, quiet_count=quiet_streak, scanned_frames=[row[0] for row in scanned_rows],
                    walk_stop_detail=walk_stop_detail,
                )
    return notes


def review_one_frame_boundaries(
    reader: WindowFrames,
    items: list[Track],
    stamps: list[float],
    slow_notes: dict[tuple[int, bool], dict[str, Any]],
    cfg: VisibilityConfig,
    *,
    one_diag: dict[tuple[int, bool], dict[str, Any]] | None = None,
) -> dict[tuple[int, bool], dict[str, Any]]:
    """Stage 2B: Conservative +-1 frame secondary review using local quiet calibration & distinct strokes."""
    from .temporal_refinement import _distinct_evidence, _edge_supported, _evaluate

    notes: dict[tuple[int, bool], dict[str, Any]] = {}
    if not cfg.one_frame or not items:
        return notes

    def _rec_one(tid: int, is_open: bool, **info: Any) -> None:
        if one_diag is not None:
            one_diag[(tid, is_open)] = info

    total_frames = len(stamps)
    avg_dt = float(np.median(np.diff(stamps))) if len(stamps) >= 2 else 33.33
    max_step_ms = max(55.0, 1.35 * avg_dt)

    # Pass 1: Free boundaries (gap >= 3 frames from neighbors)
    for idx, track in enumerate(items):
        if not track.verified:
            continue
        for opening, edge in ((True, track.opening), (False, track.closing)):
            if edge is None or edge.template is None or edge.boundary is None or edge.internal:
                continue
            if (id(track), opening) in slow_notes:
                _rec_one(id(track), opening, stage='pass1_free', applied=False, reason='handled_by_slow_fade')
                continue
            if edge.reason == 'synchronized_fine_strokes':
                _rec_one(id(track), opening, stage='pass1_free', applied=False, reason='synchronized_fine_strokes')
                continue
            gap = (track.start - items[idx - 1].end) if (opening and idx > 0) else (
                (items[idx + 1].start - track.end) if (not opening and idx + 1 < len(items)) else 999
            )
            if gap < 3:
                _rec_one(id(track), opening, stage='pass1_free', applied=False, reason='gap_below_3', gap=gap)
                continue

            cur_edge = track.start if opening else (track.end - 1)
            step = 1 if opening else -1
            out_f = cur_edge - step
            if out_f < 0 or out_f >= total_frames:
                _rec_one(id(track), opening, stage='pass1_free', applied=False, reason='clip_edge', candidate_frame=out_f)
                continue
            if abs(stamps[cur_edge] - stamps[out_f]) > max_step_ms:
                _rec_one(id(track), opening, stage='pass1_free', applied=False, reason='step_ms_exceeded', candidate_frame=out_f, dt_ms=round(abs(stamps[cur_edge] - stamps[out_f]), 2), max_step_ms=round(max_step_ms, 2))
                continue

            # Fast pre-filter using already-measured edge responses to avoid decoding hard cuts / zero frames
            r_in0 = edge.responses.get(cur_edge)
            r_in1 = edge.responses.get(cur_edge + step)
            r_in2 = edge.responses.get(cur_edge + 2 * step)
            r_out_pre = edge.responses.get(out_f)
            if r_in0 is not None and r_in0.value >= 0.48:
                notes[(id(track), opening)] = dict(applied=False, reason='not_fade_slope')
                _rec_one(id(track), opening, stage='pass1_free', applied=False, reason='not_fade_slope', candidate_frame=out_f, r_in0=round(r_in0.value, 4))
                continue
            if r_in0 is not None and r_in1 is not None and r_in2 is not None:
                if r_in1.value < r_in0.value + 0.015 or r_in2.value - r_in0.value < 0.045:
                    notes[(id(track), opening)] = dict(applied=False, reason='not_fade_slope')
                    _rec_one(id(track), opening, stage='pass1_free', applied=False, reason='not_fade_slope', candidate_frame=out_f, r_in=[round(r_in0.value, 4), round(r_in1.value, 4), round(r_in2.value, 4)])
                    continue
            if r_out_pre is not None and r_out_pre.value < 0.012:
                notes[(id(track), opening)] = dict(applied=False, reason='below_local_noise_or_control', v_out=r_out_pre.value)
                _rec_one(id(track), opening, stage='pass1_free', applied=False, reason='below_local_noise_or_control', candidate_frame=out_f, pre_r_out=round(r_out_pre.value, 4))
                continue

            # Inner 3 frames must show a clean fading slope (not hard cut)
            in_ids = [cur_edge, cur_edge + step, cur_edge + 2 * step]
            if any(k < track.start or k >= track.end for k in in_ids):
                _rec_one(id(track), opening, stage='pass1_free', applied=False, reason='track_too_short_for_3_inner', candidate_frame=out_f)
                continue
            # Ensure out_f..out_f-4*step are evaluated
            ext_ids = [out_f - m * step for m in range(1, 6) if 0 <= out_f - m * step < total_frames]
            if opening and idx > 0:
                ext_ids = [k for k in ext_ids if k >= items[idx - 1].end]
            elif not opening and idx + 1 < len(items):
                ext_ids = [k for k in ext_ids if k < items[idx + 1].start]
            if len(ext_ids) < 2:
                _rec_one(id(track), opening, stage='pass1_free', applied=False, reason='insufficient_exterior_slots', candidate_frame=out_f)
                continue

            need = {out_f, *in_ids, *ext_ids}
            ims = reader.read(need, {edge.zone})
            _evaluate(edge, ims, need)
            if any(k not in edge.responses for k in (out_f, *in_ids)) or (edge.zone, cur_edge) not in ims or (edge.zone, out_f) not in ims:
                _rec_one(id(track), opening, stage='pass1_free', applied=False, reason='missing_frames', candidate_frame=out_f)
                continue

            # No scene cut between out_f and cur_edge
            l1_cut = _frame_l1_diff(ims[edge.zone, out_f], ims[edge.zone, cur_edge])
            if l1_cut > 38.0:
                notes[(id(track), opening)] = dict(applied=False, reason='scene_cut_veto')
                _rec_one(id(track), opening, stage='pass1_free', applied=False, reason='scene_cut_veto', candidate_frame=out_f, l1_diff=round(l1_cut, 2))
                continue

            q_blk_med, q_blk_mad, q_med, q_mad, q_cnt = _quiet_exterior_calibration(edge, reader, stamps, ext_ids, opening)
            if q_blk_med is None or q_blk_mad is None or q_cnt < 2 or abs(q_med) > 0.025:
                notes[(id(track), opening)] = dict(applied=False, reason='no_quiet_exterior')
                _rec_one(id(track), opening, stage='pass1_free', applied=False, reason='no_quiet_exterior', candidate_frame=out_f, q_cnt=q_cnt, q_med=round(q_med, 4))
                continue

            tpl = edge.template
            valid = tpl.valid
            scale = np.maximum(0.25, tpl.clear - tpl.background)
            # Avoid letting a small 2-3 frame noisy block offset erase an already multi-sample template baseline.
            if q_cnt >= 4:
                eff_blk_off = q_blk_med
            elif tpl.background_count >= 4 and abs(q_med) <= 0.020:
                eff_blk_off = np.clip(q_blk_med, q_med - 0.025, q_med + 0.025)
            else:
                eff_blk_off = 0.5 * q_blk_med + 0.5 * q_med

            def local_stats(f_idx: int) -> tuple[float, np.ndarray, float, float, float, bool]:
                m_proj, _ = tpl.project(ims[edge.zone, f_idx])
                raw_blks = (m_proj - tpl.background) / scale
                cal_blks = (raw_blks - eff_blk_off)[valid]
                val = float(np.median(cal_blks))
                blk_thr = np.maximum(0.014, 2.5 * q_blk_mad[valid])
                pos_frac = float(np.mean(cal_blks > blk_thr))
                sync_frac = float(np.mean(cal_blks > 0.020))
                gt0_frac = float(np.mean(cal_blks > 0.0))
                line_ok = tpl.line[-1] == 0 or np.unique(tpl.line[valid][cal_blks > 0.014]).size == tpl.line[-1] + 1
                return val, cal_blks, pos_frac, sync_frac, gt0_frac, line_ok

            v_out, blks_out, sup_out, sync_out, gt0_out, line_out = local_stats(out_f)
            v_in = [local_stats(k)[0] for k in in_ids]
            v_next_out, _, sup_next_out, sync_next_out, _, _ = local_stats(ext_ids[0])
            ctrl_out = edge.responses[out_f].control

            # Condition 1: Genuine fade slope inside (reject hard cuts and flat plateaus)
            if not (v_in[0] < 0.45 and v_in[1] >= v_in[0] + 0.025 and v_in[2] >= v_in[1] + 0.020 and v_in[2] - v_in[0] >= 0.060):
                notes[(id(track), opening)] = dict(applied=False, reason='not_fade_slope', v_out=v_out)
                _rec_one(id(track), opening, stage='pass1_free', applied=False, reason='not_fade_slope', candidate_frame=out_f, v_out=round(v_out, 4), v_in=[round(x, 4) for x in v_in])
                continue

            med_step = float(np.median(np.diff(v_in)))
            pred = v_in[0] - med_step
            n_valid = int(np.count_nonzero(valid))
            min_sup = 0.99 if n_valid <= 2 else 0.70

            # Path A: strict low-noise quiet background path (eff_blk_off already removes q_med)
            min_signal = max(0.018, 3.8 * q_mad)
            path_a = (
                v_out >= min_signal
                and v_out - 0.65 * ctrl_out >= 0.015
                and line_out
                and sup_out >= min_sup
                and (sup_next_out < 0.35 or sup_out - sup_next_out >= 0.40)
                and v_out <= v_in[0] - 0.020
                and pred >= 0.008
                and abs(pred - v_out) <= max(0.045, 0.45 * med_step)
            )

            # Path B: synchronized full-line onset/tail corroborated by tight linear slope
            # (protects against 1-2 noisy blocks on moving scene objects inflating MAD)
            min_sync = 0.99 if n_valid <= 2 else 0.75
            path_b = (
                v_out >= 0.030
                and v_out - 0.65 * ctrl_out >= 0.015
                and line_out
                and sync_out >= min_sync
                and gt0_out >= 0.85
                and (sync_next_out < 0.40 or sync_out - sync_next_out >= 0.40)
                and v_next_out <= v_out - 0.025
                and med_step >= 0.050
                and v_out <= v_in[0] - 0.020
                and pred >= 0.018
                and abs(pred - v_out) <= max(0.035, 0.35 * med_step)
            )

            if not (path_a or path_b):
                fail_reason = 'below_local_noise_or_control' if v_out < min_signal else (
                    'insufficient_block_support' if not (line_out and sup_out >= min_sup) else 'trend_mismatch'
                )
                notes[(id(track), opening)] = dict(
                    applied=False, reason=fail_reason, v_out=v_out, sup_out=sup_out, sync_out=sync_out, pred=pred
                )
                _rec_one(
                    id(track), opening, stage='pass1_free', applied=False, reason=fail_reason,
                    candidate_frame=out_f, v_out=round(v_out, 4), ctrl_out=round(ctrl_out, 4),
                    min_signal=round(min_signal, 4), sup_out=round(sup_out, 3), min_sup=min_sup,
                    sync_out=round(sync_out, 3), gt0_out=round(gt0_out, 3), pred=round(pred, 4),
                    v_in=[round(x, 4) for x in v_in], q_med=round(q_med, 4), q_mad=round(q_mad, 4),
                    path_a=bool(path_a), path_b=bool(path_b),
                )
                continue

            # All 4 gates passed: recover the single boundary frame!
            edge.accepted.add(out_f)
            if opening:
                track.start = out_f
                edge.boundary = out_f
                edge.rejected = out_f - 1 if out_f > 0 else None
            else:
                track.end = out_f + 1
                edge.boundary = out_f + 1
                edge.rejected = out_f + 1 if out_f + 1 < total_frames else None
            edge.reason = 'visibility_one_frame_recovered'
            notes[(id(track), opening)] = dict(
                applied=True,
                reason='visibility_one_frame_recovered',
                from_frame=cur_edge,
                to_frame=out_f,
                v_out=round(v_out, 4),
                sup_out=round(sup_out, 3),
                pred=round(pred, 4),
            )
            _rec_one(
                id(track), opening, stage='pass1_free', applied=True, reason='visibility_one_frame_recovered',
                candidate_frame=out_f, from_frame=cur_edge, to_frame=out_f,
                v_out=round(v_out, 4), sup_out=round(sup_out, 3), sync_out=round(sync_out, 3),
                pred=round(pred, 4), path_a=bool(path_a), path_b=bool(path_b), q_med=round(q_med, 4), q_mad=round(q_mad, 4),
            )

    # Pass 2: Contested 1-2 frame gaps between distinct adjacent subtitles
    for idx in range(len(items) - 1):
        a, b = items[idx], items[idx + 1]
        gap = b.start - a.end
        if not (1 <= gap <= 2 and a.verified and b.verified):
            continue
        left, right = a.closing, b.opening
        if left is None or right is None or left.template is None or right.template is None or left.zone != right.zone:
            continue
        # Protect repeated identical text
        if _visual_identity(a.subtitle.text) == _visual_identity(b.subtitle.text):
            _rec_one(id(a), False, stage='pass2_contested_gap', applied=False, reason='identical_visual_identity', gap=gap)
            _rec_one(id(b), True, stage='pass2_contested_gap', applied=False, reason='identical_visual_identity', gap=gap)
            continue
        if left.template.background_count < 2 or right.template.background_count < 2:
            _rec_one(id(a), False, stage='pass2_contested_gap', applied=False, reason='insufficient_background_count', gap=gap)
            _rec_one(id(b), True, stage='pass2_contested_gap', applied=False, reason='insufficient_background_count', gap=gap)
            continue

        # Evaluate candidate edge frame on each side:
        # side=0 (closing of a): candidate f = a.end, inner1 = a.end - 1, inner2 = a.end - 2
        # side=1 (opening of b): candidate f = b.start - 1, inner1 = b.start, inner2 = b.start + 1
        side_proposals: list[tuple[int, int, float, float, float]] = []
        side_checks: list[dict[str, Any]] = []
        for side, edge, f, inner1, inner2 in (
            (0, left, a.end, a.end - 1, a.end - 2),
            (1, right, b.start - 1, b.start, b.start + 1),
        ):
            if inner2 < 0 or inner2 >= total_frames:
                side_checks.append({'side': side, 'frame': f, 'status': 'out_of_range'})
                continue
            if side == 0 and inner2 < a.start:
                side_checks.append({'side': side, 'frame': f, 'status': 'track_too_short'})
                continue
            if side == 1 and inner2 >= b.end:
                side_checks.append({'side': side, 'frame': f, 'status': 'track_too_short'})
                continue
            if abs(stamps[inner1] - stamps[f]) > max_step_ms:
                side_checks.append({'side': side, 'frame': f, 'status': 'step_ms_exceeded'})
                continue
            if not (_edge_supported(edge, f) and f in edge.responses and edge.responses[f].level >= 1 and edge.responses[f].support >= 0.85):
                side_checks.append({'side': side, 'frame': f, 'status': 'edge_support_below_threshold'})
                continue
            if not (edge.visual_only or edge.responses[f].support >= 0.90):
                side_checks.append({'side': side, 'frame': f, 'status': 'paddle_support_below_0.90'})
                continue
            eval_ids = sorted({inner2, inner1, f} if side == 0 else {f, inner1, inner2})
            ims = reader.read(set(eval_ids) | {left.anchor.source, right.anchor.source}, {left.zone})
            if any((left.zone, k) not in ims for k in eval_ids):
                side_checks.append({'side': side, 'frame': f, 'status': 'missing_frames'})
                continue
            if _frame_l1_diff(ims[left.zone, f], ims[left.zone, inner1]) > 38.0:
                side_checks.append({'side': side, 'frame': f, 'status': 'scene_cut_veto'})
                continue
            dist = _distinct_evidence(reader, left, right, eval_ids, ims)
            if dist is None or any(k not in dist.scores for k in eval_ids):
                side_checks.append({'side': side, 'frame': f, 'status': 'distinct_unavailable'})
                continue
            d_f = dist.scores[f]
            d_1 = dist.scores[inner1]
            d_2 = dist.scores[inner2]
            own_f, rival_f = float(d_f[side]), float(d_f[1 - side])
            own_1, own_2 = float(d_1[side]), float(d_2[side])
            passed = (
                own_f >= 0.030
                and rival_f <= 0.012
                and own_f - rival_f >= 0.032
                and own_1 >= own_f + 0.045
                and own_2 >= own_1 + 0.035
            )
            side_checks.append({
                'side': side, 'frame': f, 'own_f': round(own_f, 4), 'rival_f': round(rival_f, 4),
                'own_1': round(own_1, 4), 'own_2': round(own_2, 4), 'passed': passed,
            })
            if passed:
                side_proposals.append((side, f, own_f, rival_f, own_1 - own_f))

        # Safety: never collapse a 2-frame gap completely to 0; only allow a single clear 1-frame side shift.
        if len(side_proposals) == 1:
            side, f, own_f, rival_f, rise = side_proposals[0]
            if side == 0:
                old = a.end
                a.end = f + 1
                left.boundary = a.end
                left.accepted.add(f)
                left.reason = 'visibility_contested_gap_recovered'
                note = dict(
                    applied=True, reason='visibility_contested_gap_recovered',
                    from_frame=old - 1, to_frame=f, distinct_own=round(own_f, 4),
                    distinct_rival=round(rival_f, 4), rise=round(rise, 4),
                )
                notes[(id(a), False)] = note
                _rec_one(id(a), False, stage='pass2_contested_gap', candidate_frame=f, side_checks=side_checks, **note)
            else:
                old = b.start
                b.start = f
                right.boundary = b.start
                right.accepted.add(f)
                right.reason = 'visibility_contested_gap_recovered'
                note = dict(
                    applied=True, reason='visibility_contested_gap_recovered',
                    from_frame=old, to_frame=f, distinct_own=round(own_f, 4),
                    distinct_rival=round(rival_f, 4), rise=round(rise, 4),
                )
                notes[(id(b), True)] = note
                _rec_one(id(b), True, stage='pass2_contested_gap', candidate_frame=f, side_checks=side_checks, **note)
        else:
            rej_reason = 'both_sides_proposed' if len(side_proposals) > 1 else 'no_side_passed'
            _rec_one(id(a), False, stage='pass2_contested_gap', applied=False, reason=rej_reason, gap=gap, side_checks=side_checks)
            _rec_one(id(b), True, stage='pass2_contested_gap', applied=False, reason=rej_reason, gap=gap, side_checks=side_checks)
    return notes


def _build_edge_frames(
    reader: WindowFrames,
    track: Track,
    prev_track: Track | None,
    next_track: Track | None,
    opening: bool,
    stamps: list[float],
    display_origin: int,
    plateau_level: float,
    plateau_ids: list[int],
    weak_budget_ms: float,
    review_note: dict[str, Any] | None,
) -> tuple[list[FrameVisibility], EndpointReview, int | None]:
    """Assemble FrameVisibility sequence, discrete trend, and risk diagnostics for one endpoint."""
    edge = track.opening if opening else track.closing
    total_frames = len(stamps)
    pre_f = track.preliminary[0] if track.preliminary else track.start
    fin_f = track.start if opening else (track.end - 1)
    pre_edge_f = pre_f if opening else (track.preliminary[1] - 1 if track.preliminary else track.end - 1)
    step = 1 if opening else -1

    if edge is None or edge.template is None:
        return [], EndpointReview(
            preliminary_frame=pre_edge_f,
            final_frame=fin_f,
            shift_frames=fin_f - pre_edge_f,
            applied=fin_f != pre_edge_f,
            reason='unverified_track',
            weak_budget_ms=weak_budget_ms,
            miss_risk='medium',
            miss_score=0.5,
            overextend_risk='medium',
            overextend_score=0.5,
        ), None

    # Gather window indices: 3 frames outside final edge + up to 90 frames inside (or until plateau + 4)
    out_ids = [fin_f - k * step for k in range(3, 0, -1) if 0 <= fin_f - k * step < total_frames]
    in_ids: list[int] = []
    for k in range(min(90, track.end - track.start)):
        f = fin_f + k * step
        if f < track.start or f >= track.end:
            break
        in_ids.append(f)
        # Two extra samples cover a short ramp from 92% to full brightness.
        # For long ramps keep sampling closer to the plateau.
        cutoff = 0.92 if len(in_ids) <= 15 else 0.97
        if len(in_ids) >= 5 and f in edge.responses and edge.responses[f].value >= plateau_level * cutoff:
            # Keep 2 extra steady frames
            for m in (1, 2):
                nf = f + m * step
                if track.start <= nf < track.end:
                    in_ids.append(nf)
            break

    seq_ids = out_ids + in_ids if opening else list(reversed(in_ids)) + list(reversed(out_ids))
    fin_resp = edge.responses.get(fin_f)
    is_fading_edge = fin_resp is None or fin_resp.value < plateau_level * 0.85
    cache = getattr(reader, 'cache', None)

    # Evaluate already-cached frames plus missing interior fade frames without redundant seeks on hard cuts.
    cached_missing = {
        f for f in seq_ids
        if f not in edge.responses and cache is not None and (edge.zone, f) in cache
    }
    decode_missing = {f for f in (fin_f, fin_f - step) if f in seq_ids and f not in edge.responses}
    if is_fading_edge:
        decode_missing |= {
            f for f in in_ids
            if f not in edge.responses and (abs(f - fin_f) <= 24 or len(in_ids) <= 45 or (f - fin_f) % 2 == 0)
        }
    missing = cached_missing | decode_missing
    if missing:
        from .temporal_refinement import _evaluate
        ims = reader.read(missing, {edge.zone})
        _evaluate(edge, ims, missing)

    # Check if this endpoint touches or nearly touches a different subtitle (use independent strokes if needed)
    neighbor = prev_track if opening else next_track
    neighbor_edge = (neighbor.closing if opening else neighbor.opening) if neighbor is not None else None
    touching_diff = (
        neighbor is not None
        and neighbor.verified
        and neighbor_edge is not None
        and neighbor_edge.template is not None
        and _visual_identity(track.subtitle.text) != _visual_identity(neighbor.subtitle.text)
        and (abs(track.start - neighbor.end) <= 2 if opening else abs(neighbor.start - track.end) <= 2)
    )

    indep_map: dict[int, float] = {}
    rival_map: dict[int, float] = {}
    if touching_diff and neighbor is not None and neighbor_edge is not None:
        # First reuse Seam-1212 edge.seam measurements when this is a hard cut or 1-frame fade seam.
        next_resp = edge.responses.get(fin_f + step)
        inner_settled = (next_resp is not None and next_resp.value >= plateau_level * 0.85) or not is_fading_edge
        seam_info = edge.seam if isinstance(edge.seam, dict) else None
        if seam_info is not None and seam_info.get('cut') is not None:
            cut = int(seam_info['cut'])
            own_s = seam_info.get('following' if opening else 'previous')
            riv_s = seam_info.get('previous' if opening else 'following')
            if isinstance(own_s, (list, tuple)) and len(own_s) == 2 and isinstance(riv_s, (list, tuple)) and len(riv_s) == 2:
                indep_map[cut - 1] = float(own_s[0])
                indep_map[cut] = float(own_s[1])
                rival_map[cut - 1] = float(riv_s[0])
                rival_map[cut] = float(riv_s[1])

        # Only run full multi-frame _measure_independent_sequence when multi-frame fade touches or frames are cached.
        need_full_indep = (not indep_map) or (not inner_settled)
        own_cands = [f for f in plateau_ids if track.start <= f < track.end][:2]
        if len(own_cands) < 2:
            own_cands = [f for f in range(track.start, track.end)
                         if f in edge.responses and edge.responses[f].level == 2][:2]
        riv_cands = [f for f in range(neighbor.start, neighbor.end)
                     if f in neighbor_edge.responses and neighbor_edge.responses[f].level == 2 and neighbor_edge.responses[f].support >= 0.80]
        if need_full_indep and len(riv_cands) >= 2 and len(own_cands) >= 2:
            own_pair = [own_cands[0], own_cands[-1]] if own_cands[0] != own_cands[-1] else own_cands
            riv_pair = [riv_cands[0], riv_cands[-1]] if riv_cands[0] != riv_cands[-1] else riv_cands
            if len(own_pair) == 2 and len(riv_pair) == 2:
                seam_ids = [f for f in seq_ids if abs(f - fin_f) <= 6]
                all_needed = set(own_pair) | set(riv_pair) | set(seam_ids)
                if cache is None or is_fading_edge or all((edge.zone, k) in cache for k in all_needed):
                    ims = reader.read(all_needed, {edge.zone})
                    if all((edge.zone, k) in ims for k in (*own_pair, *riv_pair, *seam_ids)):
                        own_lvls = _measure_independent_sequence(
                            edge.anchor.rects,
                            [ims[edge.zone, k] for k in own_pair],
                            [ims[edge.zone, k] for k in riv_pair],
                            [ims[edge.zone, k] for k in seam_ids],
                        )
                        if own_lvls is not None:
                            indep_map.update(dict(zip(seam_ids, own_lvls)))
                        riv_lvls = _measure_independent_sequence(
                            neighbor_edge.anchor.rects,
                            [ims[edge.zone, k] for k in riv_pair],
                            [ims[edge.zone, k] for k in own_pair],
                            [ims[edge.zone, k] for k in seam_ids],
                        )
                        if riv_lvls is not None:
                            rival_map.update(dict(zip(seam_ids, riv_lvls)))

    # Multi-template agreement on edge + 1 inner frame (only when reference & check frames are already in cache)
    agree_ids = [f for f in (fin_f, fin_f + step) if f in edge.responses]
    agree_cached = len(plateau_ids) >= 2 and (
        cache is None or all((edge.zone, k) in cache for k in (plateau_ids[0], plateau_ids[-1], *agree_ids))
    )
    agreements = _template_agreement_score(edge, reader, plateau_ids, agree_ids) if (agree_cached and abs(plateau_ids[-1] - plateau_ids[0]) <= 36) else {}

    # Pure exterior baseline for non-touching edges (reuse already-evaluated exterior responses first)
    pure_ext = [f for f in out_ids if neighbor is None or not (neighbor.start <= f < neighbor.end)]
    eval_ext = [f for f in pure_ext if f in edge.responses]
    slow_calibration = review_note is not None and 'quiet_baseline' in review_note and not touching_diff
    if slow_calibration:
        q_med = review_note['quiet_baseline']
        q_mad = review_note['quiet_noise']
        q_cnt = review_note['quiet_count']
        q_blk_med = q_blk_mad = None
    elif eval_ext and not touching_diff:
        ext_vals = np.asarray([edge.responses[f].value for f in eval_ext], dtype=np.float64)
        q_med = float(np.median(ext_vals))
        q_mad = float(_mad(ext_vals)) if len(ext_vals) >= 2 else float(edge.responses[eval_ext[0]].noise)
        q_cnt = len(eval_ext)
        q_blk_med = None
        q_blk_mad = None
    elif pure_ext and (is_fading_edge or cache is None or all((edge.zone, f) in cache for f in pure_ext)):
        q_blk_med, q_blk_mad, q_med, q_mad, q_cnt = _quiet_exterior_calibration(edge, reader, stamps, pure_ext, opening)
    else:
        q_blk_med, q_blk_mad, q_med, q_mad, q_cnt = None, None, 0.0, 0.0, 0
    tpl = edge.template
    valid = tpl.valid

    frame_vis_list: list[FrameVisibility] = []
    for f in seq_ids:
        resp = edge.responses.get(f)
        if resp is None:
            continue
        raw_val = float(resp.value)
        bg_base = float(q_med) if slow_calibration or (q_blk_med is not None and not touching_diff) else 0.0
        cal_val = raw_val - bg_base
        noise_val = float(q_mad) if slow_calibration or (q_blk_mad is not None and q_cnt >= 2 and not touching_diff) else float(resp.noise)

        # Prefer clean independent stroke visibility at touching seams when available
        comp = edge.competition.get(f)
        prev_interf = 0.0
        next_interf = 0.0
        if f in indep_map:
            vis = max(0.0, min(1.25, indep_map[f]))
            riv_v = max(0.0, rival_map.get(f, 0.0))
            if opening:
                prev_interf = riv_v
            else:
                next_interf = riv_v
        elif comp and comp.get('distinct'):
            d0, d1 = comp['distinct']
            own_d = float(d1 if opening else d0)
            riv_d = float(d0 if opening else d1)
            vis = max(0.0, min(1.25, own_d / max(0.35, plateau_level)))
            if opening:
                prev_interf = max(0.0, riv_d)
            else:
                next_interf = max(0.0, riv_d)
        else:
            vis = max(0.0, min(1.25, cal_val / max(0.35, plateau_level - bg_base)))

        pos_frac = float(np.mean(resp.blocks > max(0.015, 2.0 * noise_val))) if resp.blocks.size else 0.0
        spatial_c = 1.0 if (tpl.line[-1] == 0 or resp.level > 0) else 0.5
        agree = agreements.get(f)

        # Reliability score (0..1), decoupled from visibility magnitude
        rel = 0.35
        if q_cnt >= 4 or f in indep_map:
            rel += 0.25
        elif tpl.background_count >= 2:
            rel += 0.15
        if len(resp.blocks) >= 5:
            rel += 0.15
        elif len(resp.blocks) >= 3:
            rel += 0.08
        if resp.control <= max(0.03, 0.28 * max(vis, 0.05)):
            rel += 0.12
        if agree is not None:
            rel += 0.13 * agree
        if max(prev_interf, next_interf) > 0.25 and f not in indep_map:
            rel -= 0.20
        rel = float(max(0.05, min(0.99, rel)))

        in_track = track.start <= f < track.end
        if not in_track:
            state = 'rival_only' if max(prev_interf, next_interf) >= 0.15 else 'invisible'
        elif max(prev_interf, next_interf) >= 0.15 and vis >= 0.12:
            state = 'crossfade'
        elif vis >= 0.84:
            state = 'stable_plateau'
        elif vis >= 0.25:
            state = 'transition'
        elif vis >= 0.02:
            state = 'faint_transition'
        else:
            state = 'uncertain'

        frame_vis_list.append(
            FrameVisibility(
                frame=f,
                display_index=f + display_origin,
                pts_ms=float(stamps[f]),
                visibility=float(vis),
                raw_response=raw_val,
                calibrated_response=float(cal_val),
                background_baseline=bg_base,
                background_noise=noise_val,
                control_response=float(resp.control),
                block_support=float(resp.support),
                positive_block_fraction=pos_frac,
                spatial_consistency=spatial_c,
                template_agreement=agree,
                prev_interference=float(prev_interf),
                next_interference=float(next_interf),
                reliability=rel,
                state=state,
            )
        )

    # Trend analysis on interior frames starting at fin_f
    in_vis = [fv for fv in frame_vis_list if track.start <= fv.frame < track.end]
    trend = analyze_discrete_trend(
        [fv.frame for fv in in_vis],
        [fv.pts_ms for fv in in_vis],
        [fv.visibility for fv in in_vis],
        opening=opening,
        plateau_level=plateau_level,
        noise_floor=q_mad if q_cnt >= 2 else float(edge.responses[fin_f].noise if fin_f in edge.responses else 0.03),
    )

    # Outer rejected frame risk diagnostics
    out_f = fin_f - step
    out_fv = next((fv for fv in frame_vis_list if fv.frame == out_f), None)
    out_vis = out_fv.visibility if out_fv else None

    miss_score = 0.05
    if out_fv is not None and out_fv.state == 'invisible':
        if out_fv.visibility >= 0.04 and out_fv.positive_block_fraction >= 0.50:
            miss_score = 0.72
        elif out_fv.visibility >= 0.02 and out_fv.positive_block_fraction >= 0.40:
            miss_score = 0.45
        elif edge.reason == 'weak_support_time_budget':
            miss_score = 0.58
    miss_risk = 'high' if miss_score >= 0.65 else ('medium' if miss_score >= 0.35 else 'low')

    over_score = 0.05
    fin_fv = next((fv for fv in frame_vis_list if fv.frame == fin_f), None)
    if edge.template.background_count < 2:
        over_score += 0.35
    if edge.uncertain:
        over_score += 0.25
    if fin_fv is not None and fin_fv.block_support < 0.60:
        over_score += 0.25
    over_score = min(0.95, over_score)
    over_risk = 'high' if over_score >= 0.65 else ('medium' if over_score >= 0.35 else 'low')

    adj_risk = 'low'
    if edge.reason == 'ambiguous_shared_strokes' and (edge.seam is None or edge.seam.get('shift') is None):
        adj_risk = 'high'
    elif touching_diff and not indep_map:
        adj_risk = 'medium'

    applied = fin_f != pre_edge_f
    rev_reason = review_note.get('reason', edge.reason) if review_note and review_note.get('applied') else edge.reason
    unmod = None if applied else (review_note.get('reason') if review_note else 'preliminary_boundary_confirmed')

    review = EndpointReview(
        preliminary_frame=pre_edge_f,
        final_frame=fin_f,
        shift_frames=fin_f - pre_edge_f,
        applied=applied,
        reason=rev_reason,
        unmodified_reason=unmod,
        outer_rejected_frame=out_f if 0 <= out_f < total_frames else None,
        outer_rejected_visibility=round(out_vis, 4) if out_vis is not None else None,
        weak_budget_ms=weak_budget_ms,
        miss_risk=miss_risk,
        miss_score=round(miss_score, 3),
        overextend_risk=over_risk,
        overextend_score=round(over_score, 3),
        adjacent_misattribution_risk=adj_risk,
        trend=trend,
    )
    return frame_vis_list, review, trend.stable_frame


def build_track_profiles(
    reader: WindowFrames,
    items: list[Track],
    stamps: list[float],
    display_origin: int,
    weak_budget_ms: float,
    slow_notes: dict[tuple[int, bool], dict[str, Any]],
    one_notes: dict[tuple[int, bool], dict[str, Any]],
) -> list[TrackVisibilityProfile]:
    """Build unified per-frame visibility profiles for all surviving tracks in one zone."""
    profiles: list[TrackVisibilityProfile] = []
    for idx, track in enumerate(items):
        prev_t = items[idx - 1] if idx > 0 else None
        next_t = items[idx + 1] if idx + 1 < len(items) else None
        p_open, n_open, ids_open = _safe_interior_plateau(track.opening, track.start, track.end)
        p_close, n_close, ids_close = _safe_interior_plateau(track.closing, track.start, track.end)
        if n_open >= n_close and n_open > 0:
            plateau = p_open
            n_plat = n_open
            plat_ids = ids_open
        elif n_close > 0:
            plateau = p_close
            n_plat = n_close
            plat_ids = ids_close
        else:
            plateau = 1.0
            n_plat = 0
            plat_ids = []

        open_note = one_notes.get((id(track), True)) or slow_notes.get((id(track), True))
        close_note = one_notes.get((id(track), False)) or slow_notes.get((id(track), False))
        open_budget = float(slow_notes[(id(track), True)]['adaptive_budget_ms']) if (id(track), True) in slow_notes else weak_budget_ms
        close_budget = float(slow_notes[(id(track), False)]['adaptive_budget_ms']) if (id(track), False) in slow_notes else weak_budget_ms

        open_fvs, open_rev, first_stable = _build_edge_frames(
            reader, track, prev_t, next_t, True, stamps, display_origin, plateau, plat_ids, open_budget, open_note
        )
        close_fvs, close_rev, last_stable = _build_edge_frames(
            reader, track, prev_t, next_t, False, stamps, display_origin, plateau, plat_ids, close_budget, close_note
        )
        has_plateau = (
            first_stable is not None
            and last_stable is not None
            and first_stable <= last_stable
            and track.end - track.start >= 3
        )
        profile = TrackVisibilityProfile(
            zone=track.subtitle.zone_index,
            track_index=idx,
            original=track.original,
            preliminary=track.preliminary or (track.start, track.end),
            final=(track.start, track.end),
            plateau_level=round(plateau, 4),
            plateau_samples=n_plat,
            opening_frames=open_fvs,
            closing_frames=close_fvs,
            opening_review=open_rev,
            closing_review=close_rev,
            first_visible=track.start,
            first_stable=first_stable,
            last_stable=last_stable,
            last_visible=track.end - 1,
            has_interior_plateau=has_plateau,
        )
        track.visibility_profile = profile
        profiles.append(profile)
    return profiles


def export_visibility_report(
    jsonl_path: str | Path,
    csv_path: str | Path | None = None,
    html_path: str | Path | None = None,
) -> dict[str, Any]:
    """Generate standalone CSV and/or HTML visibility & boundary-risk diagnostic reports from JSONL."""
    src = Path(jsonl_path)
    tracks: list[dict[str, Any]] = []
    for line in src.read_text(encoding='utf-8').splitlines():
        item = json.loads(line)
        if item.get('type') == 'track' and item.get('survived', True):
            tracks.append(item)

    rows: list[dict[str, Any]] = []
    for i, t in enumerate(tracks, 1):
        sec = t.get('secondary_review') or {}
        risk = t.get('risk_assessment') or {}
        vis = t.get('visibility_summary') or {}
        for side in ('opening', 'closing'):
            sr = sec.get(side) or {}
            rk = risk.get(side) or {}
            tr = sr.get('trend') or {}
            rows.append({
                'track_no': i,
                'zone': t['zone'],
                'side': side,
                'text': t['text'].replace('\n', ' '),
                'original_start': t['original'][0],
                'original_end': t['original'][1],
                'preliminary_frame': sr.get('preliminary_frame', ''),
                'final_frame': sr.get('final_frame', ''),
                'shift_frames': sr.get('shift_frames', 0),
                'applied': sr.get('applied', False),
                'reason': sr.get('reason', ''),
                'unmodified_reason': sr.get('unmodified_reason', ''),
                'outer_rejected_frame': sr.get('outer_rejected_frame', ''),
                'outer_rejected_visibility': sr.get('outer_rejected_visibility', ''),
                'trend_kind': tr.get('kind', ''),
                'fit_reliability': tr.get('reliability', ''),
                'miss_risk': rk.get('miss_risk', ''),
                'overextend_risk': rk.get('overextend_risk', ''),
                'adjacent_risk': rk.get('adjacent_misattribution_risk', ''),
                'first_stable': vis.get('first_stable', ''),
                'last_stable': vis.get('last_stable', ''),
            })

    if csv_path is not None:
        dst_csv = Path(csv_path)
        dst_csv.parent.mkdir(parents=True, exist_ok=True)
        fieldnames = list(rows[0].keys()) if rows else ['track_no']
        with dst_csv.open('w', encoding='utf-8-sig', newline='') as fp:
            writer = csv.DictWriter(fp, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(rows)

    if html_path is not None:
        dst_html = Path(html_path)
        dst_html.parent.mkdir(parents=True, exist_ok=True)
        body_rows = []
        for r in rows:
            cls = ' style="background:#fff4e5"' if r['applied'] else (' style="background:#fdecea"' if r['miss_risk'] == 'high' or r['adjacent_risk'] == 'high' else '')
            cells = ''.join(f'<td>{html.escape(str(v))}</td>' for v in r.values())
            body_rows.append(f'<tr{cls}>{cells}</tr>')
        headers = ''.join(f'<th>{html.escape(k)}</th>' for k in (rows[0].keys() if rows else ['empty']))
        doc = (
            '<!doctype html><html lang="zh-CN"><head><meta charset="utf-8">'
            '<title>VideOCR Visibility 端点诊断报告</title>'
            '<style>body{font-family:sans-serif;margin:16px}table{border-collapse:collapse;font-size:12px}'
            'th,td{border:1px solid #ccc;padding:4px 6px}th{background:#f5f5f5;position:sticky;top:0}</style>'
            f'</head><body><h2>VideOCR Visibility 边界可信度与异常诊断（{len(tracks)} 条字幕）</h2>'
            f'<table><thead><tr>{headers}</tr></thead><tbody>{"".join(body_rows)}</tbody></table></body></html>'
        )
        dst_html.write_text(doc, encoding='utf-8')

    return {'tracks': len(tracks), 'endpoints': len(rows)}


def trim_zero_visibility_tail_plateau(
    items: list[Track],
    profiles: list[TrackVisibilityProfile],
    vis_cfg: VisibilityConfig,
    *,
    one_notes: dict[tuple[int, bool], dict[str, Any]] | None = None,
    max_trim_frames: int = 4,
    vis_zero_eps: float = 1e-4,
    plateau_delta_max: float = 0.008,
    min_anchor_vis: float = 0.04,
) -> dict[int, dict[str, Any]]:
    """Conservatively trim trailing zero-visibility stationary noise plateau frames on closing edges.

    Only applies to closing boundaries under adjacent_track_competition or narrow gap (< 4 frames),
    where 1..max_trim_frames trailing frames inside [start, end) have calibrated visibility == 0.0
    and flat raw_response, immediately preceded by a clearly visible frame (>= min_anchor_vis) on a
    non-increasing fade-out slope.
    """
    trimmed: dict[int, dict[str, Any]] = {}
    if not vis_cfg.enabled or vis_cfg.bypass_only:
        return trimmed

    for idx, (track, profile) in enumerate(zip(items, profiles)):
        edge = track.closing
        if edge is None or track.end - track.start <= 1:
            continue

        next_t = items[idx + 1] if idx + 1 < len(items) else None
        gap = (next_t.start - track.end) if next_t is not None else None
        narrow_or_competed = (
            edge.reason == 'adjacent_track_competition'
            or (gap is not None and 0 <= gap < 4)
        )
        if not narrow_or_competed:
            continue

        fv_by_frame = {fv.frame: fv for fv in profile.closing_frames}
        zero_frames: list[FrameVisibility] = []
        for offset in range(1, max_trim_frames + 1):
            f = track.end - offset
            if f <= track.start:
                break
            fv = fv_by_frame.get(f)
            if fv is None or fv.visibility > vis_zero_eps:
                break
            zero_frames.append(fv)

        k = len(zero_frames)
        if k == 0 or track.end - k <= track.start:
            continue

        # Verify stationary raw_response plateau across trimmed frames (and outer frame if present).
        zero_frames_asc = list(reversed(zero_frames))
        plateau_series = [fv.raw_response for fv in zero_frames_asc]
        outer_fv = fv_by_frame.get(track.end)
        if outer_fv is not None and outer_fv.visibility <= vis_zero_eps:
            plateau_series.append(outer_fv.raw_response)

        if len(plateau_series) >= 2:
            max_step = max(abs(b - a) for a, b in zip(plateau_series, plateau_series[1:]))
            if max_step > plateau_delta_max:
                continue
        else:
            # Single zero frame without an outer zero frame to confirm flatness: be conservative.
            continue

        # Verify an unambiguous visible frame immediately precedes the zero plateau.
        anchor_f = track.end - k - 1
        anchor_fv = fv_by_frame.get(anchor_f)
        if anchor_fv is None or anchor_fv.visibility < min_anchor_vis:
            continue
        prev_anchor_fv = fv_by_frame.get(anchor_f - 1)
        if prev_anchor_fv is not None and prev_anchor_fv.visibility < anchor_fv.visibility - 0.01:
            continue

        old_end = track.end
        new_end = track.end - k
        track.end = new_end
        profile.final = (track.start, new_end)
        profile.last_visible = new_end - 1

        rev = profile.closing_review
        rev.final_frame = new_end - 1
        rev.shift_frames = (new_end - 1) - rev.preliminary_frame
        rev.applied = True
        rev.reason = 'zero_visibility_plateau_trimmed'
        rev.unmodified_reason = None
        rev.outer_rejected_frame = new_end
        rev.outer_rejected_visibility = round(float(zero_frames_asc[0].visibility), 4)

        for fv in zero_frames_asc:
            fv.state = 'invisible'

        info = {
            'applied': True,
            'reason': 'zero_visibility_plateau_trimmed',
            'old_end': old_end,
            'new_end': new_end,
            'trimmed_frames': k,
            'anchor_frame': anchor_f,
            'anchor_visibility': round(float(anchor_fv.visibility), 4),
            'plateau_raw_responses': [round(float(x), 4) for x in plateau_series],
        }
        trimmed[id(track)] = info
        if one_notes is not None:
            one_notes[(id(track), False)] = info

    return trimmed


def _union_rect(rects: Sequence[Rect], width: int, height: int, pad: int = 0) -> tuple[int, int, int, int]:
    """Compute clipped union bounding box (x0, y0, x1, y1) of rects inside (width, height)."""
    if not rects or width <= 0 or height <= 0:
        return 0, 0, max(0, width), max(0, height)
    x0 = max(0, min(int(r[0]) for r in rects) - pad)
    y0 = max(0, min(int(r[1]) for r in rects) - pad)
    x1 = min(width, max(int(r[2]) for r in rects) + pad)
    y1 = min(height, max(int(r[3]) for r in rects) + pad)
    if x1 <= x0 or y1 <= y0:
        return 0, 0, width, height
    return x0, y0, x1, y1


def _rects_union_iou(rects_a: Sequence[Rect], rects_b: Sequence[Rect]) -> float:
    """Compute spatial IoU between the union bounding boxes of two rect tuples."""
    if not rects_a or not rects_b:
        return 0.0
    ax0 = min(int(r[0]) for r in rects_a)
    ay0 = min(int(r[1]) for r in rects_a)
    ax1 = max(int(r[2]) for r in rects_a)
    ay1 = max(int(r[3]) for r in rects_a)
    bx0 = min(int(r[0]) for r in rects_b)
    by0 = min(int(r[1]) for r in rects_b)
    bx1 = max(int(r[2]) for r in rects_b)
    by1 = max(int(r[3]) for r in rects_b)

    ix0, iy0 = max(ax0, bx0), max(ay0, by0)
    ix1, iy1 = min(ax1, bx1), min(ay1, by1)
    inter = max(0, ix1 - ix0) * max(0, iy1 - iy0)
    if inter <= 0:
        return 0.0
    area_a = max(0, ax1 - ax0) * max(0, ay1 - ay0)
    area_b = max(0, bx1 - bx0) * max(0, by1 - by0)
    union = area_a + area_b - inter
    if union <= 0:
        return 0.0
    return float(np.clip(inter / union, 0.0, 1.0))


def _resize_rgb_uint8(crop: np.ndarray, out_h: int, out_w: int) -> np.ndarray:
    """Pure-NumPy bilinear resize for RGB uint8 crops to fixed (out_h, out_w, 3)."""
    if crop.size == 0 or crop.ndim != 3 or crop.shape[0] == 0 or crop.shape[1] == 0:
        return np.zeros((out_h, out_w, 3), dtype=np.uint8)
    src_h, src_w = crop.shape[:2]
    if src_h == out_h and src_w == out_w:
        return np.asarray(crop[:, :, :3], dtype=np.uint8)

    y = np.linspace(0.0, max(0, src_h - 1), out_h, dtype=np.float32)
    x = np.linspace(0.0, max(0, src_w - 1), out_w, dtype=np.float32)
    y0 = np.floor(y).astype(np.intp)
    x0 = np.floor(x).astype(np.intp)
    y1 = np.minimum(y0 + 1, src_h - 1)
    x1 = np.minimum(x0 + 1, src_w - 1)
    wy = (y - y0)[:, None, None]
    wx = (x - x0)[None, :, None]

    img = crop[:, :, :3].astype(np.float32)
    top = img[y0][:, x0] * (1.0 - wx) + img[y0][:, x1] * wx
    bot = img[y1][:, x0] * (1.0 - wx) + img[y1][:, x1] * wx
    out = top * (1.0 - wy) + bot * wy
    return np.clip(np.rint(out), 0.0, 255.0).astype(np.uint8)


def _absdiff_sum(
    a: np.ndarray,
    b: np.ndarray,
    buf1: np.ndarray | None = None,
    buf2: np.ndarray | None = None,
) -> float:
    """Exact sum of |a - b| using uint8 in-place max-min when possible (zero float32 copy)."""
    if a.dtype == np.uint8 and b.dtype == np.uint8:
        if buf1 is not None and buf2 is not None and buf1.shape == a.shape and buf2.shape == a.shape:
            np.maximum(a, b, out=buf1)
            np.minimum(a, b, out=buf2)
            np.subtract(buf1, buf2, out=buf1)
            return float(buf1.sum(dtype=np.uint64))
        diff = np.maximum(a, b)
        diff -= np.minimum(a, b)
        return float(diff.sum(dtype=np.uint64))
    return float(np.sum(np.abs(a.astype(np.float32) - b.astype(np.float32))))


def compute_frame_motion_mae(
    reader: WindowFrames,
    zone: int,
    frame_ids: Sequence[int],
    rects: Sequence[Rect],
    *,
    images: dict[tuple[int, int], np.ndarray] | None = None,
    zone_diff_cache: dict[tuple[int, int, int], float] | None = None,
) -> dict[int, tuple[float, float, float]]:
    """Compute sequence-directional (roi_mae_prev, roi_mae_next, bg_mae_prev) normalized to [0, 1].

    Out-of-bounds entries (frame_id < 0) in `frame_ids` are skipped.
    `roi` is the union box of `rects` clipped to image bounds; `bg` is the zone area outside `roi`
    (falling back to a 2-pixel outer frame border if `roi` covers nearly the entire zone).

    Uses exact algebraic complement (sum_bg = sum_whole - sum_roi) in uint8 and caches whole-zone
    adjacent diffs in `zone_diff_cache` to avoid redundant full-frame float32 allocations.
    """
    ordered = [int(f) for f in frame_ids]
    valid_set = {f for f in ordered if f >= 0}
    if not valid_set:
        return {}

    if images is not None:
        missing = {f for f in valid_set if (zone, f) not in images}
        if missing:
            images.update(reader.read(missing, {zone}))
        ims = images
    else:
        ims = reader.read(valid_set, {zone})

    sample_im: np.ndarray | None = None
    for f in ordered:
        if f >= 0 and (zone, f) in ims:
            sample_im = ims[zone, f]
            break
    if sample_im is None:
        return {}

    h, w = sample_im.shape[:2]
    channels = sample_im.shape[2] if sample_im.ndim == 3 else 1
    rx0, ry0, rx1, ry1 = _union_rect(rects, w, h, pad=0)
    roi_h, roi_w = max(0, ry1 - ry0), max(0, rx1 - rx0)
    total_pixels = h * w
    roi_pixels = roi_h * roi_w
    bg_pixels = total_pixels - roi_pixels

    use_border_fallback = bg_pixels < max(16, int(0.05 * total_pixels))
    border_mask: np.ndarray | None = None
    border_elems = 0
    if use_border_fallback:
        border_mask = np.zeros((h, w), dtype=bool)
        border_h = min(2, h)
        border_w = min(2, w)
        border_mask[:border_h, :] = True
        border_mask[h - border_h:, :] = True
        border_mask[:, :border_w] = True
        border_mask[:, w - border_w:] = True
        border_elems = int(np.count_nonzero(border_mask)) * channels

    roi_elems = roi_pixels * channels
    bg_elems = bg_pixels * channels

    whole_buf1: np.ndarray | None = None
    whole_buf2: np.ndarray | None = None
    roi_buf1: np.ndarray | None = None
    roi_buf2: np.ndarray | None = None
    if sample_im.dtype == np.uint8:
        whole_buf1 = np.empty_like(sample_im)
        whole_buf2 = np.empty_like(sample_im)
        if roi_h > 0 and roi_w > 0:
            roi_shape = (roi_h, roi_w, channels) if sample_im.ndim == 3 else (roi_h, roi_w)
            roi_buf1 = np.empty(roi_shape, dtype=np.uint8)
            roi_buf2 = np.empty(roi_shape, dtype=np.uint8)

    n = len(ordered)
    roi_prev_arr = [0.0] * n
    roi_next_arr = [0.0] * n
    bg_prev_arr = [0.0] * n
    present = [f >= 0 and (zone, f) in ims for f in ordered]

    # Compute each consecutive pair (ordered[i - 1], ordered[i]) ONCE and populate both
    # roi_prev[i]/bg_prev[i] and roi_next[i - 1].
    for i in range(1, n):
        if not (present[i - 1] and present[i]):
            continue
        pf = ordered[i - 1]
        f = ordered[i]
        im_prev = ims[zone, pf]
        im_cur = ims[zone, f]

        roi_sum = (
            _absdiff_sum(im_cur[ry0:ry1, rx0:rx1], im_prev[ry0:ry1, rx0:rx1], roi_buf1, roi_buf2)
            if roi_elems > 0
            else 0.0
        )
        roi_mae = float(np.clip(roi_sum / (roi_elems * 255.0), 0.0, 1.0)) if roi_elems > 0 else 0.0

        if not use_border_fallback:
            pair_key = (zone, pf, f) if pf < f else (zone, f, pf)
            if zone_diff_cache is not None and pair_key in zone_diff_cache:
                whole_sum = zone_diff_cache[pair_key]
            else:
                whole_sum = _absdiff_sum(im_cur, im_prev, whole_buf1, whole_buf2)
                if zone_diff_cache is not None:
                    zone_diff_cache[pair_key] = whole_sum
            bg_sum = max(0.0, whole_sum - roi_sum)
            bg_mae = float(np.clip(bg_sum / (bg_elems * 255.0), 0.0, 1.0)) if bg_elems > 0 else 0.0
        else:
            assert border_mask is not None
            b_sum = _absdiff_sum(im_cur[border_mask], im_prev[border_mask])
            bg_mae = float(np.clip(b_sum / (border_elems * 255.0), 0.0, 1.0)) if border_elems > 0 else 0.0

        roi_prev_arr[i] = roi_mae
        bg_prev_arr[i] = bg_mae
        roi_next_arr[i - 1] = roi_mae

    out: dict[int, tuple[float, float, float]] = {}
    for i, f in enumerate(ordered):
        if present[i]:
            out[f] = (roi_prev_arr[i], roi_next_arr[i], bg_prev_arr[i])
    return out


def _ensure_cached_responses(
    reader: WindowFrames,
    edge: Edge,
    cache: dict[int, StrokeResponse],
    needed_ids: Sequence[int],
    total_frames: int,
    *,
    images: dict[tuple[int, int], np.ndarray] | None = None,
) -> None:
    """Populate a local response cache without mutating edge.responses."""
    tpl = edge.template
    if tpl is None:
        return
    missing = {int(f) for f in needed_ids if 0 <= int(f) < total_frames and int(f) not in cache}
    if not missing:
        return
    if images is not None:
        to_read = {f for f in missing if (edge.zone, f) not in images}
        if to_read:
            images.update(reader.read(to_read, {edge.zone}))
        ims = images
    else:
        ims = reader.read(missing, {edge.zone})
    for f in sorted(missing):
        im = ims.get((edge.zone, f))
        if im is None:
            continue
        resp = tpl.response(*tpl.project(im))
        if resp.level < 2 and f in edge.shifts:
            shifted = tpl.project_shifted(im, *edge.shifts[f])
            if shifted is not None and shifted.level == 2 and shifted.value >= max(0.22, resp.value + 0.13):
                resp = shifted
        cache[f] = resp


def _response_block_stats(resp: StrokeResponse) -> tuple[float, float, float, float]:
    """Return (block_p25, block_p75, block_iqr, block_std), falling back to resp.blocks for legacy objects."""
    p25 = float(resp.block_p25)
    p75 = float(resp.block_p75)
    iqr = float(resp.block_iqr)
    std = float(resp.block_std)
    if p25 == 0.0 and p75 == 0.0 and std == 0.0 and resp.blocks.size > 0 and bool(np.any(resp.blocks != 0.0)):
        q25, q75 = np.quantile(resp.blocks, [0.25, 0.75])
        p25 = float(q25)
        p75 = float(q75)
        iqr = float(p75 - p25)
        std = float(np.std(resp.blocks))
    return p25, p75, iqr, std


def extract_endpoint_sequence(
    reader: WindowFrames,
    stamps: Sequence[float],
    total_frames: int,
    track: Track,
    *,
    opening: bool,
    rival_track: Track | None = None,
    dump_patches: bool = False,
    shared_resp_cache: dict[int, dict[int, StrokeResponse]] | None = None,
    zone_diff_cache: dict[tuple[int, int, int], float] | None = None,
) -> EndpointFeaturePacket | None:
    """Extract variable-length millisecond-based physical features around one subtitle endpoint.

    Strictly follows Blueprint Section 2.1–2.3:
      - Dynamic ms window: outer >= 1000ms clamped to [12, 96], inner >= 2000ms clamped to [24, 160],
        with plateau/quiet fallback extension up to MAX_SEQ_LEN=256.
      - Unified outer->inner mirror orientation (opening ascending, closing reversed) with
        rel_time_s < 0 outside, == 0 at pivot, > 0 inside.
      - Pure physical 22-channel X_seq and 10-dim X_meta; never mutates edge.responses.
    """
    edge = track.opening if opening else track.closing
    if edge is None or edge.template is None:
        return None
    total = min(int(total_frames), len(stamps))
    if total <= 0:
        return None

    boundary_frame = int(track.start) if opening else int(track.end - 1)
    if not (0 <= boundary_frame < total):
        return None
    boundary_pts_ms = float(stamps[boundary_frame])

    w_out_ms = 1000.0
    min_out_frames, max_out_frames = 12, 96
    w_in_ms = 2000.0
    min_in_frames, max_in_frames = 24, 160

    out_step = -1 if opening else 1
    in_step = 1 if opening else -1
    avail_out = boundary_frame if opening else (total - 1 - boundary_frame)
    avail_in = (total - boundary_frame) if opening else (boundary_frame + 1)

    # 1. Dynamic millisecond-based outer & inner base lengths
    out_len: int | None = None
    max_probe_out = min(max_out_frames, avail_out)
    for k in range(1, max_probe_out + 1):
        f = boundary_frame + k * out_step
        if abs(float(stamps[f]) - boundary_pts_ms) >= w_out_ms - 1e-6:
            out_len = max(min_out_frames, min(max_out_frames, k))
            break
    if out_len is None:
        out_len = max(min_out_frames, avail_out) if avail_out < max_out_frames else max_out_frames

    in_len: int | None = None
    max_probe_in = min(max_in_frames - 1, avail_in - 1)
    for k in range(1, max_probe_in + 1):
        f = boundary_frame + k * in_step
        if abs(float(stamps[f]) - boundary_pts_ms) >= w_in_ms - 1e-6:
            in_len = max(min_in_frames, min(max_in_frames, k + 1))
            break
    if in_len is None:
        in_len = max(min_in_frames, avail_in) if avail_in < max_in_frames else max_in_frames

    # Local or zone-shared read-only copy of edge responses (never mutate edge.responses)
    if shared_resp_cache is not None:
        resp_cache = shared_resp_cache.setdefault(id(edge), dict(edge.responses))
    else:
        resp_cache = dict(edge.responses)

    def _window_valid_ids(o_len: int, i_len: int) -> list[int]:
        ids: list[int] = []
        for pos in range(o_len + i_len):
            f = boundary_frame + (pos - o_len) * in_step
            if 0 <= f < total:
                ids.append(f)
        return ids

    # Read base window in a single ascending pass so response evaluation, motion MAE,
    # and rival response lookup reuse the exact same decoded frames without backward seeks.
    base_ids = _window_valid_ids(out_len, in_len)
    win_images: dict[tuple[int, int], np.ndarray] = dict(reader.read(set(base_ids), {edge.zone}))
    _ensure_cached_responses(reader, edge, resp_cache, base_ids, total, images=win_images)

    # 2. Fallback dynamic extension if inner stable 5-frame plateau or outer quiet tail not yet reached
    def _has_inner_plateau(i_len: int) -> bool:
        inner_resps: list[StrokeResponse] = []
        for k in range(i_len):
            f = boundary_frame + k * in_step
            if 0 <= f < total and f in resp_cache:
                inner_resps.append(resp_cache[f])
        if len(inner_resps) < 5:
            return False
        vals = [float(r.value) for r in inner_resps]
        sups = [float(r.support) for r in inner_resps]
        for j in range(len(vals) - 4):
            w_vals = vals[j:j + 5]
            w_sups = sups[j:j + 5]
            vmin, vmax = min(w_vals), max(w_vals)
            if min(w_sups) < 0.65:
                continue
            if vmin >= 0.88:
                return True
            if vmin >= 0.75 and (vmax - vmin) <= 0.08 and (w_vals[-1] - w_vals[0]) <= 0.04:
                return True
        return False

    while (not _has_inner_plateau(in_len)) and in_len < avail_in and (out_len + in_len) < MAX_SEQ_LEN:
        grow = min(16, avail_in - in_len, MAX_SEQ_LEN - out_len - in_len)
        if grow <= 0:
            break
        # When growing backward in frame index (closing inner), prefetch up to 64 frames in one
        # ascending read to avoid repeating backward FFmpeg seeks every 16 frames.
        if in_step < 0:
            prefetch_span = min(64, avail_in - in_len, MAX_SEQ_LEN - out_len - in_len)
            prefetch_ids = {
                boundary_frame + k * in_step
                for k in range(in_len, in_len + prefetch_span)
                if 0 <= boundary_frame + k * in_step < total
                and (edge.zone, boundary_frame + k * in_step) not in win_images
            }
            if prefetch_ids:
                win_images.update(reader.read(prefetch_ids, {edge.zone}))
        new_ids = [boundary_frame + k * in_step for k in range(in_len, in_len + grow)]
        in_len += grow
        _ensure_cached_responses(reader, edge, resp_cache, new_ids, total, images=win_images)

    def _has_outer_quiet(o_len: int) -> bool:
        tail: list[StrokeResponse] = []
        for k in range(o_len, 0, -1):
            f = boundary_frame + k * out_step
            if 0 <= f < total and f in resp_cache:
                tail.append(resp_cache[f])
                if len(tail) >= 5:
                    break
        if len(tail) < 5:
            return False
        return all(abs(float(r.value)) <= 0.08 and float(r.support) < 0.45 for r in tail)

    while (not _has_outer_quiet(out_len)) and out_len < avail_out and (out_len + in_len) < MAX_SEQ_LEN:
        grow = min(16, avail_out - out_len, MAX_SEQ_LEN - out_len - in_len)
        if grow <= 0:
            break
        # When growing backward in frame index (opening outer), prefetch up to 64 frames in one
        # ascending read to avoid repeating backward FFmpeg seeks every 16 frames.
        if out_step < 0:
            prefetch_span = min(64, avail_out - out_len, MAX_SEQ_LEN - out_len - in_len)
            prefetch_ids = {
                boundary_frame + k * out_step
                for k in range(out_len + 1, out_len + prefetch_span + 1)
                if 0 <= boundary_frame + k * out_step < total
                and (edge.zone, boundary_frame + k * out_step) not in win_images
            }
            if prefetch_ids:
                win_images.update(reader.read(prefetch_ids, {edge.zone}))
        new_ids = [boundary_frame + k * out_step for k in range(out_len + 1, out_len + grow + 1)]
        out_len += grow
        _ensure_cached_responses(reader, edge, resp_cache, new_ids, total, images=win_images)

    seq_len = out_len + in_len
    pivot = out_len

    # 3. Build unified outer->inner frame_ids and pts_ms arrays
    frame_ids = np.full(seq_len, -1, dtype=np.int32)
    pts_ms = np.zeros(seq_len, dtype=np.float64)
    for pos in range(seq_len):
        raw_f = boundary_frame + (pos - pivot) * in_step
        if 0 <= raw_f < total:
            frame_ids[pos] = raw_f
            pts_ms[pos] = float(stamps[raw_f])

    valid_fids = [int(f) for f in frame_ids if int(f) >= 0]
    win_min_f = min(valid_fids) if valid_fids else 0
    win_max_f = max(valid_fids) if valid_fids else 0

    # 4. Local quiet baseline & plateau denominator for calibrated_vis (pure physical, no rule states)
    rival_orig_s, rival_orig_e = (-1, -1)
    if rival_track is not None:
        rival_orig_s, rival_orig_e = int(rival_track.original[0]), int(rival_track.original[1])

    outer_vals_clean: list[float] = []
    outer_vals_all: list[float] = []
    for pos in range(pivot):
        f = int(frame_ids[pos])
        if f >= 0 and f in resp_cache:
            v = float(resp_cache[f].value)
            outer_vals_all.append(v)
            if rival_track is None or not (rival_orig_s <= f < rival_orig_e):
                outer_vals_clean.append(v)

    bg_pool = outer_vals_clean if outer_vals_clean else outer_vals_all
    if bg_pool:
        arr_bg = np.asarray(bg_pool, dtype=np.float64)
        min_abs = float(np.min(np.abs(arr_bg)))
        quiet_mask = np.abs(arr_bg) <= max(0.030, min_abs + 0.025)
        bg_base = float(np.median(arr_bg[quiet_mask])) if int(np.count_nonzero(quiet_mask)) >= 2 else float(np.median(arr_bg))
    else:
        bg_base = 0.0

    inner_vals = [float(resp_cache[int(frame_ids[pos])].value) for pos in range(pivot, seq_len)
                  if int(frame_ids[pos]) >= 0 and int(frame_ids[pos]) in resp_cache]
    plateau_val = float(np.quantile(inner_vals, 0.80)) if inner_vals else 1.0
    plateau_denom = max(0.35, plateau_val - bg_base)

    # 5. Frame-to-frame motion MAE in unified sequence direction (reusing win_images + zone_diff_cache)
    motion_map = compute_frame_motion_mae(
        reader,
        edge.zone,
        frame_ids.tolist(),
        edge.anchor.rects,
        images=win_images,
        zone_diff_cache=zone_diff_cache,
    )

    # 6. Rival track responses (read-only cache, reusing shared_resp_cache & win_images)
    rival_edge: Edge | None = None
    rival_resp_cache: dict[int, StrokeResponse] = {}
    rival_in_scope = False
    if rival_track is not None:
        rival_edge = (rival_track.closing if opening else rival_track.opening) or rival_track.opening or rival_track.closing
        r_lo = min(int(rival_track.start), rival_orig_s)
        r_hi = max(int(rival_track.end), rival_orig_e)
        rival_in_scope = bool(valid_fids) and (r_lo <= win_max_f and r_hi > win_min_f)
        if rival_in_scope and rival_edge is not None and rival_edge.template is not None:
            if shared_resp_cache is not None:
                rival_resp_cache = shared_resp_cache.setdefault(id(rival_edge), dict(rival_edge.responses))
            else:
                rival_resp_cache = dict(rival_edge.responses)
            _ensure_cached_responses(reader, rival_edge, rival_resp_cache, valid_fids, total, images=win_images)

    # 7. Populate 22-channel X_seq [L, 22]
    x_seq = np.zeros((seq_len, SEQ_CHANNELS), dtype=np.float32)
    orig_s, orig_e = int(track.original[0]), int(track.original[1])

    for pos in range(seq_len):
        f = int(frame_ids[pos])
        if f < 0 or f not in resp_cache:
            continue
        resp = resp_cache[f]

        rel_s = ((pts_ms[pos] - boundary_pts_ms) if opening else (boundary_pts_ms - pts_ms[pos])) / 1000.0
        rel_s = float(np.clip(rel_s, -5.0, 5.0))

        if pos > 0 and int(frame_ids[pos - 1]) >= 0 and x_seq[pos - 1, 0] > 0.5:
            dt_ms = abs(pts_ms[pos] - pts_ms[pos - 1])
            log_dt = float(np.clip(np.log1p(dt_ms / 33.333), 0.0, 4.0))
        else:
            log_dt = 0.0

        in_orig = 1.0 if (orig_s <= f < orig_e) else 0.0
        raw_resp = float(np.clip(resp.value, -1.5, 2.5))
        cal_vis = float(np.clip((resp.value - bg_base) / plateau_denom, -0.5, 2.0))
        ctrl_resp = float(np.clip(resp.control, 0.0, 2.5))
        snr_margin = float(np.clip((resp.value - 0.55 * resp.control) / max(float(resp.noise), 0.01), -10.0, 30.0))
        blk_sup = float(np.clip(resp.support, 0.0, 1.0))
        pos_frac = float(np.clip(np.mean(resp.blocks > 0.0), 0.0, 1.0)) if resp.blocks.size else 0.0
        p25, p75, iqr, std = _response_block_stats(resp)
        p25 = float(np.clip(p25, -1.5, 2.5))
        p75 = float(np.clip(p75, -1.5, 2.5))
        iqr = float(np.clip(iqr, 0.0, 3.0))
        std = float(np.clip(std, 0.0, 2.0))

        roi_prev, roi_next, bg_prev = motion_map.get(f, (0.0, 0.0, 0.0))
        ratio = float(np.clip(roi_prev / (bg_prev + 0.004), 0.0, 20.0))

        if rival_in_scope:
            r_resp = rival_resp_cache.get(f)
            r_raw = float(np.clip(r_resp.value, -1.5, 2.5)) if r_resp is not None else 0.0
            r_sup = float(np.clip(r_resp.support, 0.0, 1.0)) if r_resp is not None else 0.0
            r_in_orig = 1.0 if (rival_orig_s <= f < rival_orig_e) else 0.0
            r_exists = 1.0
        else:
            r_raw = r_sup = r_in_orig = r_exists = 0.0

        x_seq[pos, 0] = 1.0
        x_seq[pos, 1] = rel_s
        x_seq[pos, 2] = log_dt
        x_seq[pos, 3] = in_orig
        x_seq[pos, 4] = raw_resp
        x_seq[pos, 5] = cal_vis
        x_seq[pos, 6] = ctrl_resp
        x_seq[pos, 7] = snr_margin
        x_seq[pos, 8] = blk_sup
        x_seq[pos, 9] = pos_frac
        x_seq[pos, 10] = p25
        x_seq[pos, 11] = p75
        x_seq[pos, 12] = iqr
        x_seq[pos, 13] = std
        x_seq[pos, 14] = roi_prev
        x_seq[pos, 15] = roi_next
        x_seq[pos, 16] = bg_prev
        x_seq[pos, 17] = ratio
        x_seq[pos, 18] = r_raw
        x_seq[pos, 19] = r_sup
        x_seq[pos, 20] = r_in_orig
        x_seq[pos, 21] = r_exists

    # 8. Populate 10-dim static metadata X_meta
    qs = edge.template.quality_summary()
    avg_dt = float(np.median(np.diff(stamps[:total]))) if total >= 2 else 33.333

    def _end_time_ms(end_excl: int) -> float:
        if 0 <= end_excl < total:
            return float(stamps[end_excl])
        last_idx = max(0, min(total - 1, end_excl - 1))
        return float(stamps[last_idx]) + avg_dt

    orig_s_clamped = max(0, min(total - 1, orig_s))
    orig_dur_ms = max(0.0, _end_time_ms(orig_e) - float(stamps[orig_s_clamped]))

    if rival_track is not None:
        if opening:
            gap_ms = max(0.0, float(stamps[orig_s_clamped]) - _end_time_ms(rival_orig_e))
        else:
            r_start_clamped = max(0, min(total - 1, rival_orig_s))
            gap_ms = max(0.0, float(stamps[r_start_clamped]) - _end_time_ms(orig_e))
        log_neighbor_gap = float(np.log1p(gap_ms / 1000.0))
        rival_iou = _rects_union_iou(edge.anchor.rects, rival_edge.anchor.rects) if rival_edge is not None else 0.0
    else:
        log_neighbor_gap = float(np.log1p(10.0))
        rival_iou = 0.0

    x_meta = np.asarray(
        [
            1.0 if opening else 0.0,
            float(np.log1p(max(0.0, qs['valid_block_count']))),
            float(np.log1p(max(0.0, qs['background_count']))),
            float(np.log1p(max(0.0, qs['clear_count']))),
            float(np.log1p(max(0.0, qs['scale_median']))),
            float(np.clip(qs['noise_median'], 0.0, 2.0)),
            float(min(qs['line_count'], 3.0) / 3.0),
            float(np.log1p(orig_dur_ms / 1000.0)),
            log_neighbor_gap,
            rival_iou,
        ],
        dtype=np.float32,
    )

    x_seq = np.nan_to_num(x_seq, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
    x_meta = np.nan_to_num(x_meta, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)

    # 9. Optional +-6 frame RGB patches [13, 48, 192, 3] uint8 around pivot
    patches: np.ndarray | None = None
    if dump_patches:
        patches = np.zeros((PATCH_FRAMES, PATCH_HEIGHT, PATCH_WIDTH, 3), dtype=np.uint8)
        half = PATCH_FRAMES // 2
        patch_fids: list[int] = []
        for offset in range(-half, half + 1):
            pos = pivot + offset
            if 0 <= pos < seq_len and int(frame_ids[pos]) >= 0:
                patch_fids.append(int(frame_ids[pos]))
        if patch_fids:
            missing_p = {f for f in patch_fids if (edge.zone, f) not in win_images}
            if missing_p:
                win_images.update(reader.read(missing_p, {edge.zone}))
            for idx_p, offset in enumerate(range(-half, half + 1)):
                pos = pivot + offset
                if not (0 <= pos < seq_len):
                    continue
                f = int(frame_ids[pos])
                if f < 0:
                    continue
                im = win_images.get((edge.zone, f))
                if im is None:
                    continue
                ih, iw = im.shape[:2]
                x0, y0, x1, y1 = _union_rect(edge.anchor.rects, iw, ih, pad=4)
                patches[idx_p] = _resize_rgb_uint8(im[y0:y1, x0:x1], PATCH_HEIGHT, PATCH_WIDTH)

    return EndpointFeaturePacket(
        x_seq=x_seq,
        x_meta=x_meta,
        pivot=pivot,
        frame_ids=frame_ids,
        pts_ms=pts_ms,
        is_opening=bool(opening),
        boundary_frame=boundary_frame,
        track_start=int(track.start),
        track_end=int(track.end),
        zone=int(edge.zone),
        patches=patches,
    )
