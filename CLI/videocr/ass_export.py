"""Serialize independent subtitle events in ASS v4+ format."""
from __future__ import annotations

import math
import re
from collections.abc import Callable
from fractions import Fraction
from os import PathLike, fspath
from typing import Any

from .models import PredictedSubtitle

REVIEW_EFFECT_TEXT = '建议复核时间轴'
REVIEW_EFFECT_OPEN = '待复核(入场)'
REVIEW_EFFECT_CLOSE = '待复核(出场)'
REVIEW_EFFECT_BOTH = '待复核(入场+出场)'
REVIEW_EFFECT_SHORT = '待复核(短残句)'


def format_review_effect(sub: PredictedSubtitle) -> str:
    """Format ASS Effect column review hint from review_flag and review_reasons."""
    if not getattr(sub, 'review_flag', False):
        return ''
    reasons = tuple(getattr(sub, 'review_reasons', ()) or ())
    if 'short_residual_fragment' in reasons:
        return REVIEW_EFFECT_SHORT
    has_open = any(str(r).startswith('open:') for r in reasons)
    has_close = any(str(r).startswith('close:') for r in reasons)
    if has_open and has_close:
        return REVIEW_EFFECT_BOTH
    if has_open:
        return REVIEW_EFFECT_OPEN
    if has_close:
        return REVIEW_EFFECT_CLOSE
    return REVIEW_EFFECT_TEXT


def select_format(path: str | PathLike[str], subtitle_format: str | None) -> str:
    format_name = subtitle_format if subtitle_format is not None else ('ass' if fspath(path).lower().endswith('.ass') else 'srt')
    if format_name not in ('srt', 'ass'):
        raise ValueError(f'Unsupported subtitle format: {format_name}')
    return format_name


def _timestamp(centiseconds: int) -> str:
    seconds, cs = divmod(centiseconds, 100)
    minutes, s = divmod(seconds, 60)
    hours, m = divmod(minutes, 60)
    return f'{hours}:{m:02}:{s:02}.{cs:02}'


def _escape(text: str) -> str:
    text = ''.join(char for char in text if ord(char) >= 32 or char in '\r\n\t')
    # Protect literal ASS newline/space sequences, even in input paths or code.
    text = re.sub(r'\\(?=[Nnh{}])', lambda _: '\\\u2060', text)
    return (text.replace('{', r'\{').replace('}', r'\}').replace('\t', '    ')
            .replace('\r\n', '\n').replace('\r', '\n').replace('\n', r'\N'))


def _frame_safe_cs(ms: float, *, tick: float | None = None, previous_ms: float | None = None) -> int:
    cs = max(0, math.floor((ms + 1e-4) / 10.0))
    # FFmpeg passes int(pts * av_q2d(time_base) * 1000) to libass. Even a
    # mathematically exact centisecond can round just below that boundary.
    if tick and previous_ms is not None and cs > 0 and abs(ms - cs * 10) < 1e-4:
        pts = round(ms / (1000 * tick))
        rendered_ms = pts * tick * 1000
        if abs(rendered_ms - ms) < 1e-4 and int(rendered_ms) < cs * 10:
            if previous_ms + 1e-4 < (cs - 1) * 10:
                return cs - 1
    return cs


def _alpha_byte(visibility: float) -> int:
    vis = max(0.02, min(1.0, float(visibility)))
    return min(245, max(0, round(255.0 * (1.0 - vis))))


def _aligned_fade_in_start_cs(
    fi: Any,
    start_ms: float,
    base_start_cs: int,
    prev_end_cs: int,
    prev_frame_ms: float | None,
) -> int:
    """Compute a consistent, frame-safe fade-in Start centisecond across all ASS animation branches.

    For multi-frame fade-ins with a known invisible preceding frame, extrapolate the zero-opacity
    origin inside (prev_frame_ms, start_ms] while staying >= prev_end_cs and strictly after
    prev_frame_ms so neither the preceding invisible frame nor any touching cut is altered.
    """
    if fi is None or fi.frame_count < 2 or prev_frame_ms is None or fi.transition_ms is None:
        return base_start_cs
    v0 = float(fi.initial_visibility if fi.initial_visibility is not None else 0.0)
    if v0 >= 0.90 or fi.transition_ms <= start_ms:
        return base_start_cs
    min_safe_cs = max(prev_end_cs, math.floor((prev_frame_ms + 1e-4) / 10.0) + 1)
    if min_safe_cs >= base_start_cs:
        return base_start_cs
    t_zero = start_ms - v0 * (fi.transition_ms - start_ms) / max(0.05, 1.0 - v0)
    return min(base_start_cs, max(min_safe_cs, round(t_zero / 10.0)))


def _build_animation_tags(
    sub: PredictedSubtitle,
    start_ms: float,
    end_ms: float,
    base_start_cs: int,
    base_end_cs: int,
    prev_end_cs: int,
    frame_timestamps: dict[int, float] | None,
    start_time_offset_ms: float,
    anim_diag: dict[str, Any] | None = None,
) -> tuple[int, int, str]:
    fi = sub.fade_in
    fo = sub.fade_out
    has_in = bool(fi and fi.status == 'estimated' and fi.transition_ms is not None)
    has_out = bool(fo and fo.status == 'estimated' and fo.transition_ms is not None)
    if not has_in and not has_out:
        if anim_diag is not None:
            anim_diag.update(
                branch='none',
                reason='no_estimated_fade',
                fade_in_status=fi.status if fi else None,
                fade_in_kind=fi.kind if fi else None,
                fade_out_status=fo.status if fo else None,
                fade_out_kind=fo.kind if fo else None,
            )
        return base_start_cs, base_end_cs, ''

    # Fallback for simple/unit-test FadeEstimate without per-frame visibility profile
    has_profile_in = has_in and fi is not None and bool(fi.frame_visibilities)
    has_profile_out = has_out and fo is not None and bool(fo.frame_visibilities)
    if not has_profile_in and not has_profile_out:
        start_cs, end_cs = base_start_cs, base_end_cs
        duration_ms = (end_cs - start_cs) * 10
        t_in = round(fi.transition_ms - start_cs * 10) if has_in and fi and fi.transition_ms is not None else 0
        t_out = round(end_cs * 10 - fo.transition_ms) if has_out and fo and fo.transition_ms is not None else 0
        t_in, t_out = max(0, t_in), max(0, t_out)
        if t_in + t_out > duration_ms:
            t_in = round(t_in * duration_ms / (t_in + t_out))
            t_out = duration_ms - t_in
        tag_str = f'\\fad({t_in},{t_out})' if (t_in or t_out) else ''
        if anim_diag is not None:
            anim_diag.update(branch='fad_no_profile' if tag_str else 'none', reason='no_per_frame_profile', t_in=t_in, t_out=t_out)
        return start_cs, end_cs, tag_str

    vis_indices = sub.visible_indices
    prev_frame_ms: float | None = None
    last_frame_ms: float | None = None
    if frame_timestamps is not None and vis_indices is not None:
        first_idx, end_excl_idx = vis_indices
        if first_idx - 1 in frame_timestamps:
            prev_frame_ms = frame_timestamps[first_idx - 1] - start_time_offset_ms
        if end_excl_idx - 1 in frame_timestamps:
            last_frame_ms = frame_timestamps[end_excl_idx - 1] - start_time_offset_ms

    # Unified frame-safe fade-in Start centisecond shared across Branches 1, 2, and 3
    aligned_start_cs = (
        _aligned_fade_in_start_cs(fi, start_ms, base_start_cs, prev_end_cs, prev_frame_ms)
        if has_in else base_start_cs
    )

    # Branch 1: Prefer clean \fad when both active transitions are multi-frame linear
    # and libass rendering closely matches first/last visible frame opacity without encroaching.
    fad_ok = True
    fad_veto: list[str] = []
    cand_start_cs = base_start_cs
    t_in_fad = 0
    t_out_fad = 0
    if has_in and fi is not None:
        if fi.kind not in ('linear', 'slow_linear') or fi.frame_count < 2 or prev_frame_ms is None:
            fad_ok = False
            fad_veto.append(f'in_not_multiframe_linear(kind={fi.kind},frames={fi.frame_count},has_prev={prev_frame_ms is not None})')
        else:
            v0 = float(fi.initial_visibility if fi.initial_visibility is not None else 0.0)
            min_safe_cs = max(prev_end_cs, math.floor((prev_frame_ms + 1e-4) / 10.0) + 1)
            assert fi.transition_ms is not None
            if v0 >= 0.90 or fi.transition_ms <= start_ms:
                fad_ok = False
                fad_veto.append(f'in_v0_or_transition(v0={v0:.3f})')
            else:
                cand = aligned_start_cs
                t_in = max(1, round(fi.transition_ms - cand * 10))
                rendered_v0 = (math.floor(start_ms + 1e-4) - cand * 10) / t_in
                if cand < min_safe_cs or rendered_v0 < max(0.04, 0.55 * v0) or abs(rendered_v0 - v0) > 0.12:
                    fad_ok = False
                    fad_veto.append(f'in_opacity_or_encroach(cand={cand},min_safe={min_safe_cs},rendered_v0={rendered_v0:.3f},v0={v0:.3f})')
                else:
                    cand_start_cs = cand
                    t_in_fad = t_in

    if fad_ok and has_out and fo is not None:
        if fo.kind not in ('linear', 'slow_linear') or fo.frame_count < 2 or last_frame_ms is None:
            fad_ok = False
            fad_veto.append(f'out_not_multiframe_linear(kind={fo.kind},frames={fo.frame_count},has_last={last_frame_ms is not None})')
        else:
            v_last = float(fo.initial_visibility if fo.initial_visibility is not None else 0.0)
            assert fo.transition_ms is not None
            t_out = max(1, round(base_end_cs * 10 - fo.transition_ms))
            rendered_v_last = (base_end_cs * 10 - math.floor(last_frame_ms + 1e-4)) / t_out
            if rendered_v_last < max(0.04, 0.55 * v_last) or abs(rendered_v_last - v_last) > 0.14:
                fad_ok = False
                fad_veto.append(f'out_opacity_mismatch(rendered={rendered_v_last:.3f},v_last={v_last:.3f})')
            else:
                t_out_fad = t_out

    if fad_ok and (t_in_fad or t_out_fad):
        duration_ms = (base_end_cs - cand_start_cs) * 10
        if t_in_fad + t_out_fad > duration_ms:
            t_in_fad = round(t_in_fad * duration_ms / (t_in_fad + t_out_fad))
            t_out_fad = duration_ms - t_in_fad
        if t_in_fad or t_out_fad:
            if anim_diag is not None:
                anim_diag.update(branch='fad', reason='clean_linear_fad', t_in=t_in_fad, t_out=t_out_fad, cand_start_cs=cand_start_cs)
            return cand_start_cs, base_end_cs, f'\\fad({t_in_fad},{t_out_fad})'

    # Use the same frame-safe fade-in Start centisecond as Branch 1 (always strictly inside
    # (prev_frame_ms, start_ms] and >= prev_end_cs, keeping touching cuts and 1-frame fades exact).
    start_cs, end_cs = aligned_start_cs, base_end_cs
    s_ms = start_cs * 10
    dur_ms = (end_cs - start_cs) * 10
    if dur_ms <= 0:
        if anim_diag is not None:
            anim_diag.update(branch='none', reason='non_positive_duration', fad_veto=fad_veto)
        return start_cs, end_cs, ''

    # Branch 2: Piecewise \alpha + \t when either active transition is nonlinear (supports 2-3 segments via control_points)
    in_ctrl = tuple(fi.control_points) if (has_in and fi is not None and getattr(fi, 'control_points', ())) else ()
    out_ctrl = tuple(fo.control_points) if (has_out and fo is not None and getattr(fo, 'control_points', ())) else ()
    in_nonlin = has_in and fi is not None and fi.kind == 'nonlinear' and (
        bool(in_ctrl) or (fi.midpoint_ms is not None and fi.midpoint_visibility is not None)
    )
    out_nonlin = has_out and fo is not None and fo.kind == 'nonlinear' and (
        bool(out_ctrl) or (fo.midpoint_ms is not None and fo.midpoint_visibility is not None)
    )
    if in_nonlin or out_nonlin:
        parts: list[str] = []
        t_cur = 0
        if has_in and fi is not None and fi.transition_ms is not None:
            v0 = float(fi.initial_visibility if fi.initial_visibility is not None else 0.05)
            a1 = _alpha_byte(v0)
            t1 = max(0, min(dur_ms - 1, math.ceil(start_ms - s_ms - 1e-4)))
            t2 = max(t1 + 1, min(dur_ms, math.floor(fi.transition_ms - s_ms + 1e-4)))
            parts.append(f'\\alpha&H{a1:02X}&')
            if in_nonlin:
                raw_pts = in_ctrl if in_ctrl else ((fi.midpoint_ms, fi.midpoint_visibility),)
                knots: list[tuple[int, int]] = []
                prev_t = t1
                for pt_ms, pt_vis in raw_pts:
                    if pt_ms is None or pt_vis is None:
                        continue
                    tk = max(prev_t + 1, min(t2 - 1, round(pt_ms - s_ms)))
                    if prev_t < tk < t2:
                        knots.append((tk, _alpha_byte(pt_vis)))
                        prev_t = tk
                if knots:
                    seg_start = t1
                    for tk, ak in knots:
                        parts.append(f'\\t({seg_start},{tk},\\alpha&H{ak:02X}&)')
                        seg_start = tk
                    parts.append(f'\\t({seg_start},{t2},\\alpha&H00&)')
                else:
                    parts.append(f'\\t({t1},{t2},\\alpha&H00&)')
            else:
                parts.append(f'\\t({t1},{t2},\\alpha&H00&)')
            t_cur = t2
        if has_out and fo is not None and fo.transition_ms is not None:
            v_last = float(fo.initial_visibility if fo.initial_visibility is not None else 0.05)
            a3 = _alpha_byte(v_last)
            t3 = max(t_cur, min(dur_ms - 1, math.ceil(fo.transition_ms - s_ms - 1e-4)))
            ref_last = last_frame_ms if last_frame_ms is not None else (end_ms - 1.0)
            t4 = max(t3 + 1, min(dur_ms, math.floor(ref_last - s_ms + 1e-4)))
            if out_nonlin:
                raw_pts = out_ctrl if out_ctrl else ((fo.midpoint_ms, fo.midpoint_visibility),)
                knots = []
                prev_t = t3
                for pt_ms, pt_vis in raw_pts:
                    if pt_ms is None or pt_vis is None:
                        continue
                    tk = max(prev_t + 1, min(t4 - 1, round(pt_ms - s_ms)))
                    if prev_t < tk < t4:
                        knots.append((tk, _alpha_byte(pt_vis)))
                        prev_t = tk
                if knots:
                    seg_start = t3
                    for tk, ak in knots:
                        parts.append(f'\\t({seg_start},{tk},\\alpha&H{ak:02X}&)')
                        seg_start = tk
                    parts.append(f'\\t({seg_start},{t4},\\alpha&H{a3:02X}&)')
                else:
                    parts.append(f'\\t({t3},{t4},\\alpha&H{a3:02X}&)')
            else:
                parts.append(f'\\t({t3},{t4},\\alpha&H{a3:02X}&)')
        if anim_diag is not None:
            anim_diag.update(
                branch='nonlinear_alpha_t',
                reason='nonlinear_piecewise',
                fad_veto=fad_veto,
                in_control_points=len(in_ctrl),
                out_control_points=len(out_ctrl),
            )
        return start_cs, end_cs, ''.join(parts)

    # Branch 3: Standard \fade(a1, 0, a3, t1, t2, t3, t4) preserves non-zero first/last frames
    # and 1-frame fades at exact touching cut boundaries without modifying Start/End.
    if has_in and fi is not None and fi.transition_ms is not None:
        v0 = float(fi.initial_visibility if fi.initial_visibility is not None else 0.08)
        a1 = max(8, _alpha_byte(v0))
        t1 = max(0, min(dur_ms - 1, math.ceil(start_ms - s_ms - 1e-4)))
        t2 = max(t1 + 1, min(dur_ms, math.floor(fi.transition_ms - s_ms + 1e-4)))
    else:
        a1, t1, t2 = 0, 0, 0

    if has_out and fo is not None and fo.transition_ms is not None:
        v_last = float(fo.initial_visibility if fo.initial_visibility is not None else 0.08)
        a3 = max(8, _alpha_byte(v_last))
        t3 = max(t2, min(dur_ms - 1, math.ceil(fo.transition_ms - s_ms - 1e-4)))
        ref_last = last_frame_ms if last_frame_ms is not None else (end_ms - 1.0)
        t4 = max(t3 + 1, min(dur_ms, math.floor(ref_last - s_ms + 1e-4)))
    else:
        a3, t3, t4 = 0, dur_ms, dur_ms

    if anim_diag is not None:
        anim_diag.update(branch='fade', reason='preserve_edge_alpha_and_boundaries', fad_veto=fad_veto, params=[a1, 0, a3, t1, t2, t3, t4])
    return start_cs, end_cs, f'\\fade({a1},0,{a3},{t1},{t2},{t3},{t4})'


def render_ass(subtitles: list[PredictedSubtitle], get_times: Callable[[PredictedSubtitle], tuple[float, float]],
               width: int, height: int, zones: list[dict[str, Any]], alignments: list[str | None],
               animate: bool, *, frame_timestamps: dict[int, float] | None = None,
               start_time_offset_ms: float = 0.0, time_base: str | None = None,
               diag_records: list[dict[str, Any]] | None = None,
               include_review_hints: bool = True) -> str:
    font_size = max(12, round(height * .055))
    margin = max(8, round(height * .035))
    lines = [
        '[Script Info]', 'ScriptType: v4.00+', 'WrapStyle: 0', 'ScaledBorderAndShadow: yes',
        f'PlayResX: {width}', f'PlayResY: {height}', '', '[V4+ Styles]',
        'Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, '
        'Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, '
        'Alignment, MarginL, MarginR, MarginV, Encoding',
        f'Style: Default,Arial,{font_size},&H00FFFFFF,&H000000FF,&H00000000,&H80000000,'
        f'0,0,0,0,100,100,0,0,1,{max(1, round(font_size / 14))},0,2,{margin},{margin},{margin},1', '',
        '[Events]', 'Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text',
    ]
    present = {sub.zone_index for sub in subtitles}
    rank = {zone: i for i, zone in enumerate(sorted(present, key=lambda z: zones[z]['midpoint_y']))}
    shared_alignment = len(present) > 1 and len({alignments[z] for z in present}) == 1
    max_lines = max((sub.text.count('\n') + 1 for sub in subtitles), default=1)
    prev_end_by_zone: dict[int, int] = {}

    tick = float(Fraction(time_base)) if time_base else None

    def boundary_cs(ms: float, index: int) -> int:
        previous = frame_timestamps.get(index - 1) if frame_timestamps else None
        return _frame_safe_cs(ms, tick=tick, previous_ms=(
            previous - start_time_offset_ms if previous is not None else None
        ))

    for sub_idx, sub in enumerate(subtitles, 1):
        start_ms, end_ms = get_times(sub)
        if end_ms <= max(0, start_ms):
            if diag_records is not None:
                diag_records.append({
                    'sub_obj_id': id(sub),
                    'event_index': sub_idx,
                    'skipped': True,
                    'skip_reason': 'non_positive_ms_interval',
                    'start_ms': start_ms,
                    'end_ms': end_ms,
                })
            continue
        first, stop = sub.visible_indices or (sub.index_start, sub.index_end + 1)
        base_start = boundary_cs(start_ms, first)
        base_end = max(base_start + 1, boundary_cs(end_ms, stop))
        start, end = base_start, base_end
        zone = sub.zone_index
        tags = ''
        alignment = alignments[zone]
        if alignment:
            tags = '\\' + alignment
        if shared_alignment:
            if alignment is None:
                y = min(height - margin, max(margin, round(zones[zone]['midpoint_y'])))
                tags = f'\\an5\\pos({width // 2},{y})'
            else:
                position = int(alignment[2]) - 1
                col, row = position % 3, position // 3
                x = (margin, width // 2, width - margin)[col]
                separation = round(font_size * 1.3 * max_lines)
                offset = rank[zone] * separation
                y = (height - margin - separation + offset, height // 2 - separation // 2 + offset,
                     margin + offset)[row]
                y = min(height - margin, max(margin, y))
                tags += f'\\pos({x},{y})'

        anim_diag: dict[str, Any] | None = {} if diag_records is not None else None
        anim_tags = ''
        if animate:
            start, end, anim_tags = _build_animation_tags(
                sub, start_ms, end_ms, start, end, prev_end_by_zone.get(zone, 0),
                frame_timestamps, start_time_offset_ms, anim_diag=anim_diag,
            )
            tags += anim_tags
        elif anim_diag is not None:
            anim_diag.update(branch='disabled', reason='restore_fade_animation_off')
        prev_end_by_zone[zone] = end
        text = ('{' + tags + '}' if tags else '') + _escape(sub.text)
        review_flagged = bool(getattr(sub, 'review_flag', False))
        effect = format_review_effect(sub) if include_review_hints else ''
        dialogue_line = f'Dialogue: 0,{_timestamp(start)},{_timestamp(end)},Default,,0,0,0,{effect},{text}'
        lines.append(dialogue_line)
        if diag_records is not None:
            raw_start_floor_cs = max(0, math.floor((start_ms + 1e-4) / 10.0))
            raw_end_floor_cs = max(0, math.floor((end_ms + 1e-4) / 10.0))
            diag_records.append({
                'sub_obj_id': id(sub),
                'event_index': sub_idx,
                'skipped': False,
                'start_ms': start_ms,
                'end_ms': end_ms,
                'base_start_cs': base_start,
                'base_end_cs': base_end,
                'final_start_cs': start,
                'final_end_cs': end,
                'start_str': _timestamp(start),
                'end_str': _timestamp(end),
                'frame_safe_start_adjusted': base_start < raw_start_floor_cs,
                'frame_safe_end_adjusted': base_end < raw_end_floor_cs,
                'quant_err_start_ms': round(start * 10.0 - start_ms, 4),
                'quant_err_end_ms': round(end * 10.0 - end_ms, 4),
                'anim_tags': anim_tags,
                'animation_decision': anim_diag,
                'effect': effect,
                'review_flagged': review_flagged,
                'review_hint_written': bool(effect),
                'review_reasons': list(getattr(sub, 'review_reasons', ()) or ()),
                'review_score': round(float(getattr(sub, 'review_score', 0.0)), 4),
                'exported_line': dialogue_line,
            })
    return '\n'.join(lines) + '\n'
