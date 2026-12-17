"""Lightweight diagnostic log query and offline replay CLI for VideOCR runs."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

from .diagnostics import MANAGED_RUNS_SUBDIR, RUN_MANIFEST_NAME
from .models import PredictedFrames
from .observations import FrameObservation, PipelineObservations, RecognitionObservation, ZoneObservations
from .video import Video


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    rows: list[dict[str, Any]] = []
    with path.open('r', encoding='utf-8') as fp:
        for line in fp:
            s = line.strip()
            if s:
                rows.append(json.loads(s))
    return rows


def _parse_time_ms(token: str) -> float:
    token = token.strip()
    if ':' not in token:
        return float(token)
    parts = [float(p) for p in token.split(':')]
    if len(parts) == 2:
        return (parts[0] * 60 + parts[1]) * 1000.0
    if len(parts) == 3:
        return (parts[0] * 3600 + parts[1] * 60 + parts[2]) * 1000.0
    raise ValueError(f'Invalid time value: {token}')


def _parse_range(spec: str, parser_fn: Any) -> tuple[Any, Any]:
    if ':' in spec:
        a, b = spec.split(':', 1)
        return parser_fn(a), parser_fn(b)
    v = parser_fn(spec)
    return v, v


def list_runs(log_root: str | Path) -> list[dict[str, Any]]:
    """List known runs under <log_root>/managed_runs sorted newest first."""
    managed = Path(log_root) / MANAGED_RUNS_SUBDIR
    if not managed.is_dir():
        return []
    items: list[dict[str, Any]] = []
    for entry in managed.iterdir():
        manifest_path = entry / RUN_MANIFEST_NAME
        if not entry.is_dir() or not manifest_path.is_file():
            continue
        try:
            manifest = json.loads(manifest_path.read_text(encoding='utf-8'))
            summary_path = entry / 'run_summary.json'
            summary = json.loads(summary_path.read_text(encoding='utf-8')) if summary_path.is_file() else {}
            items.append({
                'run_id': manifest.get('run_id'),
                'path': str(entry),
                'log_level': manifest.get('log_level'),
                'status': manifest.get('status'),
                'started_at': manifest.get('started_at_iso'),
                'started_at_epoch_ns': manifest.get('started_at_epoch_ns', 0),
                'video': (summary.get('video') or {}).get('path'),
                'exported_count': (summary.get('export') or {}).get('exported_count'),
            })
        except (OSError, ValueError):
            continue
    items.sort(key=lambda x: x.get('started_at_epoch_ns', 0), reverse=True)
    return items


def resolve_run_dir(run_or_root: str | Path) -> Path:
    p = Path(run_or_root)
    if (p / 'run_summary.json').is_file() or (p / RUN_MANIFEST_NAME).is_file():
        return p
    runs = list_runs(p)
    if not runs:
        raise FileNotFoundError(f'No VideOCR diagnostic runs found at {p}')
    return Path(runs[0]['path'])


def query_run(
    run_dir: str | Path,
    *,
    sub_index: int | None = None,
    sub_id: str | None = None,
    text: str | None = None,
    frame: int | None = None,
    frame_range: tuple[int, int] | None = None,
    time_range_ms: tuple[float, float] | None = None,
    boundary_proposals: bool = False,
    rejected_merges: bool = False,
    all_merges: bool = False,
    include_summary: bool = False,
    frames_detail: bool = False,
) -> dict[str, Any]:
    """Query structured records in a run directory with focused filtering."""
    root = resolve_run_dir(run_dir)
    summary_path = root / 'run_summary.json'
    summary = json.loads(summary_path.read_text(encoding='utf-8')) if summary_path.is_file() else {}
    sub_rows = _read_jsonl(root / 'subtitles.jsonl')
    cand_rows = _read_jsonl(root / 'refinement_candidates.jsonl')
    ml_rows = _read_jsonl(root / 'ml_endpoints.jsonl')
    obs_rows = _read_jsonl(root / 'observations.jsonl') if frames_detail or frame is not None or frame_range is not None or text else []

    exported = [r for r in sub_rows if r.get('record_type') == 'exported_subtitle']
    tracks = [r for r in sub_rows if r.get('record_type') == 'track_lifecycle']
    cues = [r for r in sub_rows if r.get('record_type') == 'cue_initial']
    merges = [r for r in sub_rows if r.get('record_type') == 'merge_decision']
    splits = [r for r in sub_rows if r.get('record_type') == 'split_event']
    deletes = [r for r in sub_rows if r.get('record_type') == 'deleted_event']

    if frame is not None and frame_range is None:
        frame_range = (frame, frame)
    half_open_query_range = (frame_range[0], frame_range[1] + 1) if frame_range is not None else None

    def _range_overlaps(rng: list[int] | tuple[int, int] | None, target: tuple[int, int]) -> bool:
        if not rng or len(rng) < 2:
            return False
        a, b = int(rng[0]), int(rng[1])
        return a < target[1] and b > target[0]

    def _time_overlaps(pts: list[float] | None, target: tuple[float, float]) -> bool:
        if not pts or len(pts) < 2:
            return False
        return float(pts[0]) <= target[1] and float(pts[1]) >= target[0]

    matched_exported: list[dict[str, Any]] = []
    for row in exported:
        ok = True
        if sub_index is not None and row.get('subtitle_index') != sub_index:
            ok = False
        if sub_id is not None and sub_id not in (row.get('subtitle_id'),):
            ok = False
        if text is not None and text.casefold() not in str(row.get('text', '')).casefold():
            ok = False
        if half_open_query_range is not None and not _range_overlaps(row.get('internal_range'), half_open_query_range):
            ok = False
        if time_range_ms is not None and not _time_overlaps(row.get('pts_ms'), time_range_ms):
            ok = False
        if ok:
            matched_exported.append(row)

    target_sub_obj_ids = {r.get('subtitle_id') for r in matched_exported if r.get('subtitle_id')}
    if sub_id is not None:
        target_sub_obj_ids.add(sub_id)

    matched_tracks: list[dict[str, Any]] = []
    for trk in tracks:
        ok = True
        if sub_index is not None or sub_id is not None:
            ok = (
                trk.get('subtitle_obj_id') in target_sub_obj_ids
                or trk.get('track_id') == sub_id
                or trk.get('timeline', {}).get('parent_cue_id') == sub_id
                or any(_range_overlaps(trk.get('final_range'), r.get('internal_range')) for r in matched_exported if r.get('zone') == trk.get('zone'))
            )
        if text is not None and ok:
            t_ev = trk.get('text_evolution') or {}
            blob = ' '.join(str(t_ev.get(k, '')) for k in ('initial', 'after_clear_vote', 'final'))
            if text.casefold() not in blob.casefold():
                ok = False
        if half_open_query_range is not None and ok:
            orig = trk.get('timeline', {}).get('original')
            ok = _range_overlaps(trk.get('final_range'), half_open_query_range) or _range_overlaps(orig, half_open_query_range)
        if time_range_ms is not None and ok and matched_exported:
            ok = any(_range_overlaps(trk.get('final_range'), r.get('internal_range')) for r in matched_exported if r.get('zone') == trk.get('zone'))
        if ok:
            matched_tracks.append(trk)

    target_track_ids = {t.get('track_id') for t in matched_tracks if t.get('track_id')}
    target_cue_ids = {t.get('timeline', {}).get('parent_cue_id') for t in matched_tracks if t.get('timeline')} | target_sub_obj_ids

    matched_cues = [
        c for c in cues
        if (
            (not (sub_index or sub_id or text or frame_range or time_range_ms))
            or c.get('cue_id') in target_cue_ids
            or (text and text.casefold() in str(c.get('text', '')).casefold())
            or (half_open_query_range and _range_overlaps([c.get('start'), c.get('end_exclusive')], half_open_query_range))
        )
    ]

    matched_merges: list[dict[str, Any]] = []
    if rejected_merges or all_merges or sub_index is not None or sub_id is not None or text is not None or frame_range is not None:
        for m in merges:
            if rejected_merges and not all_merges and m.get('accepted'):
                continue
            meas = m.get('measurements') or {}
            if sub_index is not None or sub_id is not None:
                if not (
                    m.get('left_id') in (target_track_ids | target_cue_ids)
                    or m.get('right_id') in (target_track_ids | target_cue_ids)
                    or any(
                        _range_overlaps(meas.get('left_range') or meas.get('left_original'), r.get('internal_range'))
                        or _range_overlaps(meas.get('right_range') or meas.get('right_original'), r.get('internal_range'))
                        for r in matched_exported
                    )
                ):
                    continue
            if text is not None:
                blob = f"{meas.get('raw_text_a', '')} {meas.get('raw_text_b', '')} {meas.get('left_text', '')} {meas.get('right_text', '')}"
                if text.casefold() not in blob.casefold():
                    continue
            if half_open_query_range is not None:
                if not (
                    _range_overlaps(meas.get('left_range') or meas.get('left_original'), half_open_query_range)
                    or _range_overlaps(meas.get('right_range') or meas.get('right_original'), half_open_query_range)
                ):
                    continue
            matched_merges.append(m)

    matched_candidates: list[dict[str, Any]] = []
    if boundary_proposals or frames_detail or sub_index is not None or sub_id is not None or frame_range is not None:
        for c in cand_rows:
            rtype = c.get('record_type')
            if rtype == 'candidate_frame' and not frames_detail and frame_range is None:
                continue
            if target_track_ids and rtype in ('edge_decision', 'candidate_frame', 'anchor_rejected'):
                if c.get('track_id') not in target_track_ids:
                    continue
            if target_track_ids and rtype in ('pair_competition', 'seam_decision'):
                if c.get('left_track_id') not in target_track_ids and c.get('right_track_id') not in target_track_ids:
                    continue
            if frame_range is not None and rtype == 'candidate_frame':
                f = c.get('frame')
                if f is None or not (frame_range[0] <= f <= frame_range[1]):
                    continue
            matched_candidates.append(c)

    matched_obs: list[dict[str, Any]] = []
    if obs_rows and (frames_detail or frame_range is not None or text is not None):
        # Expand search range slightly around matched tracks if querying by subtitle.
        search_range = frame_range
        if search_range is None and matched_exported:
            lo = min(r['internal_range'][0] for r in matched_exported) - 3
            hi = max(r['internal_range'][1] for r in matched_exported) + 3
            search_range = (lo, hi)
        for o in obs_rows:
            if o.get('record_type') == 'frame' and not frames_detail and frame_range is None:
                continue
            idx = o.get('frame_index') if o.get('record_type') != 'recognition' else o.get('start')
            if search_range is not None and isinstance(idx, int):
                if not (search_range[0] <= idx <= search_range[1]):
                    continue
            if text is not None and o.get('record_type') == 'recognition':
                if text.casefold() not in str(o.get('filtered_text', '')).casefold():
                    words_blob = ' '.join(str(w.get('text', '')) for w in (o.get('words') or []))
                    if text.casefold() not in words_blob.casefold():
                        continue
            matched_obs.append(o)

    matched_ml: list[dict[str, Any]] = []
    if ml_rows:
        for rec in ml_rows:
            if target_track_ids and rec.get('track_id') not in target_track_ids:
                continue
            if text is not None and text.casefold() not in str(rec.get('text', '')).casefold():
                continue
            matched_ml.append(rec)

    out: dict[str, Any] = {
        'run_dir': str(root),
        'run_id': summary.get('run_id'),
        'log_level': summary.get('log_level'),
        'exported_subtitles': matched_exported,
        'tracks': matched_tracks,
        'initial_cues': matched_cues,
        'splits': splits,
        'deletes': deletes,
        'merges': matched_merges,
        'boundary_records': matched_candidates,
        'ml_endpoints': matched_ml,
        'observations': matched_obs,
    }
    if include_summary or not any([sub_index, sub_id, text, frame_range, time_range_ms, boundary_proposals, rejected_merges, all_merges]):
        out['summary'] = summary
    return out


def load_run_for_replay(run_dir: str | Path, *, video_path_override: str | None = None) -> tuple[Video, dict[str, Any], dict[str, Any]]:
    """Reconstruct Video, PipelineObservations, and pred_frames from an enhanced log directory without OCR models."""
    root = resolve_run_dir(run_dir)
    summary = json.loads((root / 'run_summary.json').read_text(encoding='utf-8'))
    replay_path = root / 'replay_state.json'
    if not replay_path.is_file():
        raise FileNotFoundError(
            f'Offline replay requires replay_state.json (created in enhanced log mode). Not found in {root}'
        )
    state = json.loads(replay_path.read_text(encoding='utf-8'))
    video_path = video_path_override or (summary.get('video') or {}).get('path')
    if not video_path or not Path(video_path).is_file():
        raise FileNotFoundError(f'Source video not found for replay: {video_path}')

    models = summary.get('models') or {}
    cfg = summary.get('effective_config') or {}
    v = Video(
        video_path,
        '',
        models.get('det_model_dir') or '',
        models.get('rec_model_dir') or '',
        models.get('cls_model_dir') or '',
        '',
    )
    v.lang = cfg.get('lang', state.get('lang', 'en'))
    v.use_fullframe = bool(cfg.get('use_fullframe', False))
    v.validated_zones = state['validated_zones']
    v.frame_timestamps = {int(k): float(val) for k, val in state['frame_timestamps'].items()}
    v.start_time_offset_ms = float(state.get('start_time_offset_ms', v.start_time_offset_ms))
    v.avg_frame_duration_ms = float(state.get('avg_frame_duration_ms', 0.0))
    v.refine_subtitle_tracks = bool(cfg.get('refine_subtitle_tracks', True))
    raw_bm = cfg.get('boundary_model')
    bm_mode = str(raw_bm).strip().lower() if raw_bm else 'off'
    v.boundary_model = bm_mode if bm_mode in ('off', 'shadow', 'active') else 'off'
    raw_bm_path = cfg.get('boundary_model_path')
    v.boundary_model_path = str(raw_bm_path) if raw_bm_path else None

    conf_ratio = float(state.get('conf_threshold', cfg.get('conf_threshold', 75))) / 100.0
    engine = state.get('engine', models.get('effective_rec_engine', 'paddleocr'))
    num_zones = max(1, len(v.validated_zones))
    obs = PipelineObservations(
        [ZoneObservations() for _ in range(num_zones)],
        engine,
        conf_ratio,
        display_origin=int(state.get('display_origin', 0)),
        source_pts={int(k): val for k, val in state.get('source_pts', {}).items()},
        time_base=state.get('time_base'),
        terminal_ms=state.get('terminal_ms'),
        range_end_ms=state.get('range_end_ms'),
        detection_images=(summary.get('counts') or {}).get('detection_images', 0),
        recognition_images=(summary.get('counts') or {}).get('recognition_images', 0),
        pass_calls=(summary.get('counts') or {}).get('ocr_calls', 2),
    )
    for rec in state.get('recognition_meta', []):
        z = int(rec['zone'])
        ev = RecognitionObservation(
            start=int(rec['start']),
            source=int(rec['source']),
            members=tuple(int(m) for m in rec['members']),
            status=str(rec.get('status', 'recognized')),
            boxes=rec.get('boxes'),
            boxes_source=str(rec.get('boxes_source', 'unavailable')),
            words=rec.get('words') or [],
            filtered_text=str(rec.get('filtered_text', '')),
            filtered_confidence=rec.get('filtered_confidence'),
        )
        obs.zones[z].recognition[ev.start] = ev
        for idx in ev.members:
            obs.zones[z].frames[idx] = FrameObservation(gate_passed=True, group=ev.start)

    v.observations = obs

    ocr_outputs = {(int(item['frame_index']), int(item['zone_index'])): item['result'] for item in state.get('ocr_outputs', [])}
    active_coords = {tuple(x) for x in state.get('surviving_frames_meta', [])} | {tuple(x) for x in state.get('empty_frames_meta', [])}
    by_zone: dict[int, list[PredictedFrames]] = {0: [], 1: []}
    lang = state.get('lang', 'en')
    norm_zh = bool(state.get('normalize_to_simplified_chinese', True))
    for frame_index, zone_index in sorted(active_coords):
        ocr_res = ocr_outputs.get((frame_index, zone_index), [])
        pred_data = [ocr_res] if ocr_res else [[]]
        pf = PredictedFrames(engine, frame_index, pred_data, conf_ratio, zone_index, lang, norm_zh)
        by_zone.setdefault(zone_index, []).append(pf)

    ocr_end = int(state.get('ocr_end', len(v.frame_timestamps)))
    for z_idx, frames in by_zone.items():
        frames.sort(key=lambda f: f.start_index)
        for i in range(len(frames) - 1):
            frames[i].end_index = frames[i + 1].start_index - 1
        if frames:
            frames[-1].end_index = ocr_end - 1
    v.pred_frames_zone1 = by_zone.get(0, [])
    v.pred_frames_zone2 = by_zone.get(1, [])
    return v, summary, state


def replay_run(
    run_dir: str | Path,
    *,
    video_path_override: str | None = None,
    refine: bool | None = None,
    animate: bool | None = None,
    subtitle_format: str | None = None,
    boundary_model: str | None = None,
    ass_review_hints: bool | None = None,
    compare: bool = True,
) -> dict[str, Any]:
    """Re-run subtitle generation, refinement, and export offline from an enhanced log run."""
    root = resolve_run_dir(run_dir)
    v, summary, _ = load_run_for_replay(root, video_path_override=video_path_override)
    cfg = summary.get('effective_config') or {}
    if refine is not None:
        v.refine_subtitle_tracks = refine
    fmt = subtitle_format or cfg.get('subtitle_format') or (
        'ass' if str(cfg.get('output_path', '')).lower().endswith('.ass') else 'srt'
    )
    est_anim = bool(cfg.get('restore_fade_animation', False)) if animate is None else animate
    eff_boundary_model = (
        v.boundary_model if boundary_model is None else str(boundary_model).strip().lower()
    )
    eff_review_hints = (
        bool(cfg.get('ass_review_hints', False)) if ass_review_hints is None else bool(ass_review_hints)
    )
    content = v.get_subtitles(
        int(cfg.get('sim_threshold', 80)),
        float(cfg.get('max_merge_gap_sec', 0.1)),
        str(cfg.get('lang', 'en')),
        bool(cfg.get('post_processing', False)),
        float(cfg.get('min_subtitle_duration_sec', 0.2)),
        cfg.get('subtitle_alignments') or [None, None],
        subtitle_format=fmt,
        restore_fade_animation=est_anim if fmt == 'ass' and v.refine_subtitle_tracks else False,
        ass_review_hints=eff_review_hints,
        boundary_model=eff_boundary_model,
    )
    replayed = [
        {
            'index': i,
            'zone': s.zone_index,
            'start': s.index_start,
            'end_exclusive': s.index_end + 1,
            'text': s.text,
        }
        for i, s in enumerate(v.pred_subs, 1)
    ]
    diff_report = None
    if compare:
        orig_rows = [
            r for r in _read_jsonl(root / 'subtitles.jsonl')
            if r.get('record_type') == 'exported_subtitle'
        ]
        orig = [
            {
                'index': r.get('subtitle_index'),
                'zone': r.get('zone'),
                'start': r['internal_range'][0],
                'end_exclusive': r['internal_range'][1],
                'text': r.get('text'),
            }
            for r in orig_rows
        ]
        changed = []
        for idx in range(max(len(orig), len(replayed))):
            o = orig[idx] if idx < len(orig) else None
            n = replayed[idx] if idx < len(replayed) else None
            if o != n:
                changed.append({'slot': idx + 1, 'original': o, 'replayed': n})
        diff_report = {
            'original_count': len(orig),
            'replayed_count': len(replayed),
            'identical': len(changed) == 0,
            'differences': changed,
        }
    return {
        'run_dir': str(root),
        'subtitle_format': fmt,
        'refine_subtitle_tracks': v.refine_subtitle_tracks,
        'restore_fade_animation': est_anim,
        'boundary_model': v.boundary_model,
        'ass_review_hints': eff_review_hints,
        'replayed_count': len(replayed),
        'comparison': diff_report,
        'content': content,
    }


def _format_text_report(result: dict[str, Any]) -> str:
    lines: list[str] = [
        f"Run: {result.get('run_id')} ({result.get('log_level')}) | {result.get('run_dir')}",
    ]
    if 'summary' in result:
        s = result['summary']
        lines.append(f"Status: {s.get('status')} | Video: {(s.get('video') or {}).get('path')}")
        lines.append(f"Models: {json.dumps(s.get('models'), ensure_ascii=False)}")
        lines.append(f"Counts: {json.dumps(s.get('counts'), ensure_ascii=False)}")
        lines.append(f"Performance: {json.dumps(s.get('performance'), ensure_ascii=False)}")
        if s.get('warnings'):
            lines.append(f"Warnings: {s.get('warnings')}")
    if result['exported_subtitles']:
        lines.append(f"\nExported Subtitles ({len(result['exported_subtitles'])}):")
        for r in result['exported_subtitles']:
            lines.append(
                f"  #{r['subtitle_index']} [{r['subtitle_id']}] z{r['zone']} frames={r['internal_range']} "
                f"pts={r['pts_ms']} fade=({r.get('fade_in_kind')},{r.get('fade_out_kind')}) text={r['text']!r}"
            )
    if result['tracks']:
        lines.append(f"\nTracks ({len(result['tracks'])}):")
        for t in result['tracks']:
            lines.append(
                f"  {t['track_id']} z{t['zone']} survived={t['survived']} drop={t.get('drop_reason')} "
                f"timeline={json.dumps(t.get('timeline'), ensure_ascii=False)} text={t['text_evolution']['final']!r}"
            )
    if result['merges']:
        lines.append(f"\nMerge Decisions ({len(result['merges'])}):")
        for m in result['merges']:
            lines.append(
                f"  [{m['stage']}] accepted={m['accepted']} reason={m['reason']} "
                f"{m.get('left_id')} + {m.get('right_id')} meas={json.dumps(m.get('measurements'), ensure_ascii=False)}"
            )
    if result['boundary_records']:
        lines.append(f"\nBoundary & Candidate Records ({len(result['boundary_records'])}):")
        for b in result['boundary_records']:
            lines.append(f"  {json.dumps(b, ensure_ascii=False)}")
    if result['observations']:
        lines.append(f"\nObservations ({len(result['observations'])}):")
        for o in result['observations']:
            lines.append(f"  {json.dumps(o, ensure_ascii=False)}")
    return '\n'.join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description='Query or replay VideOCR diagnostic runs.')
    parser.add_argument('target', help='Path to a specific run_* directory or log root directory')
    parser.add_argument('--list', action='store_true', help='List available runs under log root')
    parser.add_argument('--summary', action='store_true', help='Include run summary')
    parser.add_argument('--sub-index', type=int, default=None, help='Filter by 1-based exported subtitle index')
    parser.add_argument('--sub-id', type=str, default=None, help='Filter by subtitle/track/cue ID')
    parser.add_argument('--text', type=str, default=None, help='Filter by subtitle text substring')
    parser.add_argument('--frame', type=int, default=None, help='Filter by single 0-based frame index')
    parser.add_argument('--frame-range', type=str, default=None, help='Filter by frame range START:END')
    parser.add_argument('--time-range', type=str, default=None, help='Filter by time range START:END (ms or MM:SS)')
    parser.add_argument('--boundary-proposals', action='store_true', help='Include boundary proposal and seam/competition decisions')
    parser.add_argument('--rejected-merges', action='store_true', help='Include rejected merge candidates')
    parser.add_argument('--all-merges', action='store_true', help='Include all merge candidates')
    parser.add_argument('--frames-detail', action='store_true', help='Include per-frame candidate measurements and observations')
    parser.add_argument('--replay', action='store_true', help='Replay subtitle generation and refinement offline')
    parser.add_argument('--video', type=str, default=None, help='Override source video path for replay')
    parser.add_argument('--out', type=str, default=None, help='Write replayed subtitle output to file')
    parser.add_argument('--json', action='store_true', help='Emit machine-readable JSON output')
    args = parser.parse_args(argv)

    if args.list:
        runs = list_runs(args.target)
        print(json.dumps(runs, ensure_ascii=False, indent=2) if args.json else '\n'.join(
            f"{r['run_id']} | {r['log_level']} | {r['status']} | {r['started_at']} | {r['path']}" for r in runs
        ))
        return 0

    if args.replay:
        rep = replay_run(args.target, video_path_override=args.video)
        if args.out:
            Path(args.out).write_text(rep['content'], encoding='utf-8')
        if args.json:
            payload = {k: v for k, v in rep.items() if k != 'content'}
            print(json.dumps(payload, ensure_ascii=False, indent=2))
        else:
            print(f"Replayed {rep['run_dir']} -> {rep['replayed_count']} subtitles ({rep['subtitle_format']})")
            print(json.dumps(rep['comparison'], ensure_ascii=False, indent=2))
        return 0

    f_range = _parse_range(args.frame_range, int) if args.frame_range else None
    t_range = _parse_range(args.time_range, _parse_time_ms) if args.time_range else None
    res = query_run(
        args.target,
        sub_index=args.sub_index,
        sub_id=args.sub_id,
        text=args.text,
        frame=args.frame,
        frame_range=f_range,
        time_range_ms=t_range,
        boundary_proposals=args.boundary_proposals,
        rejected_merges=args.rejected_merges,
        all_merges=args.all_merges,
        include_summary=args.summary,
        frames_detail=args.frames_detail,
    )
    print(json.dumps(res, ensure_ascii=False, indent=2) if args.json else _format_text_report(res))
    return 0


if __name__ == '__main__':
    sys.exit(main())
