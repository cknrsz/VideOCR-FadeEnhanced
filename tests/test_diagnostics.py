"""Comprehensive tests for diagnostic logging modes, safety cleanup, fault tolerance, replay, and query CLI."""
from __future__ import annotations

import contextlib
import io
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import av
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'CLI'))

from test_temporal_refinement import mock_recognition, synthetic_clip
from videocr.api import save_subtitles_to_file
from videocr.diagnostics import (
    ACTIVE_LOCK_NAME,
    MANAGED_RUNS_SUBDIR,
    RUN_MANIFEST_NAME,
    DiagnosticLogger,
    cleanup_managed_runs,
    inspect_managed_run,
    resolve_log_level,
)
from videocr.log_query import list_runs, main as log_query_main, query_run, replay_run
from videocr.video import Video


def _fake_paddle_stream(cues_by_img_idx: dict[int, tuple[str, float]]):
    counter = {'det': 0, 'rec': 0}

    def _stream(args: list[str], log_name: str, extra_env=None):
        inp = args[args.index('--input') + 1]
        files = sorted(os.listdir(inp))
        if args[1] == 'text_detection':
            for name in files:
                yield f'ppocr INFO: **********{name}**********'
                yield 'ppocr INFO: [[[10.0, 20.0], [180.0, 20.0], [180.0, 48.0], [10.0, 48.0]], 0.96]'
                counter['det'] += 1
        elif args[1] == 'ocr':
            save_path = args[args.index('--save_path') + 1] if '--save_path' in args else None
            for name in files:
                idx = counter['rec']
                counter['rec'] += 1
                text, score = cues_by_img_idx.get(idx, ('HELLO', 0.97))
                box = [[10.0, 20.0], [180.0, 20.0], [180.0, 48.0], [10.0, 48.0]]
                yield f'ppocr INFO: **********{name}**********'
                if text:
                    yield f"ppocr INFO: {repr([box, (text, score)])}"
                else:
                    yield 'ppocr INFO: []'
                if save_path:
                    stem = os.path.splitext(name)[0]
                    Path(save_path, f'{stem}_res.json').write_text(
                        json.dumps({'dt_polys': [box] if text else []}), encoding='utf-8'
                    )

    return _stream


class DiagnosticsTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)

    def test_resolve_log_level_compatibility(self):
        self.assertEqual(resolve_log_level(None, False), 'off')
        self.assertEqual(resolve_log_level(None, True), 'enhanced')
        self.assertEqual(resolve_log_level('off', True), 'off')
        self.assertEqual(resolve_log_level('basic', False), 'basic')
        self.assertEqual(resolve_log_level('enhanced', False), 'enhanced')
        with self.assertRaises(ValueError):
            resolve_log_level('invalid', False)

    def test_output_consistency_across_log_modes_and_recovery_paths(self):
        video_path = self.root / 'clip.mp4'
        cues = [
            ('HELLO', 56, 300, 450, 1200, 1350, 1.0),
            ('WORLD', 56, 1350, 1450, 2200, 2350, 1.0),
        ]
        a, b = synthetic_clip(video_path, cues, closing_ms=2600)

        results: dict[tuple[bool, bool, str], str] = {}
        for refine in (False, True):
            for animate in (False, True):
                if animate and not refine:
                    continue
                for mode in ('off', 'basic', 'enhanced'):
                    out_file = self.root / f'out_{refine}_{animate}_{mode}.ass'
                    log_root = self.root / f'logs_{refine}_{animate}_{mode}'
                    fake_stream = _fake_paddle_stream({
                        0: ('HELLO', 0.98),
                        1: ('WORLD', 0.97),
                        2: ('', 0.0),
                    })
                    with (
                        contextlib.redirect_stdout(io.StringIO()),
                        patch('videocr.api.utils.find_executable', return_value='paddleocr.exe'),
                        patch('videocr.api.utils.perform_hardware_check'),
                        patch('videocr.api.utils.resolve_model_dirs', return_value=('d', 'r', 'c')),
                        patch('videocr.video.utils.stream_cli_process', side_effect=fake_stream),
                    ):
                        save_subtitles_to_file(
                            str(video_path),
                            out_file,
                            ocr_engine='paddleocr',
                            lang='en',
                            frames_to_skip=4,
                            use_fullframe=True,
                            subtitle_format='ass',
                            refine_subtitle_tracks=refine,
                            restore_fade_animation=animate,
                            log_level=mode,
                            log_dir=str(log_root),
                        )
                    results[(refine, animate, mode)] = out_file.read_text(encoding='utf-8')
                    managed = log_root / MANAGED_RUNS_SUBDIR
                    if mode == 'off':
                        self.assertFalse(log_root.exists())
                    elif mode == 'basic':
                        runs = list_runs(log_root)
                        self.assertEqual(len(runs), 1)
                        run_dir = Path(runs[0]['path'])
                        self.assertTrue((run_dir / 'run_summary.json').is_file())
                        self.assertTrue((run_dir / 'events.jsonl').is_file())
                        self.assertTrue((run_dir / 'subtitles.jsonl').is_file())
                        self.assertTrue((run_dir / 'refinement_candidates.jsonl').is_file())
                        self.assertFalse((run_dir / 'observations.jsonl').exists())
                        self.assertFalse((run_dir / 'replay_state.json').exists())
                        self.assertFalse((run_dir / 'detection_input').exists())
                    else:
                        runs = list_runs(log_root)
                        self.assertEqual(len(runs), 1)
                        run_dir = Path(runs[0]['path'])
                        self.assertTrue((run_dir / 'observations.jsonl').is_file())
                        self.assertTrue((run_dir / 'replay_state.json').is_file())
                        self.assertTrue((run_dir / 'detection_input').is_dir())
                        self.assertTrue(managed.is_dir())
                        rep_real = replay_run(run_dir)
                        self.assertTrue(rep_real['comparison']['identical'], rep_real['comparison'])
                        self.assertEqual(rep_real['content'], results[(refine, animate, mode)])

                self.assertEqual(results[(refine, animate, 'off')], results[(refine, animate, 'basic')])
                self.assertEqual(results[(refine, animate, 'off')], results[(refine, animate, 'enhanced')])

    def test_cross_stage_provenance_rejected_merges_candidate_states_and_replay_query(self):
        video_path = self.root / 'case.mp4'
        # Create two distinct cues with a short punctuation-variant intro followed by main cue
        cues = [
            ('HELLO', 56, 300, 420, 1200, 1300, 1.0),
            ('WORLD', 56, 1300, 1334, 2200, 2300, 1.0),
        ]
        a, b = synthetic_clip(video_path, cues, closing_ms=2600)
        log_root = self.root / 'diag_logs'

        v = mock_recognition(video_path, [
            (0, 360, '.HELLO', a, 0.85),
            (0, 480, '...HELLO', a, 0.99),
            (0, 900, '...HELLO', a, 0.99),
            (0, 1500, 'WORLD', b, 0.99),
            (0, 2400, '', a, 0.0),
        ])
        # Simulate an attached enhanced DiagnosticLogger directly on Video
        logger = DiagnosticLogger('enhanced', log_root, managed_externally=False)
        logger.set_environment_and_config(
            video_props={'path': str(video_path), 'width': v.width, 'height': v.height},
            models={'ocr_engine': 'paddleocr', 'effective_rec_engine': 'paddleocr'},
            effective_config={
                'lang': 'en', 'sim_threshold': 80, 'max_merge_gap_sec': 0.18,
                'min_subtitle_duration_sec': 0.0, 'refine_subtitle_tracks': True,
                'restore_fade_animation': True, 'subtitle_format': 'ass',
            },
        )
        v.diagnostics = logger
        v._own_diagnostics = True

        with contextlib.redirect_stdout(io.StringIO()):
            ass_out = v.get_subtitles(80, 0.18, 'en', False, 0.0, [None, None], subtitle_format='ass', restore_fade_animation=True)

        self.assertIn('Dialogue:', ass_out)
        run_dir = logger.run_dir
        assert run_dir is not None
        summary = json.loads((run_dir / 'run_summary.json').read_text(encoding='utf-8'))
        self.assertEqual(summary['status'], 'completed')
        self.assertEqual(summary['log_format_version'], '1.0.0')
        self.assertGreaterEqual(summary['counts']['final_subtitles'], 1)

        # Verify query tool filters
        q_sub1 = query_run(run_dir, sub_index=1, boundary_proposals=True, rejected_merges=True, frames_detail=True)
        self.assertEqual(len(q_sub1['exported_subtitles']), 1)
        self.assertTrue(len(q_sub1['tracks']) >= 1)
        self.assertTrue(any(r['record_type'] == 'candidate_frame' for r in q_sub1['boundary_records']))

        # Check candidate frame states are explicitly classified and uncomputed frames do not fake zeros
        cand_rows = [
            json.loads(line) for line in (run_dir / 'refinement_candidates.jsonl').read_text(encoding='utf-8').splitlines()
            if line.strip()
        ]
        states = {r.get('candidate_state') for r in cand_rows if r.get('record_type') == 'candidate_frame'}
        self.assertIn('accepted', states)
        self.assertIn('rejected', states)
        for r in cand_rows:
            if r.get('record_type') == 'candidate_frame' and r.get('candidate_state') == 'uncomputed':
                self.assertIsNone(r['response'])

        # Check CLI entry point works cleanly
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            rc = log_query_main([str(run_dir), '--sub-index', '1', '--boundary-proposals', '--json'])
        self.assertEqual(rc, 0)
        parsed_cli = json.loads(buf.getvalue())
        self.assertEqual(parsed_cli['exported_subtitles'][0]['subtitle_index'], 1)

        # Verify rejected merge record when sim_threshold is not met
        sub_rows = [
            json.loads(line) for line in (run_dir / 'subtitles.jsonl').read_text(encoding='utf-8').splitlines()
            if line.strip()
        ]
        self.assertTrue(any(r.get('record_type') == 'merge_decision' and not r.get('accepted') for r in sub_rows))

        # Test offline replay from enhanced run_dir (mocking replay_state.json as produced by run_ocr)
        replay_state = {
            'engine': 'paddleocr',
            'conf_threshold': 75,
            'lang': 'en',
            'normalize_to_simplified_chinese': False,
            'ocr_end': len(v.frame_timestamps),
            'display_origin': 0,
            'time_base': None,
            'terminal_ms': v.observations.terminal_ms,
            'range_end_ms': None,
            'start_time_offset_ms': v.start_time_offset_ms,
            'avg_frame_duration_ms': float(v.avg_frame_duration_ms),
            'width': v.width,
            'height': v.height,
            'validated_zones': v.validated_zones,
            'frame_timestamps': {str(k): val for k, val in v.frame_timestamps.items()},
            'source_pts': {str(k): val for k, val in v.observations.source_pts.items()},
            'empty_frames_meta': [
                [pf.start_index, 0] for pf in v.pred_frames_zone1 if not pf.text
            ],
            'surviving_frames_meta': [
                [ev.start, 0] for ev in v.observations.zones[0].recognition.values()
            ],
            'rec_image_map': {},
            'ocr_outputs': [
                {
                    'frame_index': pf.start_index,
                    'zone_index': 0,
                    'result': [[w.bounding_box, [w.text, w.confidence]] for line in pf.lines for w in line],
                }
                for pf in v.pred_frames_zone1
            ],
            'recognition_meta': [
                {
                    'zone': 0,
                    'start': ev.start,
                    'source': ev.source,
                    'members': list(ev.members),
                    'status': ev.status,
                    'boxes_source': ev.boxes_source,
                    'boxes': ev.boxes,
                    'words': ev.words,
                    'filtered_text': ev.filtered_text,
                    'filtered_confidence': ev.filtered_confidence,
                }
                for ev in v.observations.zones[0].recognition.values()
            ],
        }
        (run_dir / 'replay_state.json').write_text(json.dumps(replay_state), encoding='utf-8')
        with contextlib.redirect_stdout(io.StringIO()):
            rep = replay_run(run_dir)
        self.assertTrue(rep['comparison']['identical'], rep['comparison'])
        self.assertEqual(rep['content'], ass_out)

    def test_auto_cleanup_retention_active_lock_failed_and_safety(self):
        log_root = self.root / 'cleanup_root'
        managed_root = log_root / MANAGED_RUNS_SUBDIR
        managed_root.mkdir(parents=True)

        # Create protected legacy/foreign directories & files outside and inside managed_runs
        legacy_dir = log_root / 'run-archived'
        legacy_dir.mkdir()
        (legacy_dir / 'marker.txt').write_text('keep me', encoding='utf-8')
        manual_dir = log_root / 'manual_archives'
        manual_dir.mkdir()
        (manual_dir / 'archive.txt').write_text('keep me', encoding='utf-8')
        foreign_in_managed = managed_root / 'foreign_dir'
        foreign_in_managed.mkdir()
        (foreign_in_managed / 'data.txt').write_text('do not delete', encoding='utf-8')

        # External target + junction/symlink inside managed_runs must NEVER be traversed or deleted
        external_dir = self.root / 'external_important'
        external_dir.mkdir()
        sentinel = external_dir / 'sentinel.txt'
        sentinel.write_text('must survive', encoding='utf-8')
        link_path = managed_root / 'run_fake_link'
        try:
            if os.name == 'nt':
                subprocess.run(['cmd', '/c', 'mklink', '/J', str(link_path), str(external_dir)], check=True, capture_output=True)
            else:
                os.symlink(external_dir, link_path)
        except Exception:
            pass

        # Create 1 active running logger (must NOT be deleted even when >3 ended runs exist)
        active_logger = DiagnosticLogger('basic', log_root, managed_externally=True)
        active_run_dir = active_logger.run_dir
        assert active_run_dir is not None

        # Create 5 sequential ended runs (mix of basic, enhanced, completed, failed, interrupted)
        ended_dirs: list[Path] = []
        for idx, (lvl, status) in enumerate([
            ('basic', 'completed'),
            ('enhanced', 'failed'),
            ('basic', 'interrupted'),
            ('enhanced', 'completed'),
            ('basic', 'completed'),
        ]):
            lg = DiagnosticLogger(lvl, log_root, managed_externally=True)
            assert lg.run_dir is not None
            ended_dirs.append(lg.run_dir)
            # Ensure monotonic timestamp order
            manifest_p = lg.run_dir / RUN_MANIFEST_NAME
            m = json.loads(manifest_p.read_text(encoding='utf-8'))
            m['started_at_epoch_ns'] = 1_000_000_000 + idx * 1000
            manifest_p.write_text(json.dumps(m), encoding='utf-8')
            lg.finalize(status=status, error='boom' if status != 'completed' else None)

        # Active run must still exist!
        self.assertTrue(active_run_dir.is_dir())
        # Oldest 2 ended runs must be deleted; newest 3 ended runs must remain!
        self.assertFalse(ended_dirs[0].exists())
        self.assertFalse(ended_dirs[1].exists())
        self.assertTrue(ended_dirs[2].is_dir())
        self.assertTrue(ended_dirs[3].is_dir())
        self.assertTrue(ended_dirs[4].is_dir())

        # Create a crashed/abandoned run (status='running', active.lock exists and unlocked, dead PID)
        abandoned_dir = managed_root / 'run_20260101T000000_deadbeef'
        abandoned_dir.mkdir()
        (abandoned_dir / ACTIVE_LOCK_NAME).write_bytes(b'1')
        (abandoned_dir / RUN_MANIFEST_NAME).write_text(json.dumps({
            'schema_version': 1,
            'managed_by': 'videocr_diagnostics',
            'run_id': 'run_20260101T000000_deadbeef',
            'log_level': 'basic',
            'status': 'running',
            'started_at_epoch_ns': 100,
            'pid': 99999999,
            'process_create_time': 12345.0,
        }), encoding='utf-8')
        info = inspect_managed_run(abandoned_dir)
        self.assertIsNotNone(info)
        self.assertTrue(info['ended'])
        cleanup_managed_runs(log_root, keep=3)
        self.assertFalse(abandoned_dir.exists())

        # Active run finishes now -> only newest 3 of the 4 ended runs remain
        active_logger.finalize(status='completed')
        remaining_ids = [r['run_id'] for r in list_runs(log_root)]
        self.assertEqual(len(remaining_ids), 3)
        self.assertIn(active_logger.run_id, remaining_ids)

        # Foreign files, legacy logs, and external junction target must ALL be untouched
        self.assertEqual((legacy_dir / 'marker.txt').read_text(encoding='utf-8'), 'keep me')
        self.assertEqual((manual_dir / 'archive.txt').read_text(encoding='utf-8'), 'keep me')
        self.assertEqual((foreign_in_managed / 'data.txt').read_text(encoding='utf-8'), 'do not delete')
        self.assertEqual(sentinel.read_text(encoding='utf-8'), 'must survive')

    def test_fault_tolerance_when_log_dir_unwritable(self):
        # Point log_dir to an existing file (guaranteed OSError on mkdir)
        bad_log_root = self.root / 'not_a_dir.txt'
        bad_log_root.write_text('blocker', encoding='utf-8')

        video_path = self.root / 'fault.mp4'
        synthetic_clip(video_path, [('HELLO', 56, 200, 300, 800, 900, 1.0)], closing_ms=1100)
        out_file = self.root / 'fault.srt'

        fake_stream = _fake_paddle_stream({0: ('HELLO', 0.99), 1: ('', 0.0)})
        with (
            contextlib.redirect_stdout(io.StringIO()),
            patch('videocr.api.utils.find_executable', return_value='paddleocr.exe'),
            patch('videocr.api.utils.perform_hardware_check'),
            patch('videocr.api.utils.resolve_model_dirs', return_value=('d', 'r', 'c')),
            patch('videocr.video.utils.stream_cli_process', side_effect=fake_stream),
        ):
            save_subtitles_to_file(
                str(video_path),
                out_file,
                ocr_engine='paddleocr',
                lang='en',
                frames_to_skip=3,
                use_fullframe=True,
                refine_subtitle_tracks=True,
                log_level='enhanced',
                log_dir=str(bad_log_root),
            )
        self.assertTrue(out_file.is_file())
        self.assertIn('HELLO', out_file.read_text(encoding='utf-8'))

    def test_concurrent_runs_and_cleanup_safety(self):
        import concurrent.futures

        log_root = self.root / 'concurrent_root'
        # Launch 6 concurrent DiagnosticLogger workers using threads + real subprocess lock holder
        def _run_worker(i: int) -> str:
            lg = DiagnosticLogger('basic' if i % 2 == 0 else 'enhanced', log_root, managed_externally=True)
            lg.log_event('test', 'tick', idx=i)
            lg.finalize(status='completed')
            return lg.run_id

        with concurrent.futures.ThreadPoolExecutor(max_workers=6) as pool:
            ids = list(pool.map(_run_worker, range(6)))

        self.assertEqual(len(set(ids)), 6)
        remaining = list_runs(log_root)
        self.assertEqual(len(remaining), 3)

    def test_replay_restores_boundary_model_and_ass_review_hints_and_handles_legacy_summary(self):
        from videocr.ass_export import REVIEW_EFFECT_SHORT
        from videocr.log_query import load_run_for_replay

        model_path = Path(__file__).resolve().parents[1] / 'models' / 'boundary_tcn_v1.npz'
        self.assertTrue(model_path.is_file())

        video_path = self.root / 'replay_ml.mp4'
        cues = [
            ('HELLO', 63, 300, 500, 1400, 1600, 1.0),
            ('OH', 63, 1850, 1850, 1890, 1890, 1.0),
        ]
        a, b = synthetic_clip(video_path, cues, closing_ms=2200)
        events = [
            (0, 450, 'HELLO', a, 0.96),
            (0, 900, 'HELLO', a, 0.99),
            (0, 1450, 'HELLO', a, 0.98),
            (0, 1650, '', a, 0.0),
            (0, 1860, 'OH', b, 0.95),
            (0, 1920, '', b, 0.0),
        ]

        log_root = self.root / 'ml_replay_logs'
        v = mock_recognition(video_path, events)
        logger = DiagnosticLogger('enhanced', log_root, managed_externally=False)
        logger.set_environment_and_config(
            video_props={'path': str(video_path), 'width': v.width, 'height': v.height},
            models={'ocr_engine': 'paddleocr', 'effective_rec_engine': 'paddleocr'},
            effective_config={
                'lang': 'en',
                'sim_threshold': 80,
                'max_merge_gap_sec': 0.1,
                'min_subtitle_duration_sec': 0.0,
                'refine_subtitle_tracks': True,
                'restore_fade_animation': True,
                'ass_review_hints': True,
                'subtitle_format': 'ass',
                'boundary_model': 'active',
                'boundary_model_path': str(model_path),
            },
        )
        v.diagnostics = logger
        v._own_diagnostics = True
        with contextlib.redirect_stdout(io.StringIO()):
            ass_orig = v.get_subtitles(
                80, 0.1, 'en', False, 0.0, [None, None],
                subtitle_format='ass', restore_fade_animation=True,
                ass_review_hints=True, boundary_model='active', boundary_model_path=str(model_path),
            )
        self.assertIn(REVIEW_EFFECT_SHORT, ass_orig)

        run_dir = logger.run_dir
        assert run_dir is not None
        replay_state = {
            'engine': 'paddleocr',
            'conf_threshold': 75,
            'lang': 'en',
            'normalize_to_simplified_chinese': False,
            'ocr_end': len(v.frame_timestamps),
            'display_origin': 0,
            'time_base': None,
            'terminal_ms': v.observations.terminal_ms,
            'range_end_ms': None,
            'start_time_offset_ms': v.start_time_offset_ms,
            'avg_frame_duration_ms': float(v.avg_frame_duration_ms),
            'width': v.width,
            'height': v.height,
            'validated_zones': v.validated_zones,
            'frame_timestamps': {str(k): val for k, val in v.frame_timestamps.items()},
            'source_pts': {str(k): val for k, val in v.observations.source_pts.items()},
            'empty_frames_meta': [[pf.start_index, 0] for pf in v.pred_frames_zone1 if not pf.text],
            'surviving_frames_meta': [[ev.start, 0] for ev in v.observations.zones[0].recognition.values()],
            'rec_image_map': {},
            'ocr_outputs': [
                {
                    'frame_index': pf.start_index,
                    'zone_index': 0,
                    'result': [[w.bounding_box, [w.text, w.confidence]] for line in pf.lines for w in line],
                }
                for pf in v.pred_frames_zone1
            ],
            'recognition_meta': [
                {
                    'zone': 0,
                    'start': ev.start,
                    'source': ev.source,
                    'members': list(ev.members),
                    'status': ev.status,
                    'boxes_source': ev.boxes_source,
                    'boxes': ev.boxes,
                    'words': ev.words,
                    'filtered_text': ev.filtered_text,
                    'filtered_confidence': ev.filtered_confidence,
                }
                for ev in v.observations.zones[0].recognition.values()
            ],
        }
        (run_dir / 'replay_state.json').write_text(json.dumps(replay_state), encoding='utf-8')

        # 1. Modern run_summary.json restores boundary_model='active' and ass_review_hints=True byte-identically
        v_loaded, _, _ = load_run_for_replay(run_dir)
        self.assertEqual(v_loaded.boundary_model, 'active')
        self.assertEqual(v_loaded.boundary_model_path, str(model_path))
        with contextlib.redirect_stdout(io.StringIO()):
            rep = replay_run(run_dir)
        self.assertEqual(rep['boundary_model'], 'active')
        self.assertTrue(rep['ass_review_hints'])
        self.assertTrue(rep['comparison']['identical'], rep['comparison'])
        self.assertEqual(rep['content'], ass_orig)

        # 2. Explicit overrides work without altering existing signature compatibility
        with contextlib.redirect_stdout(io.StringIO()):
            rep_override = replay_run(run_dir, boundary_model='off', ass_review_hints=False)
        self.assertEqual(rep_override['boundary_model'], 'off')
        self.assertFalse(rep_override['ass_review_hints'])
        self.assertNotIn(REVIEW_EFFECT_SHORT, rep_override['content'])

        # 3. Legacy run_summary.json missing boundary_model & ass_review_hints falls back safely to off / False
        summary_path = run_dir / 'run_summary.json'
        legacy_summary = json.loads(summary_path.read_text(encoding='utf-8'))
        legacy_summary['effective_config'].pop('boundary_model', None)
        legacy_summary['effective_config'].pop('boundary_model_path', None)
        legacy_summary['effective_config'].pop('ass_review_hints', None)
        summary_path.write_text(json.dumps(legacy_summary), encoding='utf-8')

        v_legacy, _, _ = load_run_for_replay(run_dir)
        self.assertEqual(v_legacy.boundary_model, 'off')
        self.assertIsNone(v_legacy.boundary_model_path)
        with contextlib.redirect_stdout(io.StringIO()):
            rep_legacy = replay_run(run_dir)
        self.assertEqual(rep_legacy['boundary_model'], 'off')
        self.assertFalse(rep_legacy['ass_review_hints'])
        self.assertNotIn(REVIEW_EFFECT_SHORT, rep_legacy['content'])


if __name__ == '__main__':
    unittest.main()
