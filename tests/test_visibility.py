"""Regression and unit tests for per-frame visibility, secondary boundary review, and frame-accurate ASS rendering."""
from __future__ import annotations

import json
import shutil
import subprocess
import sys
import tempfile
import unittest
from fractions import Fraction
from pathlib import Path

import av
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'CLI'))

from test_temporal_refinement import mock_recognition, subtitles, synthetic_clip
from videocr.ass_export import render_ass
from videocr.fade_estimation import estimate_track_fades
from videocr.visibility import (
    EndpointReview,
    FrameVisibility,
    TrackVisibilityProfile,
    analyze_discrete_trend,
    export_visibility_report,
)


def _fv(frame: int, vis: float, *, pts_ms: float | None = None, rel: float = 0.90,
        sup: float = 1.0, state: str | None = None) -> FrameVisibility:
    t = frame * 1000.0 / 30.0 if pts_ms is None else pts_ms
    if state is None:
        state = 'stable_plateau' if vis >= 0.84 else ('faint_transition' if vis >= 0.04 else 'invisible')
    return FrameVisibility(
        frame=frame, display_index=frame, pts_ms=t, visibility=vis,
        raw_response=vis, calibrated_response=vis, background_baseline=0.0,
        background_noise=0.01, control_response=0.01, block_support=sup,
        positive_block_fraction=sup, spatial_consistency=1.0, template_agreement=0.95,
        prev_interference=0.0, next_interference=0.0, reliability=rel, state=state,
    )


class VisibilityTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.directory = Path(self.temp.name)

    def test_low_visibility_reliability_uses_evidence(self):
        from types import SimpleNamespace
        from videocr.stroke_template import StrokeResponse
        from videocr.visibility import _build_edge_frames

        def measure(blocks, backgrounds, noise):
            template = SimpleNamespace(valid=np.ones(blocks, bool), line=[0], background_count=backgrounds)
            responses = {
                k: StrokeResponse(v, np.full(blocks, v), 1., noise, noise, .1, .025, 1)
                for k, v in enumerate([0., .05, .3, .7, 1., 1.])
            }
            edge = SimpleNamespace(template=template, responses=responses, competition={}, zone=0,
                                   reason='test', uncertain=False, seam=None)
            track = SimpleNamespace(start=1, end=6, opening=edge, preliminary=(1, 6))
            frames, _, _ = _build_edge_frames(SimpleNamespace(cache={}), track, None, None, True,
                                               [40*k for k in range(6)], 0, 1., [], 78., None)
            return next(f for f in frames if f.frame == 1)

        clean, noisy = measure(6, 5, .002), measure(2, 0, .15)
        self.assertAlmostEqual(clean.visibility, .05)
        self.assertAlmostEqual(noisy.visibility, clean.visibility)
        self.assertGreater(clean.reliability, .7)
        self.assertLess(noisy.reliability, .42)

    def test_frame_safe_cs_for_display_pts(self):
        from videocr.ass_export import _frame_safe_cs
        for num, den in [(24000, 1001), (24, 1), (25, 1), (30000, 1001),
                         (30, 1), (50, 1), (60000, 1001), (60, 1)]:
            for k in range(1, 2001):
                t = Fraction(1000 * den, num)
                event = 10 * _frame_safe_cs(float(k*t))
                self.assertLess(int((k-1)*t), event)
                self.assertLessEqual(event, int(k*t))

    def test_libass_fractional_tick_truncation(self):
        from videocr.ass_export import _frame_safe_cs
        for num, den in [(24000, 1001), (24, 1), (25, 1), (30000, 1001),
                         (30, 1), (50, 1), (60000, 1001), (60, 1)]:
            tick = den / num
            for k in range(1, 12001):
                ms = 1000 * k * den / num
                prev = 1000 * (k - 1) * den / num
                event = 10 * _frame_safe_cs(ms, tick=tick, previous_ms=prev)
                self.assertLess(int((k-1)*tick*1000), event)
                self.assertLessEqual(event, int(k*tick*1000))
        self.assertEqual(_frame_safe_cs(113400, tick=1/15360, previous_ms=113395), 11340)

    def test_quiet_tail_must_stop_falling(self):
        from videocr.visibility import _falling_quiet_tail
        self.assertTrue(_falling_quiet_tail([.02, .0, -.02, -.04, -.06, -.08]))
        self.assertFalse(_falling_quiet_tail([-.09, -.10, -.10, -.09, -.10, -.10]))

    def test_rising_high_samples_are_not_a_plateau(self):
        fit = analyze_discrete_trend([5, 6, 7, 9, 10, 11], [0, 40, 80, 160, 200, 240],
                                     [.08, .27, .49, .85, 1., 1.], opening=True,
                                     plateau_level=1., noise_floor=.005)
        self.assertEqual((fit.stable_frame, fit.transition_frames), (10, 5))


    def test_discrete_trend_protects_single_frame_fade_and_hard_cut(self):
        # 1. Hard cut: 0% -> 100% -> 100%
        hard = analyze_discrete_trend(
            [10, 11, 12, 13], [333.3, 366.7, 400.0, 433.3], [1.0, 1.0, 1.0, 1.0], opening=True
        )
        self.assertEqual(hard.kind, 'hard_cut')
        self.assertEqual(hard.transition_frames, 0)

        # 2. Single-frame fade in: 0%, 15%, 100%, 100%
        single_in = analyze_discrete_trend(
            [144, 145, 146, 147], [4800.0, 4833.3, 4866.7, 4900.0], [0.15, 1.0, 1.0, 1.0], opening=True
        )
        self.assertEqual(single_in.kind, 'single_frame')
        self.assertEqual(single_in.stable_frame, 145)

        # 3. Single-frame fade out: 100%, 100%, 12%, 0%
        single_out = analyze_discrete_trend(
            [200, 201, 202], [6666.7, 6700.0, 6733.3], [1.0, 1.0, 0.12], opening=False
        )
        self.assertEqual(single_out.kind, 'single_frame')
        self.assertEqual(single_out.stable_frame, 201)

    def test_estimate_track_fades_patterns(self):
        # Single-frame fade in [144, 270) on 30fps with F143=0%, F144=15%, F145=100%, F269=100%, F270=0%
        stamps = {k: k * 1000.0 / 30.0 for k in range(300)}
        open_fvs = [_fv(143, 0.0, state='invisible'), _fv(144, 0.1506), _fv(145, 1.0), _fv(146, 1.0)]
        close_fvs = [_fv(268, 1.0), _fv(269, 1.0), _fv(270, 0.0, state='invisible')]
        open_trend = analyze_discrete_trend([144, 145, 146], [stamps[k] for k in (144, 145, 146)], [0.1506, 1.0, 1.0], opening=True)
        close_trend = analyze_discrete_trend([268, 269], [stamps[k] for k in (268, 269)], [1.0, 1.0], opening=False)
        profile = TrackVisibilityProfile(
            zone=0, track_index=0, original=(145, 270), preliminary=(144, 270), final=(144, 270),
            plateau_level=1.0, plateau_samples=4,
            opening_frames=open_fvs, closing_frames=close_fvs,
            opening_review=EndpointReview(144, 144, trend=open_trend),
            closing_review=EndpointReview(269, 269, trend=close_trend),
            first_visible=144, first_stable=145, last_stable=269, last_visible=269, has_interior_plateau=True,
        )
        fi, fo = estimate_track_fades(profile, stamps, 300, stamps[144], stamps[270], 0.0)
        self.assertEqual((fi.status, fi.kind, fi.frame_count), ('estimated', 'single_frame', 1))
        self.assertAlmostEqual(fi.initial_visibility, 0.1506, places=3)
        self.assertEqual((fo.status, fo.kind, fo.frame_count), ('hard_cut', 'hard_cut', 0))

    def test_slow_fade_24fps_recovery_and_ass_libass_rendering(self):
        # 24 FPS slow linear fade in (1000ms) and fade out (1000ms) -> exceeds old 78ms budget at 24fps
        path = self.directory / 'slow24.mp4'
        start, end = 400, 4400
        box, = synthetic_clip(path, [('HELLO', 63, start, 1400, 3400, end, 1.0)], hz=24, closing_ms=4800)
        events = [(0, 1500, 'HELLO', box, 0.99), (0, 3200, 'HELLO', box, 0.99), (0, 4450, '', box, 0.0)]
        v = mock_recognition(path, events)
        dbg = self.directory / 'slow24.jsonl'
        v.refinement_debug = str(dbg)
        ass_text = subtitles(v, animate=True, ass=True)
        sub, = v.pred_subs
        s_ms, e_ms = v._get_subtitle_ms_times(sub)
        self.assertLessEqual(abs(s_ms - start), 85.0)
        self.assertLessEqual(abs(e_ms - end), 85.0)
        self.assertEqual(sub.fade_in.status, 'estimated')
        self.assertEqual(sub.fade_out.status, 'estimated')

        # Export CSV and HTML diagnostic reports from JSONL
        csv_p = self.directory / 'report.csv'
        html_p = self.directory / 'report.html'
        summary = export_visibility_report(dbg, csv_p, html_p)
        self.assertEqual(summary['tracks'], 1)
        self.assertTrue(csv_p.is_file() and html_p.is_file())

        # Render plain ASS vs animated ASS with FFmpeg/libass and verify identical visible frame range!
        if shutil.which('ffmpeg'):
            v_plain = mock_recognition(path, events)
            plain_ass = subtitles(v_plain, animate=False, ass=True)
            (self.directory / 'plain.ass').write_text(plain_ass, encoding='utf-8')
            (self.directory / 'anim.ass').write_text(ass_text, encoding='utf-8')
            vis_ranges = {}
            for tag in ('plain', 'anim'):
                out_nut = self.directory / f'{tag}.nut'
                subprocess.run([
                    'ffmpeg', '-hide_banner', '-loglevel', 'error',
                    '-f', 'lavfi', '-i', f'color=black:s={v.width}x{v.height}:r=24:d=4.8',
                    '-vf', f'ass={tag}.ass', '-c:v', 'rawvideo', '-pix_fmt', 'gray', str(out_nut)
                ], cwd=self.directory, check=True)
                with av.open(str(out_nut)) as c:
                    vis_ranges[tag] = [i for i, f in enumerate(c.decode(video=0)) if f.to_ndarray().max() > 0]
            self.assertEqual(vis_ranges['plain'][0], sub.index_start)
            self.assertEqual(vis_ranges['plain'][-1], sub.index_end)
            self.assertEqual(vis_ranges['anim'][0], sub.index_start)
            self.assertEqual(vis_ranges['anim'][-1], sub.index_end)

    def test_libass_single_frame_fade_and_multirate_accuracy(self):
        if not shutil.which('ffmpeg'):
            self.skipTest('ffmpeg not available')
        # Verify 1-frame fade-in at touching cut (F143 prev hard cut, F144 15% new, F145 100% new, F270 hard cut)
        from videocr.models import PredictedSubtitle
        from videocr.fade_estimation import FadeEstimate

        stamps = {k: k * 1000.0 / 30.0 for k in range(372)}
        a = PredictedSubtitle([], 0, 80, 'en', None)
        a.text = 'FIRST'
        a.visible_indices = (5, 144)
        a.fade_in = FadeEstimate('hard_cut', 0.0, stamps[5], 0.9, kind='hard_cut')
        a.fade_out = FadeEstimate('hard_cut', 0.0, stamps[144], 0.9, kind='hard_cut')

        b = PredictedSubtitle([], 0, 80, 'en', None)
        b.text = 'SECOND'
        b.visible_indices = (144, 270)
        b.fade_in = FadeEstimate('estimated', 33.33, stamps[145], 0.9, kind='single_frame',
                                 frame_count=1, first_visible_frame=144, stable_frame=145,
                                 initial_visibility=0.15, frame_visibilities=((144, stamps[144], 0.15),))
        b.fade_out = FadeEstimate('hard_cut', 0.0, stamps[270], 0.9, kind='hard_cut')

        times = {id(a): (stamps[5], stamps[144]), id(b): (stamps[144], stamps[270])}
        ass_str = render_ass([a, b], lambda s: times[id(s)], 320, 120, [{'midpoint_y': 60}], [None], True,
                             frame_timestamps=stamps, start_time_offset_ms=0.0)
        self.assertIn(r'\fade(', ass_str)
        ass_p = self.directory / 'seam_144.ass'
        out_nut = self.directory / 'seam_144.nut'
        ass_p.write_text(ass_str, encoding='utf-8')
        subprocess.run([
            'ffmpeg', '-hide_banner', '-loglevel', 'error',
            '-f', 'lavfi', '-i', 'color=gray:s=320x120:r=30:d=9.5',
            '-vf', f'ass={ass_p.name}', '-c:v', 'rawvideo', '-pix_fmt', 'rgb24', str(out_nut)
        ], cwd=self.directory, check=True)
        with av.open(str(out_nut)) as c:
            frames = [f.to_ndarray().astype(np.float32) for f in c.decode(video=0)]
        bg = frames[0]
        ref_b = frames[150]
        denom = float(np.sum((ref_b - bg) ** 2))
        ratio_144 = float(np.sum((frames[144] - bg) * (ref_b - bg)) / denom)
        ratio_145 = float(np.sum((frames[145] - bg) * (ref_b - bg)) / denom)
        # F144 must NOT be invisible (0%), must be around 15%, and F145 must be 100%!
        self.assertGreater(ratio_144, 0.10)
        self.assertLess(ratio_144, 0.25)
        self.assertGreater(ratio_145, 0.95)
        # F270 must be clean hard cut back to background
        self.assertLess(float(np.max(np.abs(frames[270] - bg))), 1.0)


if __name__ == '__main__':
    unittest.main()
