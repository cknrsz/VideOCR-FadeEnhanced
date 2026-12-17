"""Step 4 unit tests: Bayesian LLR guardrail, ML alpha fade estimation, multi-segment ASS \\t(\\alpha), and CLI wiring."""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'CLI'))

from videocr.ass_export import render_ass
from videocr.fade_estimation import FadeEstimate, _estimate_side_from_alpha, _extract_alpha_control_points
from videocr.ml_boundary import (
    SEQ_CHANNELS,
    _check_physical_shift_guardrail,
    _joint_overlap_split,
    compute_shift_llr,
)
from videocr.models import PredictedFrames, PredictedSubtitle
from videocr.visibility import compute_frame_motion_mae


def _dummy_sub(start: int, end_inclusive: int, text: str = 'テスト') -> PredictedSubtitle:
    pf = PredictedFrames('paddleocr', start, [[]], 0.75, 0, 'ja', False)
    pf.end_index = end_inclusive
    sub = PredictedSubtitle([pf], 0, 80, 'ja', None)
    sub.text = text
    sub.visible_indices = (start, end_inclusive + 1)
    return sub


class TestStep4MLIntegration(unittest.TestCase):
    def test_compute_shift_llr_signs_and_magnitudes(self) -> None:
        valid = np.ones(20, dtype=np.float32)
        p_vis = np.array([0.01] * 10 + [0.99] * 10, dtype=np.float32)
        # Moving boundary from wrong pivot=14 outward to true pred=10 should have large positive LLR
        llr_out = compute_shift_llr(p_vis, valid, pred_idx=10, pivot=14)
        self.assertGreater(llr_out, 15.0)
        # Moving boundary from wrong pivot=6 inward to true pred=10 should also have large positive LLR
        llr_in = compute_shift_llr(p_vis, valid, pred_idx=10, pivot=6)
        self.assertGreater(llr_in, 15.0)
        # Zero shift yields 0.0
        self.assertEqual(compute_shift_llr(p_vis, valid, pred_idx=10, pivot=10), 0.0)
        # Tiny hesitation (0.55 on 1 frame) stays well below default min_shift_llr=2.0
        p_weak = np.array([0.05] * 9 + [0.55] + [0.98] * 10, dtype=np.float32)
        self.assertLess(compute_shift_llr(p_weak, valid, pred_idx=9, pivot=10), 0.5)

    def test_estimate_side_from_alpha_linear_full_duration(self) -> None:
        # 10-frame 30fps linear fade: frames 10..20 (333.3 ms), exterior frame 9 is 0.0
        stamps = {i: i * (1000.0 / 30.0) for i in range(60)}
        alpha_map = {i: 0.0 for i in range(10)}
        for k in range(11):
            alpha_map[10 + k] = min(1.0, (k + 1) / 11.0)
        for i in range(21, 50):
            alpha_map[i] = 1.0

        est = _estimate_side_from_alpha(
            alpha_map, stamps, first=10, last=45,
            visible_boundary_ms=stamps[10], offset_ms=0.0, total_frames=60, opening=True,
        )
        self.assertEqual(est.status, 'estimated')
        self.assertEqual(est.kind, 'linear')
        self.assertEqual(est.stable_frame, 20)  # hits >= 0.96 at frame 20 (full 10 frames, not truncated at 0.84)
        self.assertAlmostEqual(est.duration_ms or 0.0, 333.333, delta=1.0)
        self.assertEqual(est.control_points, ())

    def test_estimate_side_from_alpha_nonlinear_control_points_and_ass_export(self) -> None:
        # Ease-in cubic curve u^3 over 12 frames (400 ms) -> strong curvature -> nonlinear with 1-2 control points
        stamps = {i: i * (1000.0 / 30.0) for i in range(80)}
        alpha_map = {i: 0.0 for i in range(10)}
        for k in range(13):
            u = (k + 1) / 13.0
            alpha_map[10 + k] = float(u ** 3)
        for i in range(23, 60):
            alpha_map[i] = 1.0
        # Ease-out closing over 12 frames (frames 60..72)
        for k in range(13):
            u = (12 - k) / 12.0
            alpha_map[60 + k] = float(1.0 - (1.0 - u) ** 3)
        alpha_map[72] = 0.08
        alpha_map[73] = 0.0

        est_in = _estimate_side_from_alpha(
            alpha_map, stamps, first=10, last=72,
            visible_boundary_ms=stamps[10], offset_ms=0.0, total_frames=80, opening=True,
        )
        est_out = _estimate_side_from_alpha(
            alpha_map, stamps, first=10, last=72,
            visible_boundary_ms=stamps[72], offset_ms=0.0, total_frames=80, opening=False,
        )
        self.assertEqual(est_in.status, 'estimated')
        self.assertEqual(est_in.kind, 'nonlinear')
        self.assertGreaterEqual(len(est_in.control_points), 1)
        self.assertLessEqual(len(est_in.control_points), 2)
        self.assertEqual(est_out.status, 'estimated')
        self.assertEqual(est_out.kind, 'nonlinear')
        self.assertGreaterEqual(len(est_out.control_points), 1)

        # Verify ASS export emits multi-segment \t(\alpha) tags cleanly without breaking format
        sub = _dummy_sub(10, 72, '非線形フェード')
        sub.fade_in = est_in
        sub.fade_out = est_out
        zones = [{'midpoint_y': 660.0}]
        ass_text = render_ass(
            [sub],
            lambda s: (stamps[s.index_start], stamps[s.index_end + 1]),
            1280, 720, zones, [None], animate=True, frame_timestamps=stamps,
        )
        dialogue_lines = [ln for ln in ass_text.splitlines() if ln.startswith('Dialogue:')]
        self.assertEqual(len(dialogue_lines), 1)
        line = dialogue_lines[0]
        self.assertIn(r'\alpha&H', line)
        # At least 2 opening segments + 2 closing segments = >= 4 \t(...) tags
        self.assertGreaterEqual(line.count(r'\t('), 4)

    def test_ass_export_backward_compatible_without_control_points(self) -> None:
        stamps = {i: i * (1000.0 / 30.0) for i in range(60)}
        sub = _dummy_sub(10, 40, '従来互換')
        sub.fade_in = FadeEstimate(
            status='estimated', duration_ms=300.0, transition_ms=stamps[19],
            confidence=0.9, kind='nonlinear', frame_count=9,
            first_visible_frame=10, stable_frame=19, initial_visibility=0.10,
            midpoint_visibility=0.35, midpoint_ms=stamps[14],
            frame_visibilities=((10, stamps[10], 0.10), (14, stamps[14], 0.35)),
            control_points=(),
        )
        sub.fade_out = FadeEstimate(status='hard_cut', duration_ms=0.0, kind='hard_cut')
        ass_text = render_ass(
            [sub],
            lambda s: (stamps[s.index_start], stamps[s.index_end + 1]),
            1280, 720, [{'midpoint_y': 660.0}], [None], animate=True, frame_timestamps=stamps,
        )
        dialogue = [ln for ln in ass_text.splitlines() if ln.startswith('Dialogue:')][0]
        self.assertEqual(dialogue.count(r'\t('), 2)

    def test_extract_alpha_control_points_linear_returns_empty(self) -> None:
        pts = [k * 33.333 for k in range(10)]
        vals = [0.1 + 0.1 * k for k in range(10)]
        self.assertEqual(_extract_alpha_control_points(pts, vals), ())

    def test_ass_export_unified_start_cs_across_branches(self) -> None:
        stamps = {i: i * (1000.0 / 30.0) for i in range(80)}
        zones = [{'midpoint_y': 660.0}]

        # Build three subtitles with identical visible interval [10, 50) and identical fade-in onset,
        # routed into Branch 1 (\fad), Branch 2 (\alpha+\t), and Branch 3 (\fade) respectively.
        def _export_start_str(kind: str, ctrl: tuple[tuple[float, float], ...], out_kind: str) -> tuple[str, str]:
            sub = _dummy_sub(10, 49, '揃いテスト')
            sub.fade_in = FadeEstimate(
                status='estimated', duration_ms=300.0, transition_ms=stamps[19],
                confidence=0.92, kind=kind, frame_count=9,
                first_visible_frame=10, stable_frame=19, initial_visibility=0.11,
                midpoint_visibility=0.40 if kind == 'nonlinear' else None,
                midpoint_ms=stamps[14] if kind == 'nonlinear' else None,
                frame_visibilities=((10, stamps[10], 0.11), (14, stamps[14], 0.40)),
                control_points=ctrl,
            )
            sub.fade_out = FadeEstimate(
                status='estimated' if out_kind != 'hard_cut' else 'hard_cut',
                duration_ms=33.33 if out_kind == 'single_frame' else (300.0 if out_kind == 'linear' else 0.0),
                transition_ms=stamps[48] if out_kind == 'single_frame' else (stamps[40] if out_kind == 'linear' else stamps[50]),
                confidence=0.9, kind=out_kind,
                frame_count=1 if out_kind == 'single_frame' else (9 if out_kind == 'linear' else 0),
                last_visible_frame=49, initial_visibility=0.11 if out_kind != 'hard_cut' else 1.0,
                frame_visibilities=((49, stamps[49], 0.11),) if out_kind != 'hard_cut' else (),
            )
            ass_text = render_ass(
                [sub], lambda s: (stamps[s.index_start], stamps[s.index_end + 1]),
                1280, 720, zones, [None], animate=True, frame_timestamps=stamps,
            )
            line = [ln for ln in ass_text.splitlines() if ln.startswith('Dialogue:')][0]
            start_ts = line.split(',', 3)[1]
            return start_ts, line

        s_fad, l_fad = _export_start_str('linear', (), 'linear')
        s_nonlin, l_nonlin = _export_start_str('nonlinear', ((stamps[14], 0.40),), 'linear')
        s_fade, l_fade = _export_start_str('linear', (), 'single_frame')

        self.assertIn(r'\fad(', l_fad)
        self.assertIn(r'\t(', l_nonlin)
        self.assertIn(r'\fade(', l_fade)
        # All three branches MUST agree on the exact same Start timestamp!
        self.assertEqual(s_fad, s_nonlin)
        self.assertEqual(s_fad, s_fade)

        # Touching cut protection: when a preceding subtitle ends right at frame 10, Start must NOT encroach.
        prev_sub = _dummy_sub(2, 9, '前')
        prev_sub.fade_in = FadeEstimate(status='hard_cut', duration_ms=0.0, kind='hard_cut')
        prev_sub.fade_out = FadeEstimate(status='hard_cut', duration_ms=0.0, kind='hard_cut')
        touch_sub = _dummy_sub(10, 49, '後')
        touch_sub.fade_in = FadeEstimate(
            status='estimated', duration_ms=300.0, transition_ms=stamps[19],
            confidence=0.92, kind='nonlinear', frame_count=9,
            first_visible_frame=10, stable_frame=19, initial_visibility=0.11,
            midpoint_visibility=0.40, midpoint_ms=stamps[14],
            frame_visibilities=((10, stamps[10], 0.11),),
            control_points=((stamps[14], 0.40),),
        )
        touch_sub.fade_out = FadeEstimate(status='hard_cut', duration_ms=0.0, kind='hard_cut')
        ass_touch = render_ass(
            [prev_sub, touch_sub], lambda s: (stamps[s.index_start], stamps[s.index_end + 1]),
            1280, 720, zones, [None], animate=True, frame_timestamps=stamps,
        )
        dlines = [ln for ln in ass_touch.splitlines() if ln.startswith('Dialogue:')]
        prev_end_ts = dlines[0].split(',', 3)[2]
        touch_start_ts = dlines[1].split(',', 3)[1]
        self.assertEqual(prev_end_ts, touch_start_ts)

    def test_physical_shift_guardrail_vetoes_and_allows(self) -> None:
        valid = np.ones(60, dtype=np.float32)

        # 1. Spurious inward shrink through strong full-opacity non-rival strokes -> VETOED
        x_strong = np.zeros((60, SEQ_CHANNELS), dtype=np.float32)
        x_strong[:, 0] = 1.0
        x_strong[20:40, 4] = 0.85   # raw_resp
        x_strong[20:40, 5] = 0.82   # cal_vis
        x_strong[20:40, 8] = 1.00   # blk_sup
        self.assertEqual(
            _check_physical_shift_guardrail(x_strong, valid, pred_idx=40, pivot=20),
            'strong_stroke_shrink_veto',
        )

        # 2. Genuine inward trim of weak/flat ghost frames -> ALLOWED
        x_weak = x_strong.copy()
        x_weak[20:40, 4] = 0.25
        x_weak[20:40, 5] = 0.10
        self.assertIsNone(_check_physical_shift_guardrail(x_weak, valid, pred_idx=40, pivot=20))

        # 3. Genuine inward trim with strong rival subtitle dominating -> ALLOWED
        x_rival = x_strong.copy()
        x_rival[20:40, 18] = 0.90   # rival_raw
        x_rival[20:40, 21] = 1.0    # rival_exists
        self.assertIsNone(_check_physical_shift_guardrail(x_rival, valid, pred_idx=40, pivot=20))

        # 4. Outward expand into completely blank frames -> VETOED
        x_blank = np.zeros((60, SEQ_CHANNELS), dtype=np.float32)
        x_blank[:, 0] = 1.0
        x_blank[15:20, 4] = 0.01
        x_blank[15:20, 5] = -0.01
        x_blank[15:20, 8] = 0.05
        self.assertEqual(
            _check_physical_shift_guardrail(x_blank, valid, pred_idx=15, pivot=20),
            'blank_stroke_expand_veto',
        )

        # 5. Outward expand into flat zero-calibrated background -> VETOED
        x_flat_bg = np.zeros((60, SEQ_CHANNELS), dtype=np.float32)
        x_flat_bg[:, 0] = 1.0
        x_flat_bg[15:20, 4] = 0.60
        x_flat_bg[15:20, 5] = 0.00
        x_flat_bg[15:20, 8] = 0.95
        self.assertEqual(
            _check_physical_shift_guardrail(x_flat_bg, valid, pred_idx=15, pivot=20),
            'flat_background_expand_veto',
        )

        # 6. Genuine outward recovery of saturated plateau (bg_cnt=0, cal=0, raw=0.98) -> ALLOWED
        x_sat = x_flat_bg.copy()
        x_sat[15:20, 4] = 0.98
        self.assertIsNone(_check_physical_shift_guardrail(x_sat, valid, pred_idx=15, pivot=20))

        # 7. Genuine outward recovery of faint fade-in (raw=0.12, cal=0.12, sup=0.70) -> ALLOWED
        x_fade = np.zeros((60, SEQ_CHANNELS), dtype=np.float32)
        x_fade[:, 0] = 1.0
        x_fade[15:20, 4] = 0.12
        x_fade[15:20, 5] = 0.12
        x_fade[15:20, 8] = 0.70
        self.assertIsNone(_check_physical_shift_guardrail(x_fade, valid, pred_idx=15, pivot=20))

    def test_joint_overlap_split_clamping_avoids_saturation_noise(self) -> None:
        # Both sides saturated > 0.99 across [10, 20): clamping treats them as equal (cut stays at lo=10)
        left_p = {f: 0.9999 for f in range(10, 20)}
        right_p = {f: 0.9990 for f in range(10, 20)}
        self.assertEqual(_joint_overlap_split(left_p, right_p, 10, 20), 10)
        # Clear handover at frame 15
        left_h = {f: (0.95 if f < 15 else 0.05) for f in range(10, 20)}
        right_h = {f: (0.05 if f < 15 else 0.95) for f in range(10, 20)}
        self.assertEqual(_joint_overlap_split(left_h, right_h, 10, 20), 15)

    def test_motion_mae_uint8_algebraic_exact_parity_and_cache(self) -> None:
        rng = np.random.default_rng(123)
        h, w = 64, 128
        frames = {(0, f): rng.integers(0, 256, (h, w, 3), dtype=np.uint8) for f in range(5)}
        rects = ((20, 16, 100, 48),)

        class _Reader:
            def __init__(self) -> None:
                self.calls = 0

            def read(self, indices: set[int], zones: set[int]) -> dict[tuple[int, int], np.ndarray]:
                self.calls += 1
                return {(z, f): frames[(z, f)] for z in zones for f in indices if (z, f) in frames}

        reader = _Reader()
        zcache: dict[tuple[int, int, int], float] = {}
        got = compute_frame_motion_mae(reader, 0, [0, 1, 2, 3, 4], rects, images=dict(frames), zone_diff_cache=zcache)
        self.assertEqual(reader.calls, 0)  # reused supplied images without calling reader.read
        self.assertEqual(len(zcache), 4)

        # Reference float32 bg_mask calculation
        bg_mask = np.ones((h, w), dtype=bool)
        bg_mask[16:48, 20:100] = False
        for i in range(1, 5):
            a = frames[(0, i)].astype(np.float32)
            b = frames[(0, i - 1)].astype(np.float32)
            exp_roi = float(np.mean(np.abs(a[16:48, 20:100] - b[16:48, 20:100])) / 255.0)
            exp_bg = float(np.mean(np.abs(a[bg_mask] - b[bg_mask])) / 255.0)
            self.assertAlmostEqual(got[i][0], exp_roi, places=6)
            self.assertAlmostEqual(got[i - 1][1], exp_roi, places=6)
            self.assertAlmostEqual(got[i][2], exp_bg, places=6)


if __name__ == '__main__':
    unittest.main()
