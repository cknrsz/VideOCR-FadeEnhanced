"""Unit tests for the 5 v2 optimizations:
1. Same-text high-overlap fade-box fallback merge
2. Japanese small/large kana variant folding (len >= 4)
3. Hard-cut exterior cliff protection against flat exterior sub-plateaus
4. Unified risk radar + short residual warning -> ASS Effect column & ml_endpoints.jsonl (shadow == off)
5. Frontend OCR safe speed defaults (tight_ssim_threshold=80, ssim_threshold=90, frames_to_skip=1, mae=2.5)
"""
from __future__ import annotations

import hashlib
import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'CLI'))
sys.path.insert(0, str(ROOT / 'tests'))

from videocr import temporal_refinement as tr
from videocr.ass_export import (
    REVIEW_EFFECT_BOTH,
    REVIEW_EFFECT_CLOSE,
    REVIEW_EFFECT_OPEN,
    REVIEW_EFFECT_SHORT,
    REVIEW_EFFECT_TEXT,
    format_review_effect,
    render_ass,
)
from videocr.diagnostics import DiagnosticLogger
from videocr.frame_change import (
    DEFAULT_MAE_THRESHOLD,
    DEFAULT_SSIM_THRESHOLD,
    DEFAULT_TIGHT_BOX_SSIM_THRESHOLD,
)
from videocr.ml_boundary import MLBoundaryRefiner, NumpyDilatedTCN
from videocr.models import PredictedSubtitle
from videocr.observations import ZoneObservations


def _make_edge(
    orig: tuple[int, int],
    opening: bool,
    boundary: int,
    rect: tuple[int, int, int, int],
    *,
    bg_count: int = 4,
    reason: str = 'visible_strokes_then_background',
    uncertain: bool = False,
    has_template: bool = True,
) -> tr.Edge:
    base = orig[0] if opening else orig[1] - 1
    anchor = tr.Anchor(base, (rect,), (base,), (base,))
    edge = tr.Edge(orig, 0, opening, base, anchor, max(0, base - 15), base + 15, (), ())
    edge.boundary = boundary
    edge.reason = reason
    edge.uncertain = uncertain
    edge.template = SimpleNamespace(background_count=bg_count) if has_template else None
    return edge


def _make_track(
    text: str,
    orig: tuple[int, int],
    start: int,
    end: int,
    rect: tuple[int, int, int, int],
    *,
    verified: bool = True,
    open_bg: int = 4,
    close_bg: int = 4,
    open_reason: str = 'visible_strokes_then_background',
    close_reason: str = 'visible_strokes_then_background',
    open_template: bool = True,
    close_template: bool = True,
    open_uncertain: bool = False,
    close_uncertain: bool = False,
) -> tr.Track:
    frame = SimpleNamespace(start_index=orig[0], end_index=orig[1] - 1, text=text, confidence=0.95, lines=[])
    sub = PredictedSubtitle([frame], 0, 80, 'japan', None)
    sub.text = text
    t = tr.Track(sub, orig, start, end, text, verified=verified)
    t.opening = _make_edge(
        orig, True, start, rect,
        bg_count=open_bg, reason=open_reason, uncertain=open_uncertain, has_template=open_template,
    )
    t.closing = _make_edge(
        orig, False, end, rect,
        bg_count=close_bg, reason=close_reason, uncertain=close_uncertain, has_template=close_template,
    )
    return t


class V2RefinementAndRadarTests(unittest.TestCase):

    # --- Item 1: Same-text high-overlap fade-box fallback merge ---
    def test_same_text_shrunk_fade_box_high_overlap_merges_and_upgrades_opening(self) -> None:
        # Mirrors 05f #64-65: identical text, shrunk fade-in box (height_ratio=0.65, width_diff=286px),
        # post-scan ranges overlap 100% on the shorter track.
        zone = ZoneObservations()
        small_rect = (340, 22, 690, 52)   # 350x30
        full_rect = (200, 14, 836, 60)    # 636x46 -> height_ratio=0.652, v_center_diff=0, width_diff=286
        t1 = _make_track('大妖精さんのことで怒ってるんでしょ?', (10202, 10216), 10197, 10261, small_rect)
        t2 = _make_track('大妖精さんのことで怒ってるんでしょ?', (10217, 10293), 10197, 10295, full_rect)

        self.assertFalse(tr._looks_alike((small_rect,), (full_rect,)))
        merged = tr._coalesce_tracks([t1, t2], zone, 0.75, False, False)
        self.assertEqual(len(merged), 1)
        self.assertEqual((merged[0].start, merged[0].end), (10197, 10295))
        # Should upgrade opening anchor to the wider full box
        self.assertEqual(merged[0].opening.anchor.rects, (full_rect,))

    def test_same_text_short_raw_fragments_full_overlap_merges(self) -> None:
        # Mirrors 05f #91-92: two 1-2 frame raw hits that both scan to cover the full cue.
        zone = ZoneObservations()
        r1 = (540, 20, 680, 47)   # 140x27
        r2 = (510, 12, 716, 55)   # 206x43 -> height_ratio=0.628
        t1 = _make_track('ぱーっか', (13621, 13623), 13620, 13668, r1)
        t2 = _make_track('ぱーっか', (13663, 13664), 13620, 13670, r2)
        merged = tr._coalesce_tracks([t1, t2], zone, 0.75, False, False)
        self.assertEqual(len(merged), 1)
        self.assertEqual((merged[0].start, merged[0].end), (13620, 13670))

    def test_same_text_fallback_protects_real_gap_and_distinct_positions(self) -> None:
        zone = ZoneObservations()
        # 1. Real blank gap (no overlap, no mutual bridge)
        r1 = (340, 22, 690, 52)
        r2 = (200, 14, 836, 60)
        g1 = _make_track('同じ台詞です', (100, 140), 98, 142, r1)
        g2 = _make_track('同じ台詞です', (160, 200), 158, 202, r2)
        res_gap = tr._coalesce_tracks([g1, g2], zone, 0.75, False, False)
        self.assertEqual(len(res_gap), 2)

        # 2. Different horizontal speaker positions (non-overlapping X) even if temporally overlapping
        left_box = (40, 20, 240, 60)
        right_box = (800, 20, 1000, 60)
        p1 = _make_track('同じ台詞です', (100, 140), 98, 180, left_box)
        p2 = _make_track('同じ台詞です', (141, 180), 98, 182, right_box)
        res_pos = tr._coalesce_tracks([p1, p2], zone, 0.75, False, False)
        self.assertEqual(len(res_pos), 2)

        # 3. Different vertical band (top vs bottom of zone)
        top_box = (200, 4, 600, 34)
        bot_box = (200, 56, 600, 86)
        v1 = _make_track('同じ台詞です', (100, 140), 98, 180, top_box)
        v2 = _make_track('同じ台詞です', (141, 180), 98, 182, bot_box)
        res_vert = tr._coalesce_tracks([v1, v2], zone, 0.75, False, False)
        self.assertEqual(len(res_vert), 2)

    # --- Item 2: Japanese small/large kana variant folding ---
    def test_kana_small_large_folding_respects_length_threshold(self) -> None:
        # >= 4 chars: folds small kana (mirrors 05f #20-23)
        a = 'ひとっひとっひとを〜。人間を〜さらえぇ〜'
        b = 'ひとつひとつひとを〜。人間を〜さらえぇ〜'
        c = 'ひとっひとつひとを〜。人間を〜さらええ〜'
        self.assertEqual(tr._visual_identity(a), tr._visual_identity(b))
        self.assertEqual(tr._visual_identity(b), tr._visual_identity(c))
        # Katakana small variants also fold for >= 4 chars
        self.assertEqual(tr._visual_identity('ファッション'), tr._visual_identity('フアツシヨン'))

        # < 4 chars: MUST NOT fold (protects short interjections / hard cuts)
        self.assertNotEqual(tr._visual_identity('あっ'), tr._visual_identity('あつ'))
        self.assertNotEqual(tr._visual_identity('きゃ'), tr._visual_identity('きや'))
        self.assertNotEqual(tr._visual_identity('ッ'), tr._visual_identity('ツ'))

        # Non-kana single-char switches stay distinct
        self.assertNotEqual(tr._visual_identity('HELLOWORLD'), tr._visual_identity('HELLOWORLA'))

    def test_kana_jitter_chain_merges_in_coalesce(self) -> None:
        zone = ZoneObservations()
        rect = (150, 20, 1100, 65)
        t1 = _make_track('ひとっひとっひとを〜。人間を〜さらえぇ〜', (3088, 3094), 3085, 3100, rect)
        t2 = _make_track('ひとつひとつひとを〜。人間を〜さらえぇ〜', (3095, 3104), 3092, 3110, rect)
        t3 = _make_track('ひとっひとつひとを〜。人間を〜さらえぇ〜', (3105, 3244), 3102, 3255, rect)
        t4 = _make_track('ひとつひとつひとを〜。人間を〜さらえぇ〜', (3252, 3271), 3248, 3275, rect)
        merged = tr._coalesce_tracks([t1, t2, t3, t4], zone, 0.75, False, False)
        self.assertEqual(len(merged), 1)
        self.assertEqual((merged[0].start, merged[0].end), (3085, 3275))

    # --- Item 3: Hard-cut exterior cliff protection ---
    def test_hard_cut_exterior_cliff_stops_flat_subplateau_without_hurting_fades_or_late_ocr(self) -> None:
        stamps = [i * 33.333 for i in range(25)]

        # 1. Hard-cut opening with 7-frame flat sub-plateau (0.579) ending in 0.0 -> must stop at orig=12
        edge_hc = tr.Edge((12, 20), 0, True, 12, tr.Anchor(12, (), (), ()), 0, 20, (), ())
        edge_hc.template = SimpleNamespace(background_count=5)
        edge_hc.visual_only = True
        edge_hc.responses = {}
        for i in range(20):
            if i >= 12:
                edge_hc.responses[i] = SimpleNamespace(level=2, value=1.0, support=1.0)
            elif i >= 5:
                edge_hc.responses[i] = SimpleNamespace(level=2, value=0.579, support=1.0)
            else:
                edge_hc.responses[i] = SimpleNamespace(level=0, value=0.0, support=0.0)
        tr._scan(edge_hc, stamps, 900.0)
        self.assertEqual(edge_hc.boundary, 12)
        self.assertEqual(edge_hc.reason, 'hard_cut_exterior_cliff')

        # 2. Hard-cut with 3-frame flat sub-plateau (0.665) ending in 0.0 -> must stop at orig=12
        edge_hc3 = tr.Edge((12, 20), 0, True, 12, tr.Anchor(12, (), (), ()), 0, 20, (), ())
        edge_hc3.template = SimpleNamespace(background_count=6)
        edge_hc3.responses = {}
        for i in range(20):
            if i >= 12:
                edge_hc3.responses[i] = SimpleNamespace(level=2, value=1.0, support=1.0)
            elif i >= 9:
                edge_hc3.responses[i] = SimpleNamespace(level=2, value=0.665, support=1.0)
            else:
                edge_hc3.responses[i] = SimpleNamespace(level=0, value=0.0, support=0.0)
        tr._scan(edge_hc3, stamps, 900.0)
        self.assertEqual(edge_hc3.boundary, 12)
        self.assertEqual(edge_hc3.reason, 'hard_cut_exterior_cliff')

        # 3. Genuine OCR late detection (full plateau 0.994 outside orig) -> MUST recover to frame 8
        edge_late = tr.Edge((12, 20), 0, True, 12, tr.Anchor(12, (), (), ()), 0, 20, (), ())
        edge_late.template = SimpleNamespace(background_count=6)
        edge_late.responses = {}
        for i in range(20):
            if i >= 12:
                edge_late.responses[i] = SimpleNamespace(level=2, value=0.997, support=1.0)
            elif i >= 8:
                edge_late.responses[i] = SimpleNamespace(level=2, value=0.994, support=1.0)
            else:
                edge_late.responses[i] = SimpleNamespace(level=0, value=0.0, support=0.0)
        tr._scan(edge_late, stamps, 900.0)
        self.assertEqual(edge_late.boundary, 8)
        self.assertNotEqual(edge_late.reason, 'hard_cut_exterior_cliff')

        # 4. Genuine monotonic fade-in -> MUST recover full fade to frame 8
        edge_fade = tr.Edge((12, 20), 0, True, 12, tr.Anchor(12, (), (), ()), 0, 20, (), ())
        edge_fade.template = SimpleNamespace(background_count=6)
        fade_vals = {12: 0.92, 11: 0.72, 10: 0.52, 9: 0.32, 8: 0.14}
        edge_fade.responses = {}
        for i in range(20):
            if i > 12:
                edge_fade.responses[i] = SimpleNamespace(level=2, value=1.0, support=1.0)
            elif i in fade_vals:
                edge_fade.responses[i] = SimpleNamespace(level=2, value=fade_vals[i], support=1.0)
            else:
                edge_fade.responses[i] = SimpleNamespace(level=0, value=0.0, support=0.0)
        tr._scan(edge_fade, stamps, 900.0)
        self.assertEqual(edge_fade.boundary, 8)

        # 5. Stepped 10fps fade (1.0 -> 0.67*3 -> 0.33*3 -> 0.0) -> MUST NOT stop at 12
        edge_step = tr.Edge((12, 20), 0, True, 12, tr.Anchor(12, (), (), ()), 0, 20, (), ())
        edge_step.template = SimpleNamespace(background_count=6)
        edge_step.responses = {}
        for i in range(20):
            if i >= 12:
                edge_step.responses[i] = SimpleNamespace(level=2, value=1.0, support=1.0)
            elif i >= 9:
                edge_step.responses[i] = SimpleNamespace(level=2, value=0.67, support=1.0)
            elif i >= 6:
                edge_step.responses[i] = SimpleNamespace(level=2, value=0.33, support=1.0)
            else:
                edge_step.responses[i] = SimpleNamespace(level=0, value=0.0, support=0.0)
        tr._scan(edge_step, stamps, 900.0)
        self.assertEqual(edge_step.boundary, 6)

    # --- Item 4: Risk radar + short residual warning -> ASS Effect & ml_endpoints.jsonl ---
    def test_risk_radar_flags_short_residual_and_high_risk_cues_in_ass_effect(self) -> None:
        rect = (100, 20, 400, 60)
        # Clean cue: should NOT be flagged
        clean_t = _make_track('通常のセリフ', (100, 160), 98, 162, rect)
        flag_c, reasons_c, _ = tr._assess_track_review_risk(clean_t, 2133.0, 1000)
        self.assertFalse(flag_c)
        self.assertEqual(reasons_c, ())

        # Short residual fragment (mirrors 05f #25 'はー', 1 frame, insufficient_stroke_evidence)
        short_t = _make_track(
            'はー', (352, 353), 352, 353, rect,
            close_bg=0, close_reason='insufficient_stroke_evidence', close_template=False,
        )
        flag_s, reasons_s, _ = tr._assess_track_review_risk(short_t, 33.3, 1000)
        self.assertTrue(flag_s)
        self.assertIn('short_residual_fragment', reasons_s)

        # Rule stationary_partial_support with shift >= 5f and non-background rejected frame
        sps_t = _make_track(
            '硬切過拡', (200, 260), 193, 260, rect,
            open_reason='stationary_partial_support',
        )
        sps_t.opening.rejected = 192
        sps_t.opening.responses[192] = SimpleNamespace(level=1, value=0.25, support=0.55)
        flag_p, reasons_p, _ = tr._assess_track_review_risk(sps_t, 2233.0, 1000)
        self.assertTrue(flag_p)
        self.assertIn('open:stationary_partial_shift', reasons_p)

        # Active ML guardrail veto triggers flag; absent in shadow/off
        ml_t = _make_track('ML否決ケース', (400, 460), 400, 460, rect)
        self.assertFalse(tr._assess_track_review_risk(ml_t, 2000.0, 1000)[0])
        setattr(ml_t, 'ml_endpoint_records', {
            'open': {
                'applied': False,
                'fallback_reason': 'strong_stroke_shrink_veto',
                'rule_boundary': 400,
                'final_boundary': 400,
                'ml_raw_boundary': 415,
                'ml_risk_score': 0.50,
                'ml_shift_llr': 8.2,
            }
        })
        flag_m, reasons_m, _ = tr._assess_track_review_risk(ml_t, 2000.0, 1000)
        self.assertTrue(flag_m)
        self.assertTrue(any('ml_guardrail_veto' in r for r in reasons_m))

        # Close-only and both-side risk tracks
        close_t = _make_track('出场过扩', (500, 560), 500, 570, rect, close_reason='stationary_partial_support')
        close_t.closing.rejected = 570
        close_t.closing.responses[570] = SimpleNamespace(level=1, value=0.25, support=0.55)
        flag_cl, reasons_cl, _ = tr._assess_track_review_risk(close_t, 2333.0, 1000)
        self.assertTrue(flag_cl)
        self.assertIn('close:stationary_partial_shift', reasons_cl)

        both_t = _make_track(
            '双端异常', (600, 660), 590, 670, rect,
            open_reason='stationary_partial_support', close_reason='stationary_partial_support',
        )
        both_t.opening.rejected = 589
        both_t.opening.responses[589] = SimpleNamespace(level=1, value=0.25, support=0.55)
        both_t.closing.rejected = 670
        both_t.closing.responses[670] = SimpleNamespace(level=1, value=0.25, support=0.55)
        flag_b, reasons_b, _ = tr._assess_track_review_risk(both_t, 2667.0, 1000)
        self.assertTrue(flag_b)
        self.assertIn('open:stationary_partial_shift', reasons_b)
        self.assertIn('close:stationary_partial_shift', reasons_b)

        fallback_t = _make_track('兜底标红', (700, 740), 700, 740, rect)
        fallback_t.subtitle.review_flag = True
        fallback_t.subtitle.review_reasons = ()
        self.assertEqual(format_review_effect(fallback_t.subtitle), REVIEW_EFFECT_TEXT)

        # Render ASS and verify Effect column distinguishes short/open/close/both/fallback
        clean_t.subtitle.review_flag = flag_c
        short_t.subtitle.review_flag = flag_s
        short_t.subtitle.review_reasons = reasons_s
        sps_t.subtitle.review_flag = flag_p
        sps_t.subtitle.review_reasons = reasons_p
        close_t.subtitle.review_flag = flag_cl
        close_t.subtitle.review_reasons = reasons_cl
        both_t.subtitle.review_flag = flag_b
        both_t.subtitle.review_reasons = reasons_b
        times = {
            id(clean_t.subtitle): (1000.0, 3000.0),
            id(short_t.subtitle): (5000.0, 5040.0),
            id(sps_t.subtitle): (6000.0, 8000.0),
            id(close_t.subtitle): (9000.0, 11000.0),
            id(both_t.subtitle): (12000.0, 14000.0),
            id(fallback_t.subtitle): (15000.0, 16000.0),
        }
        diag_recs: list[dict] = []
        ass_str = render_ass(
            [
                clean_t.subtitle,
                short_t.subtitle,
                sps_t.subtitle,
                close_t.subtitle,
                both_t.subtitle,
                fallback_t.subtitle,
            ],
            lambda s: times[id(s)],
            1280, 720, [{'midpoint_y': 660}], [None], False,
            diag_records=diag_recs,
        )
        dialogues = [l for l in ass_str.splitlines() if l.startswith('Dialogue:')]
        self.assertEqual(len(dialogues), 6)
        expected_effects = [
            '',
            REVIEW_EFFECT_SHORT,
            REVIEW_EFFECT_OPEN,
            REVIEW_EFFECT_CLOSE,
            REVIEW_EFFECT_BOTH,
            REVIEW_EFFECT_TEXT,
        ]
        for idx, exp_eff in enumerate(expected_effects):
            self.assertEqual(dialogues[idx].split(',', 9)[8], exp_eff)
            self.assertEqual(diag_recs[idx]['effect'], exp_eff)
        self.assertTrue(diag_recs[1]['review_flagged'])

    def test_ml_shadow_writes_ml_endpoints_jsonl_without_mutating_track_or_ass_effect(self) -> None:
        from test_temporal_refinement import mock_recognition, subtitles, synthetic_clip

        model_path = ROOT / 'models' / 'boundary_tcn_v1.npz'
        self.assertTrue(model_path.is_file(), 'Frozen boundary_tcn_v1.npz must exist')

        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            clip = tmp_dir / 'shadow_check.mp4'
            box, = synthetic_clip(clip, [('HELLO', 63, 400, 650, 1600, 1850, 1.0)], closing_ms=2200)
            events = [
                (0, 550, 'HELLO', box, 0.96),
                (0, 1000, 'HELLO', box, 0.99),
                (0, 1500, 'HELLO', box, 0.98),
                (0, 1950, '', box, 0.0),
            ]
            v_off = mock_recognition(clip, events)
            ass_off = subtitles(v_off, animate=True, ass=True)

            v_shadow = mock_recognition(clip, events)
            diag = DiagnosticLogger('enhanced', tmp_dir / 'logs', managed_externally=False)
            v_shadow.diagnostics = diag
            v_shadow.boundary_model = 'shadow'
            v_shadow.boundary_model_path = str(model_path)
            ass_shadow = subtitles(v_shadow, animate=True, ass=True)
            diag.finalize(status='completed')

            # Byte-identical shadow == off
            self.assertEqual(
                hashlib.sha256(ass_off.encode('utf-8')).hexdigest(),
                hashlib.sha256(ass_shadow.encode('utf-8')).hexdigest(),
            )
            # ml_endpoints.jsonl was actually emitted and contains enriched fields
            ml_jsonl = diag.run_dir / 'ml_endpoints.jsonl'
            self.assertTrue(ml_jsonl.is_file())
            rows = [json.loads(line) for line in ml_jsonl.read_text(encoding='utf-8').splitlines() if line.strip()]
            self.assertGreaterEqual(len(rows), 2)
            self.assertEqual(rows[0]['mode'], 'shadow')
            self.assertIn('rule_reason', rows[0])
            self.assertIn('rule_shift_f', rows[0])
            self.assertIn('text', rows[0])

    # --- Item 5: Frontend OCR speed defaults & tight_ssim_threshold config ---
    def test_frontend_ocr_safe_speed_defaults(self) -> None:
        self.assertEqual(DEFAULT_SSIM_THRESHOLD, 90)
        self.assertEqual(DEFAULT_TIGHT_BOX_SSIM_THRESHOLD, 80)
        # Block MAE must remain conservative (2.5 - 3.5), not raised aggressively
        self.assertGreaterEqual(DEFAULT_MAE_THRESHOLD, 2.5)
        self.assertLessEqual(DEFAULT_MAE_THRESHOLD, 3.5)

        # Verify CLI parser defaults & explicit override forwarding
        import videocr_cli
        import inspect
        from videocr import api

        sig = inspect.signature(api.save_subtitles_to_file)
        self.assertEqual(sig.parameters['ssim_threshold'].default, 90)
        self.assertEqual(sig.parameters['tight_ssim_threshold'].default, 80)
        self.assertEqual(sig.parameters['frames_to_skip'].default, 1)
        self.assertEqual(sig.parameters['mae_threshold'].default, 2.5)

        # Verify GUI constants in VideOCR.py without launching GUI window
        gui_text = (ROOT / 'VideOCR.py').read_text(encoding='utf-8')
        self.assertIn('DEFAULT_SSIM_THRESHOLD = 90', gui_text)
        self.assertIn('DEFAULT_FRAMES_TO_SKIP = 1', gui_text)
        self.assertIn('DEFAULT_MAE_THRESHOLD = 2.5', gui_text)

        # Verify save_subtitles_to_file forwards explicit tight_ssim_threshold to Video.run_ocr
        with tempfile.TemporaryDirectory() as tmp:
            out_ass = Path(tmp) / 'out.ass'
            with (
                patch('videocr.api.utils.find_executable', return_value='ocr'),
                patch('videocr.api.utils.perform_hardware_check'),
                patch('videocr.api.utils.resolve_model_dirs', return_value=('', '', '')),
                patch('videocr.api.Video') as mock_video,
            ):
                mock_video.return_value.get_subtitles.return_value = '[Script Info]\n'
                api.save_subtitles_to_file('video.mp4', out_ass, tight_ssim_threshold=82, frames_to_skip=0)
            self.assertEqual(mock_video.return_value.run_ocr.call_args.kwargs['tight_ssim_threshold'], 82)
            # Explicit frames_to_skip=0 must be respected
            self.assertEqual(mock_video.return_value.run_ocr.call_args.args[11], 0)
            self.assertIsNotNone(videocr_cli)

    def test_ass_review_hints_optional_switch_and_enhanced_ml_logging_summary(self) -> None:
        from test_temporal_refinement import mock_recognition, subtitles, synthetic_clip
        from videocr.log_query import query_run

        model_path = ROOT / 'models' / 'boundary_tcn_v1.npz'
        expected_sha = hashlib.sha256(model_path.read_bytes()).hexdigest()

        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            clip = tmp_dir / 'ml_log_test.mp4'
            # Include a normal cue + a 1-frame short cue so review radar flags at least one cue
            a, b = synthetic_clip(
                clip,
                [
                    ('HELLO', 63, 300, 500, 1400, 1600, 1.0),
                    ('OH', 63, 1850, 1850, 1890, 1890, 1.0),
                ],
                closing_ms=2200,
            )
            events = [
                (0, 450, 'HELLO', a, 0.96),
                (0, 900, 'HELLO', a, 0.99),
                (0, 1450, 'HELLO', a, 0.98),
                (0, 1650, '', a, 0.0),
                (0, 1860, 'OH', b, 0.95),
                (0, 1920, '', b, 0.0),
            ]

            # 1. ass_review_hints=False -> Effect column stays empty even if a cue is flagged
            v_no_hints = mock_recognition(clip, events)
            v_no_hints.boundary_model = 'active'
            v_no_hints.boundary_model_path = str(model_path)
            ass_no_hints = v_no_hints.get_subtitles(
                80, 0.1, 'en', False, 0.0, [None, None],
                subtitle_format='ass', restore_fade_animation=True, ass_review_hints=False,
            )
            self.assertNotIn(REVIEW_EFFECT_TEXT, ass_no_hints)
            self.assertNotIn('待复核(', ass_no_hints)

            # 2. shadow == off remains byte-identical even with ass_review_hints=True
            v_off = mock_recognition(clip, events)
            ass_off = v_off.get_subtitles(
                80, 0.1, 'en', False, 0.0, [None, None],
                subtitle_format='ass', restore_fade_animation=True, ass_review_hints=True,
                boundary_model='off',
            )
            v_shadow = mock_recognition(clip, events)
            ass_shadow = v_shadow.get_subtitles(
                80, 0.1, 'en', False, 0.0, [None, None],
                subtitle_format='ass', restore_fade_animation=True, ass_review_hints=True,
                boundary_model='shadow', boundary_model_path=str(model_path),
            )
            self.assertEqual(
                hashlib.sha256(ass_off.encode('utf-8')).hexdigest(),
                hashlib.sha256(ass_shadow.encode('utf-8')).hexdigest(),
            )

            # 3. active + enhanced logging populates run_summary['ml_boundary'], ml_endpoints.jsonl, subtitles.jsonl & log_query
            v_act = mock_recognition(clip, events)
            diag = DiagnosticLogger('enhanced', tmp_dir / 'logs_active', managed_externally=False)
            v_act.diagnostics = diag
            ass_act = v_act.get_subtitles(
                80, 0.1, 'en', False, 0.0, [None, None],
                subtitle_format='ass', restore_fade_animation=True, ass_review_hints=True,
                boundary_model='active', boundary_model_path=str(model_path),
            )
            diag.finalize(status='completed')
            self.assertTrue(any(l.startswith('Dialogue:') for l in ass_act.splitlines()))

            summary = json.loads((diag.run_dir / 'run_summary.json').read_text(encoding='utf-8'))
            ml_sum = summary['ml_boundary']
            self.assertEqual(ml_sum['mode'], 'active')
            self.assertEqual(ml_sum['model_sha256'], expected_sha)
            self.assertGreaterEqual(ml_sum['endpoints_evaluated'], 2)
            self.assertIsInstance(ml_sum['fallback_counts'], dict)
            self.assertTrue(ml_sum['ass_review_hints_enabled'])
            self.assertEqual(ml_sum['total_exported_cues'], len(v_act.pred_subs))

            ml_rows = [
                json.loads(line)
                for line in (diag.run_dir / 'ml_endpoints.jsonl').read_text(encoding='utf-8').splitlines()
                if line.strip()
            ]
            self.assertGreaterEqual(len(ml_rows), 2)
            for r in ml_rows:
                for req_k in ('rule_boundary', 'ml_raw_boundary', 'final_boundary', 'ml_shift_llr', 'ml_risk_score', 'fallback_reason', 'review_flagged', 'review_reasons', 'ml_alpha_curve'):
                    self.assertIn(req_k, r)

            q = query_run(diag.run_dir, include_summary=True)
            self.assertIn('ml_endpoints', q)
            self.assertGreaterEqual(len(q['ml_endpoints']), 2)

    def test_cli_boundary_model_defaults_active_with_refine_and_respects_overrides(self) -> None:
        import videocr_cli

        with tempfile.TemporaryDirectory() as tmp:
            dummy_vid = Path(tmp) / 'v.mp4'
            dummy_vid.write_bytes(b'0')
            out_ass = Path(tmp) / 'out.ass'

            # 1. --refine_subtitle_tracks true without --boundary_model -> defaults to active
            with patch('videocr_cli.save_subtitles_to_file') as mock_save:
                with patch.object(sys, 'argv', ['videocr_cli.py', '--video_path', str(dummy_vid), '--output', str(out_ass), '--refine_subtitle_tracks', 'true', '--ass_review_hints', 'true']):
                    videocr_cli.main()
            self.assertEqual(mock_save.call_args.kwargs['boundary_model'], 'active')
            self.assertTrue(mock_save.call_args.kwargs['ass_review_hints'])

            # 2. Explicit --boundary_model off overrides default
            with patch('videocr_cli.save_subtitles_to_file') as mock_save:
                with patch.object(sys, 'argv', ['videocr_cli.py', '--video_path', str(dummy_vid), '--output', str(out_ass), '--refine_subtitle_tracks', 'true', '--boundary_model', 'off']):
                    videocr_cli.main()
            self.assertEqual(mock_save.call_args.kwargs['boundary_model'], 'off')
            self.assertFalse(mock_save.call_args.kwargs['ass_review_hints'])

            # 3. Without --refine_subtitle_tracks -> defaults to off
            with patch('videocr_cli.save_subtitles_to_file') as mock_save:
                with patch.object(sys, 'argv', ['videocr_cli.py', '--video_path', str(dummy_vid), '--output', str(out_ass)]):
                    videocr_cli.main()
            self.assertEqual(mock_save.call_args.kwargs['boundary_model'], 'off')

    def test_m1_radar_recognizes_all_current_ml_veto_and_fallback_reasons(self) -> None:
        from videocr.ml_boundary import ML_GUARDRAIL_VETO_REASONS

        rect = (100, 20, 400, 60)
        for veto_reason in (
            'blank_stroke_expand_veto',
            'flat_background_expand_veto',
            'hard_cut_cliff_expand_veto',
            'strong_stroke_shrink_veto',
            'high_risk_fallback',
            'non_positive_duration_fallback',
            'joint_overlap_revert_fallback',
        ):
            self.assertIn(veto_reason, ML_GUARDRAIL_VETO_REASONS)
            t = _make_track('ML否决同步', (400, 460), 400, 460, rect)
            setattr(t, 'ml_endpoint_records', {
                'open': {
                    'applied': False,
                    'fallback_reason': veto_reason,
                    'rule_boundary': 400,
                    'final_boundary': 400,
                    'ml_raw_boundary': 395 if 'expand' in veto_reason else 405,
                    'ml_risk_score': 0.40,
                    'ml_shift_llr': 6.0,
                }
            })
            flagged, reasons, _ = tr._assess_track_review_risk(t, 2000.0, 1000)
            self.assertTrue(flagged, f'{veto_reason} should trigger M1 when ml_div >= 3')
            self.assertIn(f'open:ml_guardrail_veto({veto_reason})', reasons)

            # Divergence < 3 frames must NOT trigger M1
            t.ml_endpoint_records['open']['ml_raw_boundary'] = 398 if 'expand' in veto_reason else 402
            flagged_small, reasons_small, _ = tr._assess_track_review_risk(t, 2000.0, 1000)
            self.assertFalse(flagged_small)
            self.assertEqual(reasons_small, ())

    def test_refine_zone_syncs_post_guardrail_fallback_reasons_to_records_tracks_and_logs(self) -> None:
        from videocr.ml_boundary import EndpointFeaturePacket, SEQ_CHANNELS

        def _make_packet(track: tr.Track, opening: bool, target_frame: int) -> EndpointFeaturePacket:
            seq_len = 30
            pivot = 15
            boundary_frame = track.start if opening else (track.end - 1)
            in_step = 1 if opening else -1
            frame_ids = np.array([boundary_frame + (pos - pivot) * in_step for pos in range(seq_len)], dtype=np.int32)
            pts_ms = frame_ids.astype(np.float64) * 33.333
            x_seq = np.zeros((seq_len, SEQ_CHANNELS), dtype=np.float32)
            x_seq[:, 0] = 1.0
            # Weak non-saturated values so _check_physical_shift_guardrail does not fire before step 1/2
            x_seq[:, 4] = 0.25
            x_seq[:, 5] = 0.20
            x_seq[:, 8] = 0.40
            x_meta = np.zeros(10, dtype=np.float32)
            x_meta[0] = 1.0 if opening else 0.0
            # Encode target frame into scenario_json so stub model shifts step exactly to target_frame
            return EndpointFeaturePacket(
                x_seq=x_seq,
                x_meta=x_meta,
                pivot=pivot,
                frame_ids=frame_ids,
                pts_ms=pts_ms,
                is_opening=opening,
                boundary_frame=boundary_frame,
                track_start=track.start,
                track_end=track.end,
                zone=0,
                scenario_json=json.dumps({'target_frame': target_frame}),
            )

        class _StubModel:
            temperature = 1.0

            def predict(self, x_seq, valid_mask, x_meta):
                raise AssertionError('Replaced per packet below')

        # 1. Single-track non_positive_duration_fallback: [10, 20) where open->17 and close->12
        rect = (100, 20, 400, 60)
        t_nonpos = _make_track('倒挂回退', (10, 20), 10, 20, rect)
        targets_nonpos = {(id(t_nonpos), True): 17, (id(t_nonpos), False): 12}

        def _fake_extract_nonpos(reader, stamps, total_frames, track, *, opening, **kwargs):
            return _make_packet(track, opening, targets_nonpos[(id(track), opening)])

        def _predict_from_packet(pkt: EndpointFeaturePacket):
            seq_len = pkt.x_seq.shape[0]
            target_f = json.loads(pkt.scenario_json)['target_frame']
            target_idx = int(np.where(pkt.frame_ids == target_f)[0][0])
            p_vis = np.full(seq_len, 0.005, dtype=np.float32)
            p_vis[target_idx:] = 0.995
            return p_vis, p_vis.copy()

        class _PacketDrivenStub:
            temperature = 1.0

            def __init__(self, targets):
                self._targets = targets

            def predict(self, x_seq, valid_mask, x_meta):
                # Predict based on opening flag and x_seq length; packet order matches refine_zone loop
                target_idx = self._targets.pop(0)
                seq_len = x_seq.shape[0]
                p_vis = np.full(seq_len, 0.005, dtype=np.float32)
                p_vis[target_idx:] = 0.995
                return p_vis, p_vis.copy()

        # Precompute target indices in exact loop order (open then close)
        pkt_open = _make_packet(t_nonpos, True, 17)
        pkt_close = _make_packet(t_nonpos, False, 12)
        idx_open = int(np.where(pkt_open.frame_ids == 17)[0][0])
        idx_close = int(np.where(pkt_close.frame_ids == 12)[0][0])

        with tempfile.TemporaryDirectory() as tmp:
            diag = DiagnosticLogger('basic', Path(tmp) / 'logs1', managed_externally=False)
            refiner = MLBoundaryRefiner(mode='active', model=_PacketDrivenStub([idx_open, idx_close]), min_shift_llr=3.0)
            stamps = [i * 33.333 for i in range(40)]
            with patch('videocr.visibility.extract_endpoint_sequence', side_effect=_fake_extract_nonpos):
                records = refiner.refine_zone(None, stamps, 40, [t_nonpos], diag_logger=diag)
            diag.finalize(status='completed')

            self.assertEqual((t_nonpos.start, t_nonpos.end), (10, 20))
            self.assertEqual([r['fallback_reason'] for r in records], [
                'non_positive_duration_fallback',
                'non_positive_duration_fallback',
            ])
            self.assertEqual(t_nonpos.ml_endpoint_records['open']['fallback_reason'], 'non_positive_duration_fallback')
            self.assertEqual(t_nonpos.ml_endpoint_records['close']['fallback_reason'], 'non_positive_duration_fallback')

            ml_rows = [
                json.loads(line)
                for line in (diag.run_dir / 'ml_endpoints.jsonl').read_text(encoding='utf-8').splitlines()
                if line.strip()
            ]
            self.assertEqual([r['fallback_reason'] for r in ml_rows], [
                'non_positive_duration_fallback',
                'non_positive_duration_fallback',
            ])
            flagged, reasons, _ = tr._assess_track_review_risk(t_nonpos, 333.3, 40)
            self.assertTrue(flagged)
            self.assertIn('open:ml_guardrail_veto(non_positive_duration_fallback)', reasons)
            self.assertIn('close:ml_guardrail_veto(non_positive_duration_fallback)', reasons)

        # 2. Joint overlap split abnormal revert (lo_cut > hi_cut) -> joint_overlap_revert_fallback
        t_left = _make_track('左句', (10, 15), 10, 15, rect)
        t_right = _make_track('右句', (15, 18), 15, 18, rect)
        # Left: open=10 (stay), close=18 (expand +4 -> le=19)
        # Right: open=12 (expand -3 -> rs=12), close=13 (shrink -4 -> re=14)
        # With orig_le=15 <= orig_rs=15 and le>=orig_le: lo_cut=15, hi_cut=min(re-1=13, 15)=13 -> lo_cut > hi_cut!
        targets_joint = {
            (id(t_left), True): 10,
            (id(t_left), False): 18,
            (id(t_right), True): 12,
            (id(t_right), False): 13,
        }
        pred_indices = []
        for trk, is_open in ((t_left, True), (t_left, False), (t_right, True), (t_right, False)):
            pkt = _make_packet(trk, is_open, targets_joint[(id(trk), is_open)])
            pred_indices.append(int(np.where(pkt.frame_ids == targets_joint[(id(trk), is_open)])[0][0]))

        def _fake_extract_joint(reader, stamps, total_frames, track, *, opening, **kwargs):
            return _make_packet(track, opening, targets_joint[(id(track), opening)])

        with tempfile.TemporaryDirectory() as tmp:
            diag2 = DiagnosticLogger('basic', Path(tmp) / 'logs2', managed_externally=False)
            refiner2 = MLBoundaryRefiner(mode='active', model=_PacketDrivenStub(pred_indices), min_shift_llr=3.0)
            stamps = [i * 33.333 for i in range(40)]
            with patch('videocr.visibility.extract_endpoint_sequence', side_effect=_fake_extract_joint):
                records2 = refiner2.refine_zone(None, stamps, 40, [t_left, t_right], diag_logger=diag2)
            diag2.finalize(status='completed')

            self.assertEqual((t_left.start, t_left.end), (10, 15))
            self.assertEqual((t_right.start, t_right.end), (15, 18))
            # Left open stayed at rule (fallback=None); left close, right open, right close reverted
            self.assertIsNone(t_left.ml_endpoint_records['open']['fallback_reason'])
            self.assertEqual(t_left.ml_endpoint_records['close']['fallback_reason'], 'joint_overlap_revert_fallback')
            self.assertEqual(t_right.ml_endpoint_records['open']['fallback_reason'], 'joint_overlap_revert_fallback')
            self.assertEqual(t_right.ml_endpoint_records['close']['fallback_reason'], 'joint_overlap_revert_fallback')
            self.assertEqual([r['fallback_reason'] for r in records2], [
                None,
                'joint_overlap_revert_fallback',
                'joint_overlap_revert_fallback',
                'joint_overlap_revert_fallback',
            ])
            ml_rows2 = [
                json.loads(line)
                for line in (diag2.run_dir / 'ml_endpoints.jsonl').read_text(encoding='utf-8').splitlines()
                if line.strip()
            ]
            self.assertEqual([r['fallback_reason'] for r in ml_rows2], [
                None,
                'joint_overlap_revert_fallback',
                'joint_overlap_revert_fallback',
                'joint_overlap_revert_fallback',
            ])
            flagged_l, reasons_l, _ = tr._assess_track_review_risk(t_left, 166.7, 40)
            self.assertTrue(flagged_l)
            self.assertIn('close:ml_guardrail_veto(joint_overlap_revert_fallback)', reasons_l)


if __name__ == '__main__':
    unittest.main()
