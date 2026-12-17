"""Unit tests for Step 1 ML feature extraction, dynamic ms windowing, CSR shards, and pure-NumPy TCN."""
from __future__ import annotations

import math
import sys
import tempfile
import unittest
from pathlib import Path
from typing import Any

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'CLI'))

from videocr.diagnostics import DiagnosticLogger
from videocr.ml_boundary import (
    MAX_SEQ_LEN,
    META_DIM,
    META_FIELD_NAMES,
    PATCH_FRAMES,
    PATCH_HEIGHT,
    PATCH_WIDTH,
    REQUIRED_CSR_KEYS,
    SCHEMA_VERSION,
    SEQ_CHANNEL_NAMES,
    SEQ_CHANNELS,
    EndpointFeaturePacket,
    MLBoundaryRefiner,
    NumpyDilatedTCN,
    compute_endpoint_risk,
    decode_optimal_step,
    load_csr_shard,
    save_csr_shard,
    unpack_csr_shard,
)
from videocr.models import PredictedFrames, PredictedSubtitle
from videocr.stroke_template import Rect, StrokeResponse, build_template
from videocr.temporal_refinement import Anchor, Edge, Track
from videocr.visibility import compute_frame_motion_mae, extract_endpoint_sequence


class _MockReader:
    """In-memory frame reader implementing WindowFrames.read(...) for deterministic tests."""

    def __init__(self, frames: dict[tuple[int, int], np.ndarray], width: int, height: int) -> None:
        self._frames = frames
        self.zones = [{'w': width, 'h': height}]

    def read(self, indices: set[int], zones: set[int]) -> dict[tuple[int, int], np.ndarray]:
        out: dict[tuple[int, int], np.ndarray] = {}
        for z in zones:
            for f in indices:
                im = self._frames.get((z, f))
                if im is not None:
                    out[(z, f)] = im
        return out


def _render_bg(h: int, w: int, shift: int = 0) -> np.ndarray:
    """Render a gentle smooth background image (uint8 RGB)."""
    yy, xx = np.mgrid[0:h, 0:w]
    r = np.clip(28 + (xx + shift) * 0.08, 0, 255)
    g = np.clip(32 + yy * 0.12, 0, 255)
    b = np.clip(40 + ((xx - shift) * 0.05), 0, 255)
    return np.stack([r, g, b], axis=-1).astype(np.uint8)


def _render_glyph_layer(h: int, w: int, rects: tuple[Rect, ...], *, pattern: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """Build synthetic high-contrast stroke mask & RGB color inside rects (mimicking crisp glyphs)."""
    mask = np.zeros((h, w), dtype=np.float32)
    for line_idx, (x0, y0, x1, y1) in enumerate(rects):
        # Create crisp vertical + horizontal bar strokes inside the text box
        step_x = 12 if pattern == 0 else 15
        offset_x = (line_idx * 5 + pattern * 3) % step_x
        for x in range(x0 + 4 + offset_x, x1 - 4, step_x):
            mask[y0 + 3:y1 - 3, x:min(x + 3, x1 - 2)] = 1.0
        mid_y = (y0 + y1) // 2
        if pattern == 0:
            mask[mid_y - 1:mid_y + 2, x0 + 4:x1 - 4] = 1.0
            mask[y0 + 3:y0 + 5, x0 + 6:x1 - 6] = 1.0
        else:
            mask[y0 + 4:y0 + 7, x0 + 4:x1 - 4] = 1.0
            mask[y1 - 7:y1 - 4, x0 + 4:x1 - 4] = 1.0
    color = np.full((h, w, 3), 245.0, dtype=np.float32)
    return mask, color


def _composite(bg: np.ndarray, mask: np.ndarray, color: np.ndarray, alpha: float) -> np.ndarray:
    a = np.clip(float(alpha), 0.0, 1.0) * mask[:, :, None]
    out = bg.astype(np.float32) * (1.0 - a) + color * a
    return np.clip(np.rint(out), 0.0, 255.0).astype(np.uint8)


def _make_subtitle(start: int, end_excl: int, text: str, rect: Rect, zone: int = 0) -> PredictedSubtitle:
    x0, y0, x1, y1 = rect
    box = [[x0, y0], [x1, y0], [x1, y1], [x0, y1]]
    frames = [
        PredictedFrames('paddleocr', i, [[(box, (text, 0.96))]], 0.75, zone, 'japan', False)
        for i in range(start, end_excl)
    ]
    sub = PredictedSubtitle(frames=frames, zone_index=zone, sim_threshold=80, lang='japan', language_model=None)
    sub.finalize_text(False)
    return sub


def _build_synthetic_track(
    frames: dict[tuple[int, int], np.ndarray],
    rects: tuple[Rect, ...],
    start: int,
    end_excl: int,
    *,
    orig_range: tuple[int, int] | None = None,
    source_frame: int | None = None,
    near_frames: tuple[int, ...] | None = None,
    outer_open: tuple[int, ...] | None = None,
    outer_close: tuple[int, ...] | None = None,
    text: str = 'テスト字幕',
    zone: int = 0,
) -> Track:
    orig = orig_range or (start, end_excl)
    sub = _make_subtitle(orig[0], orig[1], text, rects[0], zone=zone)
    track = Track(subtitle=sub, original=orig, start=start, end=end_excl, baseline_text=text, verified=True)

    src_f = source_frame if source_frame is not None else (start + end_excl) // 2
    near = near_frames if near_frames is not None else tuple(
        f for f in (src_f - 2, src_f - 1, src_f + 1, src_f + 2) if (zone, f) in frames
    )
    ext_o = outer_open if outer_open is not None else tuple(
        f for f in range(max(0, start - 10), max(0, start - 2)) if (zone, f) in frames
    )
    ext_c = outer_close if outer_close is not None else tuple(
        f for f in range(end_excl + 2, end_excl + 10) if (zone, f) in frames
    )

    anchor = Anchor(source=src_f, rects=rects, sources=(src_f,), members=(src_f,))
    tpl_open = build_template(
        frames[(zone, src_f)],
        [frames[(zone, f)] for f in near],
        [frames[(zone, f)] for f in ext_o],
        rects,
    )
    tpl_close = build_template(
        frames[(zone, src_f)],
        [frames[(zone, f)] for f in near],
        [frames[(zone, f)] for f in ext_c],
        rects,
    )
    assert tpl_open is not None and tpl_close is not None, 'Synthetic stroke template build failed'

    edge_open = Edge(
        original=orig, zone=zone, opening=True, base=start, anchor=anchor,
        lo=max(0, start - 10), hi=min(end_excl, start + 10), near=near, outer=ext_o,
        template=tpl_open, boundary=start,
    )
    edge_close = Edge(
        original=orig, zone=zone, opening=False, base=end_excl - 1, anchor=anchor,
        lo=max(start, end_excl - 10), hi=end_excl + 10, near=near, outer=ext_c,
        template=tpl_close, boundary=end_excl,
    )
    # Seed a few responses only to confirm extract_endpoint_sequence does not mutate edge.responses.
    edge_open.responses[src_f] = tpl_open.response(*tpl_open.project(frames[(zone, src_f)]))
    edge_close.responses[src_f] = tpl_close.response(*tpl_close.project(frames[(zone, src_f)]))
    track.opening = edge_open
    track.closing = edge_close
    return track


class TestStrokeTemplateExtensions(unittest.TestCase):
    def test_stroke_response_backward_compatible_construction(self) -> None:
        blocks = np.asarray([0.2, 0.4, 0.6, 0.8], dtype=np.float32)
        r8 = StrokeResponse(0.5, blocks, 0.75, 0.02, 0.01, 0.10, 0.03, 2)
        self.assertEqual(r8.offset, (0, 0))
        self.assertEqual(r8.block_p25, 0.0)
        self.assertEqual(r8.block_p75, 0.0)
        self.assertEqual(r8.block_iqr, 0.0)
        self.assertEqual(r8.block_std, 0.0)
        self.assertEqual(r8.block_min, 0.0)

        r9 = StrokeResponse(0.5, blocks, 0.75, 0.02, 0.01, 0.10, 0.03, 2, (1, -1))
        self.assertEqual(r9.offset, (1, -1))
        self.assertEqual(r9.block_iqr, 0.0)

    def test_response_block_distribution_and_quality_summary(self) -> None:
        h, w = 120, 320
        rects_1: tuple[Rect, ...] = ((30, 50, 280, 90),)
        bg = _render_bg(h, w)
        mask, color = _render_glyph_layer(h, w, rects_1)
        clear_im = _composite(bg, mask, color, 1.0)
        fade_im = _composite(bg, mask, color, 0.55)
        tpl = build_template(clear_im, [clear_im, clear_im], [bg, bg, bg, bg], rects_1)
        self.assertIsNotNone(tpl)
        assert tpl is not None

        resp = tpl.response(*tpl.project(fade_im))
        q25, q75 = np.quantile(resp.blocks, [0.25, 0.75])
        self.assertAlmostEqual(resp.block_p25, float(q25), places=6)
        self.assertAlmostEqual(resp.block_p75, float(q75), places=6)
        self.assertAlmostEqual(resp.block_iqr, float(q75 - q25), places=6)
        self.assertAlmostEqual(resp.block_std, float(np.std(resp.blocks)), places=6)
        self.assertAlmostEqual(resp.block_min, float(np.min(resp.blocks)), places=6)

        qs = tpl.quality_summary()
        self.assertEqual(
            set(qs.keys()),
            {'valid_block_count', 'clear_count', 'background_count', 'scale_median', 'noise_median', 'line_count'},
        )
        self.assertEqual(qs['valid_block_count'], float(np.count_nonzero(tpl.valid)))
        self.assertEqual(qs['clear_count'], float(tpl.clear_count))
        self.assertEqual(qs['background_count'], float(tpl.background_count))
        self.assertEqual(qs['line_count'], 1.0)
        expected_scale = np.maximum(0.25, tpl.clear - tpl.background)
        self.assertAlmostEqual(qs['scale_median'], float(np.median(expected_scale[tpl.valid])), places=6)
        self.assertAlmostEqual(qs['noise_median'], float(np.median((tpl.noise / expected_scale)[tpl.valid])), places=6)

        # Two-line template check
        rects_2: tuple[Rect, ...] = ((30, 18, 280, 52), (30, 62, 280, 96))
        mask2, color2 = _render_glyph_layer(h, w, rects_2)
        clear2 = _composite(bg, mask2, color2, 1.0)
        tpl2 = build_template(clear2, [clear2], [bg, bg, bg], rects_2)
        self.assertIsNotNone(tpl2)
        assert tpl2 is not None
        self.assertEqual(tpl2.quality_summary()['line_count'], 2.0)


class TestComputeFrameMotionMAE(unittest.TestCase):
    def test_roi_and_bg_motion_and_reverse_direction(self) -> None:
        h, w = 80, 160
        rects: tuple[Rect, ...] = ((40, 20, 120, 60),)
        base = np.full((h, w, 3), 50, dtype=np.uint8)
        f0 = base.copy()
        f1 = base.copy()
        f1[20:60, 40:120] = 150  # ROI only changes (+100)
        f2 = f1.copy()
        f2[:, :] = 200  # Global cut: ROI +50, BG +150

        reader = _MockReader({(0, 0): f0, (0, 1): f1, (0, 2): f2}, w, h)
        # Forward order with leading out-of-bounds -1
        res = compute_frame_motion_mae(reader, 0, [-1, 0, 1, 2], rects)
        self.assertNotIn(-1, res)
        self.assertEqual(res[0][0], 0.0)
        self.assertAlmostEqual(res[0][1], 100.0 / 255.0, places=5)
        self.assertEqual(res[0][2], 0.0)

        self.assertAlmostEqual(res[1][0], 100.0 / 255.0, places=5)
        self.assertAlmostEqual(res[1][1], 50.0 / 255.0, places=5)
        self.assertAlmostEqual(res[1][2], 0.0, places=6)

        self.assertAlmostEqual(res[2][0], 50.0 / 255.0, places=5)
        self.assertEqual(res[2][1], 0.0)
        self.assertAlmostEqual(res[2][2], 150.0 / 255.0, places=5)

        # Reversed order (closing edge orientation)
        rev = compute_frame_motion_mae(reader, 0, [2, 1, 0], rects)
        self.assertAlmostEqual(rev[1][0], 50.0 / 255.0, places=5)   # prev in reversed order is frame 2
        self.assertAlmostEqual(rev[1][1], 100.0 / 255.0, places=5)  # next in reversed order is frame 0
        self.assertAlmostEqual(rev[1][2], 150.0 / 255.0, places=5)  # bg diff against frame 2

        # Nearly full-frame ROI fallback to border pixels
        full_rects: tuple[Rect, ...] = ((0, 0, w, h),)
        res_full = compute_frame_motion_mae(reader, 0, [0, 2], full_rects)
        self.assertAlmostEqual(res_full[2][2], 150.0 / 255.0, places=5)


class TestExtractEndpointSequence(unittest.TestCase):
    def _make_clip(
        self,
        total_frames: int,
        stamps: list[float],
        sub_start: int,
        sub_end: int,
        fade_frames: int = 4,
    ) -> tuple[_MockReader, Track, tuple[Rect, ...], np.ndarray]:
        h, w = 100, 280
        rects: tuple[Rect, ...] = ((25, 30, 255, 70),)
        bg = _render_bg(h, w)
        mask, color = _render_glyph_layer(h, w, rects, pattern=0)
        frames: dict[tuple[int, int], np.ndarray] = {}
        for f in range(total_frames):
            if f < sub_start or f >= sub_end:
                alpha = 0.0
            else:
                d_in = f - sub_start
                d_out = (sub_end - 1) - f
                if fade_frames > 0 and d_in < fade_frames:
                    alpha = (d_in + 1) / (fade_frames + 1)
                elif fade_frames > 0 and d_out < fade_frames:
                    alpha = (d_out + 1) / (fade_frames + 1)
                else:
                    alpha = 1.0
            frames[(0, f)] = _composite(bg, mask, color, alpha)
        reader = _MockReader(frames, w, h)
        track = _build_synthetic_track(frames, rects, sub_start, sub_end)
        return reader, track, rects, bg

    def test_dynamic_window_lengths_24_30_60_fps_and_vfr(self) -> None:
        # 24 / 30 / 60 fps checks
        cases = [
            (24.0, 24, 49),   # 1000ms = 24f, 2000ms = 48 intervals -> 49f
            (30.0, 30, 61),   # 1000ms = 30f, 2000ms = 60 intervals -> 61f
            (60.0, 60, 121),  # 1000ms = 60f, 2000ms = 120 intervals -> 121f
        ]
        for fps, exp_out, exp_in in cases:
            with self.subTest(fps=fps):
                total = 420
                dt = 1000.0 / fps
                stamps = [i * dt for i in range(total)]
                sub_start, sub_end = 150, 330
                reader, track, _, _ = self._make_clip(total, stamps, sub_start, sub_end, fade_frames=3)
                assert track.opening is not None
                orig_keys = set(track.opening.responses.keys())

                pkt = extract_endpoint_sequence(reader, stamps, total, track, opening=True)
                self.assertIsNotNone(pkt)
                assert pkt is not None
                # Must not mutate edge.responses
                self.assertEqual(set(track.opening.responses.keys()), orig_keys)
                self.assertEqual(pkt.pivot, exp_out)
                self.assertEqual(pkt.x_seq.shape, (exp_out + exp_in, SEQ_CHANNELS))
                self.assertEqual(pkt.x_meta.shape, (META_DIM,))
                self.assertEqual(pkt.x_seq.dtype, np.float32)
                self.assertEqual(pkt.x_meta.dtype, np.float32)
                self.assertTrue(np.all(np.isfinite(pkt.x_seq)))
                self.assertTrue(np.all(np.isfinite(pkt.x_meta)))
                self.assertEqual(int(pkt.frame_ids[pkt.pivot]), sub_start)
                self.assertAlmostEqual(float(pkt.x_seq[pkt.pivot, 1]), 0.0, places=6)

        # VFR check: outer side at 60fps (16.667ms/f), inner side at 20fps (50ms/f)
        stamps_vfr: list[float] = [0.0]
        for i in range(1, 300):
            step = (1000.0 / 60.0) if i <= 120 else 50.0
            stamps_vfr.append(stamps_vfr[-1] + step)
        reader_v, track_v, _, _ = self._make_clip(300, stamps_vfr, 120, 220, fade_frames=2)
        pkt_v = extract_endpoint_sequence(reader_v, stamps_vfr, 300, track_v, opening=True)
        self.assertIsNotNone(pkt_v)
        assert pkt_v is not None
        self.assertEqual(pkt_v.pivot, 60)             # 1000ms at 60fps -> 60 frames
        self.assertEqual(pkt_v.x_seq.shape[0] - pkt_v.pivot, 41)  # 2000ms at 20fps -> 40 intervals + 1
        # Verify log_dt_ms differs across VFR boundary
        outer_log_dt = float(pkt_v.x_seq[pkt_v.pivot - 5, 2])
        inner_log_dt = float(pkt_v.x_seq[pkt_v.pivot + 5, 2])
        self.assertGreater(inner_log_dt, outer_log_dt + 0.3)

    def test_video_boundary_truncation_and_padding(self) -> None:
        total = 50
        stamps = [i * (1000.0 / 30.0) for i in range(total)]
        # Subtitle starts at frame 2 and ends at frame 48 (both near video edges)
        reader, track, _, _ = self._make_clip(total, stamps, 2, 48, fade_frames=2)

        pkt_open = extract_endpoint_sequence(reader, stamps, total, track, opening=True, dump_patches=True)
        self.assertIsNotNone(pkt_open)
        assert pkt_open is not None
        # Outer has only frames 0, 1 -> min_out_frames=12 forces 10 invalid leading frames
        self.assertEqual(pkt_open.pivot, 12)
        self.assertTrue(np.all(pkt_open.frame_ids[:10] == -1))
        self.assertTrue(np.all(pkt_open.x_seq[:10, 0] == 0.0))
        self.assertTrue(np.all(pkt_open.x_seq[:10, :] == 0.0))
        self.assertTrue(np.all(pkt_open.x_seq[10:12, 0] == 1.0))
        self.assertEqual(int(pkt_open.frame_ids[12]), 2)
        self.assertTrue(np.all(np.isfinite(pkt_open.x_seq)))
        self.assertTrue(np.all(np.isfinite(pkt_open.x_meta)))
        assert pkt_open.patches is not None
        self.assertEqual(pkt_open.patches.shape, (PATCH_FRAMES, PATCH_HEIGHT, PATCH_WIDTH, 3))
        self.assertEqual(pkt_open.patches.dtype, np.uint8)
        # Frames before video start in patch window (offsets -6..-3) must be zero
        self.assertEqual(int(pkt_open.patches[0].sum()), 0)
        self.assertGreater(int(pkt_open.patches[PATCH_FRAMES // 2].sum()), 0)

        pkt_close = extract_endpoint_sequence(reader, stamps, total, track, opening=False)
        self.assertIsNotNone(pkt_close)
        assert pkt_close is not None
        self.assertEqual(pkt_close.pivot, 12)
        # Closing outer frames are 48, 49 (2 valid frames), so 10 leading positions are padded
        self.assertTrue(np.all(pkt_close.frame_ids[:10] == -1))
        self.assertTrue(np.all(pkt_close.x_seq[:10, 0] == 0.0))
        self.assertEqual(int(pkt_close.frame_ids[12]), 47)
        self.assertTrue(np.all(np.isfinite(pkt_close.x_seq)))

    def test_opening_closing_mirror_symmetry_and_rel_time_signs(self) -> None:
        total = 260
        dt = 1000.0 / 30.0
        stamps = [i * dt for i in range(total)]
        # Symmetric interval [70, 190) around midpoint 129.5
        reader, track, _, _ = self._make_clip(total, stamps, 70, 190, fade_frames=6)

        pkt_open = extract_endpoint_sequence(reader, stamps, total, track, opening=True)
        pkt_close = extract_endpoint_sequence(reader, stamps, total, track, opening=False)
        self.assertIsNotNone(pkt_open)
        self.assertIsNotNone(pkt_close)
        assert pkt_open is not None and pkt_close is not None

        self.assertEqual(pkt_open.x_seq.shape, pkt_close.x_seq.shape)
        self.assertEqual(pkt_open.pivot, pkt_close.pivot)

        # Strict rel_time_s sign verification on both sides
        for pkt in (pkt_open, pkt_close):
            valid = pkt.x_seq[:, 0] > 0.5
            rel = pkt.x_seq[:, 1]
            self.assertTrue(np.all(rel[:pkt.pivot][valid[:pkt.pivot]] < 0.0))
            self.assertAlmostEqual(float(rel[pkt.pivot]), 0.0, places=7)
            self.assertTrue(np.all(rel[pkt.pivot + 1:][valid[pkt.pivot + 1:]] > 0.0))

        # Mirror symmetry across all 22 sequence channels
        np.testing.assert_allclose(pkt_open.x_seq, pkt_close.x_seq, atol=1e-5, rtol=1e-5)
        self.assertEqual(float(pkt_open.x_meta[0]), 1.0)
        self.assertEqual(float(pkt_close.x_meta[0]), 0.0)
        np.testing.assert_allclose(pkt_open.x_meta[1:], pkt_close.x_meta[1:], atol=1e-5, rtol=1e-5)

    def test_rival_track_channels_and_metadata(self) -> None:
        total = 240
        dt = 1000.0 / 30.0
        stamps = [i * dt for i in range(total)]
        h, w = 100, 280
        rects_a: tuple[Rect, ...] = ((25, 30, 255, 70),)
        rects_b: tuple[Rect, ...] = ((45, 30, 275, 70),)  # Partial horizontal overlap
        bg = _render_bg(h, w)
        mask_a, color_a = _render_glyph_layer(h, w, rects_a, pattern=0)
        mask_b, color_b = _render_glyph_layer(h, w, rects_b, pattern=1)

        frames: dict[tuple[int, int], np.ndarray] = {}
        # Track A: [40, 110), gap of 3 frames [110, 113), Track B: [113, 195)
        for f in range(total):
            im = bg.copy()
            if 40 <= f < 110:
                im = _composite(im, mask_a, color_a, 1.0)
            if 113 <= f < 195:
                im = _composite(im, mask_b, color_b, 1.0)
            frames[(0, f)] = im

        reader = _MockReader(frames, w, h)
        track_a = _build_synthetic_track(
            frames, rects_a, 40, 110, source_frame=75,
            outer_open=tuple(range(10, 35)), outer_close=tuple(range(10, 35)), text='前の台詞',
        )
        track_b = _build_synthetic_track(
            frames, rects_b, 113, 195, source_frame=155,
            outer_open=tuple(range(205, 230)), outer_close=tuple(range(205, 230)), text='次の台詞',
        )

        # Without rival
        pkt_no_rival = extract_endpoint_sequence(reader, stamps, total, track_b, opening=True, rival_track=None)
        self.assertIsNotNone(pkt_no_rival)
        assert pkt_no_rival is not None
        self.assertTrue(np.all(pkt_no_rival.x_seq[:, 18:22] == 0.0))
        self.assertAlmostEqual(float(pkt_no_rival.x_meta[8]), math.log1p(10.0), places=5)
        self.assertAlmostEqual(float(pkt_no_rival.x_meta[9]), 0.0, places=6)

        # With rival track_a on opening of track_b
        pkt_rival = extract_endpoint_sequence(reader, stamps, total, track_b, opening=True, rival_track=track_a)
        self.assertIsNotNone(pkt_rival)
        assert pkt_rival is not None
        valid = pkt_rival.x_seq[:, 0] > 0.5
        self.assertTrue(np.all(pkt_rival.x_seq[valid, 21] == 1.0))
        # On frames belonging to track_a (e.g., frame 105), rival_in_orig == 1 and rival_raw_resp > 0.5
        idx_105 = int(np.flatnonzero(pkt_rival.frame_ids == 105)[0])
        self.assertEqual(float(pkt_rival.x_seq[idx_105, 20]), 1.0)
        self.assertGreater(float(pkt_rival.x_seq[idx_105, 18]), 0.5)
        self.assertGreater(float(pkt_rival.x_seq[idx_105, 19]), 0.5)
        # On frames belonging to track_b (e.g., frame 130), rival_in_orig == 0
        idx_130 = int(np.flatnonzero(pkt_rival.frame_ids == 130)[0])
        self.assertEqual(float(pkt_rival.x_seq[idx_130, 20]), 0.0)

        # Metadata gap (3 frames = 100ms) and IoU
        expected_gap = math.log1p((3 * dt) / 1000.0)
        self.assertAlmostEqual(float(pkt_rival.x_meta[8]), expected_gap, places=4)
        # Union A=[25,30,255,70] (w=230), Union B=[45,30,275,70] (w=230), inter w=210, union w=250 -> IoU=210/250=0.84
        self.assertAlmostEqual(float(pkt_rival.x_meta[9]), 210.0 / 250.0, places=5)

    def test_slow_ramp_fallback_extension_capped_at_max_seq_len(self) -> None:
        total = 320
        dt = 1000.0 / 30.0
        stamps = [i * dt for i in range(total)]
        h, w = 100, 280
        rects: tuple[Rect, ...] = ((25, 30, 255, 70),)
        bg = _render_bg(h, w)
        mask, color = _render_glyph_layer(h, w, rects)

        # Very slow ramp: 0 for f<40, linear fade over 110 frames [40..150), full plateau [150..300)
        frames: dict[tuple[int, int], np.ndarray] = {}
        for f in range(total):
            if f < 40:
                a = 0.0
            elif f < 150:
                a = 0.05 + 0.60 * ((f - 40) / 110.0)
            else:
                a = 1.0
            frames[(0, f)] = _composite(bg, mask, color, a)
        reader = _MockReader(frames, w, h)
        track = _build_synthetic_track(
            frames, rects, 40, 260, source_frame=200,
            outer_open=tuple(range(5, 25)), outer_close=tuple(range(5, 25)),
        )
        pkt = extract_endpoint_sequence(reader, stamps, total, track, opening=True)
        self.assertIsNotNone(pkt)
        assert pkt is not None
        # Base 30fps inner length is 61 (reaches frame 100, still on ramp), so fallback extends past 61
        self.assertGreater(pkt.x_seq.shape[0] - pkt.pivot, 61)
        self.assertLessEqual(pkt.x_seq.shape[0], MAX_SEQ_LEN)


class TestCSRShardRoundTrip(unittest.TestCase):
    def test_variable_length_csr_shard_roundtrip_and_patches(self) -> None:
        rng = np.random.default_rng(42)
        lengths = [36, 91, 180]
        packets: list[EndpointFeaturePacket] = []
        for idx, seq_len in enumerate(lengths):
            pivot = seq_len // 3
            x_seq = rng.standard_normal((seq_len, SEQ_CHANNELS)).astype(np.float32)
            x_seq[:, 0] = 1.0
            x_meta = rng.standard_normal((META_DIM,)).astype(np.float32)
            x_meta[0] = 1.0 if idx % 2 == 0 else 0.0
            fids = np.arange(100, 100 + seq_len, dtype=np.int32)
            pts = fids.astype(np.float64) * 33.333
            has_gt = idx != 1
            y_vis = (np.arange(seq_len) >= pivot).astype(np.float32) if has_gt else None
            alpha_gt = np.linspace(0.0, 1.0, seq_len, dtype=np.float32) if has_gt else None
            patches = rng.integers(0, 256, size=(PATCH_FRAMES, PATCH_HEIGHT, PATCH_WIDTH, 3), dtype=np.uint8)
            packets.append(
                EndpointFeaturePacket(
                    x_seq=x_seq,
                    x_meta=x_meta,
                    pivot=pivot,
                    frame_ids=fids,
                    pts_ms=pts,
                    is_opening=(idx % 2 == 0),
                    boundary_frame=int(fids[pivot]),
                    track_start=int(fids[pivot]),
                    track_end=int(fids[-1]) + 1,
                    zone=idx % 2,
                    sample_id=f'sample_{idx}',
                    source_group=f'src_{idx}',
                    font_group=f'font_{idx}',
                    scenario_json=f'{{"idx": {idx}}}',
                    y_vis=y_vis,
                    alpha_gt=alpha_gt,
                    gt_boundary_idx=pivot if has_gt else -1,
                    patches=patches,
                )
            )

        with tempfile.TemporaryDirectory() as tmp:
            shard_path = Path(tmp) / 'shard_0000.npz'
            save_csr_shard(shard_path, packets, save_patches=True)

            # Verify raw main .npz keys & dtypes, and ensure patches are NOT inside main 1D shard
            with np.load(shard_path, allow_pickle=False) as raw:
                for key in REQUIRED_CSR_KEYS:
                    self.assertIn(key, raw.files)
                self.assertNotIn('patches', raw.files)
                self.assertEqual(int(raw['schema_version']), SCHEMA_VERSION)
                self.assertEqual(raw['x_seq_flat'].dtype, np.float32)
                self.assertEqual(raw['seq_offsets'].dtype, np.int64)
                self.assertEqual(raw['pivots'].dtype, np.int32)
                self.assertEqual(raw['frame_ids_flat'].dtype, np.int32)
                self.assertEqual(raw['pts_ms_flat'].dtype, np.float64)
                self.assertEqual(raw['x_meta'].dtype, np.float32)
                self.assertEqual(raw['y_vis_flat'].dtype, np.float32)
                self.assertEqual(raw['alpha_gt_flat'].dtype, np.float32)
                self.assertEqual(raw['gt_boundary_idx'].dtype, np.int32)
                self.assertEqual(raw['x_seq_flat'].shape, (sum(lengths), SEQ_CHANNELS))
                self.assertEqual(raw['seq_offsets'].tolist(), [0, 36, 127, 307])

            patch_path = Path(tmp) / 'shard_0000_patches.npz'
            self.assertTrue(patch_path.is_file())

            loaded = load_csr_shard(shard_path)
            self.assertIn('patches', loaded)
            restored = unpack_csr_shard(loaded)
            self.assertEqual(len(restored), len(packets))

            for orig, got in zip(packets, restored):
                np.testing.assert_array_equal(orig.x_seq, got.x_seq)
                np.testing.assert_array_equal(orig.x_meta, got.x_meta)
                np.testing.assert_array_equal(orig.frame_ids, got.frame_ids)
                np.testing.assert_array_equal(orig.pts_ms, got.pts_ms)
                self.assertEqual(orig.pivot, got.pivot)
                self.assertEqual(orig.is_opening, got.is_opening)
                self.assertEqual(orig.boundary_frame, got.boundary_frame)
                self.assertEqual(orig.track_start, got.track_start)
                self.assertEqual(orig.track_end, got.track_end)
                self.assertEqual(orig.zone, got.zone)
                self.assertEqual(orig.sample_id, got.sample_id)
                self.assertEqual(orig.source_group, got.source_group)
                self.assertEqual(orig.font_group, got.font_group)
                self.assertEqual(orig.scenario_json, got.scenario_json)
                self.assertEqual(orig.gt_boundary_idx, got.gt_boundary_idx)
                if orig.y_vis is None:
                    self.assertIsNone(got.y_vis)
                    self.assertIsNone(got.alpha_gt)
                else:
                    assert got.y_vis is not None and got.alpha_gt is not None and orig.alpha_gt is not None
                    np.testing.assert_array_equal(orig.y_vis, got.y_vis)
                    np.testing.assert_array_equal(orig.alpha_gt, got.alpha_gt)
                assert orig.patches is not None and got.patches is not None
                np.testing.assert_array_equal(orig.patches, got.patches)

            # Empty shard safety
            empty_path = Path(tmp) / 'empty.npz'
            save_csr_shard(empty_path, [])
            self.assertEqual(unpack_csr_shard(load_csr_shard(empty_path)), [])


class TestDecoderRiskTCNAndRefiner(unittest.TestCase):
    def test_decode_optimal_step_matches_bruteforce_and_handles_padding(self) -> None:
        rng = np.random.default_rng(7)
        for seq_len in (20, 64, 150):
            true_b = seq_len // 3
            p = np.concatenate([
                rng.uniform(0.01, 0.25, size=true_b),
                rng.uniform(0.75, 0.99, size=seq_len - true_b),
            ])
            mask = np.ones(seq_len, dtype=np.float32)
            mask[:3] = 0.0
            mask[-4:] = 0.0
            # Put misleading probabilities inside masked regions
            p[:3] = 0.99
            p[-4:] = 0.01

            pred = decode_optimal_step(p, mask)
            self.assertEqual(pred, true_b)

            # Compare against O(L^2) brute force
            eps = 1e-6
            best_b = 1
            best_val = -1e18
            for b in range(1, seq_len):
                val = 0.0
                for t in range(seq_len):
                    if mask[t] <= 0.5:
                        continue
                    val += math.log(1.0 - p[t] + eps) if t < b else math.log(p[t] + eps)
                if val > best_val + 1e-12:
                    best_val = val
                    best_b = b
            self.assertEqual(pred, best_b)

    def test_compute_endpoint_risk_properties(self) -> None:
        mask = np.ones(40, dtype=np.float32)
        clean_p = np.concatenate([np.full(15, 0.01), np.full(25, 0.99)])
        low_risk = compute_endpoint_risk(clean_p, mask, pred_idx=15, pivot=15)
        self.assertGreaterEqual(low_risk, 0.0)
        self.assertLess(low_risk, 0.15)

        noisy_p = np.asarray([0.5 if i % 2 == 0 else 0.2 for i in range(40)], dtype=np.float32)
        high_risk = compute_endpoint_risk(noisy_p, mask, pred_idx=28, pivot=15)
        self.assertGreater(high_risk, low_risk + 0.35)
        self.assertLessEqual(high_risk, 1.0)

        for temp in (0.5, 1.0, 2.0):
            r = compute_endpoint_risk(noisy_p, mask, pred_idx=20, pivot=15, temperature=temp)
            self.assertTrue(0.0 <= r <= 1.0 and math.isfinite(r))

    def test_numpy_dilated_tcn_variable_lengths_and_strict_mask_isolation(self) -> None:
        tcn = NumpyDilatedTCN.random_init(channels=64, dilations=(1, 2, 4, 8, 16), seed=123)
        rng = np.random.default_rng(456)
        x_meta = rng.standard_normal(META_DIM).astype(np.float32)

        for seq_len in (36, 64, 120, 180, 256):
            with self.subTest(seq_len=seq_len):
                x_seq = rng.standard_normal((seq_len, SEQ_CHANNELS)).astype(np.float32)
                mask = np.ones(seq_len, dtype=np.float32)
                pad_left = 5
                pad_right = 7
                mask[:pad_left] = 0.0
                mask[seq_len - pad_right:] = 0.0
                x_seq[:, 0] = mask

                p1, a1 = tcn.predict(x_seq, mask, x_meta)
                self.assertEqual(p1.shape, (seq_len,))
                self.assertEqual(a1.shape, (seq_len,))
                self.assertEqual(p1.dtype, np.float32)
                self.assertEqual(a1.dtype, np.float32)
                self.assertTrue(np.all(np.isfinite(p1)))
                self.assertTrue(np.all(np.isfinite(a1)))
                self.assertTrue(np.all((p1 >= 0.0) & (p1 <= 1.0)))
                self.assertTrue(np.all((a1 >= 0.0) & (a1 <= 1.0)))
                self.assertTrue(np.all(p1[mask < 0.5] == 0.0))
                self.assertTrue(np.all(a1[mask < 0.5] == 0.0))

                # Corrupt padded positions with extreme values and NaN: valid outputs must be bit-exact
                x_corrupt = x_seq.copy()
                x_corrupt[:pad_left, :] = 1e6
                x_corrupt[seq_len - pad_right:, :] = -1e6
                x_corrupt[0, 4] = np.nan
                x_corrupt[-1, 7] = np.inf

                p2, a2 = tcn.predict(x_corrupt, mask, x_meta)
                valid = mask > 0.5
                np.testing.assert_array_equal(p1[valid], p2[valid])
                np.testing.assert_array_equal(a1[valid], a2[valid])
                self.assertTrue(np.all(p2[~valid] == 0.0))
                self.assertTrue(np.all(a2[~valid] == 0.0))

        # Round-trip save_npz / from_npz
        with tempfile.TemporaryDirectory() as tmp:
            w_path = Path(tmp) / 'tcn_weights.npz'
            tcn.save_npz(w_path)
            loaded = NumpyDilatedTCN.from_npz(w_path)
            x_test = rng.standard_normal((90, SEQ_CHANNELS)).astype(np.float32)
            m_test = np.ones(90, dtype=np.float32)
            p_a, a_a = tcn.predict(x_test, m_test, x_meta)
            p_b, a_b = loaded.predict(x_test, m_test, x_meta)
            np.testing.assert_array_equal(p_a, p_b)
            np.testing.assert_array_equal(a_a, a_b)

    def test_ml_boundary_refiner_shadow_and_active_guardrails(self) -> None:
        total = 200
        dt = 1000.0 / 30.0
        stamps = [i * dt for i in range(total)]
        h, w = 100, 280
        rects: tuple[Rect, ...] = ((25, 30, 255, 70),)
        bg = _render_bg(h, w)
        mask, color = _render_glyph_layer(h, w, rects)

        frames: dict[tuple[int, int], np.ndarray] = {}
        for f in range(total):
            vis = (40 <= f < 90) or (95 <= f < 155)
            frames[(0, f)] = _composite(bg, mask, color, 1.0 if vis else 0.0)
        reader = _MockReader(frames, w, h)
        t1 = _build_synthetic_track(frames, rects, 40, 90, source_frame=65,
                                    outer_open=tuple(range(10, 30)), outer_close=tuple(range(10, 30)), text='一句目')
        t2 = _build_synthetic_track(frames, rects, 95, 155, source_frame=125,
                                    outer_open=tuple(range(165, 185)), outer_close=tuple(range(165, 185)), text='二句目')

        # 1. Shadow mode must NEVER modify track boundaries and logs diagnostics
        captured: list[tuple[EndpointFeaturePacket, dict[str, Any]]] = []
        tcn = NumpyDilatedTCN.random_init(channels=16, dilations=(1, 2, 4), seed=5)
        with tempfile.TemporaryDirectory() as tmp:
            logger = DiagnosticLogger('basic', log_root=tmp)
            refiner = MLBoundaryRefiner(
                mode='shadow', model=tcn, packet_callback=lambda pkt, rec: captured.append((pkt, rec))
            )
            recs = refiner.refine_zone(reader, stamps, total, [t1, t2], diag_logger=logger)
            logger.finalize()
            self.assertEqual(len(recs), 4)
            self.assertEqual(len(captured), 4)
            self.assertEqual((t1.start, t1.end), (40, 90))
            self.assertEqual((t2.start, t2.end), (95, 155))
            assert logger.run_dir is not None
            self.assertTrue((logger.run_dir / 'ml_endpoints.jsonl').is_file())

        # 2. Active mode with synthetic deterministic stub model creating overlap -> guardrail splits cleanly
        class _OverlapStubModel:
            temperature = 1.0

            def predict(self, x_seq: np.ndarray, valid_mask: np.ndarray, x_meta: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
                seq_len = x_seq.shape[0]
                is_open = bool(x_meta[0] >= 0.5)
                # Shift closing of t1 outward (+10 frames) and opening of t2 outward (-10 frames) to force overlap
                step_idx = max(1, seq_len // 3 - 10) if not is_open else max(1, seq_len // 3 - 10)
                p = np.where(np.arange(seq_len) >= step_idx, 0.98, 0.02).astype(np.float32) * valid_mask
                return p, p.copy()

        refiner_active = MLBoundaryRefiner(mode='active', model=_OverlapStubModel())  # type: ignore[arg-type]
        refiner_active.refine_zone(reader, stamps, total, [t1, t2], coexisting=set())
        # Guardrail enforces end - start >= 1 and non-overlapping non-coexisting pair
        self.assertGreaterEqual(t1.end - t1.start, 1)
        self.assertGreaterEqual(t2.end - t2.start, 1)
        self.assertLessEqual(t1.end, t2.start)

    def test_schema_constants_match_blueprint(self) -> None:
        self.assertEqual(SCHEMA_VERSION, 1)
        self.assertEqual(SEQ_CHANNELS, 22)
        self.assertEqual(META_DIM, 10)
        self.assertEqual(MAX_SEQ_LEN, 256)
        self.assertEqual(len(SEQ_CHANNEL_NAMES), 22)
        self.assertEqual(len(META_FIELD_NAMES), 10)
        self.assertEqual(SEQ_CHANNEL_NAMES[0], 'valid_mask')
        self.assertEqual(SEQ_CHANNEL_NAMES[1], 'rel_time_s')
        self.assertEqual(SEQ_CHANNEL_NAMES[-1], 'rival_exists_mask')
        self.assertEqual(META_FIELD_NAMES[0], 'is_opening')
        self.assertEqual(META_FIELD_NAMES[-1], 'rival_spatial_iou')


if __name__ == '__main__':
    unittest.main()
