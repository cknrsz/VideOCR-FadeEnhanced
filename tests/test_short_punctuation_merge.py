"""Targeted regression tests for short-subtitle (<= 300 ms) punctuation-variant merging."""
from __future__ import annotations

import contextlib
import io
import json
import sys
import tempfile
import unittest
from fractions import Fraction
from pathlib import Path

import av
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'CLI'))

from videocr import utils
from videocr.diagnostics import DiagnosticLogger
from videocr.models import PredictedFrames, PredictedSubtitle
from videocr.observations import PipelineObservations, RecognitionObservation, ZoneObservations
from videocr.video import Video

GLYPHS = {
    'A': ('01110', '11011', '10001', '10001', '11111', '10001', '10001'),
    'B': ('11110', '10011', '10011', '11110', '10011', '10011', '11110'),
    'E': ('11111', '10000', '10000', '11110', '10000', '10000', '11111'),
    'H': ('10001', '10001', '10001', '11111', '10001', '10001', '10001'),
    'L': ('10000', '10000', '10000', '10000', '10000', '10000', '11111'),
    'O': ('01110', '11011', '10001', '10001', '10001', '11011', '01110'),
    '!': ('00100', '00100', '00100', '00100', '00100', '00000', '00100'),
    '?': ('01110', '10001', '00010', '00100', '00100', '00000', '00100'),
    '.': ('00000', '00000', '00000', '00000', '00000', '01100', '01100'),
}


def _render_word_mask(text: str, width: int, height: int, y: int, *, x_override: int | None = None) -> tuple[np.ndarray, np.ndarray, list[list[float]]]:
    glyphs = [np.asarray([[int(x) for x in row] for row in GLYPHS[c]], dtype=np.uint8) for c in text]
    glyphs = [np.pad(glyph, ((0, 0), (0, 1))) for glyph in glyphs]
    scale = 3
    pixels = np.repeat(np.repeat(np.concatenate(glyphs, axis=1), scale, axis=0), scale, axis=1)
    h, w = pixels.shape
    x = x_override if x_override is not None else (width - w) // 2
    mask = np.zeros((height, width), dtype=np.uint8)
    mask[y:y + h, x:x + w] = pixels
    padded = np.pad(mask, 1)
    outline = np.maximum.reduce([padded[1:-1, :-2], padded[1:-1, 2:], padded[:-2, 1:-1], padded[2:, 1:-1], mask])
    color = np.where(mask[:, :, None], np.asarray([245, 240, 220]), np.asarray([16, 18, 22]))
    return outline[:, :, None], color, [[float(x), float(y)], [float(x + w), float(y)], [float(x + w), float(y + h)], [float(x), float(y + h)]]


def _make_clip(
    path: Path,
    cues: list[tuple[str, int, int, int, int, int, int | None]],
    *,
    width: int = 320,
    height: int = 120,
    hz: int = 30,
    closing_ms: int = 2600,
    frame_deltas_ms: list[int] | None = None,
) -> list[list[list[float]]]:
    """Render synthetic outlined text cues with configurable fade/hard-cut intervals."""
    layers = [(_render_word_mask(text, width, height, y, x_override=x_ovr), start, full, fade, end)
              for text, y, start, full, fade, end, x_ovr in cues]
    unit = Fraction(1, 1000)
    with av.open(str(path), 'w') as container:
        stream = container.add_stream('libx264', rate=hz)
        stream.width, stream.height, stream.pix_fmt = width, height, 'yuv420p'
        stream.codec_context.time_base = unit
        stream.options = {'crf': '20', 'preset': 'ultrafast', 'bf': '0'}
        t = 0
        idx = 0
        while t < closing_ms:
            rgb = np.full((height, width, 3), 52, dtype=np.float32)
            for (mask, color, _), start, full, fade, end in layers:
                if not start <= t < end:
                    continue
                ramp = 1.0 if t >= full else (t - start) / max(1, full - start)
                if t >= fade and end > fade:
                    ramp = min(ramp, (end - t) / max(1, end - fade))
                blend = mask * ramp
                rgb = rgb * (1.0 - blend) + color * blend
            frame = av.VideoFrame.from_ndarray(np.rint(rgb).astype(np.uint8), format='rgb24')
            frame.pts = t
            frame.time_base = unit
            for packet in stream.encode(frame):
                container.mux(packet)
            idx += 1
            if frame_deltas_ms is not None:
                t += frame_deltas_ms[(idx - 1) % len(frame_deltas_ms)]
            else:
                t = round(idx * 1000 / hz)
        for packet in stream.encode():
            container.mux(packet)
    return [layer[0][2] for layer in layers]


def _shift_poly(poly: list[list[float]], dx_left: float = 0.0, dx_right: float = 0.0) -> list[list[float]]:
    x0 = poly[0][0] + dx_left
    x1 = poly[1][0] + dx_right
    y0, y1 = poly[0][1], poly[2][1]
    return [[x0, y0], [x1, y0], [x1, y1], [x0, y1]]


def _setup_video(
    path: Path,
    events: list[tuple[int, int, str, list[list[float]], float | None]],
    *,
    engine: str = 'paddleocr',
    refine: bool = True,
    zones: int = 1,
    diag_logger: DiagnosticLogger | None = None,
) -> Video:
    v = Video(str(path), '', '', '', '', '')
    v.refine_subtitle_tracks = refine
    v.diagnostics = diag_logger
    v.validated_zones = [
        dict(
            w=v.width,
            h=v.height,
            crop_str=f'{v.width}:{v.height}:0:0',
            scale_str=f'{v.width}:{v.height}:flags=area:threads=1',
            midpoint_y=v.height * (0.8 - z * 0.6),
        )
        for z in range(zones)
    ]
    v.observations = obs = PipelineObservations([ZoneObservations() for _ in range(zones)], engine, 0.75)
    with av.open(str(path)) as container:
        stream = container.streams.video[0]
        for i, frame in enumerate(container.decode(stream)):
            v.frame_timestamps[i] = float(frame.pts * stream.time_base * 1000)
            obs.source_pts[i] = frame.pts
            obs.terminal_ms = v.frame_timestamps[i] + float(frame.duration * stream.time_base * 1000)
    v.avg_frame_duration_ms = float(np.mean(np.diff(list(v.frame_timestamps.values()))))

    output: list[list[PredictedFrames]] = [[] for _ in range(zones)]
    for zone, idx, text, box, conf in events:
        if engine == 'hayai':
            data = [[box, (text, None)]] if text else []
            pf = PredictedFrames('hayai', idx, [data], 0.75, zone, 'ja', False)
            output[zone].append(pf)
            if data:
                ev = RecognitionObservation(idx, idx, (idx,))
                ev.status = 'recognized'
                ev.filtered_text = pf.text
                ev.words = [{'box': box, 'text': text, 'confidence': None, 'passed': True, 'reason': 'independent', 'line': {'strength': 10.0, 'accepted': True}}]
                obs.zones[zone].recognition[idx] = ev
        else:
            data = [[box, [text, conf]]] if text else []
            pf = PredictedFrames('paddleocr', idx, [data], 0.75, zone, 'ja', False)
            output[zone].append(pf)
            if data:
                obs.zones[zone].recognition[idx] = RecognitionObservation(idx, idx, (idx,))
                obs.record_recognition(zone, idx, data, pf.text, pf.confidence, [box])
    for frames in output:
        frames.sort(key=lambda f: f.start_index)
        for left, right in zip(frames, frames[1:]):
            left.end_index = right.start_index - 1
        if frames:
            frames[-1].end_index = len(v.frame_timestamps) - 1
    v.pred_frames_zone1 = output[0]
    v.pred_frames_zone2 = output[1] if zones > 1 else []
    return v


def _run_subtitles(v: Video, *, ass: bool = False, animate: bool = False) -> str:
    with contextlib.redirect_stdout(io.StringIO()):
        return v.get_subtitles(
            80, 0.2, 'ja', False, 0.0, [None, None],
            subtitle_format='ass' if ass else 'srt',
            restore_fade_animation=animate,
        )


class ShortPunctuationMergeTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.dir = Path(self.temp.name)

    def test_unicode_punctuation_normalization(self) -> None:
        self.assertEqual(utils.punctuation_stripped_body('・青空?'), '青空')
        self.assertEqual(utils.punctuation_stripped_body('...青空?'), '青空')
        self.assertEqual(utils.punctuation_stripped_body('……青空？'), '青空')
        self.assertEqual(utils.punctuation_stripped_body('そうだよ。'), 'そうだよ')
        self.assertEqual(utils.punctuation_stripped_body('「こんにちは」'), 'こんにちは')
        self.assertEqual(utils.punctuation_stripped_body('「こんにちは'), 'こんにちは')
        # Prolonged sound mark and semantic characters are preserved.
        self.assertEqual(utils.punctuation_stripped_body('セーラー!'), 'セーラー')
        self.assertNotEqual(utils.punctuation_stripped_body('セーラ'), utils.punctuation_stripped_body('セーラー'))
        # Pure punctuation yields empty body so it is never merged via this rule.
        for pure in ('……', '？', '！！！', '「……」', '...', '・'):
            self.assertEqual(utils.punctuation_stripped_body(pure), '')
        # Different line counts are not collapsed.
        self.assertNotEqual(utils.punctuation_stripped_body('そう\nだよ'), utils.punctuation_stripped_body('そうだよ'))

    def test_leading_short_fragment_merges_and_keeps_continuous_fade(self) -> None:
        clip = self.dir / 'leading.mp4'
        box_full, = _make_clip(clip, [('...LO?', 44, 300, 600, 1800, 2100, None)], closing_ms=2400)
        # Frames at 30 FPS: 300ms = frame 9, 600ms = frame 18, 2100ms = frame 63.
        # "...LO?" (6 chars) vs "LO?" (3 chars): similarity = 6/9 = 67% < 80% global threshold.
        box_short = _shift_poly(box_full, dx_left=36.0)
        events = [
            (0, 10, 'LO?', box_short, 0.92),
            (0, 11, 'LO?', box_short, 0.93),
            (0, 14, '...LO?', box_full, 0.96),
            (0, 25, '...LO?', box_full, 0.99),
            (0, 50, '...LO?', box_full, 0.98),
            (0, 65, '', box_full, 0.0),
        ]
        log_root = self.dir / 'logs_on'
        logger = DiagnosticLogger('enhanced', log_root, managed_externally=False)
        self.addCleanup(logger.finalize)
        v = _setup_video(clip, events, refine=True, diag_logger=logger)
        ass_text = _run_subtitles(v, ass=True, animate=True)
        self.assertEqual(len(v.pred_subs), 1)
        sub = v.pred_subs[0]
        self.assertEqual(sub.text, '...LO?')
        self.assertLessEqual(sub.index_start, 10)
        self.assertGreaterEqual(sub.index_end, 60)
        # Single ASS dialogue line with fade animation and no internal split.
        dialogues = [line for line in ass_text.splitlines() if line.startswith('Dialogue:')]
        self.assertEqual(len(dialogues), 1)
        self.assertTrue('\\fad' in dialogues[0] or '\\fade' in dialogues[0])

        # Verify diagnostic log captured full merge reasoning.
        sub_jsonl = logger.run_dir / 'subtitles.jsonl'
        rows = [json.loads(line) for line in sub_jsonl.read_text(encoding='utf-8').splitlines() if line.strip()]
        merges = [r for r in rows if r.get('record_type') == 'merge_decision' and 'short_punctuation_merge' in r.get('stage', '') and r.get('accepted')]
        self.assertTrue(merges)
        m = merges[0]['measurements']
        self.assertEqual(m['normalized_body'], 'lo')
        self.assertEqual(m['short_threshold_ms'], 300.0)
        self.assertTrue(m['short_threshold_passed'])
        self.assertTrue(m['temporal_continuous'])
        self.assertTrue(m['spatial_compatible'])
        self.assertEqual(m['merged_text'], '...LO?')

        # Boundary recovery OFF path also merges when directly frame-adjacent.
        v_off = _setup_video(clip, events, refine=False)
        _run_subtitles(v_off, ass=False, animate=False)
        self.assertEqual(len(v_off.pred_subs), 1)
        self.assertEqual(v_off.pred_subs[0].text, '...LO?')

    def test_trailing_short_fragment_merges(self) -> None:
        clip = self.dir / 'trailing.mp4'
        box_full, = _make_clip(clip, [('...LO?', 44, 300, 450, 1600, 1950, None)], closing_ms=2300)
        box_short = _shift_poly(box_full, dx_left=36.0)
        events = [
            (0, 11, '...LO?', box_full, 0.99),
            (0, 24, '...LO?', box_full, 0.99),
            (0, 46, '...LO?', box_full, 0.98),
            (0, 56, 'LO?', box_short, 0.92),
            (0, 57, 'LO?', box_short, 0.91),
            (0, 60, '', box_full, 0.0),
        ]
        for refine in (True, False):
            v = _setup_video(clip, events, refine=refine)
            _run_subtitles(v, ass=refine, animate=refine)
            self.assertEqual(len(v.pred_subs), 1, f'Expected 1 merged cue for refine={refine}')
            self.assertEqual(v.pred_subs[0].text, '...LO?')

    def test_300ms_threshold_inclusive_and_exclusive(self) -> None:
        # 30 FPS: 9 frames = 300.0 ms (merges); 10 frames = 333.33 ms (stays separate).
        # "...LO?" vs "LO": sim = 4/8 = 50% < 80%; width diff > 38% so _looks_alike is False.
        clip = self.dir / 'threshold.mp4'
        box_full, = _make_clip(clip, [('...LO?', 44, 330, 330, 1800, 1800, None)], closing_ms=2200)
        box_narrow = _shift_poly(box_full, dx_left=36.0, dx_right=-12.0)

        # Exactly 300.0 ms: frames [10, 19) -> 9 * 33.333ms = 300.0ms, plus [19, 45)
        events_300 = [
            (0, 10, 'LO', box_narrow, 0.98),
            (0, 14, 'LO', box_narrow, 0.98),
            (0, 19, '...LO?', box_full, 0.99),
            (0, 35, '...LO?', box_full, 0.99),
            (0, 45, '', box_full, 0.0),
        ]
        for refine in (True, False):
            v_ok = _setup_video(clip, events_300, refine=refine)
            _run_subtitles(v_ok)
            self.assertEqual(len(v_ok.pred_subs), 1, f'300.0 ms boundary should merge (refine={refine})')

        # 333.3 ms vs 866.7 ms: frames [10, 20) and [20, 46) -> both > 300 ms
        events_333 = [
            (0, 10, 'LO', box_narrow, 0.98),
            (0, 15, 'LO', box_narrow, 0.98),
            (0, 20, '...LO?', box_full, 0.99),
            (0, 35, '...LO?', box_full, 0.99),
            (0, 46, '', box_full, 0.0),
        ]
        for refine in (True, False):
            v_no = _setup_video(clip, events_333, refine=refine)
            _run_subtitles(v_no)
            self.assertEqual(len(v_no.pred_subs), 2, f'Both > 300 ms must not merge (refine={refine})')

    def test_consecutive_short_punctuation_variants_merge(self) -> None:
        clip = self.dir / 'chain.mp4'
        box, = _make_clip(clip, [('...LO?', 44, 300, 600, 1800, 2100, None)], closing_ms=2400)
        events = [
            (0, 10, 'LO', _shift_poly(box, dx_left=40.0, dx_right=-12.0), 0.90),
            (0, 12, 'LO?', _shift_poly(box, dx_left=36.0), 0.93),
            (0, 14, '...LO?', box, 0.97),
            (0, 30, '...LO?', box, 0.99),
            (0, 50, '...LO?', box, 0.99),
            (0, 64, '', box, 0.0),
        ]
        for refine in (True, False):
            v = _setup_video(clip, events, refine=refine)
            _run_subtitles(v)
            self.assertEqual(len(v.pred_subs), 1, f'Chain of short variants should merge (refine={refine})')
            self.assertEqual(v.pred_subs[0].text, '...LO?')

    def test_protections_real_gap_diff_body_pure_punct_spatial_and_hard_switch(self) -> None:
        # 1. Real blank gap
        clip_gap = self.dir / 'gap.mp4'
        box_g, _ = _make_clip(clip_gap, [
            ('HELLO', 44, 200, 200, 350, 350, None),
            ('HELLO?', 44, 650, 650, 1500, 1500, None),
        ], closing_ms=1800)
        events_gap = [
            (0, 7, 'HELLO', box_g, 0.96),
            (0, 12, '', box_g, 0.0),
            (0, 20, 'HELLO?', box_g, 0.98),
            (0, 35, 'HELLO?', box_g, 0.98),
            (0, 46, '', box_g, 0.0),
        ]
        for refine in (True, False):
            v = _setup_video(clip_gap, events_gap, refine=refine)
            _run_subtitles(v)
            self.assertEqual(len(v.pred_subs), 2, f'Real blank gap must stay split (refine={refine})')

        # 2. Distinct body text even when <= 300 ms
        clip_diff = self.dir / 'diff_body.mp4'
        box_d, _ = _make_clip(clip_diff, [
            ('ALL', 44, 300, 300, 420, 420, None),
            ('BEO', 44, 420, 420, 1400, 1400, None),
        ], closing_ms=1700)
        events_diff = [
            (0, 10, 'ALL', box_d, 0.96),
            (0, 13, 'BEO', box_d, 0.98),
            (0, 30, 'BEO', box_d, 0.98),
            (0, 43, '', box_d, 0.0),
        ]
        for refine in (True, False):
            v = _setup_video(clip_diff, events_diff, refine=refine)
            _run_subtitles(v)
            self.assertEqual(len(v.pred_subs), 2)

        # 3. Pure punctuation subtitles must never merge (use < 80% raw similarity so legacy doesn't merge)
        clip_punct = self.dir / 'pure_punct.mp4'
        box_p, = _make_clip(clip_punct, [('...???', 44, 300, 300, 1400, 1400, None)], closing_ms=1700)
        events_punct = [
            (0, 10, '...', box_p, 0.95),
            (0, 13, '...???', box_p, 0.98),
            (0, 30, '...???', box_p, 0.98),
            (0, 43, '', box_p, 0.0),
        ]
        for refine in (True, False):
            v = _setup_video(clip_punct, events_punct, refine=refine)
            _run_subtitles(v)
            self.assertEqual(len(v.pred_subs), 2, f'Pure punctuation must not merge (refine={refine})')

        # 4. Different spatial position (same body, <= 300 ms, different speaker X position)
        clip_pos = self.dir / 'diff_pos.mp4'
        box_left, box_right = _make_clip(clip_pos, [
            ('LO', 44, 300, 300, 450, 450, 16),
            ('...LO?', 44, 450, 450, 1500, 1500, 180),
        ], closing_ms=1800)
        events_pos = [
            (0, 10, 'LO', box_left, 0.97),
            (0, 14, '...LO?', box_right, 0.98),
            (0, 30, '...LO?', box_right, 0.98),
            (0, 46, '', box_right, 0.0),
        ]
        for refine in (True, False):
            v = _setup_video(clip_pos, events_pos, refine=refine)
            _run_subtitles(v)
            self.assertEqual(len(v.pred_subs), 2, f'Different spatial X must not merge (refine={refine})')

        # 5. Distinct full-brightness punctuation change (hard cut from "LO?" to "LO!!!")
        clip_swap = self.dir / 'punct_swap.mp4'
        box_q, box_e = _make_clip(clip_swap, [
            ('LO?', 44, 300, 300, 480, 480, 80),
            ('LO!!!', 44, 480, 480, 1500, 1500, 80),
        ], closing_ms=1800)
        events_swap = [
            (0, 10, 'LO?', box_q, 0.98),
            (0, 12, 'LO?', box_q, 0.98),
            (0, 15, 'LO!!!', box_e, 0.99),
            (0, 30, 'LO!!!', box_e, 0.99),
            (0, 46, '', box_e, 0.0),
        ]
        v_swap = _setup_video(clip_swap, events_swap, refine=True)
        _run_subtitles(v_swap)
        self.assertEqual(len(v_swap.pred_subs), 2)
        self.assertEqual([s.text for s in v_swap.pred_subs], ['LO?', 'LO!!!'])

    def test_vfr_exact_300ms_and_different_zones(self) -> None:
        clip_vfr = self.dir / 'vfr.mp4'
        box, = _make_clip(clip_vfr, [('HELLO?', 44, 200, 300, 1200, 1400, None)],
                          frame_deltas_ms=[50, 50, 50, 50, 50, 50], closing_ms=1600)
        # With 50ms deltas: frames 4..9 = 6 frames = 300ms (4*50=200ms to 10*50=500ms -> 300.0ms)
        events = [
            (0, 4, 'HELLO', box, 0.94),
            (0, 10, 'HELLO?', box, 0.99),
            (0, 20, 'HELLO?', box, 0.99),
            (0, 29, '', box, 0.0),
        ]
        v = _setup_video(clip_vfr, events, refine=True)
        _run_subtitles(v)
        self.assertEqual(len(v.pred_subs), 1)
        self.assertEqual(v.pred_subs[0].text, 'HELLO?')

        # Different zones must never merge
        events_2z = [
            (0, 4, 'HELLO', box, 0.96),
            (0, 9, '', box, 0.0),
            (1, 10, 'HELLO?', box, 0.99),
            (1, 20, 'HELLO?', box, 0.99),
            (1, 29, '', box, 0.0),
        ]
        v2 = _setup_video(clip_vfr, events_2z, refine=True, zones=2)
        _run_subtitles(v2, ass=True, animate=False)
        self.assertEqual(len(v2.pred_subs), 2)

    def test_text_selection_prefers_stable_reliable_over_hallucinated_punct(self) -> None:
        clip = self.dir / 'text_guard.mp4'
        box, = _make_clip(clip, [('LO?', 44, 300, 450, 1600, 1800, None)], closing_ms=2100)
        events = [
            (0, 10, 'LO???', _shift_poly(box, dx_right=24.0), 0.78),
            (0, 15, 'LO?', box, 0.99),
            (0, 25, 'LO?', box, 0.99),
            (0, 35, 'LO?', box, 0.99),
            (0, 45, 'LO?', box, 0.99),
            (0, 56, '', box, 0.0),
        ]
        v = _setup_video(clip, events, refine=True)
        _run_subtitles(v)
        self.assertEqual(len(v.pred_subs), 1)
        self.assertEqual(v.pred_subs[0].text, 'LO?')


if __name__ == '__main__':
    unittest.main()
