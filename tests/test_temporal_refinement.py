"""Regression tests for RGB recovery, ASS export, and the optional execution modes."""
from __future__ import annotations

import contextlib
import io
import json
import shutil
import subprocess
import sys
import tempfile
import unittest
from fractions import Fraction
from pathlib import Path
from unittest.mock import patch

import av
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'CLI'))

from videocr.api import save_subtitles_to_file
from videocr.ass_export import render_ass, select_format
from videocr.fade_estimation import FadeEstimate, estimate_fade
from videocr.models import PredictedFrames, PredictedSubtitle
from videocr.observations import PipelineObservations, RecognitionObservation, ZoneObservations
from videocr.stroke_template import StrokeResponse
from videocr.temporal_refinement import _ordered_boundary, _visual_identity, identity
from videocr.video import Video

GLYPHS = {
    'A': ('01110', '11011', '10001', '10001', '11111', '10001', '10001'),
    'B': ('11110', '10011', '10011', '11110', '10011', '10011', '11110'),
    'D': ('11110', '10011', '10001', '10001', '10001', '10011', '11110'),
    'E': ('11111', '10000', '10000', '11110', '10000', '10000', '11111'),
    'F': ('11111', '10000', '10000', '11110', '10000', '10000', '10000'),
    'H': ('10001', '10001', '10001', '11111', '10001', '10001', '10001'),
    'L': ('10000', '10000', '10000', '10000', '10000', '10000', '11111'),
    'O': ('01110', '11011', '10001', '10001', '10001', '11011', '01110'),
    'R': ('11110', '10001', '10001', '11110', '10100', '10010', '10001'),
    'T': ('11111', '00100', '00100', '00100', '00100', '00100', '00100'),
    'W': ('10001', '10001', '10001', '10101', '10101', '11011', '10001'),
}


def text_layer(text, width, height, y):
    glyphs = [np.asarray([[int(x) for x in row] for row in GLYPHS[c]], dtype=np.uint8) for c in text]
    glyphs = [np.pad(glyph, ((0, 0), (0, 1))) for glyph in glyphs]
    scale = max(2, height // 40)
    pixels = np.repeat(np.repeat(np.concatenate(glyphs, axis=1), scale, axis=0), scale, axis=1)
    h, w = pixels.shape
    x = (width - w) // 2
    mask = np.zeros((height, width), dtype=np.uint8)
    mask[y:y+h, x:x+w] = pixels
    padded = np.pad(mask, 1)
    outline = np.maximum.reduce([padded[1:-1, :-2], padded[1:-1, 2:], padded[:-2, 1:-1], padded[2:, 1:-1], mask])
    color = np.where(mask[:, :, None], np.asarray([243, 224, 170]), np.asarray([13, 17, 26]))
    return outline[:, :, None], color, [[x, y], [x+w, y], [x+w, y+h], [x, y+h]]


def synthetic_clip(path, cues, *, width=288, height=112, hz=30, variable=False, moving=False,
                   opening_ms=0, closing_ms=3600, pts_offset_ms=0, cut_ms=None):
    """Render outlined glyphs onto a moving YUV420P H.264 background."""
    x, y = np.meshgrid(np.arange(width), np.arange(height))
    layers = [(text_layer(text, width, height, baseline), start, full, fade, end, curve)
              for text, baseline, start, full, fade, end, curve in cues]
    unit = Fraction(1, 1000)
    with av.open(str(path), 'w') as container:
        stream = container.add_stream('libx264', rate=hz)
        stream.width, stream.height, stream.pix_fmt = width, height, 'yuv420p'
        stream.codec_context.time_base = unit
        stream.options = {'crf': '25', 'preset': 'ultrafast', 'bf': '0'}
        t = opening_ms
        index = 0
        while t < closing_ms:
            k = index if moving else 0
            shift = 7 if cut_ms is not None and t >= cut_ms else 0
            scene = 62 + 20 * np.sin((x + k * 5 + shift * 23) / 26) + 10 * np.cos((y - k * 2) / 15)
            # Moving high-contrast shapes and chroma provide distractors.
            scene += 28 * ((x // 26 + y // 18 + shift + k // 3) % 4 == 0)
            rgb = np.stack((scene, scene + 8, scene * .74 + 18), axis=-1)
            for (mask, color, _), start, full, fade, end, curve in layers:
                if not start <= t < end:
                    continue
                ramp = 1 if t >= full else (t - start) / max(1, full - start)
                if t >= fade and end > fade:
                    ramp = min(ramp, (end - t) / (end - fade))
                blend = mask * ramp**curve
                rgb = rgb * (1 - blend) + color * blend
            frame = av.VideoFrame.from_ndarray(np.rint(rgb).astype(np.uint8), format='rgb24')
            frame.pts = t + pts_offset_ms
            frame.time_base = unit
            for packet in stream.encode(frame):
                container.mux(packet)
            index += 1
            if variable:
                t += (24, 35, 29, 47, 21)[index % 5]
            else:
                t = opening_ms + round(index * 1000 / hz)
        for packet in stream.encode():
            container.mux(packet)
    return [layer[0][2] for layer in layers]


def mock_recognition(path, events, *, zones=1):
    """Simulate recognition at selected clear or incorrect OCR frames."""
    v = Video(str(path), '', '', '', '', '')
    v.refine_subtitle_tracks = True
    v.validated_zones = [
        dict(w=v.width, h=v.height, crop_str=f'{v.width}:{v.height}:0:0',
             scale_str=f'{v.width}:{v.height}:flags=area:threads=1', midpoint_y=v.height * (.8 - z * .6))
        for z in range(zones)
    ]
    v.observations = obs = PipelineObservations([ZoneObservations() for _ in range(zones)], 'paddleocr', .75)
    with av.open(str(path)) as container:
        stream = container.streams.video[0]
        for i, frame in enumerate(container.decode(stream)):
            v.frame_timestamps[i] = float(frame.pts * stream.time_base * 1000)
            obs.source_pts[i] = frame.pts
            obs.terminal_ms = v.frame_timestamps[i] + float(frame.duration * stream.time_base * 1000)
    v.avg_frame_duration_ms = np.mean(np.diff(list(v.frame_timestamps.values())))
    output = [[] for _ in range(zones)]
    for zone, time_ms, text, box, confidence in events:
        index = min(v.frame_timestamps, key=lambda i: abs(v.frame_timestamps[i] - v.start_time_offset_ms - time_ms))
        data = [[box, [text, confidence]]] if text else []
        predicted = PredictedFrames('paddleocr', index, [data], .75, zone, 'en', False)
        output[zone].append(predicted)
        if data:
            obs.zones[zone].recognition[index] = RecognitionObservation(index, index, (index,))
            obs.record_recognition(zone, index, data, predicted.text, predicted.confidence, [box])
    for frames in output:
        frames.sort(key=lambda f: f.start_index)
        for left, right in zip(frames, frames[1:]):
            left.end_index = right.start_index - 1
        if frames:
            frames[-1].end_index = len(v.frame_timestamps) - 1
    v.pred_frames_zone1 = output[0]
    v.pred_frames_zone2 = output[1] if zones > 1 else []
    return v


def subtitles(v, animate=False, ass=False):
    with contextlib.redirect_stdout(io.StringIO()):
        return v.get_subtitles(80, .18, 'en', False, 0, [None, None],
                               subtitle_format='ass' if ass else 'srt', restore_fade_animation=animate)


class FadeRecoveryTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.directory = Path(self.temp.name)

    def test_compressed_sequences(self):
        cases = [
            # fade-in, fade-out, fps, moving, curve, variable timing
            (0, 0, 30, False, 1., False),
            (40, 0, 30, False, 1., False),
            (100, 0, 60, False, 1., False),
            (0, 200, 30, False, 1., False),
            (200, 200, 60, True, 1., False),
            (500, 500, 30, True, 1.4, True),
            (1000, 1000, 30, False, 1., False),
            (1350, 600, 24, False, 1.3, False),
        ]
        for i, (fade_in, fade_out, hz, moving, curve, variable) in enumerate(cases):
            with self.subTest(fade_in=fade_in, fade_out=fade_out, hz=hz):
                video = self.directory / f'case-{i}.mp4'
                start, end = 400, 3100
                full, fade = start + fade_in, end - fade_out
                box, = synthetic_clip(video, [('HELLO', 63, start, full, fade, end, curve)],
                                       hz=hz, moving=moving, variable=variable, pts_offset_ms=1000 if variable else 0,
                                       width=384 if variable else 288, height=120 if variable else 112)
                events = [(0, full + 75, 'HELLO', box, .99), (0, fade - 80, 'HELLO', box, .98),
                          (0, fade + 40, '', box, 0.)]
                v = mock_recognition(video, events)
                v.refine_subtitle_tracks = False
                v.observations = None
                legacy = subtitles(v)
                self.assertIn('HELLO', legacy)
                v = mock_recognition(video, events)
                with patch('videocr.fade_estimation.estimate_fade', side_effect=AssertionError('animation was called')):
                    refined = subtitles(v)
                baseline = [(s.index_start, s.index_end, s.text) for s in v.pred_subs]
                self.assertEqual(len(baseline), 1)
                self.assertNotIn(r'\fad', refined)
                ass = subtitles(v, animate=True, ass=True)
                self.assertEqual(baseline, [(s.index_start, s.index_end, s.text) for s in v.pred_subs])
                sub, = v.pred_subs
                time_start, time_end = v._get_subtitle_ms_times(sub)
                errors = time_start - start, time_end - end
                statuses = sub.fade_in.status, sub.fade_out.status
                measured = sub.fade_in.duration_ms, sub.fade_out.duration_ms
                if SHOW_METRICS:
                    print('synthetic', (fade_in, fade_out, hz, moving, curve, variable),
                          'boundary errors', [round(x, 1) for x in errors], 'animation', statuses, measured)
                self.assertLessEqual(max(abs(x) for x in errors), max(180, fade_in * .25))
                if not fade_in and not fade_out:
                    self.assertNotIn(r'\fad', ass)
                    self.assertEqual(statuses, ('hard_cut', 'hard_cut'))
                if fade_in >= 100 and not moving:
                    self.assertEqual(statuses[0], 'estimated')
                if fade_out >= 200 and not moving:
                    self.assertEqual(statuses[1], 'estimated')

    def test_fragment_and_similar_switch(self):
        path = self.directory / 'switch.mp4'
        cues = [('HELLO', 63, 400, 520, 1600, 1600, 1.),
                ('HELLA', 63, 1600, 1600, 2750, 2750, 1.)]
        a, b = synthetic_clip(path, cues, cut_ms=1500)
        events = [(0, 470, 'ELLO', a, .99), (0, 560, 'HELLO', a, .99), (0, 1470, 'HELLO', a, .99),
                  (0, 1600, 'HELLA', b, .99), (0, 2050, 'HELLA', b, .98), (0, 2750, '', b, 0.)]
        v = mock_recognition(path, events)
        text = subtitles(v, animate=True, ass=True)
        self.assertIn('HELLO', text)
        self.assertIn('HELLA', text)
        self.assertNotIn(',,ELLO', text)
        a_sub, b_sub = v.pred_subs
        self.assertAlmostEqual(v._get_subtitle_ms_times(a_sub)[1], 1600, delta=45)
        self.assertAlmostEqual(v._get_subtitle_ms_times(b_sub)[0], 1600, delta=45)

    def test_repeated_text_with_real_blank(self):
        path = self.directory / 'repeat.mp4'
        cues = [('HELLO', 63, 400, 400, 1200, 1200, 1.),
                ('HELLO', 63, 1300, 1300, 2300, 2300, 1.)]
        a, b = synthetic_clip(path, cues)
        v = mock_recognition(path, [(0, 420, 'HELLO', a, .99), (0, 1200, '', a, 0.),
                                    (0, 1320, 'HELLO', b, .98), (0, 2300, '', b, 0.)])
        subtitles(v)
        one, two = v.pred_subs
        self.assertAlmostEqual(v._get_subtitle_ms_times(one)[1], 1200, delta=35)
        self.assertAlmostEqual(v._get_subtitle_ms_times(two)[0], 1300, delta=35)

    def test_crossfade_without_replaying_overlapping_events(self):
        path = self.directory / 'crossfade.mp4'
        cues = [('HELLO', 59, 400, 400, 1200, 1710, 1.),
                ('WORLD', 66, 1310, 1650, 2500, 2500, 1.)]
        a, b = synthetic_clip(path, cues)
        v = mock_recognition(path, [(0, 500, 'HELLO', a, .99), (0, 1200, 'HELLO', a, .99),
                                    (0, 1500, 'WORLD', b, .97), (0, 1770, 'WORLD', b, .99),
                                    (0, 2500, '', b, 0.)])
        ass = subtitles(v, animate=True, ass=True)
        old, new = v.pred_subs
        self.assertEqual((old.text, new.text), ('HELLO', 'WORLD'))
        self.assertGreater(v._get_subtitle_ms_times(old)[1], v._get_subtitle_ms_times(new)[0])
        self.assertEqual(ass.count('Dialogue:'), 2)

    def test_analysis_only_and_short_cue_at_clip_edges(self):
        path = self.directory / 'edges.mp4'
        cues = [('HELLO', 53, 0, 0, 900, 900, 1.),
                ('WORLD', 65, 1620, 1620, 1667, 1667, 1.)]
        a, b = synthetic_clip(path, cues, closing_ms=1667)
        v = mock_recognition(path, [(0, 100, 'HELLO', a, .99), (0, 500, 'HELLO', a, .99),
                                    (0, 900, '', a, 0.), (0, 1633, 'WORLD', b, .99)])
        v.refine_subtitle_tracks = False
        with patch('videocr.temporal_refinement.refine_tracks', side_effect=AssertionError('recovery was called')):
            observed = v.observations
            v.observations = None
            expected = subtitles(v)
            v.observations = observed
        v.refinement_debug = str(self.directory / 'evidence.jsonl')
        self.assertEqual(subtitles(v), expected)
        records = [json.loads(line) for line in Path(v.refinement_debug).read_text(encoding='utf-8').splitlines()]
        self.assertTrue(any(record['type'] == 'response' for record in records))
        self.assertEqual(records[0]['extra_ocr_calls'], 0)
        v.refine_subtitle_tracks = True
        subtitles(v, animate=True, ass=True)
        self.assertEqual(v.pred_subs[0].visible_start, 0.)
        self.assertEqual(v.pred_subs[0].fade_in.status, 'unknown')
        self.assertEqual(v.pred_subs[-1].text, 'WORLD')
        self.assertEqual(v.pred_subs[-1].fade_out.status, 'unknown')

    def test_multiline_and_dual_zone_on_compressed_frames(self):
        path = self.directory / 'multiple.mp4'
        cues = [('HELLO', 56, 400, 600, 2100, 2100, 1.),
                ('WORLD', 80, 400, 600, 2100, 2100, 1.),
                ('ALERT', 16, 850, 850, 1950, 2180, 1.)]
        a, b, c = synthetic_clip(path, cues)
        events = [(0, 680, 'HELLO', a, .99), (0, 1300, 'HELLO', a, .98), (0, 2140, '', a, 0.),
                  (1, 900, 'ALERT', c, .99), (1, 1750, 'ALERT', c, .98), (1, 1950, '', c, 0.)]
        v = mock_recognition(path, events, zones=2)
        for frame in v.pred_frames_zone1:
            if frame.text:
                data = [[a, ['HELLO', .99]], [b, ['WORLD', .99]]]
                multiline = PredictedFrames('paddleocr', frame.start_index, [data], .75, 0, 'en', False)
                frame.text, frame.lines = multiline.text, multiline.lines
                v.observations.record_recognition(0, frame.start_index, data, frame.text, frame.confidence, [a, b])
        content = subtitles(v, animate=True, ass=True)
        self.assertEqual(len(v.pred_subs), 2)
        self.assertIn(r'HELLO\NWORLD', content)
        self.assertIn('ALERT', content)
        self.assertEqual(content.count(r'\fad('), 2)
        self.assertEqual(content.count('Dialogue:'), 2)

    def test_ass_format_animation_and_dual_zone(self):
        a = PredictedSubtitle([], 0, 80, 'en', None)
        b = PredictedSubtitle([], 1, 80, 'en', None)
        a.text = 'はあ？ {tag}, ' + r'\N' + '\n字幕'
        b.text = 'Second zone'
        a.fade_in = FadeEstimate('estimated', 100, 101.5, .95)
        a.fade_out = FadeEstimate('unknown', 99, None, None)
        times = {0: (1.5, 120.5), 1: (50.5, 211.5)}
        output = render_ass([a, b], lambda sub: times[sub.zone_index], 384, 120,
                            [{'midpoint_y': 95}, {'midpoint_y': 20}], [None, None], True)
        self.assertEqual(output.count('Dialogue:'), 2)
        self.assertEqual(output.count(r'\fad('), 1)
        self.assertIn(r'\fad(102,0)', output)
        self.assertIn(r'\{tag\}', output)
        self.assertIn(r'\N字幕', output)
        self.assertIn('PlayResX: 384', output)
        executable = shutil.which('ffmpeg')
        if executable:
            (self.directory / 'output.ass').write_text(output, encoding='utf-8')
            subprocess.run([executable, '-hide_banner', '-loglevel', 'error', '-f', 'lavfi',
                            '-i', 'color=s=384x120:d=0.25', '-vf', 'ass=output.ass', '-f', 'null', '-'],
                           cwd=self.directory, check=True, capture_output=True)

    def test_api_option_validation_and_plain_ass(self):
        target = self.directory / 'out.ass'
        with self.assertRaisesRegex(ValueError, 'requires ASS'):
            save_subtitles_to_file('video.mp4', target, restore_fade_animation=True)
        with self.assertRaisesRegex(ValueError, 'debug file must differ'):
            save_subtitles_to_file('video.mp4', target, refinement_debug=str(target))
        with (patch('videocr.api.utils.find_executable', return_value='ocr'),
              patch('videocr.api.utils.perform_hardware_check'),
              patch('videocr.api.utils.resolve_model_dirs', return_value=('', '', '')),
              patch('videocr.api.Video') as video):
            video.return_value.get_subtitles.return_value = '[Script Info]\n'
            save_subtitles_to_file('video.mp4', target)
        self.assertEqual(target.read_text(encoding='utf-8'), '[Script Info]\n')
        self.assertFalse(video.return_value.run_ocr.call_args.kwargs['refine_subtitle_tracks'])
        self.assertEqual(video.return_value.get_subtitles.call_args.kwargs['subtitle_format'], 'ass')
        self.assertFalse(video.return_value.get_subtitles.call_args.kwargs['restore_fade_animation'])

    def test_isolated_numeric_background_keeps_old_interval(self):
        path = self.directory / 'numeric.mp4'
        box, = synthetic_clip(path, [('HELLO', 63, 850, 850, 2000, 2000, 1.)], moving=True)
        v = mock_recognition(path, [(0, 300, '17', box, .99), (0, 333, '', box, 0.),
                                    (0, 900, 'HELLO', box, .99), (0, 2000, '', box, 0.)])
        subtitles(v, animate=True, ass=True)
        number, dialogue = v.pred_subs
        self.assertEqual((number.text, dialogue.text), ('17', 'HELLO'))
        self.assertAlmostEqual(number.visible_end_exclusive - number.visible_start, 33, delta=1)
        self.assertEqual(number.fade_in.status, 'unknown')

    def test_ocr_jitter_not_split_and_no_false_early_start(self):
        path = self.directory / 'jitter.mp4'
        cues = [('WORLD', 63, 100, 100, 400, 400, 1.),
                ('HELLO', 63, 750, 900, 2900, 2900, 1.)]
        a, b = synthetic_clip(path, cues, moving=True, closing_ms=3400)
        # High-confidence OCR oscillates HELLO -> HELLA (sustained) -> HELLO while pixels stay HELLO.
        events = [
            (0, 150, 'WORLD', a, .99), (0, 350, 'WORLD', a, .99), (0, 410, '', a, 0.),
            (0, 820, 'HELLO', b, .99), (0, 1050, 'HELLO', b, .99), (0, 1200, 'HELLO', b, .99),
            (0, 1400, 'HELLA', b, .98), (0, 1550, 'HELLA', b, .98), (0, 1750, 'HELLA', b, .98),
            (0, 2000, 'HELLO', b, .99), (0, 2300, 'HELLO', b, .99), (0, 2750, 'HELLO', b, .99),
            (0, 2910, '', b, 0.),
        ]
        v = mock_recognition(path, events)
        subtitles(v)
        self.assertEqual([s.text for s in v.pred_subs], ['WORLD', 'HELLO'])
        world, hello = v.pred_subs
        self.assertAlmostEqual(v._get_subtitle_ms_times(world)[1], 400, delta=45)
        self.assertAlmostEqual(v._get_subtitle_ms_times(hello)[0], 750, delta=60)
        self.assertAlmostEqual(v._get_subtitle_ms_times(hello)[1], 2900, delta=45)

    def test_long_text_single_char_switch_preserved(self):
        path = self.directory / 'long_switch.mp4'
        cues = [('HELLOWORLD', 63, 300, 300, 1500, 1500, 1.),
                ('HELLOWORLA', 63, 1500, 1500, 2700, 2700, 1.)]
        a, b = synthetic_clip(path, cues, width=420, height=112, closing_ms=3100)
        events = [
            (0, 400, 'HELLOWORLD', a, .99), (0, 900, 'HELLOWORLD', a, .99), (0, 1380, 'HELLOWORLD', a, .99),
            (0, 1530, 'HELLOWORLA', b, .99), (0, 1950, 'HELLOWORLA', b, .99), (0, 2550, 'HELLOWORLA', b, .99),
            (0, 2720, '', b, 0.),
        ]
        v = mock_recognition(path, events)
        subtitles(v)
        self.assertEqual([s.text for s in v.pred_subs], ['HELLOWORLD', 'HELLOWORLA'])
        first, second = v.pred_subs
        self.assertAlmostEqual(v._get_subtitle_ms_times(first)[1], 1500, delta=45)
        self.assertAlmostEqual(v._get_subtitle_ms_times(second)[0], 1500, delta=45)

    def test_bridge_across_disjoint_background_misrecognition(self):
        path = self.directory / 'bridge_bg.mp4'
        cues = [('HELLO', 63, 400, 400, 2500, 2500, 1.)]
        box, = synthetic_clip(path, cues, moving=True, closing_ms=3000)
        # Disjoint box on the far right (moving background only, no text rendered there).
        bg_box = [[235, 10], [278, 10], [278, 42], [235, 42]]
        events = [
            (0, 500, 'HELLO', box, .99), (0, 1100, 'HELLO', box, .99), (0, 1400, 'HELLO', box, .99),
            (0, 1467, 'W', bg_box, .89),
            (0, 1500, 'HELLO', box, .99), (0, 1750, 'HELLO', box, .99), (0, 2400, 'HELLO', box, .99),
            (0, 2510, '', box, 0.),
        ]
        v = mock_recognition(path, events)
        subtitles(v)
        self.assertEqual(len(v.pred_subs), 1)
        hello, = v.pred_subs
        self.assertEqual(hello.text, 'HELLO')
        self.assertAlmostEqual(v._get_subtitle_ms_times(hello)[0], 400, delta=45)
        self.assertAlmostEqual(v._get_subtitle_ms_times(hello)[1], 2500, delta=45)

    def test_bridge_preserves_independent_coexisting_text(self):
        path = self.directory / 'bridge_coexist.mp4'
        cues = [('HELLO', 68, 400, 400, 2500, 2500, 1.),
                ('ALERT', 14, 1300, 1300, 1500, 1500, 1.)]
        main_box, popup_box = synthetic_clip(path, cues, width=320, height=120, closing_ms=3000)
        # OCR temporarily misses HELLO and reads the independent top text ALERT for 150ms.
        events = [
            (0, 500, 'HELLO', main_box, .99), (0, 1100, 'HELLO', main_box, .99), (0, 1267, 'HELLO', main_box, .99),
            (0, 1333, 'ALERT', popup_box, .98), (0, 1400, 'ALERT', popup_box, .98),
            (0, 1500, 'HELLO', main_box, .99), (0, 2200, 'HELLO', main_box, .99),
            (0, 2510, '', main_box, 0.),
        ]
        v = mock_recognition(path, events)
        subtitles(v)
        texts = [s.text for s in v.pred_subs]
        self.assertEqual(texts, ['HELLO', 'ALERT'])
        hello, alert = v.pred_subs
        self.assertAlmostEqual(v._get_subtitle_ms_times(hello)[0], 400, delta=45)
        self.assertAlmostEqual(v._get_subtitle_ms_times(hello)[1], 2500, delta=45)
        self.assertAlmostEqual(v._get_subtitle_ms_times(alert)[0], 1300, delta=45)
        self.assertAlmostEqual(v._get_subtitle_ms_times(alert)[1], 1500, delta=45)

    def test_bridge_preserves_unverified_real_short_text(self):
        path = self.directory / 'bridge_short_real.mp4'
        cues = [('HELLO', 68, 400, 400, 2500, 2500, 1.),
                ('W', 14, 1330, 1330, 1470, 1470, 1.)]
        main_box, short_box = synthetic_clip(path, cues, width=320, height=120, closing_ms=3000)
        # Single-char 'W' with 1 recognition fails _anchor (verified=False), yet its real
        # rendered strokes persist across 4 frames and must coexist with bridged HELLO.
        events = [
            (0, 500, 'HELLO', main_box, .99), (0, 1100, 'HELLO', main_box, .99), (0, 1300, 'HELLO', main_box, .99),
            (0, 1367, 'W', short_box, .95),
            (0, 1467, 'HELLO', main_box, .99), (0, 2200, 'HELLO', main_box, .99),
            (0, 2510, '', main_box, 0.),
        ]
        v = mock_recognition(path, events)
        subtitles(v)
        self.assertEqual([s.text for s in v.pred_subs], ['HELLO', 'W'])
        hello, short = v.pred_subs
        self.assertAlmostEqual(v._get_subtitle_ms_times(hello)[0], 400, delta=45)
        self.assertAlmostEqual(v._get_subtitle_ms_times(hello)[1], 2500, delta=45)
        self.assertAlmostEqual(v._get_subtitle_ms_times(short)[0], 1367, delta=35)

    def test_small_units(self):
        self.assertEqual(select_format('out.ASS', None), 'ass')
        self.assertEqual(select_format('out.unknown', None), 'srt')
        self.assertEqual(_visual_identity('ぺット'), _visual_identity('ペット'))
        self.assertNotEqual(identity('ぺット'), identity('ペット'))
        self.assertEqual(_ordered_boundary([(1., -1.), (-1., -1.), (-1., 1.)]), (1, 2))
        self.assertEqual(_ordered_boundary([(1., -1.), (-1., 1.)]), (1, 1))
        samples = {
            i: StrokeResponse(response, np.array([response, response]), 1., 0., 0., .1, .025, 2 if response else 0)
            for i, response in enumerate((0., .14, .3, .7, 1., .7, .3, .14, 0.))
        }
        stamps = {i: i * 33.3 for i in samples}
        self.assertEqual(estimate_fade(samples, stamps, 1, 7, stamps[1], opening=True, uncertain=False).status, 'unknown')


SHOW_METRICS = '--metrics' in sys.argv
if __name__ == '__main__':
    if SHOW_METRICS:
        sys.argv.remove('--metrics')
    unittest.main()
