"""Unit tests for overlapping duplicate track deduplication and zero-visibility tail plateau trimming."""
from __future__ import annotations

import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'CLI'))

from videocr.models import PredictedFrames, PredictedSubtitle, PredictedText
from videocr.temporal_refinement import (
    Track,
    _dedupe_overlapping_duplicate_tracks,
    _overlap_text_equivalent,
)
from videocr.video import Video
from videocr.visibility import (
    EndpointReview,
    FrameVisibility,
    TrackVisibilityProfile,
    VisibilityConfig,
    trim_zero_visibility_tail_plateau,
)


def _make_sub(start: int, end_excl: int, text: str, rect: tuple[int, int, int, int], zone: int = 0) -> PredictedSubtitle:
    x0, y0, x1, y1 = rect
    box = [[x0, y0], [x1, y0], [x1, y1], [x0, y1]]
    frames = [
        PredictedFrames('hayai', i, [[(box, (text, 0.95))]], 0.75, zone, 'japan', False)
        for i in range(start, end_excl)
    ]
    sub = PredictedSubtitle(frames=frames, zone_index=zone, sim_threshold=80, lang='japan', language_model=None)
    sub.finalize_text(False)
    return sub


def _make_track(start: int, end_excl: int, text: str, rect: tuple[int, int, int, int], *, verified: bool = True, zone: int = 0) -> Track:
    sub = _make_sub(start, end_excl, text, rect, zone=zone)
    return Track(
        subtitle=sub,
        original=(start, end_excl),
        start=start,
        end=end_excl,
        verified=verified,
        baseline_text=text,
    )


def _make_fv(frame: int, vis: float, raw: float, state: str = 'transition') -> FrameVisibility:
    return FrameVisibility(
        frame=frame,
        display_index=frame,
        pts_ms=frame * 33.333,
        visibility=vis,
        raw_response=raw,
        calibrated_response=raw,
        background_baseline=0.0,
        background_noise=0.001,
        control_response=0.01,
        block_support=1.0,
        positive_block_fraction=1.0,
        spatial_consistency=1.0,
        template_agreement=None,
        prev_interference=0.0,
        next_interference=0.0,
        reliability=0.8,
        state=state,
    )


class TestOverlapDeduplication(unittest.TestCase):
    def test_text_equivalence_handles_combining_dakuten_and_punct(self):
        ok, rsn = _overlap_text_equivalent('え\u3099', 'え...')
        self.assertTrue(ok)
        self.assertEqual(rsn, 'combining_mark_stripped')
        ok2, _ = _overlap_text_equivalent('わかる。', '私達にも')
        self.assertFalse(ok2)

    def test_merges_overlapping_duplicate_tracks_and_tiny_adjacent_fragment(self):
        # Reproduces run2 #22 ('え゙' [10,52)), #23 ('え...' [52,53)), #24 ('え゙' [10,50))
        rect = (600, 30, 680, 70)
        t1 = _make_track(10, 52, 'え\u3099', rect)
        t2 = _make_track(52, 53, 'え...', rect)
        t3 = _make_track(10, 50, 'え\u3099', rect)
        stamps = [i * 33.333 for i in range(80)]
        spec = {'w': 1280, 'h': 86, 'ocr_w': 1280, 'ocr_h': 86}

        kept = _dedupe_overlapping_duplicate_tracks(
            None, [t1, t2, t3], None, spec, stamps, 80 * 33.333,
            0.75, False, False, coexisting=set(),
        )
        self.assertEqual(len(kept), 1)
        self.assertEqual((kept[0].start, kept[0].end), (10, 53))

    def test_protects_coexisting_and_spatially_distinct_overlaps(self):
        t_top = _make_track(10, 50, 'え\u3099', (600, 5, 680, 35))
        t_bot = _make_track(10, 50, 'え\u3099', (600, 50, 680, 80))
        stamps = [i * 33.333 for i in range(80)]
        spec = {'w': 1280, 'h': 86, 'ocr_w': 1280, 'ocr_h': 86}

        # Different vertical positions -> protected
        kept = _dedupe_overlapping_duplicate_tracks(
            None, [t_top, t_bot], None, spec, stamps, 80 * 33.333,
            0.75, False, False, coexisting=set(),
        )
        self.assertEqual(len(kept), 2)

        # Explicitly marked coexisting -> protected even if same rect
        t_a = _make_track(10, 50, 'え\u3099', (600, 30, 680, 70))
        t_b = _make_track(10, 50, 'え\u3099', (600, 30, 680, 70))
        kept_coex = _dedupe_overlapping_duplicate_tracks(
            None, [t_a, t_b], None, spec, stamps, 80 * 33.333,
            0.75, False, False, coexisting={(id(t_a), id(t_b))},
        )
        self.assertEqual(len(kept_coex), 2)

    def test_legacy_recovery_off_dedupes_overlapping_duplicates(self):
        v = object.__new__(Video)
        v.diagnostics = None
        v.observations = None
        v._get_subtitle_duration_sec = lambda s: (s.index_end - s.index_start + 1) * 0.033333

        rect = (600, 30, 680, 70)
        s1 = _make_sub(10, 52, 'え\u3099', rect)
        s2 = _make_sub(10, 50, 'え\u3099', rect)
        s3 = _make_sub(10, 50, '別の台詞', rect)
        out = v._dedupe_overlapping_duplicate_subtitles([s1, s2, s3], post_processing=False)
        self.assertEqual(len(out), 2)
        self.assertEqual(out[0].text, 'え\u3099')
        self.assertEqual(out[1].text, '別の台詞')


class TestZeroVisibilityTailPlateauTrim(unittest.TestCase):
    def _build_pair(self, close_fvs: list[FrameVisibility], *, reason: str = 'adjacent_track_competition', gap: int = 2):
        rect = (100, 20, 900, 70)
        t1 = _make_track(598, 757, 'わかる。', rect)
        t1.closing = SimpleNamespace(reason=reason)
        t2 = _make_track(757 + gap, 900, '私達にも', rect)
        t2.closing = SimpleNamespace(reason='weak_tail_ended')
        p1 = TrackVisibilityProfile(
            zone=0, track_index=0, original=(598, 757), preliminary=(598, 757), final=(598, 757),
            plateau_level=1.0, plateau_samples=10, opening_frames=[], closing_frames=close_fvs,
            opening_review=EndpointReview(preliminary_frame=598, final_frame=598),
            closing_review=EndpointReview(preliminary_frame=756, final_frame=756),
            first_visible=598, first_stable=608, last_stable=745, last_visible=756, has_interior_plateau=True,
        )
        p2 = TrackVisibilityProfile(
            zone=0, track_index=1, original=(757 + gap, 900), preliminary=(757 + gap, 900), final=(757 + gap, 900),
            plateau_level=1.0, plateau_samples=10, opening_frames=[], closing_frames=[],
            opening_review=EndpointReview(preliminary_frame=757 + gap, final_frame=757 + gap),
            closing_review=EndpointReview(preliminary_frame=899, final_frame=899),
            first_visible=757 + gap, first_stable=765 + gap, last_stable=890, last_visible=899, has_interior_plateau=True,
        )
        return [t1, t2], [p1, p2]

    def test_trims_two_trailing_zero_visibility_plateau_frames(self):
        # Reproduces run1 #3: 753=0.22, 754=0.1016, 755=0.0(0.1933), 756=0.0(0.1931), 757=0.0(0.1933)
        fvs = [
            _make_fv(753, 0.22, 0.42),
            _make_fv(754, 0.1016, 0.30),
            _make_fv(755, 0.0, 0.1933, state='uncertain'),
            _make_fv(756, 0.0, 0.1931, state='uncertain'),
            _make_fv(757, 0.0, 0.1933, state='invisible'),
        ]
        tracks, profiles = self._build_pair(fvs, reason='adjacent_track_competition', gap=2)
        trimmed = trim_zero_visibility_tail_plateau(tracks, profiles, VisibilityConfig())
        self.assertIn(id(tracks[0]), trimmed)
        self.assertEqual(tracks[0].end, 755)
        self.assertEqual(profiles[0].final, (598, 755))
        self.assertEqual(profiles[0].last_visible, 754)
        self.assertEqual(profiles[0].closing_review.reason, 'zero_visibility_plateau_trimmed')
        self.assertEqual(profiles[0].closing_review.shift_frames, -2)

    def test_does_not_trim_genuine_faint_slow_fade_tail(self):
        fvs = [
            _make_fv(753, 0.12, 0.30),
            _make_fv(754, 0.06, 0.24),
            _make_fv(755, 0.03, 0.21, state='faint_transition'),
            _make_fv(756, 0.015, 0.195, state='faint_transition'),
            _make_fv(757, 0.0, 0.18, state='invisible'),
        ]
        tracks, profiles = self._build_pair(fvs, reason='adjacent_track_competition', gap=2)
        trimmed = trim_zero_visibility_tail_plateau(tracks, profiles, VisibilityConfig())
        self.assertEqual(trimmed, {})
        self.assertEqual(tracks[0].end, 757)

    def test_does_not_trim_wide_gap_non_competed_edge(self):
        fvs = [
            _make_fv(753, 0.22, 0.42),
            _make_fv(754, 0.10, 0.30),
            _make_fv(755, 0.0, 0.1933, state='uncertain'),
            _make_fv(756, 0.0, 0.1931, state='uncertain'),
            _make_fv(757, 0.0, 0.1933, state='invisible'),
        ]
        tracks, profiles = self._build_pair(fvs, reason='weak_tail_ended', gap=20)
        trimmed = trim_zero_visibility_tail_plateau(tracks, profiles, VisibilityConfig())
        self.assertEqual(trimmed, {})
        self.assertEqual(tracks[0].end, 757)


if __name__ == '__main__':
    unittest.main()
