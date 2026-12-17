"""No model download or GPU required."""

import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "CLI"))
from videocr import temporal_refinement as tr, utils
from videocr.hayai import decide, infer, partial_support, read_results, runtime, visible_dots
from videocr.line_crops import bounds, png, polygon, rows, source_zone
from videocr.models import PredictedFrames, PredictedSubtitle
from videocr.observations import FrameObservation
from test_temporal_refinement import mock_recognition, synthetic_clip, subtitles


class Core(unittest.TestCase):
    def test_gui_progress_counts_complete_lines_and_validates_final_result(self):
        with tempfile.TemporaryDirectory() as tmp:
            job = Path(tmp)
            records = [{"id": i} for i in range(3)]
            chunks = iter([b'{"id":2}\n{"id":', b'0}\n', b'{"id":1}\n'])

            def poll():
                chunk = next(chunks, None)
                if chunk is None:
                    return 0
                with (job / "results.jsonl").open("ab") as fp:
                    fp.write(chunk)
                return 0 if chunk == b'{"id":1}\n' else None

            worker = SimpleNamespace(poll=poll, returncode=0)
            with (
                patch("videocr.hayai.runtime", return_value=(job, job)),
                patch("videocr.hayai.subprocess.Popen", return_value=worker),
                patch("videocr.hayai.time.sleep"),
                patch("builtins.print") as output,
            ):
                infer(job, job, records, False)
            self.assertEqual(
                [call.args[0] for call in output.call_args_list],
                [
                    "Starting Hayai (verifying and loading model)...",
                    *(f"Step 3/3: Performing OCR on image {i} of 3" for i in range(4)),
                ],
            )

    def test_infer_reports_worker_stage_transitions_before_ocr(self):
        with tempfile.TemporaryDirectory() as tmp:
            job = Path(tmp)
            records = [{"id": 0}, {"id": 1}]
            events = iter([
                ("log", b"HAYAI_STAGE:planning_batches\n"),
                ("log", b"HAYAI_STAGE:ocr_started\n"),
                ("res", b'{"id":0}\n'),
                ("res", b'{"id":1}\n'),
            ])

            def poll():
                ev = next(events, None)
                if ev is None:
                    return 0
                kind, data = ev
                if kind == "log":
                    with (job / "worker.log").open("ab") as fp:
                        fp.write(data)
                    return None
                with (job / "results.jsonl").open("ab") as fp:
                    fp.write(data)
                return 0 if data == b'{"id":1}\n' else None

            worker = SimpleNamespace(poll=poll, returncode=0)
            with (
                patch("videocr.hayai.runtime", return_value=(job, job)),
                patch("videocr.hayai.subprocess.Popen", return_value=worker),
                patch("videocr.hayai.time.sleep"),
                patch("builtins.print") as output,
            ):
                infer(job, job, records, False)
            self.assertEqual(
                [call.args[0] for call in output.call_args_list],
                [
                    "Starting Hayai (verifying and loading model)...",
                    "Planning Hayai OCR batches for 2 image(s)...",
                    "Step 3/3: Performing OCR on image 0 of 2",
                    "Step 3/3: Performing OCR on image 1 of 2",
                    "Step 3/3: Performing OCR on image 2 of 2",
                ],
            )

    def test_export_lines_reports_progress(self):
        from contextlib import nullcontext
        from videocr import line_crops

        with tempfile.TemporaryDirectory() as tmp:
            obs = SimpleNamespace(
                zones=[
                    SimpleNamespace(
                        recognition={
                            0: SimpleNamespace(source=0),
                            5: SimpleNamespace(source=5),
                        }
                    )
                ]
            )
            video = SimpleNamespace(
                path="dummy.mp4",
                observations=obs,
                validated_zones=[{"crop_str": "10:10:0:0", "w": 10, "h": 10}],
            )
            fake_reader = SimpleNamespace(decoded=2, converted=2, peak_cache_bytes=0)
            rgb = np.zeros((4, 4, 3), dtype=np.uint8)
            seen = []

            def fake_records(_video, _reader, _z, event, _integrated):
                yield {"id": f"f{event.source}"}, rgb

            with (
                patch("videocr.line_crops.WindowFrames", return_value=nullcontext(fake_reader)),
                patch("videocr.line_crops.line_records", side_effect=fake_records),
            ):
                records = line_crops.export_lines(
                    video,
                    tmp,
                    progress=lambda done, total: seen.append((done, total)),
                )
            self.assertEqual(len(records), 2)
            self.assertEqual(seen[0], (0, 2))
            self.assertEqual(seen[-1], (2, 2))

    def test_contested_blank_needs_separation_and_short_frame_time(self):
        image = np.zeros((4, 4), dtype=np.uint8)
        reader = SimpleNamespace(read=lambda ids, zones: {(0, i): image for i in ids})
        for gap, step, strength, expected in [(1, 33, .06, 3), (2, 33, .06, 2),
                                              (1, 80, .06, 2), (1, 33, .02, 2)]:
            vote = dict(previous=-.01, following=-.09, distinct=(strength, .001))
            left = SimpleNamespace(zone=0, opening=False, visual_only=True,
                                   competition={1: dict(distinct=(.19, 0)), 2: vote},
                                   template=SimpleNamespace(background_count=4),
                                   responses={2: SimpleNamespace(level=2, support=.95)},
                                   interior=set(), accepted={1, 2}, anchor=SimpleNamespace(source=1))
            a = SimpleNamespace(closing=left, end=2)
            b = SimpleNamespace(opening=SimpleNamespace(competition={2: vote}), start=2+gap)
            tr._diagnose_blank(reader, a, b, SimpleNamespace(recognition={}), [0, step, 2*step])
            self.assertEqual(a.end, expected)

    def test_clipped_segment_needs_same_row_peer(self):
        rows = [dict(id=str(i), group=i, zone=0, source=i, row=0, pts_ms=i*30,
                     det_score=.8, neighbors=[.96, .97], core=(90, 0, 220, 20),
                     crop=(85, 0, 225, 22), strength=20, points=False) for i in range(6)]
        raw = dict(text="subtitle", mean_logp=-.08, stop="eos", special=[], repetitive=False)
        results = {r["id"]: raw for r in rows}
        results["5"] = dict(raw, text="variant")
        rows.append(dict(rows[0], id="peer", core=(10, 4, 75, 22), row=1))
        results["peer"] = dict(raw, text="title", mean_logp=-.01)
        decide(rows, results)
        self.assertFalse(rows[0]["accepted"])
        rows[-1]["row"] = 0
        decide(rows, results)
        self.assertEqual(rows[0]["decision"], "confirmed_row_segment")
        self.assertFalse(rows[1]["accepted"])

    def test_partial_is_timing_only_and_requires_local_consensus(self):
        main = dict(accepted=True, independent_sources=4, zone=0, source=8, pts_ms=280,
                    core=(20, 10, 160, 30), raw=dict(text="今日はいい天気"))
        row = dict(decision="unconfirmed", accepted=False, det_score=.51, strength=7, neighbors=[.7],
                   zone=0, source=10, pts_ms=350, core=(20, 10, 81, 30),
                   raw=dict(text="今日は", mean_logp=-.05))
        self.assertTrue(partial_support(row, main))
        self.assertFalse(row["accepted"])
        for changes in (dict(zone=1), dict(pts_ms=550), dict(source=8), dict(clipped=True),
                        dict(core=(100, 10, 158, 30)), dict(decision="decoder_warning"),
                        dict(raw=dict(text="今", mean_logp=-.01))):
            self.assertFalse(partial_support({**row, **changes}, main))
        self.assertFalse(partial_support(row, dict(main, independent_sources=2)))

    def test_uncalibrated_tail_cannot_replace_covering_mask(self):
        for covered in (True, False):
            main, tail = [tr.Track(SimpleNamespace(frames=[], text="abc"), interval, interval[0], end, "abc")
                          for interval, end in [((2, 20), 23), ((20, 21), 29)]]
            for track, count in [(main, 6), (tail, 0)]:
                track.closing = SimpleNamespace(template=SimpleNamespace(background_count=count),
                                                boundary=track.end, uncertain=False,
                                                accepted={20} if covered else set())
            tr._merge_track_pair(main, tail, None, .85, False, False)
            self.assertEqual(main.end, 23 if covered else 29)

    def test_exterior_static_plateau_only_stops_uncalibrated_mask(self):
        for count in (0, 3):
            edge = tr.Edge((5, 9), 0, True, 5, tr.Anchor(5, (), (), ()), 0, 9, (), ())
            edge.template = SimpleNamespace(background_count=count)
            edge.responses = {i: SimpleNamespace(level=2, value=.71 if i < 5 else 1.)
                              for i in range(9)}
            tr._scan(edge, [i * 33 for i in range(9)], 300)
            self.assertEqual(edge.boundary, 5 if not count else 0)

    def test_onset_requires_two_references_and_sustained_rise(self):
        rng = np.random.default_rng(42)
        clear = rng.integers(0, 256, (36, 80, 3), dtype=np.uint8)
        contour = clear.copy()
        contour[:, 32:] = 0
        images = {(0, i): a for i, a in enumerate(
            [contour, contour, clear // 16, clear // 4, clear // 2, clear, clear.copy()])}

        def onset():
            return tr._fine_onset(images, 0, (0, 0, 80, 36), (5, 6), list(range(5)))

        self.assertEqual(onset(), 2)
        images[0, 3] = contour
        self.assertIsNone(onset())
        images[0, 3] = clear // 4
        images[0, 6] = 255-clear
        self.assertIsNone(onset())
        images[0, 6] = clear
        images[0, 0] = clear // 16
        self.assertIsNone(onset())

    def test_partial_onset_never_crosses_missing_frames_or_long_vfr_gap(self):
        for missing, step, expected in [(True, 33, 0), (False, 50, 0), (False, 33, 3)]:
            edge = tr.Edge((5, 8), 0, True, 5, tr.Anchor(5, ((0, 0, 80, 36),), (), ()), 0, 8, (), ())
            edge.visual_only = True
            edge.boundary = 0
            edge.accepted = set(range(6))
            if missing:
                edge.accepted.remove(1)
            edge.responses = {i: SimpleNamespace(level=2, support=.5 if i<3 else 1, value=.8,
                              offset=(0, 0), blocks=[0, .8]) for i in range(8)}
            with patch.object(tr, '_fine_onset', return_value=3):
                tr._review_partial_onset(edge, [1000+step*i for i in range(8)],
                                         {(0, i): None for i in range(8)}, None)
            self.assertEqual(edge.boundary, expected)

    def test_seed_gap_both_directions(self):
        for opening in [True, False]:
            for invalid in [0, 1, None, 2]:
                source, base = (9, 1) if opening else (1, 9)
                edge = tr.Edge((1, 10), 0, opening, base, tr.Anchor(source, (), (), ()), 0, 11, (), ())
                edge.responses = {k: SimpleNamespace(level=2, value=0.8) for k in range(11)}
                if invalid is None:
                    edge.responses.pop(4)
                else:
                    edge.responses[4].level = invalid
                tr._scan(edge, [500 + i * 35 + (i % 2) * 2 for i in range(11)], 900)
                self.assertEqual(edge.seed, base)
                self.assertEqual(tr._edge_supported(edge, 5), invalid == 2)

    def test_mutual_or_long_cycle(self):
        for choices in [{0: 1, 1: 0}, {0: 1, 1: 2, 2: 0}, {0: 1, 1: 2, 2: 3}]:
            tracks = [
                tr.Track(SimpleNamespace(frames=[], text=str(i)), (i, i + 1), i, i + 1, str(i)) for i in range(4)
            ]

            def candidate(x, y, *args):
                return choices.get(x.start) == y.start

            with patch.object(tr, "_fragment_compatible", candidate):
                kept = tr._assign_fragments(tracks, None, None, [0, 35, 70, 105], 140)
            self.assertTrue(kept)
            self.assertEqual(
                sorted([t.start for t in kept] + [a["start"] for t in kept for a in t.absorbed]), list(range(4))
            )

    def test_projection_scale_grid_and_zone(self):
        for w, h, x, y in [(640, 48, 20, 60), (1280, 720, 0, 0), (320, 48, 200, 600)]:
            spec = source_zone(dict(crop_str=f"{w}:{h}:{x}:{y}", w=w * 2, h=h * 2))
            rect = (18, 2, 100, 46)
            local = polygon(rect, spec["sx"], spec["sy"])
            for offset in (0, 150):
                p = [[i, j + offset] for i, j in local]
                box, cell = utils.unstitch_polygon(p, [dict(x=0, y=offset, w=w * 2, h=h * 2)])[0]
                self.assertEqual(bounds(box, spec), rect)
            self.assertEqual(bounds(polygon((-10, -20, 9999, 9999)), spec), (0, 0, w, h))

    def test_line_order_punctuation_and_empty(self):
        spec = dict(w=400, h=100, sx=1, sy=1)
        dets = [
            dict(poly=polygon(r), score=0.7)
            for r in [(40, 46, 200, 75), (150, 5, 220, 35), (30, 5, 133, 33), (225, 27, 231, 33)]
        ]
        a = rows(dets, spec)
        self.assertEqual([x["rect"] for x in a], [(30, 5, 231, 35), (40, 46, 200, 75)])
        self.assertFalse(rows([], spec))
        self.assertNotEqual(FrameObservation(False).state, FrameObservation(True).state)
        self.assertNotEqual(FrameObservation(True).state, FrameObservation(True, detection=[]).state)

    def test_punctuation_and_unscored(self):
        self.assertEqual(tr.visual_key("んん!?"), tr.visual_key("んん！？"))
        self.assertNotEqual(tr.visual_key("うん"), tr.visual_key("うん…"))
        self.assertNotEqual(tr.visual_key("よ"), tr.visual_key("ょ"))
        for text in ["5", "あ", "...", "うん。"]:
            p = PredictedFrames("hayai", 0, [[[polygon((0, 0, 40, 16)), (text, None)]]], 0.99, 0, "japan", True)
            self.assertIsNone(p.confidence)
            self.assertEqual(PredictedSubtitle([p], 0, 80, "japan", None).text, text)

    def test_dots_need_pixels_and_termination(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "三点.png"
            im = np.zeros((20, 64, 3), dtype="uint8")
            png(path, im)
            row = dict(
                path=str(path),
                zone=0,
                id="a",
                points=True,
                source=1,
                core=(0, 8, 64, 28),
                crop=(0, 8, 64, 28),
                pts_ms=20,
                neighbors=[0.98],
                strength=20,
                det_score=0.78,
            )
            self.assertFalse(visible_dots(row))
            for x in (10, 30, 50):
                im[8:13, x : x + 5] = 255
            png(path, im)
            self.assertTrue(visible_dots(row))
            raw = dict(text="...", mean_logp=-0.02, stop="eos", special=[], repetitive=False)
            decide([row], {"a": raw})
            self.assertTrue(row["accepted"])
            decide([row], {"a": dict(raw, stop="truncated")})
            self.assertFalse(row["accepted"])

    def test_manifest_and_runtime(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            records = [dict(id="f1"), dict(id="f2")]
            with self.assertRaises(FileNotFoundError):
                runtime(root)
            for batch in [records[::-1], records[:1], records + records[:1]]:
                (root / "results.jsonl").write_text("\n".join(map(json.dumps, batch)))
                if len(batch) == 2:
                    self.assertEqual(read_results(root, records)["f2"], records[1])
                else:
                    with self.assertRaises(ValueError):
                        read_results(root, records)

    def test_modes(self):
        for lang, d in [("en", "manga"), ("japan", "standard"), ("japan", "hayai")]:
            with self.assertRaises(ValueError):
                utils.resolve_model_dirs(lang, det_model=d, rec_model="hayai")
        self.assertTrue(
            utils.resolve_model_dirs("japan", det_model="server", rec_model="hayai")[0].endswith("medium_det")
        )

    def test_partial_needs_continuous_strokes(self):
        def edge(box):
            return SimpleNamespace(
                visual_only=True,
                anchor=SimpleNamespace(rects=[box]),
                accepted=set(range(9, 17)),
                responses={k: SimpleNamespace(level=2, support=0.9) for k in range(9, 17)},
            )

        a = SimpleNamespace(
            original=(2, 10), closing=edge((5, 30, 113, 70)), subtitle=SimpleNamespace(text="うん...")
        )
        b = SimpleNamespace(
            original=(16, 25), opening=edge((6, 30, 80, 70)), subtitle=SimpleNamespace(text="うん...")
        )
        self.assertTrue(tr._continuous_partial_line(a, b))
        b.subtitle.text = "うん。"
        self.assertFalse(tr._continuous_partial_line(a, b))
        b.subtitle.text = "うん..."
        a.closing.accepted.remove(12)
        self.assertFalse(tr._continuous_partial_line(a, b))

    def test_true_short_blanks(self):
        with tempfile.TemporaryDirectory() as d:
            for n in (1, 2):
                path = Path(d) / f"gap{n}.mp4"
                resume = 1200 + round(n * 1000 / 30)
                a, b = synthetic_clip(
                    path, [("HELLO", 63, 400, 400, 1200, 1200, 1.0), ("HELLO", 63, resume, resume, 2300, 2300, 1.0)]
                )
                v = mock_recognition(
                    path,
                    [
                        (0, 420, "HELLO", a, 0.99),
                        (0, 1200, "", a, 0.0),
                        (0, resume, "HELLO", b, 0.98),
                        (0, 2300, "", b, 0.0),
                    ],
                )
                subtitles(v)
                self.assertEqual(len(v.pred_subs), 2)
                self.assertEqual(v.pred_subs[1].index_start - v.pred_subs[0].index_end - 1, n)

    def test_single_source_recall_and_hard_vetoes(self):
        base = dict(zone=0, group=10, row=0, source=10, pts_ms=333.3, crop=(20, 20, 500, 70),
                    core=(24, 24, 496, 66), points=False)
        rows = [
            # 1. Static hard-cut onset long line (left neighbor ~0, right neighbor ~1, moderate strength >= 4)
            dict(base, id="hard_cut_long", det_score=0.88, strength=4.5, neighbors=[0.02, 0.999]),
            # 2. Dynamic background high-confidence single frame (near between 0.45 and 0.83)
            dict(base, id="dyn_high_conf", pts_ms=3000.0, source=90, group=90,
                 det_score=0.82, strength=4.2, neighbors=[0.10, 0.55]),
            # 3. Gray-zone recall fallback (near > 0.30, det_score >= 0.55, ambiguity <= 0.25)
            dict(base, id="gray_fallback", pts_ms=6000.0, source=180, group=180,
                 det_score=0.58, strength=2.5, neighbors=[0.05, 0.35]),
            # 4. Hard vetoes must still reject
            dict(base, id="veto_rep", pts_ms=9000.0, source=270, group=270,
                 det_score=0.95, strength=20.0, neighbors=[0.99, 0.99]),
            dict(base, id="veto_unstable", pts_ms=12000.0, source=360, group=360,
                 det_score=0.45, strength=10.0, neighbors=[0.90, 0.95]),
            dict(base, id="veto_empty", pts_ms=15000.0, source=450, group=450,
                 det_score=0.90, strength=10.0, neighbors=[0.90, 0.95]),
            dict(base, id="below_fallback", pts_ms=18000.0, source=540, group=540,
                 det_score=0.45, strength=3.0, neighbors=[0.10, 0.20]),
        ]
        results = {
            "hard_cut_long": dict(text="それで私屋台やっているじゃないですか", mean_logp=-0.02, stop="eos", special=[], repetitive=False),
            "dyn_high_conf": dict(text="動きのある背景の台詞", mean_logp=-0.04, stop="eos", special=[], repetitive=False),
            "gray_fallback": dict(text="薄い字幕の救済テスト", mean_logp=-0.20, stop="eos", special=[], repetitive=False),
            "veto_rep": dict(text="あああああ", mean_logp=-0.01, stop="eos", special=[], repetitive=True),
            "veto_unstable": dict(text="ッ", mean_logp=-0.25, stop="eos", special=[], repetitive=False),
            "veto_empty": dict(text="   ", mean_logp=0.0, stop="eos", special=[], repetitive=False),
            "below_fallback": dict(text="ノイズ", mean_logp=-0.05, stop="eos", special=[], repetitive=False),
        }
        decide(rows, results)
        by_id = {r["id"]: r for r in rows}
        self.assertTrue(by_id["hard_cut_long"]["accepted"])
        self.assertEqual(by_id["hard_cut_long"]["decision"], "neighbor_strokes")
        self.assertTrue(by_id["dyn_high_conf"]["accepted"])
        self.assertEqual(by_id["dyn_high_conf"]["decision"], "high_conf_single")
        self.assertTrue(by_id["gray_fallback"]["accepted"])
        self.assertEqual(by_id["gray_fallback"]["decision"], "recall_fallback")
        self.assertFalse(by_id["veto_rep"]["accepted"])
        self.assertEqual(by_id["veto_rep"]["decision"], "decoder_warning")
        self.assertFalse(by_id["veto_unstable"]["accepted"])
        self.assertEqual(by_id["veto_unstable"]["decision"], "unstable_reading")
        self.assertFalse(by_id["veto_empty"]["accepted"])
        self.assertEqual(by_id["veto_empty"]["decision"], "empty_text")
        self.assertFalse(by_id["below_fallback"]["accepted"])
        self.assertEqual(by_id["below_fallback"]["decision"], "unconfirmed")

    def test_process_ssim_group_prefers_non_first_stable_frame(self):
        frame = utils.Frame(bytes([128] * (40 * 40 * 3)), 40, 40)
        grids = {"g.jpg": frame}
        rect = [[5.0, 5.0, 35.0, 35.0]]

        def make_group(entries):
            return [
                (idx, rect, score, {"grid_file": "g.jpg", "frame_idx": idx, "x": 0, "y": 0, "w": 40, "h": 40})
                for idx, score in entries
            ]

        # 2-frame group where onset has slightly higher score -> still prefers f1 (non-first)
        items, _ = utils.process_ssim_group(rect, make_group([(10, 0.90), (20, 0.87)]), grids, 0.8, retain_mapping=True)
        self.assertEqual(items[0]["frame_idx"], 10)
        self.assertEqual(items[0]["source_idx"], 20)

        # 3-frame group avoids onset frame 10
        items3, _ = utils.process_ssim_group(
            rect, make_group([(10, 0.91), (20, 0.88), (30, 0.89)]), grids, 0.8, retain_mapping=True
        )
        self.assertEqual(items3[0]["frame_idx"], 10)
        self.assertIn(items3[0]["source_idx"], (20, 30))

        # Falls back to first frame when non-first frames have much lower or weak score
        items_low, _ = utils.process_ssim_group(
            rect, make_group([(10, 0.90), (20, 0.60)]), grids, 0.8, retain_mapping=True
        )
        self.assertEqual(items_low[0]["source_idx"], 10)

        # Single-frame group keeps the single frame
        items_single, _ = utils.process_ssim_group(rect, make_group([(10, 0.90)]), grids, 0.8, retain_mapping=True)
        self.assertEqual(items_single[0]["source_idx"], 10)


