from __future__ import annotations

import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import av
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
CLI_DIR = ROOT / "CLI"
if str(CLI_DIR) not in sys.path:
    sys.path.insert(0, str(CLI_DIR))

from videocr import save_subtitles_to_file, utils
from videocr.video import Video


def _write_dummy_video(path: Path, frames: int = 3) -> None:
    container = av.open(str(path), mode="w")
    try:
        stream = container.add_stream("libx264", rate=10)
        stream.width = 128
        stream.height = 64
        stream.pix_fmt = "yuv420p"
        for i in range(frames):
            img = np.full((64, 128, 3), 20 if i == 0 else 200, dtype=np.uint8)
            frame = av.VideoFrame.from_ndarray(img, format="rgb24")
            for packet in stream.encode(frame):
                container.mux(packet)
        for packet in stream.encode():
            container.mux(packet)
    finally:
        container.close()


class MangaModelSelectionTests(unittest.TestCase):
    def test_resolve_model_dirs_combinations_and_legacy_fallback(self) -> None:
        det_dir, rec_dir, _ = utils.resolve_model_dirs("japan", False)
        self.assertEqual(os.path.basename(det_dir), "PP-OCRv6_small_det")
        self.assertEqual(os.path.basename(rec_dir), "PP-OCRv6_small_rec")

        det_dir, rec_dir, _ = utils.resolve_model_dirs("japan", True)
        self.assertEqual(os.path.basename(det_dir), "PP-OCRv6_medium_det")
        self.assertEqual(os.path.basename(rec_dir), "PP-OCRv6_medium_rec")

        expected_det = {
            "standard": "PP-OCRv6_small_det",
            "server": "PP-OCRv6_medium_det",
            "manga": "PP-OCRv6_manga_det",
        }
        expected_rec = {
            "standard": "PP-OCRv6_small_rec",
            "server": "PP-OCRv6_medium_rec",
            "manga": "PP-OCRv6_manga_rec",
        }
        for det_mode, det_name in expected_det.items():
            for rec_mode, rec_name in expected_rec.items():
                det_dir, rec_dir, _ = utils.resolve_model_dirs(
                    "japan", False, det_model=det_mode, rec_model=rec_mode
                )
                self.assertEqual(os.path.basename(det_dir), det_name)
                self.assertEqual(os.path.basename(rec_dir), rec_name)

        # Partial override respects legacy use_server_model for the unspecified side
        det_dir, rec_dir, _ = utils.resolve_model_dirs("japan", True, det_model="manga")
        self.assertEqual(os.path.basename(det_dir), "PP-OCRv6_manga_det")
        self.assertEqual(os.path.basename(rec_dir), "PP-OCRv6_medium_rec")

    def test_get_paddle_model_name_and_font(self) -> None:
        self.assertEqual(utils.get_paddle_model_name(r"C:\models\PP-OCRv6_manga_det"), "PP-OCRv6_tiny_det")
        self.assertEqual(utils.get_paddle_model_name(r"C:\models\PP-OCRv6_manga_rec"), "PP-OCRv6_small_rec")
        self.assertEqual(utils.get_paddle_model_name(r"C:\models\PP-OCRv6_small_det"), "PP-OCRv6_small_det")
        self.assertEqual(os.path.basename(utils.resolve_font_path("korean", rec_model="manga")), "simfang.ttf")

    def test_api_forwards_det_and_rec_models(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            target = Path(tmp) / "out.srt"
            with (
                patch("videocr.api.utils.find_executable", return_value="ocr"),
                patch("videocr.api.utils.perform_hardware_check"),
                patch("videocr.api.utils.resolve_model_dirs", return_value=("d", "r", "c")) as resolve_mock,
                patch("videocr.api.Video") as video_cls,
            ):
                video_cls.return_value.get_subtitles.return_value = ""
                save_subtitles_to_file("v.mp4", target, ocr_engine="paddleocr", lang="japan", det_model="manga", rec_model="server")
                resolve_mock.assert_called_once_with("japan", False, det_model="manga", rec_model="server")

                resolve_mock.reset_mock()
                save_subtitles_to_file("v.mp4", target, ocr_engine="google_lens", lang="ja", det_model="manga", rec_model="manga")
                resolve_mock.assert_called_once_with("en", False, det_model="manga", rec_model=None)

    def test_video_passes_manga_det_thresholds_only_for_manga_det(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            video_path = Path(tmp) / "clip.mp4"
            _write_dummy_video(video_path)

            def fake_stream(args: list[str], log_name: str, extra_env=None):
                recorded_calls.append(list(args))
                if args[1] == "text_detection":
                    inp = args[args.index("--input") + 1]
                    for name in sorted(os.listdir(inp)):
                        yield f"ppocr INFO: **********{name}**********"
                        yield "ppocr INFO: [[[10.0, 10.0], [100.0, 10.0], [100.0, 40.0], [10.0, 40.0]], 0.95]"
                elif args[1] == "ocr":
                    inp = args[args.index("--input") + 1]
                    for name in sorted(os.listdir(inp)):
                        yield f"ppocr INFO: **********{name}**********"
                        yield "ppocr INFO: [[[10.0, 10.0], [100.0, 10.0], [100.0, 40.0], [10.0, 40.0]], ('テスト', 0.98)]"

            # 1. Manga DET + Manga REC
            recorded_calls: list[list[str]] = []
            v_manga = Video(
                str(video_path),
                "paddleocr.exe",
                str(ROOT / "models" / "PP-OCRv6_manga" / "det" / "PP-OCRv6_manga_det"),
                str(ROOT / "models" / "PP-OCRv6_manga" / "rec" / "PP-OCRv6_manga_rec"),
                "cls",
                "chrome-lens.exe",
            )
            with patch("videocr.video.utils.stream_cli_process", side_effect=fake_stream):
                v_manga.run_ocr(
                    True, "paddleocr", "japan", False, "0:00", "", 75, True, None, 94, "any", 0, [], 720, True, True, False, ""
                )
            det_args, ocr_args = recorded_calls
            self.assertEqual(det_args[det_args.index("--model_name") + 1], "PP-OCRv6_tiny_det")
            self.assertEqual(det_args[det_args.index("--thresh") + 1], "0.15")
            self.assertEqual(det_args[det_args.index("--box_thresh") + 1], "0.25")
            self.assertEqual(det_args[det_args.index("--unclip_ratio") + 1], "1.4")

            self.assertEqual(ocr_args[ocr_args.index("--text_detection_model_name") + 1], "PP-OCRv6_tiny_det")
            self.assertEqual(ocr_args[ocr_args.index("--text_recognition_model_name") + 1], "PP-OCRv6_small_rec")
            self.assertEqual(ocr_args[ocr_args.index("--text_det_thresh") + 1], "0.15")
            self.assertEqual(ocr_args[ocr_args.index("--text_det_box_thresh") + 1], "0.25")
            self.assertEqual(ocr_args[ocr_args.index("--text_det_unclip_ratio") + 1], "1.4")

            # 2. Standard DET + Manga REC (existing DET default parameters must stay untouched)
            recorded_calls = []
            v_mixed = Video(
                str(video_path),
                "paddleocr.exe",
                r"C:\det\PP-OCRv6_small_det",
                str(ROOT / "models" / "PP-OCRv6_manga" / "rec" / "PP-OCRv6_manga_rec"),
                "cls",
                "chrome-lens.exe",
            )
            with patch("videocr.video.utils.stream_cli_process", side_effect=fake_stream):
                v_mixed.run_ocr(
                    True, "paddleocr", "japan", False, "0:00", "", 75, True, None, 94, "any", 0, [], 720, True, True, False, ""
                )
            det_args, ocr_args = recorded_calls
            self.assertEqual(det_args[det_args.index("--model_name") + 1], "PP-OCRv6_small_det")
            self.assertNotIn("--thresh", det_args)
            self.assertNotIn("--box_thresh", det_args)
            self.assertNotIn("--unclip_ratio", det_args)

            self.assertEqual(ocr_args[ocr_args.index("--text_detection_model_name") + 1], "PP-OCRv6_small_det")
            self.assertEqual(ocr_args[ocr_args.index("--text_recognition_model_name") + 1], "PP-OCRv6_small_rec")
            self.assertNotIn("--text_det_thresh", ocr_args)
            self.assertNotIn("--text_det_box_thresh", ocr_args)
            self.assertNotIn("--text_det_unclip_ratio", ocr_args)

    def test_cpu_only_paddleocr_forces_cpu_mode(self) -> None:
        self.assertTrue(utils.is_cpu_only_paddleocr(r"C:\app\PaddleOCR-CPU-v3.7.0\paddleocr.exe"))
        self.assertFalse(utils.is_cpu_only_paddleocr(r"C:\app\PaddleOCR-GPU-v3.7.0-CUDA-12.9\paddleocr.exe"))
        self.assertFalse(utils.is_cpu_only_paddleocr("paddleocr.exe"))
        with tempfile.TemporaryDirectory() as tmp:
            target = Path(tmp) / "out.srt"
            with (
                patch("videocr.api.utils.find_executable", return_value=r"C:\app\PaddleOCR-CPU-v3.7.0\paddleocr.exe"),
                patch("videocr.api.utils.perform_hardware_check") as hw_mock,
                patch("videocr.api.utils.resolve_model_dirs", return_value=("d", "r", "c")),
                patch("videocr.api.Video") as video_cls,
            ):
                video_cls.return_value.get_subtitles.return_value = ""
                save_subtitles_to_file("v.mp4", target, use_gpu=True)
                hw_mock.assert_called_once_with(r"C:\app\PaddleOCR-CPU-v3.7.0\paddleocr.exe", False)
                self.assertFalse(video_cls.return_value.run_ocr.call_args.args[0])


if __name__ == "__main__":
    unittest.main()
