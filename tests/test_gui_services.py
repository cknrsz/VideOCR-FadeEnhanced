import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from urllib.error import HTTPError

import gui_services as gui


class ReleaseTests(unittest.TestCase):
    def setUp(self):
        opener = patch("gui_services.urllib.request.urlopen")
        self.open = opener.start()
        self.addCleanup(opener.stop)
        self.response = self.open.return_value.__enter__.return_value
        self.response.status = 200
        self.response.geturl.return_value = gui.LATEST_URL

    def check(self, tag, current="1.6.0", **extra):
        data = dict(tag_name=tag, html_url=f"{gui.PROJECT_URL}/releases/tag/{tag}",
                    draft=False, prerelease=False)
        data.update(extra)
        self.response.read.return_value = json.dumps(data).encode()
        return gui.check_release(current)

    def test_first_fork_version(self):
        for tag in ("v0.9.9", "1.0.0", "v1.0.0"):
            self.assertEqual(self.check(tag, current="1.0.0"), ("-NO_UPDATE_FOUND-", None))
        self.assertEqual(self.check("v1.0.1", current="1.0.0")[0], "-NEW_VERSION_FOUND-")

    def test_numeric_comparison_and_destination(self):
        event, payload = self.check("v1.10.0")
        self.assertEqual(event, "-NEW_VERSION_FOUND-")
        self.assertEqual(payload["url"], "https://github.com/cknrsz/VideOCR-FadeEnhanced/releases/tag/v1.10.0")
        self.assertEqual(self.open.call_args.args[0].full_url,
                         "https://api.github.com/repos/cknrsz/VideOCR-FadeEnhanced/releases/latest")
        for tag in ("1.6.0", "v1.5.99"):
            self.assertEqual(self.check(tag), ("-NO_UPDATE_FOUND-", None))

    def test_no_release(self):
        self.open.side_effect = HTTPError(gui.LATEST_URL, 404, "", {}, None)
        self.assertEqual(self.check("1.7.0"), ("-NO_RELEASE-", None))

    def test_reject_foreign_links_and_unstable_releases(self):
        for extra in (dict(html_url="https://github.com/timminator/VideOCR/releases/tag/v2.0.0"),
                      dict(draft=True), dict(prerelease=True)):
            with self.assertRaises(ValueError):
                self.check("v2.0.0", **extra)
        self.response.geturl.return_value = "https://example.org"
        with self.assertRaises(ValueError):
            self.check("v2.0.0")

    def test_malformed_responses(self):
        for tag in (None, "vv1.7.0", "v1.7.0-beta", "2.0.0/.."):
            with self.assertRaises(ValueError):
                self.check(tag)
        for raw in (b"{", b"[]", b"{}"):
            self.response.read.return_value = raw
            with self.assertRaises(ValueError):
                gui.check_release("1.6.0")

    def test_network_failure(self):
        self.open.side_effect = TimeoutError()
        with self.assertRaises(TimeoutError):
            self.check("v2.0.0")


class DirectoryTests(unittest.TestCase):
    def test_portable(self):
        with tempfile.TemporaryDirectory() as folder:
            app = Path(folder)
            (app / "portable_mode.txt").touch()
            self.assertEqual(gui.user_dir(app), app)
            self.assertEqual(gui.diagnostic_dir(app), str(app / "logs"))

    def test_installed(self):
        with tempfile.TemporaryDirectory() as folder:
            base = Path(folder)
            for platform, config, state in (("win32", "APPDATA", "LOCALAPPDATA"),
                                            ("linux", "XDG_CONFIG_HOME", "XDG_STATE_HOME")):
                env = {key: str(base / key) for key in (config, state)}
                with patch.dict(os.environ, env), patch.object(gui.sys, "platform", platform):
                    self.assertEqual(gui.user_dir(base), base / config / "VideOCR-FadeEnhanced")
                    self.assertEqual(gui.diagnostic_dir(base), str(base / state / "VideOCR-FadeEnhanced" / "logs"))

    def test_relative_xdg_paths_ignored(self):
        with tempfile.TemporaryDirectory() as folder, patch.object(gui.sys, "platform", "linux"),                 patch.dict(os.environ, XDG_CONFIG_HOME="relative", XDG_STATE_HOME=""):
            self.assertEqual(gui.user_dir(folder), Path.home() / ".config" / gui.APP_NAME)
            self.assertEqual(gui.user_dir(folder, state=True), Path.home() / ".local/state" / gui.APP_NAME)


class ComponentTests(unittest.TestCase):
    def test_partial_and_independent_choices(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for kind, size in (("det", "medium"), ("rec", "small"), ("rec", "manga")):
                model = root / "PaddleOCR.PP-OCRv6.support.files" / kind / f"PP-OCRv6_{size}_{kind}"
                model.mkdir(parents=True)
                for ext in ("json", "yml", "pdiparams"):
                    (model / f"inference.{ext}").touch()
            self.assertEqual(gui.installed_models(root), ({"server"}, {"standard", "manga"}))
            (model / "inference.yml").unlink()
            lens = root / "Chrome-Lens-OCR-v3.4.0"
            lens.mkdir()
            (lens / "chrome-lens.exe").touch()
            self.assertEqual(gui.installed_models(root), ({"server"}, {"standard", "google_lens"}))
            (root / "hayai").mkdir()
            self.assertNotIn("hayai", gui.installed_models(root)[1])

    def test_gpu_runtime_detection(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self.assertTrue(gui.gpu_runtime_available(root))
            cpu = root / "PaddleOCR-CPU-v3.7.0"
            cpu.mkdir()
            (cpu / "paddleocr.exe").touch()
            self.assertFalse(gui.gpu_runtime_available(root))
            gpu = root / "PaddleOCR-GPU-v3.7.0-CUDA-12.9"
            gpu.mkdir()
            (gpu / "paddleocr.exe").touch()
            self.assertTrue(gui.gpu_runtime_available(root))
