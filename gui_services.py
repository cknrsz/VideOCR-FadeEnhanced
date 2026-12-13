"""Paths and release checks shared by the GUI and its headless tests."""
import json
import os
import re
import sys
import urllib.error
import urllib.request
from pathlib import Path

APP_NAME = "VideOCR-FadeEnhanced"
PROJECT_URL = "https://github.com/cknrsz/VideOCR-FadeEnhanced"
LATEST_URL = "https://api.github.com/repos/cknrsz/VideOCR-FadeEnhanced/releases/latest"


def user_dir(app_dir, *, state=False):
    base = Path(app_dir)
    if (base / "portable_mode.txt").exists():
        return base
    if sys.platform == "win32":
        env, folder = ("LOCALAPPDATA", "Local") if state else ("APPDATA", "Roaming")
        default = Path.home() / "AppData" / folder
    else:
        env = "XDG_STATE_HOME" if state else "XDG_CONFIG_HOME"
        default = Path.home() / (".local/state" if state else ".config")
    root = Path(os.environ.get(env) or default)
    return (root if root.is_absolute() else default) / APP_NAME


def diagnostic_dir(app_dir):
    return str(user_dir(app_dir, state=True) / "logs")


def _version_key(tag):
    if not isinstance(tag, str) or not re.fullmatch(r"v?[0-9]{1,9}(?:[.][0-9]{1,9}){2}", tag):
        raise ValueError("Invalid release version")
    return tuple(map(int, tag.lstrip("v").split(".")))


def check_release(current):
    request = urllib.request.Request(LATEST_URL, headers={"User-Agent": APP_NAME})
    try:
        with urllib.request.urlopen(request, timeout=5) as response:
            if response.status != 200 or response.geturl() != LATEST_URL:
                raise ValueError("Unexpected release response")
            data = json.loads(response.read(1048577).decode("utf-8"))
    except urllib.error.HTTPError as error:
        if error.code == 404:
            return "-NO_RELEASE-", None
        raise

    if not isinstance(data, dict):
        raise ValueError("Invalid release metadata")
    tag = data.get("tag_name")
    version = _version_key(tag)
    url = f"{PROJECT_URL}/releases/tag/{tag}"
    if data.get("html_url") != url or data.get("draft") is not False or data.get("prerelease") is not False:
        raise ValueError("Unexpected release source or status")
    if version > _version_key(current):
        return "-NEW_VERSION_FOUND-", {"version": tag, "url": url}
    return "-NO_UPDATE_FOUND-", None



def installed_models(app_dir):
    """Match the independent GUI choices to complete local model directories."""
    root = Path(app_dir)
    support = root / "PaddleOCR.PP-OCRv6.support.files"

    def local(kind):
        result = set()
        for key, name in (("standard", "small"), ("server", "medium"), ("manga", "manga")):
            folder = support / kind / f"PP-OCRv6_{name}_{kind}"
            if all((folder / f"inference.{ext}").is_file() for ext in ("json", "pdiparams", "yml")):
                result.add(key)
        return result

    det, rec = local("det"), local("rec")
    if any(path.is_file() for name in ("chrome-lens.exe", "chrome-lens", "chrome-lens.bin")
           for path in root.glob(f"Chrome-Lens-OCR-*/{name}")):
        rec.add("google_lens")
    if det & {"server", "manga"} and all((root / "hayai" / file).is_file() for file in (
        "python/python.exe", "worker.py", "model/model.safetensors",
        "python/Lib/site-packages/torch/lib/torch_cuda.dll",
    )):
        rec.add("hayai")
    return det, rec


def gpu_runtime_available(app_dir):
    """Return False only when a CPU-only PaddleOCR runtime is bundled without a GPU build."""
    root = Path(app_dir)

    def has_paddle(pattern):
        return any(
            (folder / name).is_file()
            for folder in root.glob(pattern)
            for name in ("paddleocr.exe", "paddleocr.bin", "paddleocr")
        )

    if has_paddle("PaddleOCR-GPU-*"):
        return True
    if has_paddle("PaddleOCR-CPU-*"):
        return False
    return True
