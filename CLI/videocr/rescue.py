"""Opt-in low-score review. Never change the global word cutoff."""

from __future__ import annotations

import ast
from collections import Counter, defaultdict
from pathlib import Path
import re
import tempfile

import numpy as np

from . import utils
from .line_crops import bounds, png, source_zone, _ink, _patch, _agreement
from .models import PredictedFrames
from .refinement_frames import WindowFrames
from .temporal_refinement import identity


def clusters(zone, spec, stamps, paddle):
    groups = defaultdict(list)
    for event in sorted(zone.recognition.values(), key=lambda e: e.source):
        if event.filtered_text:
            continue
        for word in event.words:
            key = identity(word["text"] or "")
            if len(key) < 2 or not any(c.isalpha() for c in key):
                continue
            if paddle and (word["confidence"] or 0) < 0.60:
                continue
            if not paddle and (
                word["reason"] != "unconfirmed"
                or word["line"]["clipped"]
                or (word["line"]["raw"]["mean_logp"] or 0.0) < -0.12
                or word["line"]["det_score"] < 0.55
            ):
                continue
            rect = bounds(word["box"], spec)
            x, y, r, b = rect
            if min(r - x, b - y) < 5:
                continue
            runs = groups[key]
            if runs:
                previous, _, (l, t, u, v) = runs[-1][-1]
                if previous.source == event.source:
                    continue
                if (
                    stamps[event.source] - stamps[previous.source] > 1500.001
                    or abs(x + r - l - u) > 2 * max(b - y, v - t)
                    or min(b, v) - max(y, t) < 0.58 * min(b - y, v - t)
                    or min(r, u) - max(x, l) < 0.52 * min(r - x, u - l)
                ):
                    runs.append([])
            else:
                runs.append([])
            runs[-1].append((event, word, rect))
    for key, runs in groups.items():
        for run in runs:
            if len(run) >= 3 and stamps[run[-1][0].source] - stamps[run[0][0].source] >= 160:
                yield key, run


def _paddle_batch(video, directory, gpu):
    args = [
        video.paddleocr_path,
        "text_recognition",
        "--device",
        "gpu" if gpu else "cpu",
        "--model_dir",
        video.rec_model_dir,
        "--model_name",
        utils.get_paddle_model_name(video.rec_model_dir),
        "--input",
        str(directory),
    ]
    current = None
    texts = {}
    for line in utils.stream_cli_process(args, "rescue.log"):
        match = re.search(r"\*{5,}(.+?\.png)\*{5,}", line)
        if match:
            current = Path(match.group(1)).stem
        elif current and "INFO: [(" in line:
            raw = ast.literal_eval(line.split("INFO: ", 1)[1])
            texts[current] = raw[0][0]
            current = None
    return texts


def review(video, gpu):
    obs = video.observations
    if not obs or obs.engine not in ("paddleocr", "hayai") or video.lang not in ("ja", "japan"):
        return
    paddle = obs.engine == "paddleocr"
    zones = [source_zone(z) for z in video.validated_zones]
    plans = []
    staged = {}
    with (
        tempfile.TemporaryDirectory(prefix="videocr-review-") as name,
        WindowFrames(video.path, obs, zones) as reader,
    ):
        for z, zone in enumerate(obs.zones):
            frames = (video.pred_frames_zone1, video.pred_frames_zone2)[z]
            for key, run in clusters(zone, zones[z], video.frame_timestamps, paddle):
                start, end = run[0][0].start, run[-1][0].source
                existing = [f for f in frames if f.text and f.start_index <= end + 1 and f.end_index >= start - 1]
                if any(
                    identity(f.text) != key and not (len(identity(f.text)) == 1 and identity(f.text) in key)
                    for f in existing
                ):
                    continue
                if existing and any(identity(f.text) == key for f in existing):
                    # Only extend a poorly supported beginning or end.
                    if existing[0].start_index <= start + 2 and existing[-1].end_index >= end - 2:
                        continue
                rect = tuple(map(int, np.median([rect for _, _, rect in run], axis=0)))
                clear = []
                for event, word, _ in run:
                    rgb = reader.read({event.source}, {z})[z, event.source]
                    patch = _patch(rgb, rect)
                    clear.append((float(_ink(patch).std()), event.source, patch.copy()))
                clear.sort(reverse=True, key=lambda a: a[0])
                ref = _ink(clear[0][2])
                if clear[0][0] < 6:
                    continue
                # Check every intervening display frame including gate skips.
                continuous = True
                for i in range(run[0][0].source, end + 1):
                    im = reader.read({i}, {z}).get((z, i))
                    if im is None or _agreement(ref, _ink(_patch(im, rect))) < 0.43:
                        continuous = False
                        break
                if not continuous:
                    continue
                ids = []
                for _, source, image in clear[:5]:
                    ident = f"c{len(plans)}_{source}"
                    ids.append(ident)
                    if paddle:
                        png(Path(name) / (ident + ".png"), image)
                    else:
                        staged[ident] = next(w["text"] for e, w, _ in run if e.source == source)
                plans.append((z, key, run, ids, existing))
        if paddle and plans:
            staged = _paddle_batch(video, Path(name), gpu)
            obs.pass_calls += 1
            obs.recognition_images += len(staged)
    for z, key, run, ids, existing in plans:
        candidates = Counter(staged[k] for k in ids if k in staged and identity(staged[k]) == key)
        if not candidates or sum(candidates.values()) < 3:
            continue
        display = candidates.most_common(1)[0][0]
        events = {e.start: (e, w) for e, w, _ in run}
        frames = (video.pred_frames_zone1, video.pred_frames_zone2)[z]
        for i, frame in enumerate(frames):
            if frame.start_index not in events or frame.text:
                continue
            event, word = events[frame.start_index]
            pred = PredictedFrames(
                "hayai", event.start, [[[word["box"], (display, None)]]], 0, z, video.lang, False
            )
            pred.end_index = frame.end_index
            frames[i] = pred
            event.status = "recognized"
            event.filtered_text = display
            event.review = dict(
                sources=ids, readings=[staged.get(k) for k in ids], key=key, action="attach" if existing else "new"
            )
