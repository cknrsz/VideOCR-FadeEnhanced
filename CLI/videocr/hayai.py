"""Manifest-based IPC. Keep CUDA and the optional model out of the parent process."""

from __future__ import annotations

from collections import defaultdict
import json
import os
from pathlib import Path
import subprocess
import time
import unicodedata

from .line_crops import export_lines


def runtime(home):
    home = Path(home).resolve()
    exe = home / "python/python.exe"
    worker = home / "worker.py"
    missing = [
        str(p)
        for p in (exe, worker, home / "model/model.safetensors", home / "model.json", home / "siglip.json")
        if not p.is_file()
    ]
    if missing:
        raise FileNotFoundError(
            f"Hayai missing {missing[0]}. Run py -3.12 hayai/prepare.py or set VIDEOCR_HAYAI_HOME."
        )
    return exe, worker


def read_results(job, records):
    expected = {r["id"] for r in records}
    results = {}
    with (job / "results.jsonl").open(encoding="utf8") as fp:
        for line in fp:
            item = json.loads(line)
            key = item["id"]
            if key not in expected or key in results:
                raise ValueError(f"Unexpected or duplicate Hayai ID {key}")
            results[key] = item
    if len(results) != len(records) or expected != results.keys():
        raise ValueError("Missing or duplicated Hayai requests/results")
    return results


def infer(home, job, records, gpu):
    if not records:
        return {}
    exe, worker = runtime(home)
    args = [str(exe), "-B", "-X", "utf8", "-u", str(worker), str(job.resolve()), "cuda" if gpu else "cpu"]
    log = job / "worker.log"
    total = len(records)

    def report(count):
        print(f"Step 3/3: Performing OCR on image {count} of {total}", flush=True)

    print("Starting Hayai (verifying and loading model)...", flush=True)
    with log.open("wb") as fp:
        proc = subprocess.Popen(
            args,
            stdout=fp,
            stderr=subprocess.STDOUT,
            cwd=exe.parent,
            env=dict(os.environ, VIDEOCR_HAYAI_HOME=str(worker.parent)),
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        try:
            last = time.monotonic()
            size = completed = log_size = 0
            planned = ocr_started = False
            result = job / "results.jsonl"

            def poll_worker_stages():
                nonlocal log_size, planned, ocr_started, last
                if not log.exists() or log.stat().st_size == log_size:
                    return
                with log.open("rb") as stream:
                    stream.seek(log_size)
                    chunk = stream.read()
                    log_size = stream.tell()
                if not planned and b"HAYAI_STAGE:planning_batches" in chunk:
                    planned = True
                    last = time.monotonic()
                    print(f"Planning Hayai OCR batches for {total} image(s)...", flush=True)
                if not ocr_started and b"HAYAI_STAGE:ocr_started" in chunk:
                    ocr_started = True
                    last = time.monotonic()
                    report(0)

            while proc.poll() is None:
                poll_worker_stages()
                if result.exists() and result.stat().st_size != size:
                    # The worker flushes one JSON line per crop. Ignore unfinished lines.
                    with result.open("rb") as stream:
                        stream.seek(size)
                        added = stream.read().count(b"\n")
                        size = stream.tell()
                    last = time.monotonic()
                    completed += added
                    if added:
                        if not ocr_started:
                            ocr_started = True
                            report(0)
                        if completed < total:
                            report(completed)
                if time.monotonic() - last > (300 if gpu else 900):
                    raise TimeoutError("No progress from Hayai worker")
                time.sleep(0.5)
            poll_worker_stages()
        finally:
            if proc.poll() is None:
                proc.kill()
                proc.wait()
    if proc.returncode:
        raise RuntimeError(
            f"Hayai worker failed ({proc.returncode}): " + log.read_text("utf8", errors="replace")[-1600:]
        )
    results = read_results(job, records)
    if not ocr_started:
        report(0)
    report(total)
    return results


def _key(text):
    return unicodedata.normalize("NFKC", text).strip().casefold()


def _same_line(a, b):
    x, y, r, t = a["core"]
    l, u, v, w = b["core"]
    return abs(y + t - u - w) <= max(t - y, w - u) * 0.7 and min(r, v) - max(x, l) >= 0.65 * max(r - x, v - l)


def visible_dots(row):
    import av
    import numpy as np
    from .line_crops import _ink

    with av.open(row["path"]) as source:
        im = next(source.decode(video=0)).to_ndarray(format="rgb24")
    contrast = np.max(abs(_ink(im)), axis=2)
    mask = contrast > max(7.0, contrast.max() * 0.35)
    xs = np.flatnonzero(mask.any(axis=0))
    if len(xs) < 4:
        return False
    blobs = []
    for cluster in np.split(xs, np.where(np.diff(xs) > 1)[0] + 1):
        yy = np.where(mask[:, cluster])[0]
        if len(yy) < 3:
            continue
        if not 0.38 <= len(cluster) / (np.ptp(yy) + 1) <= 2.5:
            return False
        blobs.append((cluster.mean(), yy.mean(), len(cluster)))
    if len(blobs) < 2:
        return False
    x, y, width = np.asarray(blobs).T
    return bool(
        np.std(y) < 0.45 * np.mean(width)
        and max(width) < 2.4 * min(width)
        and max(np.diff(x)) < 1.6 * min(np.diff(x))
    )


def decide(records, results):
    peers = defaultdict(list)
    spatial = defaultdict(list)
    for row in records:
        spatial[row["zone"], int(row["pts_ms"] // 400)].append(row)
        raw = results[row["id"]]
        key = _key(raw["text"])
        row.update(raw=raw, accepted=False)
        if not key:
            row["decision"] = "empty_text"
        elif raw["stop"] != "eos" or raw["special"] or raw["repetitive"]:
            row["decision"] = "decoder_warning"
        elif not key.strip(".・…⋯。") and not row["points"]:
            row["decision"] = "no_visible_points"
        else:
            peers[row["zone"], key].append(row)
    for (_, key), group in peers.items():
        for row in group:
            agreement = {
                other["source"]
                for other in group
                if abs(other["pts_ms"] - row["pts_ms"]) <= 1200 and _same_line(other, row)
            }
            row["independent_sources"] = len(agreement)
            near = max(row["neighbors"], default=0.0)
            replicated = len(agreement) >= 2 and near > 0.44 and row["strength"] >= 3
            clear = near > 0.83 and row["strength"] >= 4 and row["det_score"] >= 0.58
            x, y, r, b = row["core"]
            # Raw decoder evidence is a veto for ambiguous crops only. Never map it to Paddle confidence.
            ambiguity = -(row["raw"]["mean_logp"] or 0.0)
            high_conf_single = (
                row["det_score"] >= 0.75
                and ambiguity <= 0.10
                and row["strength"] >= 4
                and near > 0.45
            )
            recall_fallback = (
                row["det_score"] >= 0.55
                and ambiguity <= 0.25
                and near > 0.30
            )
            bucket = int(row["pts_ms"] // 400)
            local = [
                q
                for k in range(bucket - 1, bucket + 2)
                for q in spatial[row["zone"], k]
                if abs(q["pts_ms"] - row["pts_ms"]) <= 400 and _same_line(q, row)
            ]
            consistent = sum(_key(q["raw"]["text"]) == key for q in local)
            clipped = y <= 2 and row["crop"][1] <= 2
            uncertain = consistent * 2 < len(local) or clipped or row["det_score"] < 0.55
            row.update(local_agreement=[consistent, len(local)], clipped=clipped)
            if (uncertain and ambiguity > 0.16) or (ambiguity > 0.44 and consistent < 4):
                row["decision"] = "unstable_reading"
            elif (
                clipped
                and ambiguity > 0.06
                and (consistent < 3 or consistent < len(local) or (r - x) > 1.4 * len(key) * (b - y))
            ):
                row["decision"] = "truncated_roi"
            elif not key.strip(".・…⋯。") and (ambiguity > 0.15 or not visible_dots(row)):
                row["decision"] = "point_shape_veto"
            elif (r - x) > max(2.4, 1.8 * len(key)) * (b - y) and ambiguity > 0.09:
                row["decision"] = "geometry_conflict"
            elif replicated or clear or high_conf_single or recall_fallback:
                row["accepted"] = True
                row["decision"] = (
                    "independent"
                    if replicated
                    else "neighbor_strokes"
                    if clear
                    else "high_conf_single"
                    if high_conf_single
                    else "recall_fallback"
                )
            else:
                row["decision"] = "unconfirmed"

    # Freeze first-pass votes. Recovered rows must never validate one another.
    accepted_rows = {(r["zone"], r["group"], r["row"]) for r in records
                     if r["accepted"] and "row" in r}
    for row in records:
        if row["decision"] not in ("geometry_conflict", "truncated_roi"):
            continue
        count, total = row["local_agreement"]
        if count < 4 or row["independent_sources"] < 4 or row["det_score"] < .6:
            continue
        bucket = int(row["pts_ms"] // 400)
        key = _key(row["raw"]["text"])
        if row["decision"] == "geometry_conflict":
            # A stray DET box can widen a short line for one frame.
            if count != total or len(key) < 2 or row["raw"]["mean_logp"] < -.25:
                continue
            sides = set()
            x, y, r, b = row["core"]
            nearby = (q for k in range(bucket-1, bucket+2) for q in spatial[row["zone"], k])
            for other in nearby:
                if (other["decision"] != "independent" or _key(other["raw"]["text"]) != key
                        or not 0 < abs(other["pts_ms"] - row["pts_ms"]) <= 55):
                    continue
                l, u, v, w = other["core"]
                if abs(y+b-u-w) <= .7*max(b-y,w-u) and min(r,v)-max(x,l) >= .8*min(r-x,v-l):
                    sides.add(other["pts_ms"] > row["pts_ms"])
            if len(sides) == 2:
                row.update(accepted=True, decision="bracketed_reading")
        elif ("row" in row and (row["zone"], row["group"], row["row"]) in accepted_rows
              and count >= .8 * total and row["raw"]["mean_logp"] >= -.1
              and min(row["neighbors"], default=0) > .85 and len(key) >= 3):
            row.update(accepted=True, decision="confirmed_row_segment")


def partial_support(row, main):
    """Timing evidence only. Never promote a partial decode to a subtitle or anchor."""
    if (row.get("decision") != "unconfirmed" or row.get("clipped")
            or row["det_score"] < .4 or row["strength"] < 4
            or max(row["neighbors"], default=0) < .5
            or row["raw"]["mean_logp"] is None or row["raw"]["mean_logp"] < -.12
            or not main["accepted"] or main.get("independent_sources", 0) < 3
            or row["zone"] != main["zone"] or row["source"] == main["source"]
            or abs(row["pts_ms"] - main["pts_ms"]) > 200):
        return False
    part, full = (_key(r["raw"]["text"]) for r in (row, main))
    if len(part) < 3 or sum(c.isalnum() for c in part) < 2 or len(part) >= len(full):
        return False
    x, y, r, b = row["core"]
    l, u, v, w = main["core"]
    h = max(b-y, w-u)
    if abs(y+b-u-w) > .7*h or min(r,v)-max(x,l) < .8*(r-x):
        return False
    return ((full.startswith(part) and abs(x-l) <= h)
            or (full.endswith(part) and abs(r-v) <= h))


def attach(video, records, results):
    decide(records, results)
    grouped = defaultdict(list)
    for row in records:
        grouped[row["zone"], row["group"]].append(row)
    outputs = {}
    for z, zone in enumerate(video.observations.zones):
        for start, event in zone.recognition.items():
            lines = sorted(grouped[z, start], key=lambda r: r["line"])
            event.boxes_source = "first_pass"
            event.boxes = [r["box"] for r in lines]
            event.words = [
                dict(
                    box=r["box"],
                    text=r["raw"]["text"],
                    confidence=None,
                    passed=r["accepted"],
                    reason=r["decision"],
                    line=r,
                )
                for r in lines
            ]
            accepted_rows = [r for r in lines if r["accepted"] and r["raw"]["text"].strip()]
            accepted = [[r["box"], (r["raw"]["text"].strip(), None)] for r in accepted_rows]
            outputs[start, z] = accepted
            row_texts: dict[int, list[str]] = defaultdict(list)
            for r in accepted_rows:
                row_texts[r.get("row", r["line"])].append(r["raw"]["text"].strip())
            event.filtered_text = "\n".join(" ".join(row_texts[k]) for k in sorted(row_texts))
            event.filtered_confidence = None
            event.status = (
                "recognized"
                if accepted
                else "recognition_failed"
                if not lines
                else "empty_text"
                if all(not w["text"].strip() for w in event.words)
                else "unconfirmed"
            )
    return outputs


def recognize(video, directory, gpu, integrated):
    job = Path(directory) / "hayai_lines"
    job.mkdir(parents=True, exist_ok=False)

    def report_export(done, total):
        print(f"Exporting Hayai line crops: {done} of {total}", flush=True)

    records = export_lines(video, job, integrated, progress=report_export)
    results = infer(video.rec_model_dir, job, records, gpu)
    video.observations.recognition_images = len(records)
    outputs = attach(video, records, results)
    with (job / "decisions.jsonl").open("w", encoding="utf8") as fp:
        for record in records:
            fp.write(json.dumps(record, ensure_ascii=False) + "\n")
    return outputs
