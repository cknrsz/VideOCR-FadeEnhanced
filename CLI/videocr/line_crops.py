"""Lossless source-frame line crops from first-pass detections, independent of the REC runtime."""

from __future__ import annotations

import json
from pathlib import Path
import struct
import time
import zlib

import numpy as np

from .refinement_frames import WindowFrames


def png(path, rgb):
    def chunk(tag, data):
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data))

    h, w, _ = rgb.shape
    header = struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0)
    scan = b"".join(b"\0" + row.tobytes() for row in rgb)
    path.write_bytes(
        b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", header) + chunk(b"IDAT", zlib.compress(scan, 2)) + chunk(b"IEND", b"")
    )


def source_zone(zone):
    w, h, x, y = map(int, zone["crop_str"].split(":"))
    return dict(
        zone, w=w, h=h, ox=x, oy=y, sx=w / zone["w"], sy=h / zone["h"], scale_str=f"{w}:{h}:flags=area:threads=1"
    )


def polygon(rect, sx=1, sy=1):
    x, y, r, b = rect
    return [[a / sx, c / sy] for a, c in ((x, y), (r, y), (r, b), (x, b))]


def bounds(poly, spec):
    pts = np.asarray(poly) * [spec["sx"], spec["sy"]]
    x, y = np.maximum(0, np.floor(pts.min(0))).astype(int)
    r, b = np.minimum([spec["w"], spec["h"]], np.ceil(pts.max(0))).astype(int)
    return tuple(map(int, (x, y, r, b)))


def _ink(im):
    # Signed local contrasts preserve coloured glyphs on moving backgrounds.
    a = im.astype("f")
    d = a - 0.25 * (np.roll(a, 2, 0) + np.roll(a, -2, 0) + np.roll(a, 2, 1) + np.roll(a, -2, 1))
    d[:2] = d[-2:] = d[:, :2] = d[:, -2:] = 0
    return d


def _patch(im, rect):
    x, y, r, b = rect
    return im[y:b, x:r]


def _agreement(a, b):
    return float((a * b).sum() / max(1.0, np.sqrt((a * a).sum() * (b * b).sum())))


def _split(im, box):
    x, y, r, b = box
    if b - y < 18 or r - x < (b - y) * 1.6:
        return [box]
    v = np.abs(_ink(_patch(im, box))).mean((1, 2))
    t = len(v) // 3
    k = t + int(v[t:-t].argmin())
    floor = min(v[:k].mean(), v[k:].mean())
    if floor > 5 and max(v[k - 1 : k + 2]) < floor * 0.27:
        return [(x, y, r, y + k), (x, y + k, r, b)]
    return [box]


def rows(dets, spec, im=None):
    boxes = []
    for i, d in enumerate(dets):
        rect = bounds(d["poly"], spec)
        if rect[2] - rect[0] < 3 or rect[3] - rect[1] < 3:
            continue
        pieces = _split(im, rect) if im is not None else [rect]
        for piece in pieces:
            boxes.append((piece, i, len(pieces) > 1))
    groups = []
    for (x, y, r, b), i, split in sorted(boxes, key=lambda p: p[0][1] - p[0][3]):
        choices = []
        for j, g in enumerate(groups):
            l, t, u, v = g["rect"]
            h = v - t
            overlap = min(v, b) - max(t, y)
            gap = max(x - u, l - r, 0)
            small = b - y < 0.62 * h
            aligned = overlap >= 0.55 * min(h, b - y) or abs((t + v - y - b) / 2) <= 0.35 * h
            if (
                aligned
                and gap <= 1.8 * h
                and (
                    (small and t <= (y + b) / 2 <= v + 0.10 * h)
                    or (not small and abs(b - v) <= 0.39 * h and max(b, v) - min(t, y) <= 1.4 * h)
                )
            ):
                choices.append((gap + abs(v - b) * 0.5, j))
        if choices:
            g = groups[min(choices)[1]]
            l, t, u, v = g["rect"]
            g["rect"] = min(l, x), min(t, y), max(u, r), max(v, b)
            g["parts"].append((x, i))
            g["score"] = max(g["score"], dets[i]["score"])
        else:
            g = dict(rect=(x, y, r, b), parts=[(x, i)], score=dets[i]["score"], split=split)
            groups.append(g)
    ordered = sorted(groups, key=lambda g: (g["rect"][1], g["rect"][0]))
    row_bands: list[tuple[int, int, list[tuple[int, int]]]] = []
    for g in ordered:
        x, y, r, b = g["rect"]
        h = max(1, b - y)
        assigned = None
        for r_idx, (rt, rb, spans) in enumerate(row_bands):
            rh = max(1, rb - rt)
            v_overlap = min(rb, b) - max(rt, y)
            c_diff = abs((rt + rb - y - b) / 2)
            h_disjoint = all(max(x, sx) >= min(r, sr) - 0.15 * min(h, rh) for sx, sr in spans)
            if h_disjoint and (v_overlap >= 0.55 * min(h, rh) or c_diff <= 0.35 * max(h, rh)):
                assigned = r_idx
                spans.append((x, r))
                row_bands[r_idx] = (min(rt, y), max(rb, b), spans)
                break
        if assigned is None:
            assigned = len(row_bands)
            row_bands.append((y, b, [(x, r)]))
        g["row"] = assigned
    return sorted(ordered, key=lambda g: (g["row"], g["rect"][0]))


def _dots(ink, *, main_ref: float = 0.0, sign: int = 0, h: int = 0):
    mask = np.max(abs(ink), 2)
    if mask.size == 0:
        return False
    strip_cut = float(mask.max()) * 0.36
    if main_ref > 0:
        strip_cut = min(strip_cut, main_ref * 0.85)
    thresh = max(8.5, strip_cut, main_ref * 0.45)
    active = mask > thresh
    xs = np.flatnonzero(active.any(0))
    if not len(xs):
        return False
    clusters = np.split(xs, np.where(np.diff(xs) > 1)[0] + 1)
    sw = mask.shape[1]
    blobs = []
    for c in clusters:
        yy = np.where(active[:, c])[0]
        if len(yy) < 3:
            continue
        cw = int(c[-1] - c[0]) + 1
        yh = int(np.ptp(yy)) + 1
        if yh > 0.68 * len(mask):
            continue
        blobs.append((int(c[0]), int(c[-1]), float(yy.mean()), cw))
    if len(blobs) < 2:
        return False
    if sign != 0 and h > 0:
        nearest_gap = (sw - 1 - blobs[-1][1]) if sign < 0 else blobs[0][0]
        if nearest_gap > round(0.95 * h):
            return False
    centers = [b[2] for b in blobs]
    widths = [b[3] for b in blobs]
    return bool(np.std(centers) < 0.18 * len(mask) and max(widths) <= 2.6 * min(widths))


def _adjacent_glyph(im, main_rect, strip, sign, near):
    if strip[2] - strip[0] < 5 or strip[3] - strip[1] < 6:
        return None
    main_patch = _patch(im, main_rect)
    main_ink = _ink(main_patch)
    main_mag = np.max(np.abs(main_ink), axis=2)
    if main_mag.size == 0:
        return None
    main_peak = float(np.percentile(main_mag, 95))
    if main_peak < 18.0:
        return None
    s_patch = _patch(im, strip)
    s_ink = _ink(s_patch)
    s_mag = np.max(np.abs(s_ink), axis=2)
    thresh = max(14.0, main_peak * 0.45)
    active = s_mag > thresh
    xs = np.flatnonzero(active.any(axis=0))
    if len(xs) < 2:
        return None
    h = main_rect[3] - main_rect[1]
    sw = strip[2] - strip[0]
    clusters = np.split(xs, np.where(np.diff(xs) > 2)[0] + 1)
    ordered = reversed(clusters) if sign < 0 else clusters
    main_rgb = np.median(main_patch[main_mag > thresh].astype(np.float32), axis=0) if np.any(main_mag > thresh) else None
    if main_rgb is None:
        return None
    for c in ordered:
        c0, c1 = int(c[0]), int(c[-1])
        cw = c1 - c0 + 1
        gap = (sw - 1 - c1) if sign < 0 else c0
        outer_margin = c0 if sign < 0 else (sw - 1 - c1)
        if gap > round(0.55 * h) or not (2 <= cw <= max(4, round(0.80 * h))) or outer_margin < 2:
            continue
        yy = np.where(active[:, c])[0]
        if len(yy) < 4:
            continue
        y_span = int(np.ptp(yy)) + 1
        if not (0.20 * h <= y_span <= 1.15 * len(s_mag)):
            continue
        sub_active = active[:, c0 : c1 + 1]
        glyph_rgb = np.median(s_patch[:, c0 : c1 + 1][sub_active].astype(np.float32), axis=0)
        if float(np.linalg.norm(glyph_rgb - main_rgb)) > 52.0:
            continue
        if near and not any(_agreement(s_ink, _ink(_patch(v, strip))) > 0.74 for v in near):
            return "veto"
        return (c0, c1)
    return None


def _expand(im, rect, near, top, bottom, left, right, reasons):
    x, y, r, b = rect
    h = b - y
    dy = max(2, round(0.22 * h))
    dx = max(4, round(0.32 * h))
    a, c = max(left, x - dx), min(right, r + dx)
    y_ext, b_ext = max(top, y - dy), min(bottom, b + dy)
    main_patch = _patch(im, rect)
    main_mag = np.max(np.abs(_ink(main_patch)), axis=2)
    main_peak = float(np.percentile(main_mag, 95)) if main_mag.size else 0.0
    main_nonzero = main_mag[main_mag > 8.0]
    main_ref = float(np.median(main_nonzero)) if main_nonzero.size else 0.0
    main_act = main_mag > max(9.5, main_ref * 0.55)
    main_rgb = np.median(main_patch[main_act].astype(np.float32), axis=0) if np.any(main_act) else None
    # Check outlying point trains and synchronized edge brackets/punctuation separately.
    for sign, strip in ((-1, (max(left, x - 2 * h), y_ext, x, b_ext)), (1, (r, y_ext, min(right, r + 2 * h), b_ext))):
        if strip[2] - strip[0] < 6:
            continue
        s_patch = _patch(im, strip)
        ink = _ink(s_patch)
        cur_edge = x if sign < 0 else r
        dot_th = max(8.5, min(float(abs(ink).max()) * 0.36, main_ref * 0.85) if main_ref > 0 else float(abs(ink).max()) * 0.36, main_ref * 0.45)
        if _dots(ink, main_ref=main_ref, sign=sign, h=h):
            same = (not near) or any(_agreement(ink, _ink(_patch(v, strip))) > 0.74 for v in near)
            if not same:
                reasons.append("orphan_motion_veto")
                continue
            col = np.flatnonzero(abs(ink).max((0, 2)) > dot_th)
            if len(col) and col[-1] - col[0] < 1.85 * h:
                if sign < 0:
                    cur_edge = max(left, strip[0] + int(col[0]))
                    a = max(left, min(a, cur_edge - dy))
                else:
                    cur_edge = min(right, strip[0] + int(col[-1]) + 1)
                    c = min(right, max(c, cur_edge + dy))
                reasons.append("stable_edge_points")
        g_strip = (max(left, cur_edge - round(1.15 * h)), y_ext, cur_edge, b_ext) if sign < 0 else (cur_edge, y_ext, min(right, cur_edge + round(1.15 * h)), b_ext)
        hit = _adjacent_glyph(im, rect, g_strip, sign, near)
        if hit == "veto":
            reasons.append("adjacent_glyph_motion_veto")
        elif isinstance(hit, tuple):
            c0, c1 = hit
            if sign < 0:
                a = max(left, min(a, g_strip[0] + c0 - dy))
            else:
                c = min(right, max(c, g_strip[0] + c1 + 1 + dy))
            reasons.append("adjacent_edge_glyph")
    return a, y_ext, c, b_ext


def line_records(video, reader, z, event, integrated=True):
    spec = reader.zones[z]
    zone = video.observations.zones[z]
    source = event.source
    members = event.members
    near_ids = [k for k in (source - 1, source + 1) if k in video.frame_timestamps]
    peers = (
        sorted(
            (
                k
                for k in members
                if k != source and abs(video.frame_timestamps[k] - video.frame_timestamps[source]) <= 350
            ),
            key=lambda k: abs(k - source),
        )[:5]
        if integrated
        else []
    )
    frames = reader.read({source, *near_ids, *peers}, {z})
    im = frames[z, source]
    near = [frames[z, i] for i in near_ids if (z, i) in frames]
    sample = zone.frames[source]
    dets = sample.detection or []
    lines = rows(dets, spec, im)
    for n, line in enumerate(lines):
        x, y, r, b = core = line["rect"]
        h = b - y
        ink = _ink(_patch(im, core))
        strength = float(np.sqrt((ink**2).mean()))
        adjacent = [_agreement(ink, _ink(_patch(v, core))) for v in near]
        reasons = ["projection_split" if line["split"] else "first_pass"]
        rects = [core]
        for k in peers:
            peer = frames.get((z, k))
            if peer is None or _agreement(ink, _ink(_patch(peer, core))) < 0.76:
                continue
            candidates = rows(zone.frames[k].detection or [], spec)
            if len(candidates) != len(lines):
                continue
            l, t, u, v = candidates[n]["rect"]
            if (
                abs(t - y) + abs(v - b) < 0.35 * h
                and max(abs(l - x), abs(r - u)) < 0.8 * h
                and min(l, t, spec["w"] - u, spec["h"] - v) > 0
            ):
                rects.append((l, t, u, v))
        if len(rects) >= 3:
            x = min(x, int(np.percentile([p[0] for p in rects], 10)))
            r = max(r, int(np.ceil(np.percentile([p[2] for p in rects], 90))))
            reasons.append("stroke_consensus")
        top, left, bottom, right = 0, 0, spec["h"], spec["w"]
        for other in lines:
            if other is line:
                continue
            l, t, u, v = other["rect"]
            if v <= y:
                top = max(top, (v + y) // 2)
            elif t >= b:
                bottom = min(bottom, (t + b) // 2)
            elif l >= r:
                right = min(right, (l + r) // 2)
            elif u <= x:
                left = max(left, (u + x) // 2)
            else:
                reasons.append("overlap_single_frame")
                x, y, r, b = core
        extended = _expand(im, (x, y, r, b), near, top, bottom, left, right, reasons) if integrated else core
        if not integrated:
            reasons.append("single_box")
        sx, sy = spec["sx"], spec["sy"]
        offset = [spec["ox"], spec["oy"]] * 2
        meta = dict(
            id=f"z{z}-g{event.start}-f{source}-l{n}",
            zone=z,
            group=event.start,
            source=source,
            display_index=source + video.observations.display_origin,
            members=members,
            pts=video.observations.source_pts[source],
            pts_ms=video.frame_timestamps[source],
            group_ms=video.frame_timestamps[event.start],
            line=n,
            row=line.get("row", n),
            core=core,
            crop=extended,
            original=[i + j for i, j in zip(extended, offset)],
            scale=[sx, sy],
            grid=getattr(sample, "grid", None),
            detections=dets,
            box_ids=[i for _, i in sorted(line["parts"])],
            box=polygon((x, y, r, b), sx, sy),
            det_score=line["score"],
            strength=strength,
            neighbors=adjacent,
            points=_dots(ink),
            reasons=reasons,
            matched=len(rects),
        )
        yield meta, _patch(im, extended)


def export_lines(video, destination, integrated=True, sources=None, progress=None):
    folder = Path(destination)
    folder.mkdir(exist_ok=True, parents=True)
    zones = [source_zone(z) for z in video.validated_zones]
    events = sorted(
        (e.source, i, e)
        for i, zone in enumerate(video.observations.zones)
        for e in zone.recognition.values()
        if sources is None or e.source in sources
    )
    total = len(events)
    if progress is not None and total > 0:
        progress(0, total)
    step = max(1, total // 50)
    last_report = time.monotonic()
    records = []
    with (
        WindowFrames(video.path, video.observations, zones) as reader,
        (folder / "requests.jsonl").open("w", encoding="utf8") as fp,
    ):
        for idx, (_, z, event) in enumerate(events, 1):
            for meta, rgb in line_records(video, reader, z, event, integrated):
                path = folder / (meta["id"] + ".png")
                png(path, rgb)
                meta["path"] = str(path.resolve())
                fp.write(json.dumps(meta, ensure_ascii=False) + "\n")
                records.append(meta)
            if progress is not None:
                now = time.monotonic()
                if idx == total or idx % step == 0 or now - last_report >= 0.5:
                    progress(idx, total)
                    last_report = now
        (folder / "decode.json").write_text(
            json.dumps(dict(decoded=reader.decoded, converted=reader.converted, peak_cache=reader.peak_cache_bytes))
        )
    return records


def render_overlay(rgb: np.ndarray, det_rects: list[tuple[int, int, int, int]],
                   core_rects: list[tuple[int, int, int, int]],
                   crop_rects: list[tuple[int, int, int, int]]) -> np.ndarray:
    """Draw raw DET boxes (red), grouped core boxes (yellow), and extended crop boxes (green) without external deps."""
    canvas = rgb.copy()
    h, w, _ = canvas.shape

    def draw_box(rect, color, thickness=1):
        x0, y0, x1, y1 = rect
        x0, y0 = max(0, min(w - 1, x0)), max(0, min(h - 1, y0))
        x1, y1 = max(x0 + 1, min(w, x1)), max(y0 + 1, min(h, y1))
        t = min(thickness, max(1, (x1 - x0) // 2), max(1, (y1 - y0) // 2))
        canvas[y0 : y0 + t, x0:x1] = color
        canvas[y1 - t : y1, x0:x1] = color
        canvas[y0:y1, x0 : x0 + t] = color
        canvas[y0:y1, x1 - t : x1] = color

    for r in det_rects:
        draw_box(r, (255, 70, 70), 1)
    for r in core_rects:
        draw_box(r, (255, 220, 40), 1)
    for r in crop_rects:
        draw_box(r, (40, 235, 160), 2)
    return canvas


def main() -> None:
    import argparse
    import pickle
    import sys

    cli_root = str(Path(__file__).resolve().parents[1])
    if cli_root not in sys.path:
        sys.path.insert(0, cli_root)

    parser = argparse.ArgumentParser(description="Standalone lossless line-crop & overlay exporter (no REC loaded).")
    parser.add_argument("--state", required=True, type=Path, help="Pickled Video state with first-pass observations")
    parser.add_argument("--output", required=True, type=Path, help="Output folder for crops, overlays, and requests.jsonl")
    parser.add_argument("--sources", type=str, default="", help="Comma-separated 0-based source frame indices (optional)")
    parser.add_argument("--single", action="store_true", help="Disable cross-frame consensus and edge expansion")
    args = parser.parse_args()

    video = pickle.loads(args.state.read_bytes())
    src_set = {int(s) for s in args.sources.split(",") if s.strip()} if args.sources.strip() else None
    records = export_lines(video, args.output, integrated=not args.single, sources=src_set)
    zones = [source_zone(z) for z in video.validated_zones]
    by_frame: dict[tuple[int, int], list[dict]] = {}
    for rec in records:
        by_frame.setdefault((rec["zone"], rec["source"]), []).append(rec)
    overlay_dir = args.output / "overlays"
    overlay_dir.mkdir(exist_ok=True, parents=True)
    if by_frame:
        with WindowFrames(video.path, video.observations, zones) as reader:
            frames = reader.read({s for _, s in by_frame}, {z for z, _ in by_frame})
            for (z, s), items in sorted(by_frame.items()):
                rgb = frames.get((z, s))
                if rgb is None:
                    continue
                dets = [bounds(d["poly"], zones[z]) for d in (video.observations.zones[z].frames[s].detection or [])]
                cores = [tuple(r["core"]) for r in items]
                crops = [tuple(r["crop"]) for r in items]
                png(overlay_dir / f"overlay_z{z}_f{s:05d}.png", render_overlay(rgb, dets, cores, crops))
    print(f"Exported {len(records)} line crops and {len(by_frame)} overlays to {args.output}")


if __name__ == "__main__":
    main()
