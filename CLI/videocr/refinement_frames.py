"""Read the same OCR coordinate space directly from the unmasked video."""
from __future__ import annotations

from collections import OrderedDict
from math import sqrt
from typing import Any, cast

import av
import numpy as np

from .observations import PipelineObservations
from .pyav_adapter import Capture


def matching_zones(zones: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Bound the raster size for very large full-frame OCR configurations."""
    result = []
    for zone in zones:
        w, h = zone['w'], zone['h']
        factor = min(1., 1920 / w, 1920 / h, sqrt(460_000 / (w * h)))
        target_w, target_h = max(2, round(w * factor)), max(2, round(h * factor))
        result.append({**zone, 'ocr_w': w, 'ocr_h': h, 'w': target_w, 'h': target_h,
                       'scale_str': f'{target_w}:{target_h}:flags=area:threads=1'})
    return result


class WindowFrames:
    def __init__(self, path: str, observations: PipelineObservations, zones: list[dict[str, Any]]) -> None:
        self.capture = Capture(path)
        self.zones = zones
        self.origin = observations.display_origin
        self.indices = {pts: index for index, pts in observations.source_pts.items() if pts is not None}
        ordered = tuple(observations.source_pts.values())
        self.seekable = (len(self.indices) == len(ordered)
                         and all(a < b for a, b in zip(ordered, ordered[1:])))
        self.pts = observations.source_pts
        self.graphs: dict[int, tuple[av.filter.Graph, Any]] = {}
        self.cache: OrderedDict[tuple[int, int], np.ndarray] = OrderedDict()
        self.pending: tuple[int, av.VideoFrame] | None = None
        self.current = -1
        self.sequential_index = -self.origin
        self.decoded = 0
        self.converted = 0
        self.cache_bytes = 0
        self.peak_cache_bytes = 0

    def __enter__(self) -> WindowFrames:
        self.capture.__enter__()
        return self

    def __exit__(self, *exc: Any) -> None:
        self.capture.__exit__(*exc)

    def _seek(self, index: int) -> None:
        capture = self.capture
        if capture.container is None or capture.stream is None:
            return
        if not self.seekable:
            # Missing or repeated PTS need exact display order. Reopening also covers nonseekable files.
            capture.__exit__(None, None, None)
            capture.__enter__()
            self.sequential_index = -self.origin
        else:
            pts = self.pts[index]
            assert pts is not None
            try:
                capture.container.seek(pts, stream=capture.stream, backward=True)
                capture.frame_iterator = capture.container.decode(capture.stream)
            except av.error.FFmpegError:
                capture.__exit__(None, None, None)
                capture.__enter__()
        self.pending = None
        self.current = -1
        self.graphs.clear()

    def _convert(self, frame: av.VideoFrame, zone: int) -> np.ndarray:
        if zone not in self.graphs:
            spec = self.zones[zone]
            graph = av.filter.Graph()
            src = graph.add_buffer(template=frame)
            crop = graph.add('crop', spec['crop_str'])
            scale = graph.add('scale', spec['scale_str'])
            fmt = graph.add('format', 'rgb24')
            sink = graph.add('buffersink')
            for left, right in zip((src, crop, scale, fmt), (crop, scale, fmt, sink)):
                left.link_to(right)
            graph.configure()
            self.graphs[zone] = graph, sink
        graph, sink = self.graphs[zone]
        graph.push(frame)
        self.converted += 1
        return cast(av.VideoFrame, sink.pull()).to_ndarray()

    def _read_until(self, index: int) -> None:
        if self.pending is not None and self.pending[0] >= index:
            return
        self.pending = None
        while True:
            ok, frame, _ = self.capture.read()
            if not ok or frame is None:
                return
            self.decoded += 1
            if self.seekable:
                display_index = self.indices.get(frame.pts, -1)
            else:
                display_index = self.sequential_index
                self.sequential_index += 1
            if display_index >= index:
                self.current = display_index
                self.pending = display_index, frame
                return

    def read(self, indices: set[int], zones: set[int]) -> dict[tuple[int, int], np.ndarray]:
        """Share decoding across zones and keep a bounded cache for overlapping requests."""
        result = {}
        for index in sorted(indices):
            missing = {zone for zone in zones if (zone, index) not in self.cache}
            if missing:
                if index < self.current or (self.seekable and index > self.current + 96):
                    self._seek(index)
                self._read_until(index)
                if self.pending is not None and self.pending[0] == index:
                    for zone in sorted(missing):
                        image = self._convert(self.pending[1], zone)
                        self.cache[zone, index] = image
                        self.cache_bytes += image.nbytes
            for zone in zones:
                key = zone, index
                if key in self.cache:
                    result[key] = self.cache[key]
                    self.cache.move_to_end(key)
            while self.cache_bytes > 384 * 1024 * 1024:
                _, image = self.cache.popitem(last=False)
                self.cache_bytes -= image.nbytes
            self.peak_cache_bytes = max(self.peak_cache_bytes, self.cache_bytes)
        return result

    @property
    def estimated_bytes_per_frame(self) -> int:
        return sum(zone['w'] * zone['h'] * 3 for zone in self.zones)
