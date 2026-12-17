from __future__ import annotations

import ast
import concurrent.futures
import copy
import json
import os
import queue
import re
import shutil
import threading
from pathlib import Path
from time import perf_counter
from typing import Any, cast

import av
import fast_ssim
import wordninja_enhanced as wordninja

from . import utils
from .diagnostics import DiagnosticLogger, resolve_log_level
from .frame_change import (
    DEFAULT_BLOCK_SIZE,
    DEFAULT_FRAME_CHANGE_METHOD,
    DEFAULT_MAE_THRESHOLD,
    DEFAULT_TIGHT_BOX_SSIM_THRESHOLD,
    max_block_mae,
)
from .models import PredictedFrames, PredictedSubtitle
from .observations import FrameObservation, PipelineObservations, RecognitionObservation, ZoneObservations
from .pyav_adapter import Capture, VideoDecodeError, get_video_properties


class Video:
    path: str
    lang: str
    use_fullframe: bool
    paddleocr_path: str
    google_lens_path: str
    post_processing: bool
    det_model_dir: str
    rec_model_dir: str
    cls_model_dir: str
    duration_ms: int
    height: int
    width: int
    coded_width: int
    sample_aspect_ratio: float
    pred_frames_zone1: list[PredictedFrames]
    pred_frames_zone2: list[PredictedFrames]
    pred_subs: list[PredictedSubtitle]
    validated_zones: list[dict[str, Any]]
    frame_timestamps: dict[int, float]
    start_time_offset_ms: float
    avg_frame_duration_ms: float

    def __init__(self, path: str, paddleocr_path: str, det_model_dir: str, rec_model_dir: str, cls_model_dir: str, google_lens_path: str) -> None:
        self.path = path
        self.paddleocr_path = paddleocr_path
        self.det_model_dir = det_model_dir
        self.rec_model_dir = rec_model_dir
        self.cls_model_dir = cls_model_dir
        self.google_lens_path = google_lens_path
        self.observations: PipelineObservations | None = None
        self.refine_subtitle_tracks = False
        self.refinement_debug: str | None = None
        self.boundary_model: str = 'off'
        self.boundary_model_path: str | None = None
        self.diagnostics: DiagnosticLogger | None = None
        self._own_diagnostics = False
        self._ocr_elapsed_ms = 0.0
        self.frame_timestamps = {}
        self.start_time_offset_ms = 0.0
        self.avg_frame_duration_ms = 0.0

        props = get_video_properties(self.path)
        self.height = props['height']
        self.width = props['width']
        self.coded_width = props['coded_width']
        self.sample_aspect_ratio = props['sample_aspect_ratio']
        self.duration_ms = props['duration_ms']
        self.start_time_offset_ms = props['start_time_offset_ms']

    def run_ocr(self, use_gpu: bool, ocr_engine: str, lang: str, use_angle_cls: bool, time_start: str, time_end: str, conf_threshold: int,
                use_fullframe: bool, brightness_threshold: int | None, ssim_threshold: int, subtitle_position: str, frames_to_skip: int,
                crop_zones: list[dict[str, int]], ocr_image_max_width: int, disable_stitching: bool, normalize_to_simplified_chinese: bool,
                save_ocr_images: bool, ocr_images_output_dir: str, *,
                frame_change_method: str = DEFAULT_FRAME_CHANGE_METHOD, block_size: int = DEFAULT_BLOCK_SIZE,
                mae_threshold: float = DEFAULT_MAE_THRESHOLD, tight_ssim_threshold: int = DEFAULT_TIGHT_BOX_SSIM_THRESHOLD,
                refine_subtitle_tracks: bool = False,
                refinement_debug: str | None = None, rec_model: str | None = None,
                log_level: str | None = None, log_dir: str | None = None,
                _diagnostics: DiagnosticLogger | None = None) -> None:
        if use_gpu and utils.is_cpu_only_paddleocr(self.paddleocr_path):
            use_gpu = False
        hayai = rec_model == 'hayai'
        if hayai:
            from .hayai import runtime
            if (ocr_engine != 'paddleocr' or lang not in ('ja','japan') or use_angle_cls
                    or os.path.basename(self.det_model_dir) not in ('PP-OCRv6_manga_det','PP-OCRv6_medium_det')):
                raise ValueError('Hayai requires horizontal Japanese, Paddle Manga/Server DET and angle classification off.')
            runtime(self.rec_model_dir)
        effective_log_level = resolve_log_level(log_level, save_ocr_images)
        effective_log_dir = log_dir if log_dir is not None else ocr_images_output_dir
        if _diagnostics is not None:
            self.diagnostics = _diagnostics
            self._own_diagnostics = False
        elif effective_log_level != 'off':
            self.diagnostics = DiagnosticLogger(effective_log_level, effective_log_dir, managed_externally=False)
            self._own_diagnostics = True
            try:
                video_size = os.path.getsize(self.path)
            except OSError:
                video_size = None
            self.diagnostics.set_environment_and_config(
                video_props={
                    'path': str(Path(self.path).resolve()) if Path(self.path).exists() else self.path,
                    'file_size_bytes': video_size,
                    'width': self.width,
                    'height': self.height,
                    'coded_width': self.coded_width,
                    'sample_aspect_ratio': self.sample_aspect_ratio,
                    'duration_ms': self.duration_ms,
                    'start_time_offset_ms': self.start_time_offset_ms,
                },
                models={
                    'ocr_engine': ocr_engine,
                    'effective_rec_engine': 'hayai' if hayai else ocr_engine,
                    'det_model_dir': self.det_model_dir,
                    'rec_model_dir': self.rec_model_dir,
                    'cls_model_dir': self.cls_model_dir,
                    'det_model_name': utils.get_paddle_model_name(self.det_model_dir) if self.det_model_dir else None,
                    'rec_model_name': 'hayai' if hayai else (utils.get_paddle_model_name(self.rec_model_dir) if self.rec_model_dir else None),
                },
                effective_config={
                    'lang': lang,
                    'time_start': time_start,
                    'time_end': time_end,
                    'conf_threshold': conf_threshold,
                    'use_fullframe': use_fullframe,
                    'use_gpu': use_gpu,
                    'use_angle_cls': use_angle_cls,
                    'brightness_threshold': brightness_threshold,
                    'ssim_threshold': ssim_threshold,
                    'tight_ssim_threshold': tight_ssim_threshold,
                    'frame_change_method': frame_change_method,
                    'block_size': block_size,
                    'mae_threshold': mae_threshold,
                    'subtitle_position': subtitle_position,
                    'frames_to_skip': frames_to_skip,
                    'crop_zones': crop_zones,
                    'ocr_image_max_width': ocr_image_max_width,
                    'disable_stitching': disable_stitching,
                    'normalize_to_simplified_chinese': normalize_to_simplified_chinese,
                    'refine_subtitle_tracks': refine_subtitle_tracks,
                    'refinement_debug': refinement_debug,
                    'log_level': effective_log_level,
                    'log_dir': effective_log_dir,
                },
                use_gpu=use_gpu,
                paddleocr_path=self.paddleocr_path,
            )
        else:
            self.diagnostics = None
            self._own_diagnostics = False

        diag = self.diagnostics
        save_images_active = bool(diag and diag.is_enhanced and diag.images_enabled and diag.run_dir is not None)
        active_images_dir = str(diag.run_dir) if save_images_active and diag is not None and diag.run_dir is not None else ''
        if save_images_active:
            print(f'OCR logs: {active_images_dir}', flush=True)
        if refinement_debug is not None and Path(refinement_debug).resolve() == Path(self.path).resolve():
            raise ValueError('The refinement debug file must differ from the input video.')
        if frame_change_method not in ("ssim", "block_mae"):
            raise ValueError(f"Invalid frame change method: {frame_change_method}")
        use_block_mae = frame_change_method == "block_mae"
        if use_block_mae:
            if not isinstance(block_size, int) or isinstance(block_size, bool) or block_size < 1:
                raise ValueError("Block Size must be a positive integer.")
            if not 0 <= mae_threshold <= 255:
                raise ValueError("MAE Threshold must be a finite number from 0 to 255.")

        if not 0 <= tight_ssim_threshold <= 100:
            raise ValueError("Tight SSIM Threshold must be an integer from 0 to 100.")
        conf_threshold_ratio = conf_threshold / 100
        ssim_threshold_ratio = ssim_threshold / 100
        tight_box_ssim_ratio = tight_ssim_threshold / 100
        filter_frames = use_block_mae or ssim_threshold_ratio < 1
        self.lang = lang
        self.use_fullframe = use_fullframe
        self.validated_zones = []
        self.pred_frames_zone1 = []
        self.pred_frames_zone2 = []
        self.frame_timestamps.clear()
        self.avg_frame_duration_ms = 0.0
        self.refine_subtitle_tracks = refine_subtitle_tracks
        self.refinement_debug = refinement_debug
        self.observations = None
        self._ocr_elapsed_ms = 0.0

        user_start_ms = 0.0
        if time_start:
            user_start_ms = utils.get_ms_from_time_str(time_start)

        target_start_ms = user_start_ms + self.start_time_offset_ms

        target_end_ms = None
        target_end_str = "Unknown"

        if time_end:
            user_end_ms = utils.get_ms_from_time_str(time_end)
            target_end_ms = user_end_ms + self.start_time_offset_ms
            target_end_str = utils.get_srt_timestamp_from_ms(user_end_ms).split(',')[0]
        elif self.duration_ms > 0:
            target_end_str = utils.get_srt_timestamp_from_ms(self.duration_ms).split(',')[0]

        for zone in crop_zones:
            if zone['y'] >= self.height:
                raise ValueError(f"Crop Y position ({zone['y']}) is outside video height ({self.height}).")
            if zone['x'] >= self.width:
                raise ValueError(f"Crop X position ({zone['x']}) is outside video width ({self.width}).")

            if zone['y'] + zone['height'] > self.height:
                print(f"Warning: Crop area extends out of bounds (crop_y + crop_height > video height ({self.height})). The crop area will be clipped.", flush=True)
            if zone['x'] + zone['width'] > self.width:
                print(f"Warning: Crop area extends out of bounds (crop_x + crop_width > video width ({self.width})). The crop area will be clipped.", flush=True)

            self.validated_zones.append({
                'x_start': zone['x'],
                'y_start': zone['y'],
                'x_end': zone['x'] + zone['width'],
                'y_end': zone['y'] + zone['height'],
                'midpoint_y': zone['y'] + (zone['height'] / 2)
            })

        # Handle full frame and fallback scenarios by injecting them as standard zones
        if self.use_fullframe:
            # Overwrite any user zones with a single full-frame zone
            self.validated_zones = [{
                'x_start': 0,
                'y_start': 0,
                'x_end': self.width,
                'y_end': self.height,
                'midpoint_y': self.height / 2
            }]
        elif not self.validated_zones:
            # Default to bottom third if no zones were provided
            self.validated_zones.append({
                'x_start': 0,
                'y_start': 2 * self.height // 3,
                'x_end': self.width,
                'y_end': self.height,
                'midpoint_y': (2 * self.height // 3) + (self.height // 6)
            })

        # Pre-calculate FFmpeg crop and scale strings for all zones
        for val_zone in self.validated_zones:
            crop_w = max(2, (min(self.width, val_zone['x_end']) - max(0, val_zone['x_start'])) & ~1)
            crop_h = max(2, (min(self.height, val_zone['y_end']) - max(0, val_zone['y_start'])) & ~1)
            crop_x = max(0, val_zone['x_start']) & ~1
            crop_y = max(0, val_zone['y_start']) & ~1

            # Resize image
            MIN_SIDE = 64
            scale_ratio = 1.0
            if ocr_image_max_width and crop_w > ocr_image_max_width:
                scale_ratio = ocr_image_max_width / crop_w

            min_required_ratio = MIN_SIDE / min(crop_w, crop_h)
            if scale_ratio < min_required_ratio:
                scale_ratio = min_required_ratio

            target_w = max(2, int(crop_w * scale_ratio) & ~1)
            target_h = max(2, int(crop_h * scale_ratio) & ~1)

            if self.sample_aspect_ratio and self.sample_aspect_ratio != 1:
                crop_x_coded = int(crop_x / self.sample_aspect_ratio) & ~1
                crop_w_coded = max(2, int(crop_w / self.sample_aspect_ratio) & ~1)
                crop_w_coded = min(crop_w_coded, (self.coded_width - crop_x_coded) & ~1)
            else:
                crop_x_coded = crop_x
                crop_w_coded = crop_w

            val_zone['w'] = target_w
            val_zone['h'] = target_h
            val_zone['crop_str'] = f"{crop_w_coded}:{crop_h}:{crop_x_coded}:{crop_y}"
            val_zone['scale_str'] = f"{target_w}:{target_h}:flags=area:threads=1"

        if hayai or refine_subtitle_tracks or refinement_debug is not None:
            self.observations = PipelineObservations(
                [ZoneObservations() for _ in self.validated_zones], "hayai" if hayai else ocr_engine, conf_threshold_ratio,
                range_end_ms=target_end_ms,
            )
        observations = self.observations
        ocr_started = perf_counter()
        temp_dir = utils.create_clean_temp_dir()

        try:
            raw_queue: queue.Queue[Any] = queue.Queue(maxsize=100)
            processed_queue: queue.Queue[Any] = queue.Queue(maxsize=100)
            write_queue: queue.Queue[Any] = queue.Queue(maxsize=200)
            start_index_queue: queue.Queue[Any] = queue.Queue()
            stop_event = threading.Event()
            drain_event = threading.Event()
            error_list: list[Exception] = []

            MAX_STITCH_WIDTH = 1500
            MAX_STITCH_HEIGHT = 1500
            GRID_SPACING = 10
            MAX_STITCH_COLS = 3
            MAX_STITCH_ROWS = 10
            FILENAME_ZERO_PADDING = 8

            batch_limits: dict[int, int] = {}
            zone_cols: dict[int, int] = {}
            for z_idx, z in enumerate(self.validated_zones):
                if disable_stitching:
                    batch_limits[z_idx] = 1
                    zone_cols[z_idx] = 1
                else:
                    cols = utils.grid_cols(z['w'], MAX_STITCH_WIDTH, GRID_SPACING, MAX_STITCH_COLS)
                    zone_cols[z_idx] = cols
                    batch_limits[z_idx] = utils.get_batch_limit(cols, z['h'], MAX_STITCH_HEIGHT, GRID_SPACING, MAX_STITCH_ROWS)

            needs_stitching = any(limit > 1 for limit in batch_limits.values())
            blank_canvas = memoryview(bytes(MAX_STITCH_WIDTH * MAX_STITCH_HEIGHT * 3 if needs_stitching else 0))

            def producer_thread() -> None:
                try:
                    with Capture(self.path) as v:
                        is_seeking = user_start_ms > 0

                        if is_seeking and observations is None:
                            v.seek(target_start_ms)

                        if observations is not None and v.stream is not None:
                            observations.time_base = str(v.stream.time_base)

                        current_index = 0
                        modulo = frames_to_skip + 1
                        first_queued = False
                        last_timestamp_ms: float | None = None

                        while not stop_event.is_set():
                            try:
                                success, raw_frame, timestamp_ms = v.read()
                            except av.error.FFmpegError as e:
                                if last_timestamp_ms is None:
                                    location = f"while reading frame {current_index + 1}"
                                else:
                                    last_timestamp = utils.get_srt_timestamp_from_ms(last_timestamp_ms - self.start_time_offset_ms).split(',')[0]
                                    location = (f"while reading frame {current_index + 1} (last successfully decoded timestamp: {last_timestamp})")
                                raise VideoDecodeError(f"Video decoding failed {location}. FFmpeg reported: {e}") from e

                            if not success:
                                break

                            last_timestamp_ms = timestamp_ms

                            # Check Start Time
                            if is_seeking:
                                if timestamp_ms < target_start_ms:
                                    if observations is not None:
                                        observations.display_origin += 1
                                    continue
                                else:
                                    is_seeking = False

                            # Check End Time
                            if target_end_ms is not None and timestamp_ms > target_end_ms:
                                if observations is not None:
                                    observations.terminal_ms = timestamp_ms
                                break

                            if observations is not None and raw_frame is not None:
                                observations.source_pts[current_index] = raw_frame.pts
                                if raw_frame.duration and v.stream is not None and v.stream.time_base is not None:
                                    observations.terminal_ms = timestamp_ms + float(raw_frame.duration * v.stream.time_base * 1000)
                                else:
                                    observations.terminal_ms = None

                            if not first_queued:
                                start_index_queue.put(current_index)
                                first_queued = True

                            should_process_frame = (current_index % modulo == 0)
                            if should_process_frame:
                                raw_queue.put((current_index, timestamp_ms, raw_frame))
                            else:
                                raw_queue.put((current_index, timestamp_ms, None))

                            current_index += 1

                except Exception as e:
                    error_list.append(e)
                    stop_event.set()

                finally:
                    if not first_queued:
                        start_index_queue.put(None)
                    raw_queue.put(None)

            def worker_thread() -> None:
                graph = None
                sinks: list[Any] = []

                try:
                    while not stop_event.is_set():
                        try:
                            item = raw_queue.get(timeout=0.5)
                        except queue.Empty:
                            continue

                        if item is None:
                            raw_queue.put(None)
                            break

                        current_index, timestamp_ms, raw_frame = item

                        if raw_frame is None:
                            processed_queue.put((current_index, timestamp_ms, None))
                            continue

                        images_to_process: list[dict[str, Any]] = []

                        # Filter Graph
                        if graph is None:
                            graph = av.filter.Graph()
                            buffer_node = graph.add_buffer(template=raw_frame)
                            num_zones = len(self.validated_zones)

                            if num_zones == 2:
                                main_split = graph.add("split", "2")
                                buffer_node.link_to(main_split)

                            for i, z in enumerate(self.validated_zones):
                                crop_node = graph.add("crop", z['crop_str'])

                                if num_zones == 2:
                                    main_split.link_to(crop_node, output_idx=i)
                                else:
                                    buffer_node.link_to(crop_node)

                                last = graph.add("scale", z['scale_str'])
                                crop_node.link_to(last)

                                fmt_base_node = graph.add("format", "rgb24")
                                last.link_to(fmt_base_node)
                                last = fmt_base_node

                                if brightness_threshold is not None:
                                    thresh_split = graph.add("split", "2")
                                    last.link_to(thresh_split)

                                    gray_node = graph.add("format", "gray")
                                    thresh_split.link_to(gray_node, output_idx=0)

                                    lut_node = graph.add("lut", f"c0='255*gt(val,{brightness_threshold})'")
                                    gray_node.link_to(lut_node)

                                    mask_rgb_node = graph.add("format", "rgb24")
                                    lut_node.link_to(mask_rgb_node)

                                    blend_node = graph.add("blend", "all_mode=multiply")
                                    thresh_split.link_to(blend_node, output_idx=1)
                                    mask_rgb_node.link_to(blend_node, input_idx=1)
                                    last = blend_node

                                    fmt_out_node = graph.add("format", "rgb24")
                                    last.link_to(fmt_out_node)
                                    last = fmt_out_node

                                sink_node = graph.add("buffersink")
                                last.link_to(sink_node)
                                sinks.append(sink_node)

                            graph.configure()

                        graph.push(raw_frame)

                        for idx, sink in enumerate(sinks):
                            processed_raw_frame = cast(av.VideoFrame, sink.pull())

                            img = utils.video_frame_to_frame(processed_raw_frame)
                            zone_idx = idx

                            sample: Any = None
                            if filter_frames:
                                w = img.width
                                if subtitle_position == "center":
                                    w_margin = int(w * 0.35)
                                    left, right = w_margin, w - w_margin
                                elif subtitle_position == "left":
                                    left, right = 0, int(w * 0.3)
                                elif subtitle_position == "right":
                                    left, right = int(w * 0.7), w
                                elif subtitle_position == "any":
                                    left, right = 0, w
                                else:
                                    raise ValueError(f"Invalid subtitle_position: {subtitle_position}")

                                if use_block_mae:
                                    sample = processed_raw_frame.to_ndarray(format="gray")[:, left:right].copy()
                                elif subtitle_position == "any":
                                    sample = img
                                else:
                                    sample = img.crop_columns(left, right)

                            images_to_process.append({
                                'zone_idx': zone_idx,
                                'img': img,
                                'change_sample': sample
                            })

                        processed_queue.put((current_index, timestamp_ms, images_to_process))

                except Exception as e:
                    error_list.append(e)
                    stop_event.set()

            def writer_thread() -> None:
                max_canvas: bytearray | None = None

                try:
                    while not stop_event.is_set():
                        try:
                            item = write_queue.get(timeout=0.5)
                        except queue.Empty:
                            if drain_event.is_set():
                                break
                            continue

                        frame_path, canvas_w, canvas_h, draw_instructions = item

                        if len(draw_instructions) == 1:
                            canvas_view = memoryview(draw_instructions[0][0].data)
                        else:
                            if max_canvas is None:
                                max_canvas = bytearray(MAX_STITCH_WIDTH * MAX_STITCH_HEIGHT * 3)

                            active_bytes = canvas_w * canvas_h * 3
                            canvas_view = memoryview(max_canvas)[:active_bytes]
                            canvas_view[:] = blank_canvas[:active_bytes]

                            for img, x, y in draw_instructions:
                                utils.blit(canvas_view, canvas_w, img, x, y)

                        jpeg_bytes = utils.encode_frame_to_jpeg(canvas_view, canvas_w, canvas_h, quality=80)
                        with open(frame_path, 'wb') as f:
                            f.write(jpeg_bytes)

                except Exception as e:
                    error_list.append(e)
                    stop_event.set()

            # Start Threads
            producer = threading.Thread(target=producer_thread)
            producer.start()

            num_workers = num_writers = (os.cpu_count() or 1) // 4 + 1
            workers: list[threading.Thread] = []
            for _ in range(num_workers):
                t = threading.Thread(target=worker_thread)
                t.start()
                workers.append(t)

            writers: list[threading.Thread] = []
            for _ in range(num_writers):
                t = threading.Thread(target=writer_thread)
                t.start()
                writers.append(t)

            def flush_batch(batch: list[Any], counter: int, zone_idx: int, prefix: str, out_dir: str, target_map: dict[str, Any]) -> int:
                queue_args = utils.prepare_stitch_batch(batch, counter, zone_idx, prefix, out_dir, target_map, zone_cols[zone_idx], GRID_SPACING, FILENAME_ZERO_PADDING)
                write_queue.put(queue_args)
                return counter + 1

            # Consumer Logic
            base_dir = active_images_dir if save_images_active else temp_dir
            det_stitched_dir = os.path.join(base_dir, "detection_input")
            utils.make_clean_ocr_image_dir(det_stitched_dir)

            det_stitch_map: dict[str, list[dict[str, Any]]] = {}
            det_counter = 0
            det_batches: dict[int, list[Any]] = {0: [], 1: []}
            frames_in_range = 0
            frames_sampled = 0
            frames_passed_gate = 0
            step1_started = perf_counter()

            prev_samples = [None] * len(self.validated_zones) if self.validated_zones else [None]
            expected_index = None
            success = False

            try:
                while expected_index is None and not stop_event.is_set():
                    if error_list:
                        break
                    try:
                        expected_index = start_index_queue.get(timeout=0.1)
                    except queue.Empty:
                        if not producer.is_alive():
                            break
                        continue

                if expected_index is not None:
                    buffer: dict[int, tuple[float, Any]] = {}
                    while not stop_event.is_set():
                        if error_list:
                            break

                        try:
                            item = processed_queue.get(timeout=0.1)
                        except queue.Empty:
                            if not producer.is_alive() and all(not w.is_alive() for w in workers) and processed_queue.empty():
                                break
                            continue

                        current_index, timestamp_ms, images_to_process = item
                        buffer[current_index] = (timestamp_ms, images_to_process)

                        # Process buffer sequentially
                        while expected_index in buffer:
                            timestamp_ms, images_to_process = buffer.pop(expected_index)
                            self.frame_timestamps[expected_index] = timestamp_ms
                            frames_in_range += 1
                            disp_origin_cur = observations.display_origin if observations is not None else 0
                            src_pts_cur = observations.source_pts.get(expected_index) if observations is not None else None

                            if expected_index % 15 == 0:
                                curr_str = utils.get_srt_timestamp_from_ms(timestamp_ms - self.start_time_offset_ms).split(',')[0]
                                print(f"\rStep 1/3: Processing video... Current: {curr_str} / {target_end_str}, Frame: {expected_index + 1}", end="", flush=True)

                            if images_to_process is None:
                                if diag is not None and diag.is_enhanced:
                                    diag.log_observation(
                                        'frame',
                                        frame_index=expected_index,
                                        display_index=expected_index + disp_origin_cur,
                                        pts=src_pts_cur,
                                        pts_ms=timestamp_ms,
                                        sampled=False,
                                        gate_method=frame_change_method if filter_frames else 'none',
                                        gate_passed=False,
                                        skip_reason='frames_to_skip',
                                    )
                            else:
                                frames_sampled += 1
                                for zone_data in images_to_process:
                                    zone_idx = zone_data['zone_idx']
                                    img = zone_data['img']
                                    observation = None
                                    if observations is not None:
                                        observation = FrameObservation(False)
                                        observations.zones[zone_idx].frames[expected_index] = observation
                                    gate_score: float | None = None
                                    gate_passed = True
                                    skip_reason: str | None = None
                                    if filter_frames:
                                        sample = zone_data['change_sample']
                                        previous = prev_samples[zone_idx]
                                        prev_samples[zone_idx] = sample
                                        if previous is not None:
                                            if use_block_mae:
                                                mae = max_block_mae(previous, sample, block_size)
                                                gate_score = float(mae)
                                                if observation is not None:
                                                    observation.mae = float(mae)
                                                if mae <= mae_threshold:
                                                    gate_passed = False
                                                    skip_reason = 'below_change_threshold'
                                            else:
                                                score = fast_ssim.ssim(previous.data, sample.data, sample.width, sample.height, channels=3, data_range=255)
                                                gate_score = float(score)
                                                if score > ssim_threshold_ratio:
                                                    gate_passed = False
                                                    skip_reason = 'below_change_threshold'

                                    if diag is not None and diag.is_enhanced:
                                        diag.log_observation(
                                            'frame',
                                            zone=zone_idx,
                                            frame_index=expected_index,
                                            display_index=expected_index + disp_origin_cur,
                                            pts=src_pts_cur,
                                            pts_ms=timestamp_ms,
                                            sampled=True,
                                            gate_method=frame_change_method if filter_frames else 'none',
                                            gate_score=round(gate_score, 5) if gate_score is not None else None,
                                            gate_threshold=mae_threshold if use_block_mae else (ssim_threshold_ratio if filter_frames else None),
                                            gate_passed=gate_passed,
                                            skip_reason=skip_reason,
                                        )
                                    if not gate_passed:
                                        continue

                                    frames_passed_gate += 1
                                    if observation is not None:
                                        observation.gate_passed = True
                                    det_batches[zone_idx].append({
                                        "img": img,
                                        "frame_idx": expected_index
                                    })

                                    if len(det_batches[zone_idx]) >= batch_limits[zone_idx]:
                                        det_counter = flush_batch(det_batches[zone_idx], det_counter, zone_idx, "det_stitched", det_stitched_dir, det_stitch_map)
                                        det_batches[zone_idx] = []

                            expected_index += 1

                    for z_idx in [0, 1]:
                        if det_batches[z_idx]:
                            det_counter = flush_batch(det_batches[z_idx], det_counter, z_idx, "det_stitched", det_stitched_dir, det_stitch_map)

                    if not error_list and expected_index > 0:
                        last_idx = expected_index - 1
                        final_ms = self.frame_timestamps.get(last_idx, 0)
                        final_str = utils.get_srt_timestamp_from_ms(final_ms - self.start_time_offset_ms).split(',')[0]

                        if target_end_ms is not None:
                            print(f"\rStep 1/3: Processing video... Current: {target_end_str} / {target_end_str}, Frame: {expected_index}", end="")
                            print("\nReached end time. Stopping.", flush=True)
                        else:
                            print(f"\rStep 1/3: Processing video... Current: {final_str} / {target_end_str}, Frame: {expected_index}", flush=True)

                success = True

            except KeyboardInterrupt:
                raise

            finally:
                is_aborting = not success or len(error_list) > 0

                if is_aborting:
                    stop_event.set()
                else:
                    drain_event.set()

                while not raw_queue.empty():
                    try:
                        raw_queue.get_nowait()
                    except queue.Empty:
                        break

                while not processed_queue.empty():
                    try:
                        processed_queue.get_nowait()
                    except queue.Empty:
                        break

                if is_aborting:
                    while not write_queue.empty():
                        try:
                            write_queue.get_nowait()
                        except queue.Empty:
                            break

                producer.join()
                for w in workers:
                    w.join()
                for w in writers:
                    w.join()

                if error_list:
                    raise error_list[0]

            ocr_end = expected_index if expected_index is not None else 0
            step1_ms = (perf_counter() - step1_started) * 1000
            if diag is not None:
                diag.update_performance({'step1_decode_filter_ms': round(step1_ms, 3)})
                diag.update_counts({
                    'frames_in_range': frames_in_range,
                    'frames_sampled': frames_sampled,
                    'frames_passed_change_gate': frames_passed_gate,
                })
                diag.update_video_runtime({
                    'display_origin': observations.display_origin if observations is not None else 0,
                    'time_base': observations.time_base if observations is not None else None,
                    'range_end_ms': target_end_ms,
                    'terminal_ms': observations.terminal_ms if observations is not None else None,
                    'validated_zones': self.validated_zones,
                    'total_decoded_frames_in_range': frames_in_range,
                })

            if len(self.frame_timestamps) > 1:
                min_idx = min(self.frame_timestamps.keys())
                max_idx = max(self.frame_timestamps.keys())
                if max_idx > min_idx:
                    total_duration = self.frame_timestamps[max_idx] - self.frame_timestamps[min_idx]
                    self.avg_frame_duration_ms = total_duration / (max_idx - min_idx)

            if diag is not None:
                diag.update_video_runtime({'avg_frame_duration_ms': self.avg_frame_duration_ms})

            if det_counter == 0:
                if diag is not None:
                    diag.log_event('detection', 'no_frames_passed_gate')
                return

            # --------------------------------------------------------
            # Detection pass and SSIM filtering on detected text boxes
            # --------------------------------------------------------
            step2_started = perf_counter()
            TIGHT_BOX_SSIM_THRESHOLD = tight_box_ssim_ratio
            total_stitched_frames = sum(len(mappings) for mappings in det_stitch_map.values())
            print(f"Running Text-Detection-Only pass on {total_stitched_frames} filtered frame(s) stitched into {det_counter} image grid(s)...", flush=True)

            is_manga_det = os.path.basename(self.det_model_dir) == "PP-OCRv6_manga_det"
            args = [
                self.paddleocr_path,
                "text_detection",
                "--input", det_stitched_dir,
                "--model_dir", self.det_model_dir,
                "--model_name", utils.get_paddle_model_name(self.det_model_dir)
            ]
            if is_manga_det:
                args += ["--thresh", "0.15", "--box_thresh", "0.25", "--unclip_ratio", "1.4"]

            if save_images_active:
                det_save_dir = os.path.join(active_images_dir, "detection_output")
                utils.make_clean_ocr_image_dir(det_save_dir)
                args += ["--save_path", det_save_dir]

            print("Starting PaddleOCR...", flush=True)

            if observations is not None:
                observations.detection_images = det_counter
                observations.pass_calls += 1

            det_ocr_outputs: dict[str, list[Any]] = {}
            current_image = None
            det_image_index = 0

            for line in utils.stream_cli_process(args, "paddleocr_error.log"):
                line = line.strip()

                if "ppocr INFO: **********" in line:
                    match = re.search(r"\*+(.+?)\*+$", line)
                    if match:
                        current_image = os.path.basename(match.group(1)).strip()
                        det_ocr_outputs[current_image] = []
                        det_image_index += 1
                        print(f"\rStep 2/3: Performing Text-Detection on image {det_image_index} of {det_counter}", end="", flush=True)
                elif current_image and '[[' in line:
                    try:
                        match = re.search(r"ppocr INFO:\s*(\[.+\])", line)
                        if match:
                            parsed = ast.literal_eval(match.group(1))
                            det_ocr_outputs[current_image].append(parsed)
                    except Exception as e:
                        print(f"Error parsing detection for {current_image}: {e}", flush=True)
            print()

            parsed_detections: dict[int, list[Any]] = {0: [], 1: []}

            for stitched_filename, det_results in det_ocr_outputs.items():
                if stitched_filename not in det_stitch_map:
                    continue

                mapping = det_stitch_map[stitched_filename]
                zone_idx = mapping[0]["zone_idx"]

                temp_polys_dict: dict[int, list[Any]] = {m["frame_idx"]: [] for m in mapping}

                for item in det_results:
                    poly = item[0]
                    score = item[1]

                    for adjusted_poly, m in utils.unstitch_polygon(poly, mapping):
                        temp_polys_dict[m["frame_idx"]].append({"poly": adjusted_poly, "score": score, "grid_poly": poly})

                for m in mapping:
                    polys_data = temp_polys_dict[m["frame_idx"]]
                    frame_score = sum(p["score"] for p in polys_data) / len(polys_data) if polys_data else 0.0
                    extracted_polygons = [p["poly"] for p in polys_data]
                    if observations is not None:
                        sample = observations.zones[zone_idx].frames[m["frame_idx"]]
                        sample.detection = polys_data
                        sample.grid = dict(file=stitched_filename, x=m["x"], y=m["y"], w=m["w"], h=m["h"])
                    if diag is not None and diag.is_enhanced:
                        vz = self.validated_zones[zone_idx]
                        crop_w_v, crop_h_v, crop_x_v, crop_y_v = [int(v) for v in vz['crop_str'].split(':')]
                        sx_orig = crop_w_v / max(1, vz['w'])
                        sy_orig = crop_h_v / max(1, vz['h'])
                        orig_boxes = [
                            {
                                'crop_poly': p['poly'],
                                'grid_poly': p['grid_poly'],
                                'orig_poly': [[round(pt[0] * sx_orig + crop_x_v, 2), round(pt[1] * sy_orig + crop_y_v, 2)] for pt in p['poly']],
                                'score': p['score'],
                            }
                            for p in polys_data
                        ]
                        diag.log_observation(
                            'detection',
                            zone=zone_idx,
                            frame_index=m["frame_idx"],
                            pts_ms=self.frame_timestamps.get(m["frame_idx"]),
                            grid=dict(file=stitched_filename, x=m["x"], y=m["y"], w=m["w"], h=m["h"]),
                            frame_score=frame_score,
                            boxes=orig_boxes,
                        )

                    parsed_detections[zone_idx].append((m["frame_idx"], extracted_polygons, frame_score, m))

            step2_det_ms = (perf_counter() - step2_started) * 1000
            step2b_started = perf_counter()

            for z_idx in parsed_detections:
                parsed_detections[z_idx].sort(key=lambda x: x[0])

            frames_processed = 0
            frames_deleted_count = 0
            frames_empty_det_count = 0
            next_print_target = 15

            base_dir = active_images_dir if save_images_active else temp_dir
            rec_images_dir = os.path.join(base_dir, "recognition_input")
            utils.make_clean_ocr_image_dir(rec_images_dir)

            empty_frames_meta: set[tuple[int, int]] = set()
            surviving_frames_meta: set[tuple[int, int]] = set()
            rec_image_map: dict[str, dict[str, int]] = {}
            rec_counter = 0

            drain_event.clear()
            rec_writers: list[threading.Thread] = []
            for _ in range(max(1, (os.cpu_count() or 1) - 1)):
                t = threading.Thread(target=writer_thread)
                t.start()
                rec_writers.append(t)

            success = False

            # Process Zones
            try:
                for z_idx, zone_data in parsed_detections.items():
                    if not zone_data:
                        continue

                    groups: list[Any] = []
                    current_group: list[Any] = []
                    current_union_rects: list[list[float]] = []

                    for _, polys, frame_score, m in zone_data:
                        if not polys or len(polys) == 0:
                            frames_deleted_count += 1
                            frames_empty_det_count += 1
                            frames_processed += 1

                            coord = (m["frame_idx"], z_idx)
                            if coord not in empty_frames_meta:
                                empty_frames_meta.add(coord)

                            if frames_processed >= next_print_target:
                                print(f"\rAnalyzing frame {frames_processed} of {total_stitched_frames}", end="", flush=True)
                                next_print_target = frames_processed + 15

                            continue

                        line_rects = utils.get_line_rects(polys)

                        if not current_group:
                            current_group = [(m["frame_idx"], line_rects, frame_score, m)]
                            current_union_rects = line_rects
                        else:
                            if utils.are_rect_lists_similar(current_union_rects, line_rects, tolerance=0.05):
                                current_group.append((m["frame_idx"], line_rects, frame_score, m))
                                new_unions: list[list[float]] = []
                                for u_rect, l_rect in zip(current_union_rects, line_rects):
                                    new_unions.append([
                                        min(u_rect[0], l_rect[0]), min(u_rect[1], l_rect[1]),
                                        max(u_rect[2], l_rect[2]), max(u_rect[3], l_rect[3])
                                    ])
                                current_union_rects = new_unions
                            else:
                                groups.append((current_union_rects, current_group))
                                current_group = [(m["frame_idx"], line_rects, frame_score, m)]
                                current_union_rects = line_rects

                    if current_group:
                        groups.append((current_union_rects, current_group))

                    # SSIM & Repacking
                    MAX_GRIDS_PER_CHUNK = 30

                    chunks: list[tuple[list[Any], set[str]]] = []
                    current_chunk_groups: list[Any] = []
                    current_chunk_grids: set[str] = set()

                    for union_rects, group_frames in groups:
                        group_grids = set()
                        for _, _, _, m in group_frames:
                            group_grids.add(m["grid_file"])

                        if len(current_chunk_grids | group_grids) > MAX_GRIDS_PER_CHUNK and current_chunk_groups:
                            chunks.append((current_chunk_groups, current_chunk_grids))
                            current_chunk_groups = []
                            current_chunk_grids = set()

                        current_chunk_groups.append((union_rects, group_frames))
                        current_chunk_grids.update(group_grids)

                    if current_chunk_groups:
                        chunks.append((current_chunk_groups, current_chunk_grids))

                    with concurrent.futures.ThreadPoolExecutor() as executor:
                        for chunk_groups, chunk_grids in chunks:
                            loaded_grids: dict[str, Any] = {}

                            for g_file, img_array in executor.map(utils.decode_jpeg_to_frame, chunk_grids):
                                loaded_grids[g_file] = img_array

                            group_args = [
                                (union_rects, group_frames, loaded_grids, TIGHT_BOX_SSIM_THRESHOLD)
                                for union_rects, group_frames in chunk_groups
                            ]

                            for ssim_args in group_args:
                                surviving_items, local_deleted = utils.process_ssim_group(
                                    *ssim_args,
                                    retain_mapping=(observations is not None) or (diag is not None and diag.is_enhanced),
                                    collect_details=(diag is not None and diag.is_enhanced),
                                )
                                frames_deleted_count += local_deleted

                                for item in surviving_items:
                                    surviving_frames_meta.add((item["frame_idx"], z_idx))

                                    filename = f"rec_image_{rec_counter:0{FILENAME_ZERO_PADDING}d}_zone{z_idx}.jpg"
                                    filepath = os.path.join(rec_images_dir, filename)
                                    h, w = item["img"].height, item["img"].width
                                    if not hayai:
                                        write_queue.put((filepath, w, h, [(item["img"], 0, 0)]))

                                    rec_image_map[filename] = {
                                        "frame_idx": item["frame_idx"],
                                        "zone_idx": z_idx
                                    }
                                    if observations is not None:
                                        zone_observations = observations.zones[z_idx]
                                        event = RecognitionObservation(item["frame_idx"], item["source_idx"], item["member_indices"])
                                        zone_observations.recognition[event.start] = event
                                        for index in event.members:
                                            zone_observations.frames[index].group = event.start
                                    if diag is not None and diag.is_enhanced:
                                        diag.log_observation(
                                            'ssim_group',
                                            zone=z_idx,
                                            group_start=item["frame_idx"],
                                            source_frame=item.get("source_idx", item["frame_idx"]),
                                            members=list(item.get("member_indices", (item["frame_idx"],))),
                                            member_ssim=item.get("member_ssim"),
                                            rec_image=None if hayai else filename,
                                        )
                                    rec_counter += 1

                                frames_processed += len(ssim_args[1])

                                if frames_processed >= next_print_target:
                                    print(f"\rAnalyzing frame {frames_processed} of {total_stitched_frames}", end="", flush=True)
                                    next_print_target = frames_processed + 15

                            loaded_grids.clear()

                print(f"\rAnalyzing frame {frames_processed} of {total_stitched_frames}", end="", flush=True)
                success = True

            except KeyboardInterrupt:
                raise

            finally:
                is_aborting = not success or len(error_list) > 0

                if is_aborting:
                    stop_event.set()
                else:
                    drain_event.set()

                if is_aborting:
                    while not write_queue.empty():
                        try:
                            write_queue.get_nowait()
                        except queue.Empty:
                            break

                for w in rec_writers:
                    w.join()

                if error_list:
                    raise error_list[0]

            print(f"\nFiltered out {frames_deleted_count} redundant frame(s) via Text-Detection and tight-box SSIM analysis.", flush=True)
            step2b_ms = (perf_counter() - step2b_started) * 1000
            if diag is not None:
                diag.update_performance({
                    'step2_detection_ms': round(step2_det_ms, 3),
                    'step2b_tight_ssim_ms': round(step2b_ms, 3),
                })
                diag.update_counts({
                    'frames_empty_detection': frames_empty_det_count,
                    'frames_tight_ssim_filtered': frames_deleted_count - frames_empty_det_count,
                    'detection_images': det_counter,
                })

            if rec_counter == 0:
                if diag is not None:
                    diag.log_event('recognition', 'no_surviving_frames')
                return

            # --------------------------------------------------------
            # Recognition Pass
            # --------------------------------------------------------
            step3_started = perf_counter()
            rec_ocr_outputs: dict[str, list[Any]] = {}
            ocr_image_index = 0
            if observations is not None:
                observations.recognition_images = rec_counter
                observations.pass_calls += 1
            second_detection: dict[str, list[Any]] = {}
            unrecognized: dict[str, list[Any]] = {}
            rec_save_dir: str | None = None

            line_outputs = {}
            if hayai:
                from .hayai import recognize
                line_outputs = recognize(self, base_dir, use_gpu, os.environ.get('VIDEOCR_LINE_MODE') != 'single')
            elif ocr_engine == "google_lens":
                if save_images_active:
                    print("Note: Google Lens doesn't support saving recognition images yet; only detection images will be saved.", flush=True)

                args = [
                    self.google_lens_path,
                    rec_images_dir,
                    self.lang,
                    "--get-coords",
                    "--oneline",
                    "-q",
                ]

                print("Starting Google Lens CLI...", flush=True)

                for line in utils.stream_cli_process(args, "google_lens_error.log"):
                    line = line.strip()
                    if not line or not line.startswith('{') or '"file"' not in line:
                        continue

                    data = json.loads(line)
                    stitched_filename = data["file"]

                    if stitched_filename not in rec_image_map:
                        continue

                    grid_w = data["dimensions"]["original_width"]
                    grid_h = data["dimensions"]["original_height"]

                    results: list[list[Any]] = []
                    for word_item in data["words"]:
                        text = word_item["text"]
                        separator = word_item["separator"]
                        geom = word_item["geometry"]

                        if not geom:
                            continue

                        cx = geom["center_x"] * grid_w
                        cy = geom["center_y"] * grid_h
                        w = geom["width"] * grid_w
                        h = geom["height"] * grid_h

                        x1, x2 = cx - w / 2.0, cx + w / 2.0
                        y1, y2 = cy - h / 2.0, cy + h / 2.0
                        box = [[x1, y1], [x2, y1], [x2, y2], [x1, y2]]

                        combined_text = text + separator
                        results.append([box, (combined_text, 1.0)])

                    rec_ocr_outputs[stitched_filename] = results
                    ocr_image_index += 1
                    print(f"\rStep 3/3: Performing OCR on image {ocr_image_index} of {len(rec_image_map)}", end="", flush=True)
                print()

            elif ocr_engine == "paddleocr":
                is_manga_det = os.path.basename(self.det_model_dir) == "PP-OCRv6_manga_det"
                is_manga_rec = os.path.basename(self.rec_model_dir) == "PP-OCRv6_manga_rec"
                args = [
                    self.paddleocr_path,
                    "ocr",
                    "--input", rec_images_dir,
                    "--device", "gpu" if use_gpu else "cpu",
                    "--use_textline_orientation", "true" if use_angle_cls else "false",
                    "--use_doc_orientation_classify", "false",
                    "--use_doc_unwarping", "false",
                    "--lang", self.lang,
                    "--text_detection_model_dir", self.det_model_dir,
                    "--text_detection_model_name", utils.get_paddle_model_name(self.det_model_dir),
                    "--text_recognition_model_dir", self.rec_model_dir,
                    "--text_recognition_model_name", utils.get_paddle_model_name(self.rec_model_dir),
                ]
                if is_manga_det:
                    args += ["--text_det_thresh", "0.15", "--text_det_box_thresh", "0.25", "--text_det_unclip_ratio", "1.4"]

                if use_angle_cls:
                    args += ["--textline_orientation_model_dir", self.cls_model_dir]
                    args += ["--textline_orientation_model_name", os.path.basename(self.cls_model_dir)]

                if save_images_active or (refinement_debug is not None and os.path.isfile(self.paddleocr_path)):
                    rec_save_dir = os.path.join(base_dir, "recognition_output")
                    utils.make_clean_ocr_image_dir(rec_save_dir)
                    args += ["--save_path", rec_save_dir]

                print("Starting PaddleOCR...", flush=True)

                current_image = None
                font_path_env = {"PADDLE_PDX_LOCAL_FONT_FILE_PATH": utils.resolve_font_path(self.lang, rec_model="manga" if is_manga_rec else None)} if rec_save_dir else None
                for line in utils.stream_cli_process(args, "paddleocr_error.log", font_path_env):
                    line = line.strip()

                    if "ppocr INFO: **********" in line:
                        match = re.search(r"\*+(.+?)\*+$", line)
                        if match:
                            current_image = os.path.basename(match.group(1)).strip()
                            rec_ocr_outputs[current_image] = []
                            ocr_image_index += 1
                            print(f"\rStep 3/3: Performing OCR on image {ocr_image_index} of {len(rec_image_map)}", end="", flush=True)
                    elif current_image and ('[[' in line or observations is not None and line.endswith('[]')):
                        try:
                            match = re.search(r"ppocr INFO:\s*(\[.*\])", line)
                            if match:
                                parsed = ast.literal_eval(match.group(1))
                                word = parsed[1] if len(parsed) >= 2 else None
                                if isinstance(word, (tuple, list)) and len(word) >= 2 and isinstance(word[0], str):
                                    rec_ocr_outputs[current_image].append(parsed)
                                elif observations is not None:
                                    boxes = second_detection.setdefault(current_image, [])
                                    if parsed:
                                        box = parsed[0] if len(parsed) == 1 or word is None else parsed
                                        boxes.append(box)
                                        unrecognized.setdefault(current_image, []).append([box])
                        except (SyntaxError, ValueError, TypeError) as e:
                            print(f"Error parsing OCR for {current_image}: {e}", flush=True)
                print()

            # Map 2D coordinates
            ocr_outputs: dict[tuple[int, int], list[Any]] = {}
            raw_ocr_outputs: dict[tuple[int, int], tuple[list[Any], list[Any] | None, str]] = {}

            for filename, results in rec_ocr_outputs.items():
                if filename not in rec_image_map:
                    continue

                m = rec_image_map[filename]
                coord_key = (m["frame_idx"], m["zone_idx"])

                if coord_key not in ocr_outputs:
                    ocr_outputs[coord_key] = []

                for word_pred in results:
                    ocr_outputs[coord_key].append([word_pred[0], word_pred[1]])
                if observations is not None:
                    boxes = second_detection.get(filename)
                    source = 'detector_stdout'
                    raw = results + unrecognized.get(filename, [])
                    if rec_save_dir is not None:
                        archive_path = os.path.join(rec_save_dir, os.path.splitext(filename)[0] + '_res.json')
                        try:
                            with open(archive_path, encoding='utf-8') as archive:
                                archived_boxes = json.load(archive).get('dt_polys')
                        except (OSError, ValueError):
                            archived_boxes = None
                        if archived_boxes is not None:
                            boxes = archived_boxes
                            source = 'detector_json'
                    # Older compact CLI results only report boxes with recognition items.
                    if ocr_engine == 'paddleocr' and boxes is None and results:
                        boxes = [word[0] for word in results]
                        source = 'recognition_polygons'
                    raw_ocr_outputs[coord_key] = raw, boxes, source

            ocr_outputs.update(line_outputs)
            active_frame_coords = surviving_frames_meta | empty_frames_meta

            frame_predictions_dict: dict[int, dict[int, PredictedFrames]] = {0: {}, 1: {}}
            rec_count = 0

            for frame_index, zone_index in active_frame_coords:
                ocr_result = ocr_outputs.get((frame_index, zone_index), [])
                pred_data = [ocr_result] if ocr_result else [[]]

                predicted_frame = PredictedFrames("hayai" if hayai else ocr_engine, frame_index, pred_data, conf_threshold_ratio, zone_index, lang, normalize_to_simplified_chinese)
                frame_predictions_dict[zone_index][frame_index] = predicted_frame
                if ocr_result:
                    rec_count += 1
                if observations is not None and (frame_index, zone_index) in raw_ocr_outputs:
                    raw, boxes, source = raw_ocr_outputs[frame_index, zone_index]
                    observations.record_recognition(zone_index, frame_index, raw, predicted_frame.text, predicted_frame.confidence,
                                                    boxes, source)

            step3_ms = (perf_counter() - step3_started) * 1000
            if diag is not None:
                diag.update_performance({'step3_recognition_ms': round(step3_ms, 3)})
                diag.update_counts({
                    'recognition_images': len(line_outputs) if hayai else rec_counter,
                    'raw_recognitions': rec_count,
                    'ocr_calls': observations.pass_calls if observations is not None else 2,
                })
                if hayai:
                    hayai_dec_path = Path(base_dir) / 'hayai_lines' / 'decisions.jsonl'
                    if hayai_dec_path.is_file():
                        try:
                            dec_counts: dict[str, int] = {}
                            hayai_rows_by_group: dict[tuple[int, int], list[dict[str, Any]]] = {}
                            for raw_line in hayai_dec_path.read_text(encoding='utf-8').splitlines():
                                if not raw_line.strip():
                                    continue
                                row = json.loads(raw_line)
                                dec = str(row.get('decision', 'unknown'))
                                dec_counts[dec] = dec_counts.get(dec, 0) + 1
                                if diag.is_enhanced:
                                    hayai_rows_by_group.setdefault((int(row['zone']), int(row['group'])), []).append(row)
                            diag.log_event('recognition', 'hayai_decisions_summary', decision_counts=dec_counts)
                        except OSError:
                            hayai_rows_by_group = {}
                    else:
                        hayai_rows_by_group = {}
                else:
                    hayai_rows_by_group = {}

                if diag.is_enhanced:
                    inv_rec_map = {(v['frame_idx'], v['zone_idx']): k for k, v in rec_image_map.items()}
                    for frame_index, zone_index in sorted(active_frame_coords):
                        pred_f = frame_predictions_dict[zone_index].get(frame_index)
                        obs_ev = observations.zones[zone_index].recognition.get(frame_index) if observations is not None else None
                        raw_entry = raw_ocr_outputs.get((frame_index, zone_index))
                        raw_words = None
                        if obs_ev is not None:
                            raw_words = obs_ev.words
                        elif raw_entry is not None:
                            raw_words = [
                                {
                                    'box': w[0],
                                    'text': w[1][0] if len(w) >= 2 else None,
                                    'confidence': w[1][1] if len(w) >= 2 and ocr_engine == 'paddleocr' else None,
                                    'passed': (w[1][1] >= conf_threshold_ratio) if len(w) >= 2 else False,
                                }
                                for w in raw_entry[0]
                            ]
                        diag.log_observation(
                            'recognition',
                            rec_id=f'z{zone_index}-rec-{frame_index:06d}',
                            zone=zone_index,
                            start=frame_index,
                            source=obs_ev.source if obs_ev is not None else frame_index,
                            members=list(obs_ev.members) if obs_ev is not None else [frame_index],
                            pts_ms=self.frame_timestamps.get(frame_index),
                            image_file=inv_rec_map.get((frame_index, zone_index)),
                            status=obs_ev.status if obs_ev is not None else ('recognized' if (pred_f and pred_f.text) else 'empty'),
                            boxes_source=obs_ev.boxes_source if obs_ev is not None else ('unavailable' if raw_entry is None else raw_entry[2]),
                            boxes=obs_ev.boxes if obs_ev is not None else (raw_entry[1] if raw_entry is not None else None),
                            words=raw_words,
                            hayai_lines=hayai_rows_by_group.get((zone_index, frame_index)),
                            filtered_text=pred_f.text if pred_f is not None else '',
                            filtered_confidence=pred_f.confidence if pred_f is not None else None,
                        )
                    if diag.run_dir is not None:
                        try:
                            replay_payload = {
                                'engine': 'hayai' if hayai else ocr_engine,
                                'conf_threshold': conf_threshold,
                                'lang': lang,
                                'normalize_to_simplified_chinese': normalize_to_simplified_chinese,
                                'ocr_end': ocr_end,
                                'display_origin': observations.display_origin if observations is not None else 0,
                                'time_base': observations.time_base if observations is not None else None,
                                'terminal_ms': observations.terminal_ms if observations is not None else None,
                                'range_end_ms': observations.range_end_ms if observations is not None else None,
                                'start_time_offset_ms': self.start_time_offset_ms,
                                'avg_frame_duration_ms': self.avg_frame_duration_ms,
                                'width': self.width,
                                'height': self.height,
                                'validated_zones': self.validated_zones,
                                'frame_timestamps': {str(k): v for k, v in self.frame_timestamps.items()},
                                'source_pts': {str(k): v for k, v in (observations.source_pts.items() if observations else ())},
                                'empty_frames_meta': sorted([list(x) for x in empty_frames_meta]),
                                'surviving_frames_meta': sorted([list(x) for x in surviving_frames_meta]),
                                'rec_image_map': rec_image_map,
                                'ocr_outputs': [
                                    {'frame_index': k[0], 'zone_index': k[1], 'result': v}
                                    for k, v in sorted(ocr_outputs.items())
                                ],
                                'recognition_meta': [
                                    {
                                        'zone': z_i,
                                        'start': ev.start,
                                        'source': ev.source,
                                        'members': list(ev.members),
                                        'status': ev.status,
                                        'boxes_source': ev.boxes_source,
                                        'boxes': ev.boxes,
                                        'words': ev.words,
                                        'filtered_text': ev.filtered_text,
                                        'filtered_confidence': ev.filtered_confidence,
                                    }
                                    for z_i, z_obs in enumerate(observations.zones if observations is not None else ())
                                    for ev in z_obs.recognition.values()
                                ],
                            }
                            (diag.run_dir / 'replay_state.json').write_text(
                                json.dumps(replay_payload, ensure_ascii=False), encoding='utf-8'
                            )
                        except (OSError, TypeError, ValueError) as exc:
                            diag._warn(f'Failed writing replay_state.json: {exc}')

            frame_predictions_list: dict[int, list[PredictedFrames]] = {}

            for zone_idx in frame_predictions_dict:
                frames = sorted(frame_predictions_dict[zone_idx].values(), key=lambda f: f.start_index)

                if not frames:
                    continue

                for i in range(len(frames) - 1):
                    current_pred = frames[i]
                    next_pred = frames[i + 1]

                    current_pred.end_index = next_pred.start_index - 1

                if frames:
                    frames[-1].end_index = ocr_end - 1

                frame_predictions_list[zone_idx] = frames

            self.pred_frames_zone1 = frame_predictions_list.get(0, [])
            self.pred_frames_zone2 = frame_predictions_list.get(1, [])
            if refine_subtitle_tracks and 'R' in os.environ.get('VIDEOCR_REFINEMENT','').upper():
                rescue_started = perf_counter()
                from .rescue import review
                review(self,use_gpu)
                if diag is not None:
                    diag.update_performance({'rescue_ms': round((perf_counter() - rescue_started) * 1000, 3)})
                    diag.log_event('rescue', 'rescue_completed')

        except KeyboardInterrupt:
            if self._own_diagnostics and diag is not None:
                diag.finalize(status='interrupted', error='KeyboardInterrupt')
            raise
        except Exception as exc:
            if self._own_diagnostics and diag is not None:
                diag.finalize(status='failed', error=str(exc))
            raise
        finally:
            self._ocr_elapsed_ms = (perf_counter() - ocr_started) * 1000
            if diag is not None:
                diag.update_performance({'ocr_elapsed_ms': round(self._ocr_elapsed_ms, 3)})
            shutil.rmtree(temp_dir, ignore_errors=True)

    def get_subtitles(self, sim_threshold: int, max_merge_gap_sec: float, lang: str, post_processing: bool, min_subtitle_duration_sec: float, subtitle_alignments: list[str | None], *,
                      subtitle_format: str = 'srt', restore_fade_animation: bool = False,
                      ass_review_hints: bool = False,
                      boundary_model: str | None = None, boundary_model_path: str | None = None) -> str:
        if subtitle_format not in ('srt', 'ass'):
            raise ValueError(f'Unsupported subtitle format: {subtitle_format}')
        if restore_fade_animation and (subtitle_format != 'ass' or not self.refine_subtitle_tracks):
            raise ValueError('Fade animation requires ASS output and subtitle boundary recovery.')
        if boundary_model is not None:
            self.boundary_model = boundary_model
        if boundary_model_path is not None:
            self.boundary_model_path = boundary_model_path
        effective_review_hints = bool(ass_review_hints and subtitle_format == 'ass' and self.refine_subtitle_tracks)
        diag = self.diagnostics
        gen_started = perf_counter()
        self._generate_subtitles(sim_threshold, max_merge_gap_sec, lang, post_processing, min_subtitle_duration_sec,
                                 subtitle_alignments, independent_zones=subtitle_format == 'ass', estimate_animation=restore_fade_animation)
        gen_ms = (perf_counter() - gen_started) * 1000
        export_started = perf_counter()

        if subtitle_format == 'ass':
            from .ass_export import render_ass
            ass_diag: list[dict[str, Any]] | None = [] if (diag is not None and diag.enabled) else None
            output_str = render_ass(
                self.pred_subs, self._get_subtitle_ms_times, self.width, self.height,
                self.validated_zones, subtitle_alignments, restore_fade_animation,
                frame_timestamps=self.frame_timestamps, start_time_offset_ms=self.start_time_offset_ms,
                time_base=getattr(self.observations, 'time_base', None) if self.refine_subtitle_tracks else None,
                diag_records=ass_diag,
                include_review_hints=effective_review_hints,
            )
            if diag is not None and diag.enabled and ass_diag is not None:
                by_obj = {rec['sub_obj_id']: rec for rec in ass_diag}
                for sub_idx, sub in enumerate(self.pred_subs, 1):
                    rec = by_obj.get(id(sub))
                    start_ms, end_ms = self._get_subtitle_ms_times(sub)
                    diag.log_subtitle_record(
                        'exported_subtitle',
                        subtitle_index=sub_idx,
                        subtitle_id=diag.get_subtitle_id(sub) or diag.bind_subtitle_id(sub, f'z{sub.zone_index}-sub'),
                        zone=sub.zone_index,
                        internal_range=[sub.index_start, sub.index_end + 1],
                        pts_ms=[start_ms, end_ms],
                        text=sub.text,
                        fade_in_status=sub.fade_in.status if sub.fade_in else None,
                        fade_in_kind=sub.fade_in.kind if sub.fade_in else None,
                        fade_in_duration_ms=sub.fade_in.duration_ms if sub.fade_in else None,
                        fade_out_status=sub.fade_out.status if sub.fade_out else None,
                        fade_out_kind=sub.fade_out.kind if sub.fade_out else None,
                        fade_out_duration_ms=sub.fade_out.duration_ms if sub.fade_out else None,
                        review_flag=bool(getattr(sub, 'review_flag', False)),
                        review_hint_written=bool(effective_review_hints and getattr(sub, 'review_flag', False)),
                        review_reasons=list(getattr(sub, 'review_reasons', ()) or ()),
                        review_score=round(float(getattr(sub, 'review_score', 0.0)), 4),
                        export_details=rec,
                    )
        else:
            srt_lines: list[str] = []
            for i, sub in enumerate(self.pred_subs, 1):
                start_time, end_time = self._get_srt_timestamps(sub)

                text = sub.text
                tag = subtitle_alignments[sub.zone_index]
                if tag:
                    text = f"{{\\{tag}}}{sub.text}"

                block = f'{i}\n{start_time} --> {end_time}\n{text}\n\n'
                srt_lines.append(block)
                if diag is not None and diag.enabled:
                    start_ms, end_ms = self._get_subtitle_ms_times(sub)
                    q_start = round(start_ms)
                    q_end = round(end_ms)
                    diag.log_subtitle_record(
                        'exported_subtitle',
                        subtitle_index=i,
                        subtitle_id=diag.get_subtitle_id(sub) or diag.bind_subtitle_id(sub, f'z{sub.zone_index}-sub'),
                        zone=sub.zone_index,
                        internal_range=[sub.index_start, sub.index_end + 1],
                        pts_ms=[start_ms, end_ms],
                        text=sub.text,
                        review_flag=bool(getattr(sub, 'review_flag', False)),
                        review_hint_written=False,
                        review_reasons=list(getattr(sub, 'review_reasons', ()) or ()),
                        review_score=round(float(getattr(sub, 'review_score', 0.0)), 4),
                        export_details={
                            'start_str': start_time,
                            'end_str': end_time,
                            'quant_err_start_ms': round(q_start - start_ms, 4),
                            'quant_err_end_ms': round(q_end - end_ms, 4),
                            'exported_line': f'{start_time} --> {end_time} | {text}',
                        },
                    )
            output_str = ''.join(srt_lines)

        export_ms = (perf_counter() - export_started) * 1000
        if diag is not None and diag.enabled:
            total_cues = len(self.pred_subs)
            flagged_cues = sum(1 for sub in self.pred_subs if getattr(sub, 'review_flag', False))
            ml_base = getattr(diag, '_ml_zone_summary', None)
            bm_mode = (self.boundary_model or 'off').strip().lower()
            ml_summary = dict(ml_base) if isinstance(ml_base, dict) else {
                'mode': bm_mode if self.refine_subtitle_tracks else 'off',
                'model_path': None,
                'model_sha256': None,
                'endpoints_evaluated': 0,
                'endpoints_applied': 0,
                'fallback_counts': {},
            }
            ml_summary.update({
                'review_flagged_cues': flagged_cues,
                'total_exported_cues': total_cues,
                'review_flagged_rate': round(flagged_cues / max(1, total_cues), 4) if total_cues else 0.0,
                'ass_review_hints_enabled': effective_review_hints,
            })
            diag.set_ml_boundary_summary(ml_summary)
            diag.update_performance({
                'subtitle_gen_ms': round(gen_ms, 3),
                'export_ms': round(export_ms, 3),
            })
            if self._own_diagnostics and not diag.managed_externally:
                diag.set_export_summary({
                    'subtitle_format': subtitle_format,
                    'bytes_written': len(output_str.encode('utf-8')),
                    'exported_count': len(self.pred_subs),
                    'status': 'generated_in_memory',
                })
                diag.finalize(status='completed')
        return output_str

    def _generate_subtitles(self, sim_threshold: int, max_merge_gap_sec: float, lang: str, post_processing: bool, min_subtitle_duration_sec: float, subtitle_alignments: list[str | None], *,
                            independent_zones: bool = False, estimate_animation: bool = False) -> None:
        print("Generating subtitles...", flush=True)

        diag = self.diagnostics
        zones = [self.pred_frames_zone1, self.pred_frames_zone2]
        params = sim_threshold, max_merge_gap_sec, lang, post_processing, min_subtitle_duration_sec
        refined = None
        if self.observations is not None and (self.refine_subtitle_tracks or self.refinement_debug is not None):
            from .temporal_refinement import refine_tracks

            candidates = [self._process_single_zone(frames, *params, before_cleanup=True,
                          split_candidates=True, _diag_phase='pre_refinement')
                          for frames in zones[:len(self.validated_zones)]]
            ml_refiner = None
            bm_mode = (self.boundary_model or 'off').strip().lower()
            if bm_mode != 'off':
                from .ml_boundary import MLBoundaryRefiner
                ml_refiner = MLBoundaryRefiner(mode=bm_mode, weights_path=self.boundary_model_path)
            proposal = refine_tracks(self, candidates, self.observations, min_subtitle_duration_sec,
                                     estimate_animation, self.refinement_debug,
                                     post_processing=post_processing, diag_logger=diag,
                                     ml_refiner=ml_refiner)
            if self.refine_subtitle_tracks:
                refined = proposal

        subs_zone1, subs_zone2 = [
            refined[i] if refined is not None and i < len(refined) and refined[i] is not None
            else self._process_single_zone(frames, *params, _diag_phase='legacy_direct')
            for i, frames in enumerate(zones)
        ]

        if subs_zone1 and not subs_zone2:
            self.pred_subs = subs_zone1
        elif not subs_zone1 and subs_zone2:
            self.pred_subs = subs_zone2
        elif subs_zone1 and subs_zone2:
            if (independent_zones or self._has_same_zone_overlap(subs_zone1, subs_zone2)
                    or subtitle_alignments[0] != subtitle_alignments[1]):
                self.pred_subs = sorted(subs_zone1 + subs_zone2, key=lambda s: s.index_start)
            else:
                self.pred_subs = self._merge_dual_zone_subtitles(subs_zone1, subs_zone2, min_subtitle_duration_sec)
        else:
            self.pred_subs = []

    @staticmethod
    def _has_same_zone_overlap(*zones: list[PredictedSubtitle]) -> bool:
        return any(a.index_end >= b.index_start for zone in zones for a, b in zip(zone, zone[1:]))

    def _process_single_zone(self, pred_frames: list[PredictedFrames], sim_threshold: int, max_merge_gap_sec: float, lang: str,
                             post_processing: bool, min_subtitle_duration_sec: float, *,
                             before_cleanup: bool = False, split_candidates: bool = False,
                             _diag_phase: str = 'legacy_direct') -> list[PredictedSubtitle]:
        if not pred_frames:
            return []

        diag = self.diagnostics
        language_mapping = {
            "en": "en",
            "fr": "fr",
            "german": "de",
            "it": "it",
            "es": "es",
            "pt": "pt"
        }

        language_model = None
        if post_processing:
            if lang in language_mapping:
                language_model = wordninja.LanguageModel(language=language_mapping[lang])

        def _log_zone_merge(stage: str, left_sub: PredictedSubtitle, right_sub: PredictedSubtitle, accepted: bool, reason: str) -> None:
            if diag is None or not diag.enabled:
                return
            import unicodedata
            _, last_end_ms = self._get_subtitle_ms_times(left_sub)
            next_start_ms, _ = self._get_subtitle_ms_times(right_sub)
            gap_ms = next_start_ms - last_end_ms
            raw_sim = utils.levenshtein_ratio(left_sub.text.replace(' ', ''), right_sub.text.replace(' ', ''), 0)
            strip_a = ''.join(ch for ch in unicodedata.normalize('NFKC', left_sub.text).casefold() if ch.isalnum())
            strip_b = ''.join(ch for ch in unicodedata.normalize('NFKC', right_sub.text).casefold() if ch.isalnum())
            diag.log_subtitle_record(
                'merge_decision',
                stage=stage,
                phase=_diag_phase,
                zone=left_sub.zone_index,
                left_id=diag.get_subtitle_id(left_sub),
                right_id=diag.get_subtitle_id(right_sub),
                accepted=accepted,
                reason=reason,
                measurements={
                    'gap_ms': round(gap_ms, 3),
                    'max_merge_gap_ms': round(max_merge_gap_sec * 1000, 3),
                    'raw_sim_ratio': raw_sim,
                    'sim_threshold': sim_threshold,
                    'left_range': [left_sub.index_start, left_sub.index_end + 1],
                    'right_range': [right_sub.index_start, right_sub.index_end + 1],
                    'raw_text_a': left_sub.text,
                    'raw_text_b': right_sub.text,
                    'stripped_punct_a': strip_a,
                    'stripped_punct_b': strip_b,
                    'stripped_punct_equal': strip_a == strip_b,
                },
            )

        subs: list[PredictedSubtitle] = []
        for frame in sorted(pred_frames, key=lambda f: f.start_index):
            new_sub = PredictedSubtitle([frame], frame.zone_index, sim_threshold, lang, language_model)
            if not new_sub.text:
                continue
            if diag is not None and diag.enabled:
                cid = diag.bind_subtitle_id(new_sub, f'z{frame.zone_index}-cue')
                s_ms, e_ms = self._get_subtitle_ms_times(new_sub)
                diag.log_subtitle_record(
                    'cue_initial',
                    phase=_diag_phase,
                    cue_id=cid,
                    zone=frame.zone_index,
                    start=new_sub.index_start,
                    end_exclusive=new_sub.index_end + 1,
                    start_ms=s_ms,
                    end_ms=e_ms,
                    rec_id=f'z{frame.zone_index}-rec-{frame.start_index:06d}',
                    text=new_sub.text,
                    confidence=frame.confidence,
                )

            if subs:
                last_sub = subs[-1]
                gap_ok = self._is_gap_mergeable(last_sub, new_sub, max_merge_gap_sec)
                sim_ok = last_sub.is_similar_to(new_sub) if gap_ok else False
                if gap_ok and sim_ok:
                    _log_zone_merge('initial_zone_merge', last_sub, new_sub, True, 'gap_and_similarity_passed')
                    last_sub.frames.extend(new_sub.frames)
                    last_sub.frames.sort(key=lambda f: f.start_index)
                else:
                    rej_reason = 'gap_exceeded' if not gap_ok else 'similarity_below_threshold'
                    _log_zone_merge('initial_zone_merge', last_sub, new_sub, False, rej_reason)
                    subs.append(new_sub)
            else:
                subs.append(new_sub)

        if split_candidates:
            from .temporal_refinement import partition_candidates
            subs = partition_candidates(subs, self, diag_logger=diag)

        for sub in subs:
            sub.finalize_text(post_processing)
        if before_cleanup:
            return subs

        subs = self._merge_short_punctuation_subtitles(subs, post_processing, _diag_phase=_diag_phase)
        subs = self._dedupe_overlapping_duplicate_subtitles(subs, post_processing, _diag_phase=_diag_phase)

        # Filter out subs that are too short
        filtered_subs: list[PredictedSubtitle] = []
        for sub in subs:
            dur_sec = self._get_subtitle_duration_sec(sub)
            if dur_sec >= min_subtitle_duration_sec:
                filtered_subs.append(sub)
            elif diag is not None and diag.enabled:
                diag.log_subtitle_record(
                    'deleted_event',
                    stage='legacy_min_duration',
                    phase=_diag_phase,
                    zone=sub.zone_index,
                    cue_id=diag.get_subtitle_id(sub),
                    start=sub.index_start,
                    end_exclusive=sub.index_end + 1,
                    duration_sec=round(dur_sec, 4),
                    min_subtitle_duration_sec=min_subtitle_duration_sec,
                    text=sub.text,
                    reason='below_min_duration',
                )

        if not filtered_subs:
            return []

        # Re-merge the cleaned-up list of subtitles if applicable
        cleaned_subs = [filtered_subs[0]]
        for next_sub in filtered_subs[1:]:
            last_sub = cleaned_subs[-1]
            gap_ok = self._is_gap_mergeable(last_sub, next_sub, max_merge_gap_sec)
            sim_ok = last_sub.is_similar_to(next_sub) if gap_ok else False
            if gap_ok and sim_ok:
                _log_zone_merge('post_cleanup_zone_merge', last_sub, next_sub, True, 'gap_and_similarity_passed')
                last_sub.frames.extend(next_sub.frames)
                last_sub.frames.sort(key=lambda f: f.start_index)
                last_sub.finalize_text(post_processing)
            else:
                rej_reason = 'gap_exceeded' if not gap_ok else 'similarity_below_threshold'
                _log_zone_merge('post_cleanup_zone_merge', last_sub, next_sub, False, rej_reason)
                cleaned_subs.append(next_sub)

        return cleaned_subs

    @staticmethod
    def _subtitle_line_rects(frame: PredictedFrames) -> tuple[tuple[int, int, int, int], ...]:
        rects: list[tuple[int, int, int, int]] = []
        for line in frame.lines:
            points = [pt for word in line if word.text.strip() and word.bounding_box for pt in word.bounding_box]
            if not points:
                continue
            xs = [pt[0] for pt in points]
            ys = [pt[1] for pt in points]
            rect = (int(min(xs)), int(min(ys)), int(round(max(xs))), int(round(max(ys))))
            if rect[2] > rect[0] and rect[3] > rect[1]:
                rects.append(rect)
        return tuple(rects)

    def _merge_short_punctuation_subtitles(
        self,
        subs: list[PredictedSubtitle],
        post_processing: bool,
        *,
        _diag_phase: str = 'legacy_direct',
    ) -> list[PredictedSubtitle]:
        """Conservatively merge adjacent same-body short-punctuation cues when boundary recovery is off."""
        if len(subs) < 2:
            return subs

        from .temporal_refinement import _select_merged_punctuation_text

        diag = self.diagnostics
        merged: list[PredictedSubtitle] = [subs[0]]
        for next_sub in subs[1:]:
            last_sub = merged[-1]
            if last_sub.zone_index != next_sub.zone_index:
                merged.append(next_sub)
                continue

            body_l = utils.punctuation_stripped_body(last_sub.text)
            body_r = utils.punctuation_stripped_body(next_sub.text)

            l_start_ms, l_end_ms = self._get_subtitle_ms_times(last_sub)
            r_start_ms, r_end_ms = self._get_subtitle_ms_times(next_sub)
            dur_l_ms = l_end_ms - l_start_ms
            dur_r_ms = r_end_ms - r_start_ms
            gap_frames = next_sub.index_start - (last_sub.index_end + 1)
            gap_ms = r_start_ms - l_end_ms

            def _log_legacy(accepted: bool, reason: str, **extra: Any) -> None:
                if diag is None or not diag.enabled:
                    return
                diag.log_subtitle_record(
                    'merge_decision',
                    stage='short_punctuation_merge_legacy',
                    phase=_diag_phase,
                    zone=last_sub.zone_index,
                    left_id=diag.get_subtitle_id(last_sub),
                    right_id=diag.get_subtitle_id(next_sub),
                    accepted=accepted,
                    reason=reason,
                    measurements={
                        'left_range': [last_sub.index_start, last_sub.index_end + 1],
                        'right_range': [next_sub.index_start, next_sub.index_end + 1],
                        'left_pts_ms': [round(l_start_ms, 3), round(l_end_ms, 3)],
                        'right_pts_ms': [round(r_start_ms, 3), round(r_end_ms, 3)],
                        'left_duration_ms': round(dur_l_ms, 3),
                        'right_duration_ms': round(dur_r_ms, 3),
                        'left_text': last_sub.text,
                        'right_text': next_sub.text,
                        'normalized_body': body_l,
                        'punctuation_diff': utils.describe_punctuation_diff(last_sub.text, next_sub.text),
                        'short_threshold_ms': utils.SHORT_PUNCT_MERGE_MAX_MS,
                        'gap_frames': gap_frames,
                        'gap_ms': round(gap_ms, 3),
                        **extra,
                    },
                )

            if not body_l or not body_r:
                if not body_l and not body_r and last_sub.text.strip() and next_sub.text.strip() and gap_frames <= 2:
                    _log_legacy(False, 'pure_punctuation_protected', short_threshold_passed=False)
                merged.append(next_sub)
                continue

            if body_l != body_r:
                merged.append(next_sub)
                continue

            short_l = dur_l_ms <= utils.SHORT_PUNCT_MERGE_MAX_MS + 1e-4
            short_r = dur_r_ms <= utils.SHORT_PUNCT_MERGE_MAX_MS + 1e-4
            short_passed = short_l or short_r
            short_side = 'both' if (short_l and short_r) else ('left' if short_l else ('right' if short_r else 'none'))
            if not short_passed:
                _log_legacy(False, 'both_tracks_exceed_300ms', short_threshold_passed=False, short_side=short_side)
                merged.append(next_sub)
                continue

            if gap_frames > 0:
                _log_legacy(
                    False, 'non_adjacent_gap_legacy',
                    short_threshold_passed=True, short_side=short_side, temporal_continuous=False,
                )
                merged.append(next_sub)
                continue

            rects_l = self._subtitle_line_rects(last_sub.frames[-1]) if last_sub.frames else ()
            rects_r = self._subtitle_line_rects(next_sub.frames[0]) if next_sub.frames else ()
            if rects_l or rects_r:
                spatial_ok, spatial_metrics = utils.punctuation_rects_compatible(rects_l, rects_r)
            else:
                spatial_ok, spatial_metrics = True, {'reason': 'no_boxes_in_legacy_frames'}
            if not spatial_ok:
                _log_legacy(
                    False, 'spatial_geometry_mismatch',
                    short_threshold_passed=True, short_side=short_side, temporal_continuous=True,
                    spatial_compatible=False, spatial_metrics=spatial_metrics,
                )
                merged.append(next_sub)
                continue

            seen = {f.start_index: f for f in last_sub.frames}
            for f in next_sub.frames:
                seen.setdefault(f.start_index, f)
            last_sub.frames = [seen[k] for k in sorted(seen)]

            zone_obs = (
                self.observations.zones[last_sub.zone_index]
                if (self.observations is not None and last_sub.zone_index < len(self.observations.zones))
                else None
            )
            paddle = (
                self.observations.engine == 'paddleocr'
                if self.observations is not None
                else any(f.confidence is not None for f in last_sub.frames)
            )
            conf_thresh = self.observations.confidence_threshold if self.observations is not None else 0.75
            chosen_text, selection_basis = _select_merged_punctuation_text(
                last_sub.frames,
                zone_obs,
                conf_thresh,
                paddle,
                post_processing,
                language_model=last_sub._language_model,
                lang=last_sub.lang,
                body=body_l,
            )
            last_sub.text = chosen_text
            m_start_ms, m_end_ms = self._get_subtitle_ms_times(last_sub)
            _log_legacy(
                True, 'short_punctuation_variant_merged_legacy',
                short_threshold_passed=True,
                short_side=short_side,
                temporal_continuous=True,
                spatial_compatible=True,
                spatial_metrics=spatial_metrics,
                visual_evidence={'boundary_recovery_enabled': False, 'direct_frame_adjacent': True},
                merged_text=last_sub.text,
                text_selection_basis=selection_basis,
                merged_range=[last_sub.index_start, last_sub.index_end + 1],
                merged_pts_ms=[round(m_start_ms, 3), round(m_end_ms, 3)],
            )
        return merged

    def _dedupe_overlapping_duplicate_subtitles(
        self,
        subs: list[PredictedSubtitle],
        post_processing: bool,
        *,
        _diag_phase: str = 'legacy_direct',
    ) -> list[PredictedSubtitle]:
        """Conservatively merge heavily overlapping same-zone duplicate subtitles when recovery is off."""
        if len(subs) < 2:
            return subs

        from .temporal_refinement import _overlap_text_equivalent, _select_merged_punctuation_text

        diag = self.diagnostics
        kept: list[PredictedSubtitle] = []
        for sub in subs:
            merged_into = False
            s_start, s_end = sub.index_start, sub.index_end + 1
            len_r = max(1, s_end - s_start)
            for existing in reversed(kept):
                if existing.zone_index != sub.zone_index:
                    continue
                e_start, e_end = existing.index_start, existing.index_end + 1
                overlap = min(e_end, s_end) - max(e_start, s_start)
                if overlap <= 0:
                    continue
                len_l = max(1, e_end - e_start)
                overlap_ratio = overlap / min(len_l, len_r)
                if overlap_ratio < 0.70:
                    continue
                text_ok, text_reason = _overlap_text_equivalent(existing.text, sub.text)
                if not text_ok:
                    continue
                rects_l = self._subtitle_line_rects(existing.frames[-1]) if existing.frames else []
                rects_r = self._subtitle_line_rects(sub.frames[0]) if sub.frames else []
                spatial_ok, spatial_metrics = utils.punctuation_rects_compatible(rects_l, rects_r)
                if not spatial_ok:
                    continue

                seen = {f.start_index: f for f in existing.frames}
                for f in sub.frames:
                    seen.setdefault(f.start_index, f)
                existing.frames = [seen[k] for k in sorted(seen)]
                zone_obs = (
                    self.observations.zones[existing.zone_index]
                    if (self.observations is not None and existing.zone_index < len(self.observations.zones))
                    else None
                )
                paddle = (
                    self.observations.engine == 'paddleocr'
                    if self.observations is not None
                    else any(f.confidence is not None for f in existing.frames)
                )
                conf_thresh = self.observations.confidence_threshold if self.observations is not None else 0.75
                chosen_text, selection_basis = _select_merged_punctuation_text(
                    existing.frames, zone_obs, conf_thresh, paddle, post_processing,
                    body=utils.punctuation_stripped_body(existing.text) or utils.punctuation_stripped_body(sub.text),
                )
                existing.text = chosen_text
                if diag is not None and diag.enabled:
                    diag.log_subtitle_record(
                        'merge_decision',
                        stage='overlapping_duplicate_merge_legacy',
                        phase=_diag_phase,
                        zone=existing.zone_index,
                        left_id=diag.get_subtitle_id(existing),
                        right_id=diag.get_subtitle_id(sub),
                        accepted=True,
                        reason='overlapping_duplicate_merged_legacy',
                        measurements={
                            'overlap_frames': overlap,
                            'overlap_ratio': round(overlap_ratio, 4),
                            'text_match_reason': text_reason,
                            'spatial_metrics': spatial_metrics,
                            'merged_text': existing.text,
                            'text_selection_basis': selection_basis,
                            'merged_range': [existing.index_start, existing.index_end + 1],
                        },
                    )
                merged_into = True
                break
            if not merged_into:
                kept.append(sub)
        return kept

    def _merge_dual_zone_subtitles(self, subs1: list[PredictedSubtitle], subs2: list[PredictedSubtitle], min_subtitle_duration_sec: float) -> list[PredictedSubtitle]:
        diag = self.diagnostics
        zones = [sorted(subs1, key=lambda s: s.index_start), sorted(subs2, key=lambda s: s.index_start)]
        all_subs = zones[0] + zones[1]

        if not all_subs:
            return []

        boundaries = sorted({s.index_start for s in all_subs} | {s.index_end + 1 for s in all_subs})
        pointers = [0, 0]
        merged_subs: list[PredictedSubtitle] = []

        for seg_start, seg_next in zip(boundaries, boundaries[1:]):
            active: list[PredictedSubtitle] = []

            for z, zone_subs in enumerate(zones):
                p = pointers[z]
                while p < len(zone_subs) and zone_subs[p].index_end < seg_start:
                    p += 1
                pointers[z] = p

                if p < len(zone_subs) and zone_subs[p].index_start <= seg_start:
                    active.append(zone_subs[p])

            if not active:
                continue

            active.sort(key=lambda s: self.validated_zones[s.zone_index]['midpoint_y'])

            segment = copy.copy(active[0])
            segment_frame = copy.copy(active[0].frames[0])
            segment_frame.start_index = seg_start
            segment_frame.end_index = seg_next - 1
            segment.frames = [segment_frame]
            segment.visible_indices = None
            segment.visible_start = None
            segment.visible_end_exclusive = None
            segment.fade_in = segment.fade_out = None
            if any(sub.visible_indices is not None for sub in active):
                segment.visible_indices = seg_start, seg_next
                segment.visible_start = self.frame_timestamps[seg_start] - self.start_time_offset_ms
                if seg_next in self.frame_timestamps:
                    segment.visible_end_exclusive = self.frame_timestamps[seg_next] - self.start_time_offset_ms
                else:
                    segment.visible_end_exclusive = max(self._get_subtitle_ms_times(sub)[1] for sub in active)
            segment.text = '\n'.join(s.text for s in active)

            dur_sec = self._get_subtitle_duration_sec(segment)
            if dur_sec < min_subtitle_duration_sec:
                if diag is not None and diag.enabled:
                    diag.log_subtitle_record(
                        'deleted_event',
                        stage='dual_zone_merge',
                        zone=segment.zone_index,
                        parent_ids=[diag.get_subtitle_id(s) for s in active],
                        start=seg_start,
                        end_exclusive=seg_next,
                        duration_sec=round(dur_sec, 4),
                        min_subtitle_duration_sec=min_subtitle_duration_sec,
                        text=segment.text,
                        reason='below_min_duration',
                    )
                continue

            if diag is not None and diag.enabled:
                seg_id = diag.bind_subtitle_id(segment, 'dual-sub')
                diag.log_subtitle_record(
                    'dual_zone_segment',
                    subtitle_id=seg_id,
                    parent_ids=[diag.get_subtitle_id(s) for s in active],
                    start=seg_start,
                    end_exclusive=seg_next,
                    text=segment.text,
                )
            merged_subs.append(segment)

        return merged_subs

    def _get_srt_timestamps(self, sub: PredictedSubtitle) -> tuple[str, str]:
        start_ms, end_ms = self._get_subtitle_ms_times(sub)
        start_time = utils.get_srt_timestamp_from_ms(start_ms)
        end_time = utils.get_srt_timestamp_from_ms(end_ms)
        return start_time, end_time

    def _get_subtitle_ms_times(self, sub: PredictedSubtitle) -> tuple[float, float]:
        if sub.visible_start is not None and sub.visible_end_exclusive is not None:
            return sub.visible_start, sub.visible_end_exclusive
        start_time_ms = self.frame_timestamps.get(sub.index_start, 0)
        end_time_ms = self.frame_timestamps.get(sub.index_end + 1)

        # For the end time, we try to get the timestamp of the next frame, if it doesn't exist, we fall back to estimating duration of last frame
        if end_time_ms is None:
            last_frame_ms = self.frame_timestamps.get(sub.index_end, start_time_ms)
            end_time_ms = last_frame_ms + self.avg_frame_duration_ms

        # Apply the correction to align with the container's start time
        corrected_start_time_ms = start_time_ms - self.start_time_offset_ms
        corrected_end_time_ms = end_time_ms - self.start_time_offset_ms

        return corrected_start_time_ms, corrected_end_time_ms

    def _get_subtitle_duration_sec(self, sub: PredictedSubtitle) -> float:
        start_ms, end_ms = self._get_subtitle_ms_times(sub)
        return (end_ms - start_ms) / 1000

    def _is_gap_mergeable(self, last_sub: PredictedSubtitle, next_sub: PredictedSubtitle, max_merge_gap_sec: float) -> bool:
        _, last_end_ms = self._get_subtitle_ms_times(last_sub)
        next_start_ms, _ = self._get_subtitle_ms_times(next_sub)
        gap_ms = next_start_ms - last_end_ms
        return gap_ms <= (max_merge_gap_sec * 1000)
