# VideOCR-FadeEnhanced End-to-End Engineering Workflow Specification

[中文](workflow_detailed.md) · [Features](features.md) · [Architecture](architecture.md) · [CLI](cli.md) · [Hayai](hayai.md) · [Diagnostics](diagnostic-logging.md) · [Benchmarks](benchmarks.md) · [Limitations](known-limitations.md)

> **Source Basis**: Verified directly against the current repository source (`VideOCR.py`, `gui_services.py`, `CLI/videocr_cli.py`, `CLI/videocr/*.py`, `models/boundary_tcn_v1.npz`), with no unverified speculation.
> **Timeline Conventions**: Internal frame indices across the entire pipeline are **0-based** using half-open intervals `[start, end_exclusive)` (the last visible frame is `end_exclusive - 1`). All timestamps are based on presentation timestamps **PTS (ms)** of frames decoded by PyAV, preserving container `start_time_offset_ms` internally and subtracting it on export.

---

## Global End-to-End Pipeline Flowchart

```mermaid
flowchart TD
    S0["Stage 0: Entry & Argument Routing\nVideOCR.py / gui_services.py\nCLI/videocr_cli.py / api.py"]
    S1["Stage 1: Video Decode, PTS Mapping & Change Gate\npyav_adapter.py / frame_change.py / video.py"]
    S2["Stage 2: DET Detection, Tight-Box Grouping & Line Crops\nvideo.py / utils.py / line_crops.py / observations.py"]
    S3["Stage 3: OCR Recognition, Hayai Decisions & Rescue\nvideo.py / hayai.py / rescue.py / models.py"]

    R_SW{"refine_subtitle_tracks\nor refinement_debug?"}
    LEG["Legacy Direct Path\nVideo._process_single_zone\n(_merge_short_punctuation_subtitles +\n_dedupe_overlapping_duplicate_subtitles)"]

    S4["Stage 4: Initial Track Assembly & Structural Merging\ntemporal_refinement.py\n(partition_candidates / _coalesce_tracks /\npunctuation merge / overlap dedupe / bridge)"]
    S5["Stage 5: Source Frame Revisit, StrokeTemplate & Rule Scan\nrefinement_frames.py / stroke_template.py\nvisibility.py / temporal_refinement.py"]

    ML_SW{"boundary_model\noff | shadow | active"}
    S6["Stage 6: Variable-Length 1D-CNN Boundary & Alpha Prediction\nml_boundary.py / visibility.py\n(shadow logs only; active joint split + guardrails)"]

    R_APPLY{"refine_subtitle_tracks\n== true?"}
    S7["Stage 7: Review Risk Radar, Fade Estimation & Export\ntemporal_refinement.py / fade_estimation.py\nass_export.py / video.py"]
    S8["Stage 8: Diagnostic Logging & Offline Replay\ndiagnostics.py / log_query.py"]

    S0 --> S1
    S1 -- "det_counter == 0: early empty return" --> S7
    S1 --> S2
    S2 -- "rec_counter == 0: early empty return" --> S7
    S2 --> S3
    S3 --> R_SW

    R_SW -- "False (both off)" --> LEG
    R_SW -- "True (either on)" --> S4
    S4 --> S5
    S5 --> ML_SW
    ML_SW -- "off and no callback" --> R_APPLY
    ML_SW -- "shadow / active" --> S6
    S6 --> R_APPLY

    R_APPLY -- "True (apply refined tracks)" --> S7
    R_APPLY -- "False (--refinement_debug analysis only)" --> LEG
    LEG --> S7

    S0 -. "init run_dir & run_summary.json" .-> S8
    S1 -. "observations.jsonl (frame)" .-> S8
    S2 -. "observations.jsonl (detection, ssim_group)" .-> S8
    S3 -. "observations.jsonl (recognition), replay_state.json, decisions.jsonl" .-> S8
    S4 -. "subtitles.jsonl (cue_initial, split_event, merge_decision)" .-> S8
    S5 -. "refinement_candidates.jsonl, --refinement_debug" .-> S8
    S6 -. "ml_endpoints.jsonl, run_summary.ml_boundary" .-> S8
    S7 -. "subtitles.jsonl (exported_subtitle), finalize()" .-> S8
```

---

## 1. Stage 0: Entry Points and Argument Routing

### 1.1 Entry Modules and Core Functions
- GUI entry: `VideOCR.py` (`get_default_settings()`, `update_model_mode_controls()`, `update_fade_controls()`, `apply_diagnostic_log_args()`, `build_cli_command()`) and `gui_services.py` (`installed_models()`, `gpu_runtime_available()`, `user_dir()`, `diagnostic_dir()`).
- CLI entry: `CLI/videocr_cli.py` (`main()`).
- Python API entry: `CLI/videocr/api.py` (`save_subtitles_to_file()`).

### 1.2 GUI vs CLI vs API Key Defaults

| Option / Switch | GUI Default (`VideOCR.py`) | CLI Default (`videocr_cli.py`) | API Default (`api.py`) | Notes |
|---|---|---|---|---|
| `--ocr_engine` | `paddleocr` (`google_lens` when Lens selected) | `paddleocr` | `google_lens` | GUI derives engine from `--rec_model` dropdown |
| `--det_model` | First available from `installed_models()` | `None` (falls back to `standard` or `server`) | `None` | Fallback via `--use_server_model` |
| `--rec_model` | First available from `installed_models()` | `None` (falls back to `standard` or `server`) | `None` | Choices: `standard` / `server` / `manga` / `hayai` |
| `--use_gpu` | `GPU_RUNTIME_AVAILABLE` (`True` if GPU runtime present; `False` and disabled on CPU-only build) | `False` | `False` | CLI/API force `False` if `is_cpu_only_paddleocr()` is true |
| `--frames_to_skip` | `1` (`DEFAULT_FRAMES_TO_SKIP`) | `1` | `1` | Sampling stride `modulo = frames_to_skip + 1` |
| `--frame_change_method` | `'block_mae'` (`DEFAULT_FRAME_CHANGE_METHOD`) | `'ssim'` | `'ssim'` | GUI and CLI defaults differ |
| `--ssim_threshold` | `90` (`DEFAULT_SSIM_THRESHOLD`) | `90` | `90` | Used in `ssim` mode |
| `--block_size` / `--mae_threshold` | `8` / `2.5` | `8` / `2.5` | `8` / `2.5` | Used in `block_mae` mode |
| `--tight_ssim_threshold` | Not exposed in GUI (uses CLI default `80`) | `80` (`DEFAULT_TIGHT_BOX_SSIM_THRESHOLD`) | `80` | Step 2b tight-box grouping threshold |
| `--ocr_image_max_width` | `1500` (`DEFAULT_OCR_IMAGE_MAX_WIDTH`) | `720` | `720` | GUI and CLI defaults differ |
| `--max_merge_gap` | `0.2` (`DEFAULT_MAX_MERGE_GAP`) | `0.1` | `0.1` | Seconds |
| `--min_subtitle_duration` | `0` (`DEFAULT_MIN_SUBTITLE_DURATION`) | `0.2` | `0.2` | Seconds |
| `--refine_subtitle_tracks` | `False` | `False` (`nargs='?'`, `const=True`) | `False` | Master switch for boundary recovery |
| `--use_ml_boundary` / `--boundary_model` | GUI checkbox `--use_ml_boundary=True` (enabled only when recovery is on) | `None` (auto `'active'` if recovery is on and weights exist, else `'off'`) | `'off'` | Explicit CLI flag always wins; GUI omits `--boundary_model` when recovery is off |
| `--restore_fade_animation` | `False` | `False` (`nargs='?'`, `const=True`) | `False` | Requires ASS + recovery enabled |
| `--ass_review_hints` | `False` | `False` (`nargs='?'`, `const=True`) | `False` | Requires ASS + recovery enabled |
| `--save_ocr_logs` / `--log_level` | Fresh config `--save_ocr_logs=False`, level dropdown `'enhanced'` | `log_level=None` (`enhanced` if `--save_ocr_images=true`, else `off`) | `log_level=None` | GUI passes `--log_level off` when unchecked; legacy INI migration noted below |

### 1.3 Argument Routing, Implicit Linkages, and Override Precedence
1. **CPU-Only Runtime Override**:
   - `gui_services.gpu_runtime_available(APP_DIR)` checks `paddleocr(.exe/.bin)` under `PaddleOCR-GPU-*` and `PaddleOCR-CPU-*`; returns `False` when only CPU builds exist, disabling the GUI `--use_gpu` checkbox.
   - `utils.is_cpu_only_paddleocr(paddleocr_path)` returns `True` when the folder name contains `"CPU"` and not `"GPU"`. Both `save_subtitles_to_file()` and `Video.run_ocr()` print a note and force `use_gpu=False` even if `use_gpu=True` was passed.
   - `utils.perform_hardware_check()` requires CPU AVX + OSXSAVE/YMM support; only when `use_gpu=True` and the folder name contains `GPU` does it run `nvidia-smi` to verify driver version and compute capability (`CUDA-11.8`: CC `6.1..8.9` / Win driver `451.22`; `CUDA-12.9`: CC `7.5..12.0` / Win driver `527.41`).
2. **Hayai Constraints and Linkages**:
   - GUI `update_model_mode_controls()`: selecting `hayai` locks the language list to `['Japanese']`, switches DET from `standard` (index 0 when `DEFAULT_DET_MODEL=='standard'`) to `server` (index 1), and disables `--conf_threshold` and `--use_angle_cls`.
   - Backend `utils.resolve_model_dirs()` and `Video.run_ocr()` enforce: `ocr_engine == 'paddleocr'`, `lang in ('ja', 'japan')`, `not use_angle_cls`, and DET folder `PP-OCRv6_manga_det` or `PP-OCRv6_medium_det`; `hayai.runtime()` verifies `python/python.exe`, `worker.py`, `model/model.safetensors`, `model.json`, and `siglip.json`, otherwise raising `ValueError` / `FileNotFoundError`.
   - `VIDEOCR_HAYAI_HOME` overrides the Hayai runtime folder; `VIDEOCR_LINE_MODE=single` disables cross-frame line expansion and edge padding.
3. **Zone Selection Precedence**:
   - `--use_fullframe=True` unconditionally discards `--crop_x*` / `--crop_x2*` and builds a single full-frame zone `[0, 0, width, height]`.
   - Partial crop coordinates (neither all 4 provided nor all 4 empty) raise `ValueError` in `videocr_cli.py`.
   - When non-fullframe and no coordinates are given, the bottom third is injected by default: `y_start = 2 * height // 3, y_end = height`.
4. **Recovery, ML Model, Animation, and Review Hints Linkage**:
   - `restore_fade_animation=True` with (`subtitle_format != 'ass'` or `not refine_subtitle_tracks`) raises `ValueError` in `api.py` / `Video.get_subtitles()`; GUI `update_fade_controls()` automatically unchecks and disables `--restore_fade_animation` and `--ass_review_hints` unless ASS + recovery are both active.
   - `ass_review_hints=True` is evaluated in `Video.get_subtitles()` as `effective_review_hints = bool(ass_review_hints and subtitle_format == 'ass' and self.refine_subtitle_tracks)`; silently disabled for SRT or recovery off without error.
   - In `CLI/videocr_cli.py`, when `--boundary_model` is `None`: if `--refine_subtitle_tracks` is `True` and (`--boundary_model_path` is provided or `resolve_default_boundary_model_path()` finds `models/boundary_tcn_v1.npz`), it auto-selects `'active'`, else `'off'`; an explicit `--boundary_model` always overrides.
   - `Video._generate_subtitles()` enters `refine_tracks()` whenever `self.observations is not None and (self.refine_subtitle_tracks or self.refinement_debug is not None)`. Passing `--refinement_debug` with `--refine_subtitle_tracks=False` runs Stages 4–6 and writes the debug JSONL, then discards `proposal` and falls back to legacy `_process_single_zone()`.
5. **Internal Refinement Flags `VIDEOCR_REFINEMENT`**:
   - Default in `refine_tracks()`: `'ABHP'` when `observations.engine == 'hayai'`, otherwise `'AB'`. Setting `VIDEOCR_REFINEMENT` (uppercase) overrides the default completely:
     - `A`: sets `edge.aligned = True`, enabling inward connectivity and alignment checks from anchor to seed.
     - `B`: enables `_assign_fragments()` (cycle-safe directed graph absorption) and `_covered_fragments()` (strong full-coverage absorption); otherwise uses simplified neighborhood matching (`items[i-4:i+5]`) and skips `_covered_fragments()`. Either `B` or `V` enables `_vote_covered_text()`.
     - `H`: enables `_review_partial_onset()` fine stripe check on independent opening boundaries (not in `preceding` and `not internal`).
     - `P`: when `not paddle` (Hayai/Lens), lets `_diagnose_blank()` actually modify 1-frame gaps (otherwise only logs suggestions when `want_diag_extras`).
     - `R`: triggers `rescue.review()` at the end of `Video.run_ocr()` when `refine_subtitle_tracks=True`.
     - `T`: applies switch re-fit boundaries in `_retry_switch()` (otherwise only computes `suggest` when `want_diag_extras`).
     - `V`: enables `_merge_variants()` local stability merging across short kana/long-vowel differences and prefix-completion voting in `_vote_covered_text()`.
     - `M`: deletes 1-frame unverified tracks classified as `'background_motion'` by `_inspect_short()`.
     - `0`: skips `visibility.py` secondary review and `TrackVisibilityProfile` construction (note: the `elif ml_refiner is not None or ml_packet_callback is not None:` branch still runs Stage 6 `MLBoundaryRefiner`, though fade estimation falls back to `_estimate()` without `visibility_profile`).
6. **Secondary Visibility Env Switch `VIDEOCR_VISIBILITY`**:
   - See `visibility.parse_visibility_config()`: `0` disables all; `BYPASS` skips `review_slow_fade_edges`, `review_one_frame_boundaries`, and `trim_zero_visibility_tail_plateau` (still builds `TrackVisibilityProfile` for fade estimation, and does not block ML); `NO_SLOW_FADE` / `NO_ONE_FRAME` disable 2A / 2B respectively; `WEAK_MS=<float>` overrides default `WEAK_MS = 78` ms.
7. **Diagnostic Log Routing**:
   - `diagnostics.resolve_log_level(log_level, save_ocr_images)`: explicit `log_level` (`off`/`basic`/`enhanced`) takes absolute precedence; otherwise `save_ocr_images=True` -> `'enhanced'`, `False` -> `'off'`.
   - GUI `VideOCR.py`: fresh configs without INI set `--save_ocr_logs=False` (passing `--log_level off`); when migrating an older INI that has neither `--save_ocr_logs` nor `--save_ocr_images`, `migrate_log_settings()` defaults `save_ocr_logs=True` (`--log_level enhanced`).

---

## 2. Stage 1: Video Decode, PTS Mapping, and Change Gate

### 2.1 Entry Modules and Core Functions
- `CLI/videocr/pyav_adapter.py`: `get_video_properties()`, `Capture` (`read()`, `seek()`).
- `CLI/videocr/video.py`: `Video.__init__()`, `Video.run_ocr()` (`producer_thread`, `worker_thread`, main consumer loop).
- `CLI/videocr/frame_change.py`: `max_block_mae()`, `_window_starts()`.

### 2.2 Frame Indexing, Nonzero Start, VFR, and Decode Pipeline
1. **Video Metadata Probing** (`get_video_properties()`):
   - Reads `stream = container.streams.video[0]`, `sar = stream.sample_aspect_ratio or Fraction(1, 1)`, `coded_width = stream.width`, display width `width = int(stream.width * sar)`.
   - `start_time_offset_ms = container.start_time / 1000.0` (default `0.0`); `duration_ms` uses `container.duration / 1000.0`, else `stream.duration * float(stream.time_base) * 1000.0`.
2. **Seeking and Start-Frame Alignment** (`producer_thread`):
   - `user_start_ms = get_ms_from_time_str(time_start)`, `target_start_ms = user_start_ms + start_time_offset_ms`; `target_end_ms = user_end_ms + start_time_offset_ms` (if `time_end` specified).
   - **Key branch**: when `user_start_ms > 0`, fast `v.seek(target_start_ms)` is used ONLY when `observations is None` (Hayai, boundary recovery, and `--refinement_debug` all off). Once `observations is not None`, **seeking is disabled** and decoding runs sequentially from frame 0, incrementing `observations.display_origin += 1` for each skipped frame with `timestamp_ms < target_start_ms`, ensuring clip-local 0-based `current_index` maps exactly to full-video `display_index = current_index + display_origin`.
3. **Timestamps and Terminal Time**:
   - `Capture.read()` returns `timestamp_ms = float(frame.pts * stream.time_base * 1000)` (`0.0` if `frame.pts is None`).
   - In-range frames record `self.frame_timestamps[expected_index] = timestamp_ms` and `observations.source_pts[current_index] = raw_frame.pts`.
   - `observations.terminal_ms`: if decode ends without exceeding `target_end_ms`, set to last frame `timestamp_ms + raw_frame.duration * time_base * 1000` (`None` if duration missing); if loop breaks on `timestamp_ms > target_end_ms`, set to that exceeding frame's `timestamp_ms`.
   - `self.avg_frame_duration_ms = (frame_timestamps[max_idx] - frame_timestamps[min_idx]) / (max_idx - min_idx)` (fallback only when `terminal_ms` or final frame duration is missing).
   - **VFR and Duplicate/Out-of-Order PTS Fallback**: at Stage 4 entry `refine_tracks()` (`temporal_refinement.py:2895`), `if not stamps or any(a > b for a, b in zip(stamps, stamps[1:]))`: empty or strictly decreasing PTS immediately aborts boundary recovery, logs `skipped (reason='empty_or_unordered_pts')`, and returns `None`, falling back to `_process_single_zone()`. Equal duplicate PTS (`a == b`) still allows `refine_tracks()` to run, with `WindowFrames.seekable = False` (which requires `a < b`).

### 2.3 Zone Cropping, Scaling, Brightness Filter, and Change Gate
1. **Zone Coordinates and Scaling** (`Video.run_ocr()`):
   - Aligns each zone to even dimensions (`& ~1`): `crop_w`, `crop_h`, `crop_x`, `crop_y`.
   - If `ocr_image_max_width` is nonzero and `crop_w > ocr_image_max_width`, `scale_ratio = ocr_image_max_width / crop_w`, clamped by `min_required_ratio = 64 / min(crop_w, crop_h)` (keeping short side `>= 64 px` unless originally smaller). Final dimensions are even `max(2, int(...) & ~1)`.
   - If `sample_aspect_ratio != 1`, `crop_x`/`crop_w` are divided by SAR to get coded coordinates `crop_x_coded` / `crop_w_coded`.
2. **FFmpeg Filter Graph** (`worker_thread`):
   - Subsamples by `current_index % (frames_to_skip + 1) == 0`; skipped frames enqueue `(current_index, timestamp_ms, None)` (recorded in `frame_timestamps`, skipping crop and change gate; enhanced logs record `skip_reason='frames_to_skip'`).
   - Sampled frames run `buffer -> (split if 2 zones) -> crop -> scale(flags=area:threads=1) -> format(rgb24)`; if `brightness_threshold` (0..255) is set, an extra branch creates binary mask `lut(c0='255*gt(val,thresh)')` and applies `blend(all_mode=multiply)`.
3. **Change-Gate Sampling Region and Decision** (`worker_thread` + consumer loop):
   - `filter_frames = (frame_change_method == 'block_mae') or (ssim_threshold / 100 < 1)`.
   - Horizontal sampling strip per `subtitle_position`: `center` `[0.35w, 0.65w]` (middle 30%), `left` `[0, 0.30w]`, `right` `[0.70w, w]`, `any` `[0, w]`.
   - **First-frame boundary**: `prev_samples[zone_idx]` starts as `None`, so **the first sampled frame of each zone always passes unconditionally** (`gate_passed=True`).
   - **Block MAE branch** (`max_block_mae()`): converts strip to grayscale `uint8`, computes 2D integral image of `abs(current - previous)`, window size `min(h, block_size) x min(w, block_size)`, stride `max(1, block_size // 2)` (always including `length - window` far edge), takes max window mean `mae`. Decision: **`mae <= mae_threshold` (default `2.5`) -> skip** (`skip_reason='below_change_threshold'`), else pass.
   - **SSIM branch**: calls `fast_ssim.ssim(..., channels=3, data_range=255)` on the RGB24 strip. Decision: **`score > ssim_threshold / 100` (default `0.90`) -> skip**, else pass.
   - **Zero-frame fallback**: if `det_counter == 0` overall, logs `no_frames_passed_gate` and returns early (empty export).

---

## 3. Stage 2: Text Detection (DET), Tight-Box Grouping, and Representative Selection

### 3.1 Entry Modules and Core Functions
- `CLI/videocr/video.py`: `Video.run_ocr()` Step 2 / Step 2b.
- `CLI/videocr/utils.py`: `grid_cols()`, `get_batch_limit()`, `prepare_stitch_batch()`, `unstitch_polygon()`, `get_line_rects()`, `are_rect_lists_similar()`, `process_ssim_group()`.
- `CLI/videocr/line_crops.py`: `source_zone()`, `rows()`, `_split()`, `_expand()`, `line_records()`, `export_lines()`.
- `CLI/videocr/observations.py`: `FrameObservation`, `RecognitionObservation`, `PipelineObservations`.

### 3.2 Stitched Detection (Stitched DET) and Coordinate Unstitching
1. **Stitching Layout**: `MAX_STITCH_WIDTH = 1500`, `MAX_STITCH_HEIGHT = 1500`, `GRID_SPACING = 10`, `MAX_STITCH_COLS = 3`, `MAX_STITCH_ROWS = 10`.
   - If `--disable_stitching=True`, forces `batch_limits[z] = 1`, `zone_cols[z] = 1` (single-frame JPEG `quality=80`).
   - Otherwise computes `cols = min(3, max(1, (1500 + 10) // (z['w'] + 10)))`, `rows = min(10, max(1, (1500 + 10) // (z['h'] + 10)))`, capacity `cols * rows` per stitched image.
2. **DET Invocation**:
   - Calls `paddleocr text_detection --input <det_stitched_dir> --model_dir <det_model_dir>`.
   - **Manga DET flags**: when `os.path.basename(self.det_model_dir) == "PP-OCRv6_manga_det"`, appends `--thresh 0.15 --box_thresh 0.25 --unclip_ratio 1.4`.
3. **Polygon Unstitching** (`unstitch_polygon()`):
   - Iterates over stitched cell `[x, y, x+w, y+h]` in `mapping`, clips polygon bounding box against cell; if intersection width and height are both `>= 5 px`, subtracts `(m['x'], m['y'])` to emit 4 local rectangle vertices into `temp_polys_dict[m['frame_idx']]`.
   - If no cell intersects `>= 5 px` (rare cross-cell case), assigns to `best_m` by nearest Euclidean center distance.
   - If `observations` is active, writes `[{"poly": ..., "score": ..., "grid_poly": ...}]` into `FrameObservation.detection`.

### 3.3 Step 2b Tight-Box Grouping and Representative (`source`) Selection
Per zone, sorts `parsed_detections` in ascending `frame_idx` order:
1. **Empty detection filtering**: frames with `not polys` are recorded in `empty_frames_meta`, incrementing `frames_empty_detection`.
2. **Line Rectangle Aggregation and Spatial Grouping**:
   - `get_line_rects(polys)` converts polygons to `[min_x, min_y, max_x, max_y]` sorted by `min_y` and merges vertically overlapping boxes (`overlap_top < overlap_bottom`).
   - `are_rect_lists_similar(current_union_rects, line_rects, tolerance=0.05)` checks equal line count and per-line width/height/center-X/center-Y relative differences `<= 0.05` (normalized by `max(dim1, dim2, 1)`). Matching frames join the current group and expand `current_union_rects` (bounding union); mismatches close the group and start a new one.
3. **Within-Group Tight-Box SSIM Splitting** (`process_ssim_group()`):
   - Decodes stitched JPEGs concurrently in chunks up to `MAX_GRIDS_PER_CHUNK = 30`.
   - Crops each frame by `union_rects` to obtain `current_crops`.
   - Computes line-wise `fast_ssim.ssim(..., data_range=255)` against `prev_crops`: if all lines pass `score > tight_box_ssim_ratio` (default `0.80`, i.e. `--tight_ssim_threshold=80`), appends to `current_similar_batch`; if any crop is empty or `score <= tight_box_ssim_ratio`, finalizes the batch and starts a new one.
4. **Representative (`source`) Selection** (`pick_best(batch)`):
   - Baseline highest DET score: `best = max(batch, key=lambda x: x["det_score"])`.
   - **Avoid-first-frame rule for multi-frame batches**: when `len(batch) >= 2`, searches `batch[1:]` (excluding `batch[0]`) for frames with `det_score >= max_score - 0.05 and det_score >= 0.75`; if any qualify, chooses the median frame `eligible[len(eligible) // 2]` as `source_idx` (since the first frame of a cut or fade often has residual or ultra-faint strokes).
   - Output retains `frame_idx = batch[0]["frame_idx"]` (group start index for interval inheritance), `source_idx = best["frame_idx"]`, and `member_indices`. When `observations` is active, writes `RecognitionObservation(start, source, members)` and binds `group = event.start` on member frames.

### 3.4 Hayai Line-Level Cropping and Neighbor/Stroke Metrics (`line_crops.py`)
When `rec_model == 'hayai'`, no `rec_image_*.jpg` files are written; instead, at the start of Step 3, `export_lines()` uses `WindowFrames` to losslessly decode representative and neighboring source frames, writing `hayai_lines/*.png` and `requests.jsonl`:
1. **Touching Double-Line Split and Line Clustering** (`rows()`):
   - `_split()`: when height `>= 18 px` and aspect ratio `>= 1.6`, computes vertical projection of `abs(_ink())`, finds valley `k` in the middle third; if both sides have mean strength `floor > 5` and valley neighborhood max `<= 0.27 * floor`, splits into two lines.
   - Line clustering: processes in descending height order, merging boxes with horizontal `gap <= 1.8 * h`, vertical alignment (overlap `>= 0.55 * min_h` or center diff `<= 0.35 * h`), or attached small punctuation, then assigns top-to-bottom `row` indices and left-to-right order.
2. **Cross-Frame Width Consensus and Neighbor Agreement** (`line_records()`):
   - Reads `near_ids = {source - 1, source + 1}` and `peers` (up to 5 nearest same-group frames within `<= 350 ms` of `source`).
   - Computes core box `_ink()` (RGB signed high-frequency difference from 4-neighbor `2 px` offsets), `strength = sqrt(mean(ink^2))`, and cosine agreement `neighbors = [_agreement(ink_source, ink_near)]`.
   - When `integrated=True` (default, unless `VIDEOCR_LINE_MODE=single`), collects peers with `_agreement >= 0.76`, same line count, vertical diff `< 0.35*h`, horizontal diff `< 0.8*h`, and non-clipped edges; with `>= 3` frames, widens left/right edges via 10%/90% quantiles (`'stroke_consensus'`).
3. **Edge Weak-Symbol Expansion and Motion Veto** (`_expand()`):
   - Base padding: `dx = max(4, round(0.32*h))`, `dy = max(2, round(0.22*h))` (clamped by midlines to other rows on the same frame).
   - `_dots()` detects exterior ellipsis/dot clusters (`>= 2` high-contrast clusters, low vertical variance, aspect `<= 2.6`): accepted if `_agreement > 0.74` with `near` (`'stable_edge_points'`), else vetoed (`'orphan_motion_veto'`).
   - `_adjacent_glyph()` detects exterior single glyphs/brackets (Euclidean color diff `<= 52.0`, gap `<= 0.55*h`, outer margin `>= 2 px`): accepted if `near` agreement `> 0.74` (`'adjacent_edge_glyph'`), else `'adjacent_glyph_motion_veto'`.

---

## 4. Stage 3: OCR Recognition and Filtering Decisions

### 4.1 Entry Modules and Core Functions
- `CLI/videocr/video.py`: `Video.run_ocr()` Step 3.
- `CLI/videocr/models.py`: `PredictedFrames.__init__()`, `PredictedSubtitle`.
- `CLI/videocr/hayai.py`: `infer()`, `decide()`, `visible_dots()`, `partial_support()`, `attach()`, `recognize()`.
- `CLI/videocr/rescue.py`: `clusters()`, `review()`, `_paddle_batch()`.

### 4.2 Three-Engine Invocation and Normalization Differences

| Dimension | PaddleOCR (`paddleocr`) | Google Lens (`google_lens`) | Hayai (`rec_model == 'hayai'`) |
|---|---|---|---|
| Command / Process | `paddleocr ocr --input <rec_images_dir>` | `chrome-lens <rec_images_dir> <lang> --get-coords --oneline -q` | Separate worker `hayai/python/python.exe worker.py <job> cuda\|cpu` |
| Model / Flags | Appends `--text_det_thresh 0.15 --text_det_box_thresh 0.25 --text_det_unclip_ratio 1.4` for `PP-OCRv6_manga_det` | Uses Pass 1 DET only to select surviving frames | Consumes `hayai_lines/*.png` & `requests.jsonl` from Stage 2, returns `results.jsonl` |
| Word Confidence | Float `[0, 1]`, filtered by `--conf_threshold` (default `75` -> `0.75`) | No true confidence; normalized to `1.0` | `mean_logp` (decoder log-prob); not mapped to Paddle confidence (`PredictedFrames.confidence = None`) |
| Word Separator | Space `' '` | Empty `''` (uses `word['separator']`) | Same-row space `' '` (grouped by `row` index) |
| Trad -> Simp (`OpenCC('t2s')`) | Active when `normalize_to_simplified_chinese` and `lang in ('ch','zh','zh-Hans')` | Same as left | **Skipped** (returns early) |
| Empty / Filtered Result | All boxes empty: `confidence=100, text=''`; all words `< conf_threshold`: `confidence=0, text=''` | Empty recognition: `confidence=100, text=''` | Fails `decide()`: `filtered_text=''`, `status='unconfirmed'` |

### 4.3 `hayai.decide()` Complete Decision State Machine

Pre-computed per-line features (`key = unicodedata.normalize("NFKC", raw["text"]).strip().casefold()`):
- **Hard Pre-Filters** (checked in order; rejected lines do not enter the `peers` pool):
  1. `not key` -> `decision = "empty_text"` (`accepted = False`)
  2. `raw["stop"] != "eos" or raw["special"] or raw["repetitive"]` -> `decision = "decoder_warning"`
  3. `not key.strip(".・…⋯。") and not row["points"]` -> `decision = "no_visible_points"`
- **Peer Corroboration and Local Statistics** (inside `peers[zone, key]`):
  - `agreement` (`independent_sources`): number of distinct `source` frames with same zone & `key`, `|other.pts_ms - row.pts_ms| <= 1200 ms`, and `_same_line(other, row)` (vertical center diff `<= 0.7 * max_h` and horizontal intersection `>= 0.65 * max_w`).
  - `near = max(row["neighbors"], default=0.0)`; `ambiguity = -(raw["mean_logp"] or 0.0)`.
  - `local` (400 ms local window): all samples in same zone with `|q.pts_ms - row.pts_ms| <= 400 ms` and `_same_line(q, row)`; `consistent = sum(_key(q) == key)`.
  - `clipped = (y <= 2 and row["crop"][1] <= 2)`; `uncertain = (consistent * 2 < len(local) or clipped or det_score < 0.55)`.
- **Main Decision Branches (strict `if/elif` priority)**:
  1. **Unstable reading veto**: `(uncertain and ambiguity > 0.16) or (ambiguity > 0.44 and consistent < 4)` -> `decision = "unstable_reading"` (rejected).
  2. **Truncated top ROI veto**: `clipped and ambiguity > 0.06 and (consistent < 3 or consistent < len(local) or (r - x) > 1.4 * len(key) * (b - y))` -> `decision = "truncated_roi"` (rejected, held for Pass 2).
  3. **Punctuation-only pixel veto**: `not key.strip(".・…⋯。") and (ambiguity > 0.15 or not visible_dots(row))` -> `decision = "point_shape_veto"` (`visible_dots()` requires `>= 2` evenly spaced dot clusters with aspect `0.38..2.5` and Y jitter `< 0.45 * mean_w`).
  4. **Wide geometry conflict veto**: `(r - x) > max(2.4, 1.8 * len(key)) * (b - y) and ambiguity > 0.09` -> `decision = "geometry_conflict"` (rejected, held for Pass 2).
  5. **Four acceptance channels** (first match sets `accepted = True`):
     - `replicated`: `len(agreement) >= 2 and near > 0.44 and strength >= 3` -> `decision = "independent"`
     - `clear`: `near > 0.83 and strength >= 4 and det_score >= 0.58` -> `decision = "neighbor_strokes"`
     - `high_conf_single`: `det_score >= 0.75 and ambiguity <= 0.10 and strength >= 4 and near > 0.45` -> `decision = "high_conf_single"`
     - `recall_fallback`: `det_score >= 0.55 and ambiguity <= 0.25 and near > 0.30` -> `decision = "recall_fallback"`
  6. **Fallback rejection**: all others -> `decision = "unconfirmed"`.
- **Pass 2 Frozen Review** (requires Pass 1 baseline `count >= 4 and independent_sources >= 4 and det_score >= 0.6` to prevent circular self-endorsement):
  - For `"geometry_conflict"`: if `count == total and len(key) >= 2 and mean_logp >= -0.25`, and `"independent"` samples of the same `key` exist on both sides within `0 < |dt| <= 55 ms` with horizontal intersection `>= 0.8 * min_w` -> promoted to `accepted = True, decision = "bracketed_reading"`.
  - For `"truncated_roi"`: if the same `(zone, group, row)` already has a Pass 1 accepted row, and `count >= 0.8 * total and mean_logp >= -0.1 and min(neighbors) > 0.85 and len(key) >= 3` -> promoted to `accepted = True, decision = "confirmed_row_segment"`.

### 4.4 Low-Confidence Rescue Module (`rescue.py`)
- **Trigger conditions**: runs at the end of `Video.run_ocr()` ONLY when `refine_subtitle_tracks=True`, `'R' in os.environ.get('VIDEOCR_REFINEMENT', '').upper()`, `observations.engine in ('paddleocr', 'hayai')`, and `video.lang in ('ja', 'japan')`.
- **Clustering (`clusters()`)**: scans failed groups (`event.filtered_text == ''`) for words with `len(identity(text)) >= 2` containing letters; Paddle requires `confidence >= 0.60`, Hayai requires `reason == 'unconfirmed' and not clipped and mean_logp >= -0.12 and det_score >= 0.55`. Clusters same-`key` samples with gap `<= 1500.001 ms`, vertical overlap `>= 0.58`, horizontal overlap `>= 0.52`, horizontal center diff `<= 2*max_h`; requires `>= 3` samples and span `>= 160 ms`.
- **Rescue acceptance (`review()`)**:
  - Must not conflict with adjacent/overlapping different-text cues (single-char substrings allowed); if matching an existing same-`key` track, only proceeds if extending ends by `> 2` frames.
  - Uses `WindowFrames` to read all display frames across the run (including gate-skipped frames), requiring reference `_ink().std() >= 6` and `_agreement >= 0.43` on **every frame** in the span.
  - Selects top-5 sharpest frames: Paddle runs batch `paddleocr text_recognition`, Hayai reuses candidate word readings; requires `>= 3` votes matching target `key`, updates `PredictedFrames`, and marks `event.status = 'recognized'` with `event.review` (`'attach'` or `'new'`).
- **Blind spots**: spans `< 160 ms` or `< 3` grouped samples, confidence `< 0.60` (Paddle) or `mean_logp < -0.12` (Hayai), `clipped` top frames, and non-Japanese videos never trigger rescue.

---

## 5. Stage 4: Track Construction, Deduplication, and Discrete Structural Merging

### 5.1 Entry Modules and Core Functions
- `CLI/videocr/video.py`: `Video._generate_subtitles()`, `Video._process_single_zone(..., before_cleanup=True, split_candidates=True)`, `Video._merge_short_punctuation_subtitles()`, `Video._dedupe_overlapping_duplicate_subtitles()`.
- `CLI/videocr/temporal_refinement.py`: `partition_candidates()`, `refine_tracks()`, `_assign_fragments()`, `_reconcile_tentative_splits()`, `_coalesce_tracks()`, `_coalesce_short_punctuation_tracks()`, `_covered_fragments()`, `_bridge_anomalous_fragments()`, `_merge_variants()`, `_inspect_short()`, `_dedupe_overlapping_duplicate_tracks()`, `_vote_covered_text()`.

### 5.2 Initial Recognition Groups to Track Assembly
1. **Interval extension**: at the end of `Video.run_ocr()`, non-skipped results per zone are sorted by `start_index`, setting `frames[i].end_index = frames[i + 1].start_index - 1` and the final group to `ocr_end - 1` (each event inherits up to the next sampled recognition or empty-detection group).
2. **Initial merging and partitioning**: `_process_single_zone(..., before_cleanup=True, split_candidates=True)` merges adjacent frames when `gap_ms <= max_merge_gap * 1000` and `levenshtein_ratio(no spaces) >= sim_threshold` into `PredictedSubtitle`. Then `partition_candidates()` runs:
   - Splits at internal genuine blanks (`frames[i].start_index > frames[i-1].end_index + 1`) into separate `switch_group`s.
   - For PaddleOCR, at internal jumps between similar lines (`confidence >= 0.91` on both sides, `min(len(a), len(b)) >= 3`, neither substring of the other), if both sides have consecutive stability or duration `>= 100 ms` (single-side stability requires `min_conf >= 0.97`), splits with a shared `_switch_group` (`split_event`).
3. **Track wrapping and clear-text voting**:
   - `refine_tracks()` wraps each `PredictedSubtitle` in `Track(subtitle, original=(index_start, index_end+1), start, end, baseline_text=text, switch_group=...)`.
   - For PaddleOCR, `_choose_clear_text()` re-votes text using only frames with `status == 'recognized'`, `confidence >= max(0.88, threshold)`, and letters present.

### 5.3 Exact Interleaved Execution Order of Stages 4 and 5 (inside `refine_tracks()`)
Note: `refine_tracks()` first builds Stage 5 templates, runs initial bidirectional `_scan()` and window expansion (updating `track.start/end` and `track.verified`), and then executes the **merge phase** in this exact order:

1. **Fragment absorption `_assign_fragments()`** (directed graph if `'B' in options`, else neighborhood loop):
   - Precondition: fragment original duration `<= 300 ms`.
   - `_fragment_compatible()` requires: `anchor.verified == True`, temporal overlap `>= 0.66`, `identity(fragment) != identity(anchor)` (rejects multi-digit pure numbers unless substring of host); text match `text in full or SequenceMatcher.ratio >= 0.62` (or `<= 115 ms` short edge fragment with `support >= 0.64`, or `<= 65 ms` with `level == 2, support >= 0.80, conf < 0.95`); every fragment `event.source` lies within an `accepted` edge of host and intersects `anchor.rects` with IoU/overlap `>= 0.32` (substrings also check horizontal position consistency `|px - fraction| <= 0.42`).
   - Cycle-safe graph: mutual pairs defer to subsequent merges; acyclic non-mutual fragments are absorbed (`_absorb(..., "fragment")`); cycles resolve to the higher-frame/longer/earlier sink.
2. **Tentative split reconciliation `_reconcile_tentative_splits()`**:
   - For adjacent `verified` tracks sharing `switch_group` with similar boxes (`_looks_alike`): if mutually `level == 2` at the seam, `_distinct_evidence()` is `None`, and minimum block response across both anchor boxes exceeds `0.58` (no local glyph change), merges via `_merge_track_pair()`.
3. **Pre-bridge visual identity coalescing `_coalesce_tracks(..., 'coalesce_pre_bridge')`**:
   - Adjacent tracks with `_visual_identity(a) == _visual_identity(b)` (NFKC + casefold without punctuation/spaces, unifying `へべぺ` -> `ヘベペ`, and **folding small kana `ぁぃぅぇぉっゃゅょゎヵヶ` to large kana only when `len(base) >= 4`** to protect `<4`-char short cues).
   - Branch A (both `verified` and overlapping/touching `last.end > track.start` or corroborated seam): merges via `_merge_track_pair()` if any of three geometric/visual criteria pass:
     1. `_looks_alike()`: equal line count, per-line vertical center diff `<= max(5, 0.65*h)`, horizontal center diff `<= max(10, 0.22*w)`, width ratio in `[0.72, 1.38]` (`merge_reason='looks_alike_overlap'`).
     2. `_continuous_partial_line()`: Hayai single-line where clipped edge punctuation narrows the box (`height+y diff <= 0.42*h`, at least one side aligned `<= 0.32*h`, width overlap `>= 0.5`, max margin diff `<= 1.5*h`) with seam frames `level==2, support>=0.8` on both sides (`merge_reason='continuous_partial_line'`).
     3. **Same-text fade box-shrink overlap fallback `_same_line_fade_box_overlap()`** (`merge_reason='same_text_high_overlap_fallback'`): requires exact match under `_visual_key_folded` (keeps punctuation, folds small kana only at `>=4` chars, deferring punctuation differences to the next step); mutual bridging (`a.end >= b.original[0] and b.start <= a.original[1]`); high overlap (`>= 2` frames and `>= 0.70` ratio, or `<= 3`-frame original fragment with `>= 2` frames and `>= 0.50` ratio); relaxed geometry (`dy <= max(12, 0.55*h_max)`, vertical overlap `>= 0.35*h_min`, height ratio `>= 0.45`, horizontal overlap `>= 0.45*w_min`). Uses `prefer_wider_opening=True` to prefer an earlier start or `>= 1.25x` larger unclipped anchor.
   - Branch B (one unverified, one verified): absorbs if the unverified fragment's original frames are fully covered by the verified track's `accepted` edge (`leading_fragment_absorbed` / `trailing_fragment_absorbed`).
4. **Pre-bridge short punctuation variant merge `_coalesce_short_punctuation_tracks(..., 'short_punctuation_merge_pre_bridge')`**:
   - Computes `body = utils.punctuation_stripped_body(text)` (per-line NFKC + `casefold()`, stripping Unicode `P`/`Z`/`C` and `⋯`/`~`, keeping `ー`; **returns `""` if no alphanumeric/kana/kanji remains**, rejecting as `'pure_punctuation_protected'`).
   - Only when `body_l == body_r`, checks:
     - **Duration cap**: after removing overlap with the partner's original interval, at least one side has effective duration `<= 300.0 ms` (`SHORT_PUNCT_MERGE_MAX_MS + 1e-4`).
     - **Temporal continuity**: `last.end >= track.start` (else rejected as `'temporal_gap_between_tracks'`).
     - **Spatial compatibility** (`utils.punctuation_rects_compatible()`): equal line count, vertical center diff `<= max(6, 0.55*h)`, vertical overlap `>= 0.50*min_h`, height ratio `>= 0.60`, horizontal overlap `>= 0.60*min_w`, at least one horizontal edge aligned `<= max(10, 0.45*h)` or narrow box contained in wide box (tolerance `max(8, 0.35*h)`), total width diff `<= max(24, 3.5*h)`.
     - **Visual continuity & hard-cut punctuation protection**:
       - Both verified with templates: every seam frame has `level >= 1` on at least one side; `_distinct_evidence()` is checked, and if `distinct.crossfade_ok` is true or the primary side's response on the short side's anchor is `>= 0.68` (indicating a clear cut like `え？` -> `え！`), **rejects** with `'distinct_punctuation_change_detected'`.
       - One unverified: requires direct OCR adjacency or `level >= 1` on the probing frame.
       - Both unverified: requires direct OCR adjacency (`last.original[1] == track.original[0]`).
     - **Text selection** (`_select_merged_punctuation_text()`): counts unique reliable `source` frames (Paddle `conf >= max(0.88, threshold)`, Hayai `status == 'recognized'`) and evidence score `reliable_span + 2 * reliable_sources`. When top two candidates are within `max(2, round(0.25 * max_ev))`, prefers the punctuated reading (`has_punct=True`, `min(punct_count, 4)`) **without ever synthesizing unobserved text**, and records `reason='short_punctuation_merge'` in `absorbed` to prevent `_vote_covered_text()` from reverting punctuation.
5. **Strong full-coverage fragment absorption `_covered_fragments()`** (`'B' in options` only):
   - Absorbs unverified tracks `<= 300 ms` fully covered by an adjacent verified edge with `level == 2, support >= 0.80` on every fragment frame (same text/box or Paddle in-box numeric fragment) when `_residual_switch()` finds no independent residual strokes (`"strong_full_coverage"`).
6. **Anomalous fragment bridging `_bridge_anomalous_fragments()`**:
   - Bridges across 1–3 intermediate fragments totaling `<= 300 ms` when outer verified tracks are `<= 300 ms` apart, share text or `switch_group` with similar boxes, have `accepted` frames across the seam with `max(level) == 2 or min(support) >= 0.64` (different text also requires `_distinct_evidence() is None`). Overlapping/evidenceless middle fragments are absorbed; independent middle fragments are preserved in `coexisting` (true two-line coexistence).
   - Also cleans up unverified background false positives `<= 150 ms` fully covered by an adjacent track at `level == 2, support >= 0.64` without independent text evidence.
7. **Post-bridge coalescing**: runs `_coalesce_tracks(..., 'coalesce_post_bridge')` and `_coalesce_short_punctuation_tracks(..., 'short_punctuation_merge_post_bridge')`.
8. **Variant folding `_merge_variants()`** (`'V' in options` only):
   - Merges verified adjacent tracks (`host.end >= item.start`, original gap `< 24` frames) differing only in a single long-vowel / small-vs-large kana (`ゃや ゅゆ ょよ っつ ぁあ ぃい ぅう ぇえ ぉお ー一`) when `_local_stability()` confirms `_ink()` similarity `>= 0.80` across 4 seam frames.
9. **Short-noise inspection `_inspect_short()`** (`'M' in options` deletes `'background_motion'`): checks 1-frame unverified tracks via shifted background matching in `[-pad, pad]` (step 2); flags `'background_motion'` if shifted alignment jumps above `max(0.58, still + 0.28)`.
10. **Post-competition duplicate deduplication `_dedupe_overlapping_duplicate_tracks(..., 'overlapping_duplicate_merge_post_pair')`**:
    - Runs after one round of Stage 5 pair competition while protecting `coexisting` pairs.
    - Triggers on non-coexisting same-zone pairs with overlap `>= 0.70` (or touching seamless pairs where shorter `<= 3` frames `tiny_adjacent`), `_overlap_text_equivalent()` (exact / stripped / NFD combining-mark stripped e.g. `え゙` vs `え` / `len >= 2` with `SequenceMatcher >= 0.85`), and `punctuation_rects_compatible()`. Keeps the longer/verified track.
11. **Legacy recovery-off path** (`refine_subtitle_tracks=False`):
    - In `_process_single_zone()`, runs only initial adjacent merge -> `finalize_text()` -> `_merge_short_punctuation_subtitles()` (**requires `gap_frames == 0`**, spatial compatibility, one side `<= 300 ms`) -> `_dedupe_overlapping_duplicate_subtitles()` (`>= 70%` overlap, `_overlap_text_equivalent`, spatial compatibility) -> `min_subtitle_duration_sec` filtering and second merge.

---

## 6. Stage 5: Source Revisit, `StrokeTemplate` Physical Signals, and Rule-Based Boundary Scan

### 6.1 Entry Modules and Core Functions
- `CLI/videocr/refinement_frames.py`: `matching_zones()`, `WindowFrames`.
- `CLI/videocr/stroke_template.py`: `build_template()`, `StrokeTemplate`, `StrokeResponse`, `distinct_strokes()`, `independent_levels()`.
- `CLI/videocr/temporal_refinement.py`: `_anchor()`, `_edge()`, `_observed_shifts()`, `_process_edges()`, `_scan()`, `_is_hard_cut_exterior_subplateau()`, `_review_partial_onset()`, `_resolve_pair()`, `_diagnose_blank()`, `_retry_switch()`, `_review_touching()`.
- `CLI/videocr/visibility.py`: `parse_visibility_config()`, `review_slow_fade_edges()`, `review_one_frame_boundaries()`, `build_track_profiles()`, `trim_zero_visibility_tail_plateau()`.

### 6.2 Source Frame Cache Strategy (`WindowFrames`)
1. **Large-frame scaling and coordinate mapping** (`matching_zones()`):
   - Scales oversized full-frame/large zones by `factor = min(1., 1920/w, 1920/h, sqrt(460_000 / (w*h)))` to keep analysis area within ~`460,000 px`; `_geometry()` and `_observed_shifts()` map DET boxes and shifts via `sx = target_w / ocr_w, sy = target_h / ocr_h`.
2. **Seek vs Sequential Decode and LRU Cache**:
   - `seekable` requires no `None` in `source_pts` and strictly increasing `a < b`.
   - `read(indices, zones)` iterates in ascending `index` order: on cache miss, calls `_seek(index)` when `index < self.current` or (`seekable` and `index > self.current + 96`); uses FFmpeg `seek(pts, backward=True)` if `seekable`, else reopens container and decodes sequentially to preserve exact display-order alignment on duplicate/missing PTS.
   - LRU cache cap is **`384 MB`** (`384 * 1024 * 1024` bytes), evicting least-recently-used `(zone, index)` RGB arrays via `OrderedDict`.

### 6.3 `StrokeTemplate` Construction, Calibration, and Per-Frame Signals
1. **Anchor selection `_anchor()`**:
   - Among recognized frames with `identity(frame.text) == identity(subtitle.text)` and boxes, prefers clear frames ~`165 ms` inside the edge (within nearest `+ 360 ms`): `score = conf - min(0.30, |dt - 165ms| / 1300)`.
   - Quality gates: Paddle requires `conf >= max(threshold, 0.87 if len<=2 else 0.90)` (else `conf >= threshold` with `>= 2` spatially consistent `independent` sources); Hayai requires `len(independent) >= 2` or a `passed` decision; single-character cues always require corroboration.
2. **Template construction `build_template()`**:
   - **Spatial filtering**: `_highpass()` computes signed directional differences between center pixels and 4-neighbor means at `radius = clamp(round(h/13), 1, 6)`, stacking `(dx+dy)*0.5` and `(dx-dy)*0.35` into 6 channels.
   - **Foreground & background**: collects seed pixels inside padded box with `energy >= max(18, quantile(0.66))` (at least 12); computes `background` median from `exterior` frames (dot-product ratio `< 0.27`, up to 3 frames), then `stable` median from `nearby` frames (`>= 0.55`).
   - **Horizontal blocks & control offsets**: divides each line into `parts = clamp(round(w / max(9, h*0.8)), 2, 40)` blocks (~0.5–1 char each), picks top 82% quantile energy pixels (8–104 per block) normalized as `weights`, and builds 4 offset control probes (left/right `max(2, int(0.32*h))`, above/below `radius + 1 + (y % 3)`) to reject background texture or unilateral motion.
   - **Clear (`clear_count`) & quiet (`background_count`) calibration**:
     - `raw_clear`: `nearby` frames with median `> 0.55*source_main` and 65% blocks `> 0.38*source_main`; median becomes `template.clear`.
     - `bg`: `exterior` frames with `median(main - 0.22*clear) < 0`; if `>= 4` samples monotonically increase `> 0.085` (fade tail contamination), trims to the quietest prefix (`<= min(level[:2]) + 0.045`, `>= 2` frames) for `background` and `noise = _mad(bg)` (if `len >= 5`, takes min with `1.35 * detrended_residual_mad`).
   - **Valid block filter & fallback**: `scale = clear - background`, keeps `valid = (scale > 0.26) & (noise < 0.22 * scale)`; returns `None` if `< 2` valid blocks or any line is uncovered. In `_process_edges()`, if `clear_count < 2` and reproduced frames (`level==2, support>=0.67, value>=0.23`) are `< 2` (with corroboration) or `< 3` (without), sets `template = None` (`'insufficient_reproduced_strokes'`).
3. **Per-frame response and level `StrokeTemplate.response()`**:
   - `blocks = (main - background) / max(0.25, clear - background)`; `value = median(blocks[valid])`; `control = max_ctrl_dir(median(|(neg - control_center)/scale|))`; `dynamic_noise = 4.0 * median(noise/scale)`.
   - Thresholds: `conservative = (nv < 3 or background_count < 2)`; `strong = max(0.10 if not conservative else 0.16, dynamic_noise, 0.45 * control)`; `weak = max(0.025 if not conservative else 0.055, 0.5 * dynamic_noise, 0.28 * control)`.
   - `support`: fraction of valid blocks `> max(weak, 2 * noise/scale)`; `spatial`: multi-line requires at least one supported block per line; `control_ok`: `value - 0.55 * control >= (0.025 if conservative else 0.012)`.
   - **Levels**:
     - `level = 2` (strong): `spatial and control_ok and value >= strong and support >= 0.50`
     - `level = 1` (weak): `spatial and control_ok and value >= weak and support >= 0.58 and (not conservative or value >= 0.025 + 0.85 * control)`
     - `level = 0` (invisible/background): otherwise.
   - Also outputs `block_p25`, `block_p75`, `block_iqr`, `block_std`, `block_min`. If `level < 2` and `observed_shifts` exist (`<= max(2, 0.19*h)`), tries `project_shifted()`, adopting only when reaching `level == 2` and `value >= max(0.22, orig + 0.13)`.

### 6.4 Rule-Layer Bidirectional `_scan()` and Window Expansion
1. **Initial search window**: `_edge()` starts with `INITIAL_MS = 450 ms` outward and `250 ms` inward; `near` adds up to 3 group sources within 165 ms (`±3, ±1, ±2`, up to 6 frames); `outer` samples up to 8 evenly spaced frames `> 165 ms` outside (short cues `< 12` frames also inspect `0, 2, 4` outside the opposite end).
2. **Far background recalibration** (`_process_edges()`): when uncontested and non-internal, if initial scan extends `> 140 ms` outward with `background_count < 4` or relative noise `> 0.035`, probes `{560, 700, 880, 1080, 1260, 1430, 1490} ms` outside `base` (bounded by `far_limit`) to rebuild and rescan.
3. **Chunked expansion**: if hitting window limit (`edge.uncertain == True`), expands outward in steps of up to `min(capacity, 20)` frames up to `LIMIT_MS = 1500 ms` (not crossing rival `anchor.source`).
4. **`_scan()` state machine** (stepping outward from `seed` with `direction = -1` or `+1`):
   - Validates `seed`: if `anchor.source` is `> 250 ms` from `base`, requires a `level==2` frame within `250 ms`, else stops (`'anchor_outside_local_window'`).
   - Per frame `i`:
     - `score is None` -> stop (`'missing_frame'`).
     - **Uncalibrated zero-bg plateau veto** (exterior, `background_count == 0`, `score.value < 0.78`, `previous > score.value + 0.06`): 4 consecutive frames `< 0.78` with `ptp < 0.02` -> stop (`'uncalibrated_background_plateau'`).
     - **Hard-cut exterior cliff protection `_is_hard_cut_exterior_subplateau()`** (exterior, `score.level >= 1`):
       - Detects cliff drop: `high_cliff` (`previous >= 0.85 and score.value <= 0.86 and drop >= 0.14`) or `mid_cliff` (`score.value < 0.78 and drop >= 0.12`);
       - Followed by `3..12` dead-flat frames (`>= 3` for `high_cliff`, `>= 4` for `mid_cliff`, `|r.value - base_val| <= 0.015`) immediately dropping to `level == 0` background -> stops (`'hard_cut_exterior_cliff'`), preventing static dark background textures from mimicking a fade plateau.
     - **`stationary_partial_support`** (`visual_only` / Hayai): `support < 0.65`, drop `> 0.08`, 4 consecutive frames `support < 0.65` with `ptp < 0.02` -> stop (`'stationary_partial_support'`).
     - **`level == 0`**: inside original span (`orig0 < i < orig1 - 1`), allows skipping 1 noisy frame if bracketed by `level==2, >=0.42`, `score.value >= 0.02`, and `dt <= 55 ms`; else stops (`'visible_strokes_then_background'`).
     - **`level == 1` weak budget**: measures elapsed PTS from `last_strong`; allows `budget = max(WEAK_MS, single_frame_dur)` (default `WEAK_MS = 78 ms`), else stops (`'weak_support_time_budget'`); stops on reversal `score.value > previous + 0.02` (`'weak_response_trend_reversed'`).
     - Reaching `lo` / `hi - 1` sets `uncertain = True`, `reason = 'video_or_window_limit'`.
5. **Partial onset check `_review_partial_onset()`** (`'H' in options`, not `preceding`, not `internal`, Hayai single-line): if starting edge has `<= 4` blocks, `support <= 0.7`, `block_min <= 0.01`, `_fine_onset()` splits into 4 vertical stripes and checks the 2nd-weakest stripe against two clear references, trimming up to `105 ms` when exterior `<= 0.006`, first frame `>= 0.012`, and next jump `>= +0.025` (`'synchronized_fine_strokes'`).

### 6.5 Adjacent Competition, Handover, and Coexistence (`_resolve_pair`, `_diagnose_blank`, `_retry_switch`, `_review_touching`)
1. **Two-track overlap competition `_resolve_pair()`**:
   - Missing template on one side truncates the templated side at the untemplated `original` boundary.
   - Different-text competition runs `_distinct_evidence()`: `distinct_strokes()` strips shared pixels with cosine `>= 0.57` (requiring `>= 16` unique pixels/block and `>= 32` total), builds a 2x2 linear response matrix requiring `xa > 0.15, yb > 0.15`, determinant `>= 0.20 * xa * yb`, and decay `xb <= 0.72*xa, ya <= 0.72*yb`. If distinct strokes cannot be isolated, hard-cuts at `b.original[0]` with `uncertain=True, reason='ambiguous_shared_strokes'`.
   - `_ordered_boundary()` combines primary votes `_vote()` and unmixed scores `min(x, dx - 0.055)` plus `±0.015` original-boundary prior via `O(N)` prefix sums to pick `[lo+i, lo+j)` (`A* -> blank* -> B*`).
   - **Crossfade allowance**: only if `distinct.crossfade_ok` (`bg_count >= 1`, `>= 2` unique blocks and `>= 25%` each, cross-talk `<= 0.68`) and `>= 2` consecutive frames satisfy `min(dx, dy) >= 0.21` and `min(x, y) >= 0.04` is overlap `a.end > b.start` kept (`'independent_crossfade'`), else `'adjacent_track_competition'`.
2. **One-frame gap and hard switches**:
   - `_diagnose_blank()` (active edit only for Hayai with `'P' in options`): assigns a 1-frame gap to the winner when unique stroke `here >= (0.04 if partial_at_edge else 0.055)`, margin over rival `> 0.03`, next inner frame rises `> 0.04`, no scene cut (`diff <= 42`), and `level == 2, support >= 0.80, dt <= 55 ms`.
   - `_retry_switch()` (`'T' in options` applies): when `ambiguous_shared_strokes`, `bg_count < 2`, or original `<= 2` frames (and both tracks `>= 10` frames), rebuilds two local templates at `±220 ms` and `±385 ms`; applies if both agree within `±2` frames.
   - `_review_touching()` (always runs by default): for exact zero-gap touching tracks (`a.end == b.start`) with text similarity `< 0.85`, uses `independent_levels()` across 3 frames on each side (`strength >= 30`, own stable `< 15%`, rival quiet `< 12%`) and shifts the seam `±1` frame when one side continues a `[0.075, 0.65]` weak tail from `[0.70, 1.25]` while the rival stays `<= 0.035` on both middle frames.

### 6.6 Secondary Visibility Review (`visibility.py`)
Runs when `vis_cfg.enabled and '0' not in options` and `not vis_cfg.bypass_only`:
1. **Stage 2A Slow-Fade Extension `review_slow_fade_edges()`**:
   - Triggers on free edges (`gap >= 4` frames), not `'synchronized_fine_strokes'`, stopped at `'weak_support_time_budget'` / `'video_or_window_limit'` / `'uncalibrated_background_plateau'`, or `uncertain`, or `bg_count < 3`.
   - Validates inner monotonic ramp (`>= 4` frames, `mono >= 0.80`, median step `[0.005, 0.11]`, median support `>= 0.70`, edge `< 0.45`).
   - Uses `adaptive_budget = clip(0.105 / slope_ms, 95, 360) ms`, scans outward in 24-frame chunks up to `2800 ms` (stopping at scene cut L1 diff `> 38.0` or 6 background frames without `_falling_quiet_tail`), recalibrates local `q_med_blk` and `q_mad`, and advances until below `max(0.018, 2.8*q_mad)`, positive block ratio `< 0.60`, slope reversal, or budget exhaustion (`'adaptive_slow_fade_recovered'`).
2. **Stage 2B One-Frame Boundary Review `review_one_frame_boundaries()`**:
   - **Pass 1 (free boundary `gap >= 3`)**: not handled by 2A and not a hard cut (3 inner monotonic frames, `v_in[0] < 0.45`, 2–5 quiet exterior frames `|q_med| <= 0.025`, frame L1 `<= 38.0`). Recovers 1 frame via **Path A** (`v_out >= max(0.018, 3.8*q_mad)`, `sup_out >= 0.70` or `0.99` if `<= 2` blocks, linear extrapolation error `<= max(0.045, 0.45*med_step)`) or **Path B** (synchronized full-line motion-resistant path `v_out >= 0.030, sync_out >= 0.75, gt0_out >= 0.85, med_step >= 0.050`) (`'visibility_one_frame_recovered'`).
   - **Pass 2 (narrow 1–2 frame contested gap `1 <= gap <= 2`)**: different text, both `bg_count >= 2`, single-side support `level >= 1, support >= 0.85` (Paddle `>= 0.90`), no scene cut, `_distinct_evidence()` has `own_f >= 0.030, rival_f <= 0.012, own_f - rival_f >= 0.032` with strict inward increase; pushes 1 frame ONLY when **exactly one side** qualifies (never collapses a genuine 2-frame gap in one shot) (`'visibility_contested_gap_recovered'`).
3. **Stage 6 Hook Placement**: runs immediately after 2B and before `build_track_profiles()` (`temporal_refinement.py:3184–3203`).
4. **Zero-Visibility Tail Plateau Trim `trim_zero_visibility_tail_plateau()`**:
   - After `build_track_profiles()`, for `adjacent_track_competition` or `0 <= gap < 4` closing edges, trims `1..4` trailing frames with calibrated visibility `<= 1e-4` and flat raw response (`step <= 0.008`) preceded by `visibility >= 0.04` (`reason='zero_visibility_plateau_trimmed'`).

---

## 7. Stage 6: Variable-Length 1D-CNN Boundary Refinement and Alpha Prediction

### 7.1 Entry Modules and Core Functions
- `CLI/videocr/ml_boundary.py`: `MLBoundaryRefiner`, `NumpyDilatedTCN`, `OnnxDilatedTCN`, `decode_optimal_step()`, `compute_shift_llr()`, `compute_endpoint_risk()`, `_check_physical_shift_guardrail()`, `_joint_overlap_split()`, `resolve_default_boundary_model_path()`.
- `CLI/videocr/visibility.py`: `extract_endpoint_sequence()`, `compute_frame_motion_mae()`.

### 7.2 `off` / `shadow` / `active` Mode Isolation and Consistency Guarantees
- **`off` mode**: `MLBoundaryRefiner` is not instantiated (or returns `[]`), zero compute/decode overhead.
- **`shadow` mode**: runs full feature extraction, TCN inference, decoding, and risk evaluation, emitting `ml_endpoints.jsonl` and `run_summary.ml_boundary`; **strictly skips `if self.mode == 'active'`**, never mutating `track.start/end` or attaching `track.ml_endpoint_records` / `track.ml_alpha_opening` / `track.ml_alpha_closing`. Thus `_assess_track_review_risk()`, `estimate_track_fades()`, and exported subtitles remain **byte-identical** to `off`.
- **`active` mode**: applies single-track boundary shifts, `non_positive_duration_fallback`, non-aggression overlap splitting, and physical guardrails, writing adjusted intervals plus `ml_alpha_opening/closing` and `ml_endpoint_records` back to `Track`.

### 7.3 Dynamic Millisecond Windowing and 22+10 Physical Feature Assembly (`extract_endpoint_sequence()`)
1. **Variable-length windowing**:
   - Sets `pivot` to the rule-layer boundary (`track.start` or `track.end - 1`).
   - **Exterior length `out_len`**: searches outward `W_out = 1000.0 ms`, clamped to `[12, 96]` frames (bounded by available video frames while keeping `min_out_frames=12` padding semantics).
   - **Interior length `in_len`**: searches inward `W_in = 2000.0 ms`, clamped to `[24, 160]` frames.
   - **Adaptive extension**: while total length `< MAX_SEQ_LEN = 256`, extends in 16-frame steps (with 64-frame prefetch in reverse-order closing reads to eliminate FFmpeg backward seeks) inward until 5 consecutive stable frames (`support >= 0.65` and `min >= 0.88`, or flat `min >= 0.75, ptp <= 0.08`), and outward until 5 consecutive quiet background frames (`|value| <= 0.08, support < 0.45`).
   - **Mirrored orientation**: always ordered `[outer 0..pivot-1 -> pivot -> inner pivot+1..L-1]` (ascending frame index for opening, descending for closing); out-of-range positions are padded with `-1` and `valid_mask = 0`.
2. **22 Per-Frame Channels `X_seq` (`SEQ_CHANNEL_NAMES`)**:
   - `[0] valid_mask`, `[1] rel_time_s` (positive inward, negative outward, clamped `[-5, 5]`), `[2] log_dt_ms = log1p(|dt| / 33.333)`, `[3] in_orig_ocr`.
   - Template physical signals: `[4] raw_response`, `[5] calibrated_vis = (value - bg_base) / max(0.35, q80_inner - bg_base)`, `[6] control_response`, `[7] snr_margin = (value - 0.55*control) / max(noise, 0.01)`, `[8] block_support`, `[9] pos_block_frac` (`blocks > 0` fraction), `[10..13] block_p25, block_p75, block_iqr, block_std`.
   - ROI & background motion (`compute_frame_motion_mae()` uses in-place `uint8` `max-min` and algebraic complement `sum_bg = sum_whole - sum_roi`): `[14] roi_mae_prev`, `[15] roi_mae_next`, `[16] bg_mae_prev`, `[17] roi_bg_mae_ratio = roi_mae_prev / (bg_mae_prev + 0.004)`.
   - Rival features: `[18] rival_raw_resp`, `[19] rival_support`, `[20] rival_in_orig`, `[21] rival_exists_mask`.
3. **10 Static Metadata Channels `X_meta` (`META_FIELD_NAMES`)**:
   - `is_opening`, `log1p(valid_block_count)`, `log1p(background_count)`, `log1p(clear_count)`, `log1p(scale_median)`, `clip(noise_median, 0, 2)`, `min(line_count, 3)/3`, `log1p(orig_dur_ms/1000)`, `log1p(neighbor_gap_ms/1000)`, `rival_spatial_iou`.
   - Reuses zone-scoped read-only `shared_resp_cache` (evicting tracks prior to `idx - 2`) and `zone_diff_cache`.

### 7.4 `boundary_tcn_v1.npz` Inference, Decoding, and Guardrails
1. **Model architecture and weight specs** (`NumpyDilatedTCN` + `models/boundary_tcn_v1.npz`):
   - Channels `C = 64`; input projection `Conv1d(22 -> 64, k=1) + GELU`; FiLM conditioning `Linear(10 -> 64) + GELU + Linear(64 -> 128) -> (gamma, beta)`.
   - 5 residual blocks with `dilations = [1, 2, 4, 8, 16]`, kernel `k = 5`: `DepthwiseConv1d(64, k=5, dilation=d) -> PointwiseConv1d(64 -> 64) -> LayerNorm(eps=1e-5) -> FiLM((1+gamma)*y + beta) -> GELU -> residual + valid_mask`.
   - Dual Sigmoid heads: `head_vis` -> `p_vis [L]`; `head_alpha` -> `alpha_hat [L]`; calibrated risk temperature `temperature = 1.2867` stored in `.npz`. Supports `.npz` (pure NumPy float32) and `.onnx` (single-thread CPU ONNX Runtime).
2. **Head 1 Optimal Active-Segment Decoding `decode_optimal_step()`**:
   - Uses `O(L)` **Kadane's algorithm** to maximize masked log-odds sum `sum(m_t * log((p_t + eps)/(1 - p_t + eps)))` over `[b, e)` (`b >= 1`); falls back to monotone prefix/suffix max score if no positive log-odds segment exists.
3. **Bayesian Gate, Risk Score, and Per-Endpoint Veto Chain** (`MLBoundaryRefiner.refine_zone()`):
   - `ml_shift_llr = compute_shift_llr(p_vis, valid_mask, pred_idx, pivot)`: net masked log-odds gain (nats) across `[pred, pivot)` or `[pivot, pred)`.
   - `ml_risk_score = compute_endpoint_risk()`: combines `0.50 * local_±2_entropy + 0.25 * (1 - exp(-|shift|/8)) + 0.25 * non_monotone_penalty`, temperature-scaled (`T = 1.2867`).
   - **Cascading fallback gates (any match reverts `ml_boundary` and sets `fallback_reason`)**:
     1. `valid_count < 8` (`min_valid_frames`) -> `'insufficient_valid_frames'`
     2. `pred_frame` out of bounds -> `'invalid_predicted_frame'`
     3. `ml_risk_score >= 0.92` (`max_fallback_risk`) -> `'high_risk_fallback'`
     4. `pred_frame != rule_boundary and ml_shift_llr < 3.0` (`min_shift_llr`) -> `'below_llr_threshold'`
     5. `pred_frame != rule_boundary and pred_idx < pivot and edge.reason == 'hard_cut_exterior_cliff'` -> **`'hard_cut_cliff_expand_veto'`** (forbids expanding onto hard-cut exterior cliff pseudo-plateaus)
     6. `_check_physical_shift_guardrail()`:
        - **Inward shrink (`pred_idx > pivot`)**: if removed frames have median `cal_vis >= 0.65`, `raw_response >= 0.65`, `block_support >= 0.70`, and rival `< 0.50` -> **`'strong_stroke_shrink_veto'`**.
        - **Outward expand (`pred_idx < pivot`)**: if expanded frames have `raw_response` P75 `< 0.04` and `block_support` median `< 0.25` -> **`'blank_stroke_expand_veto'`**; if `calibrated_vis` P75 `< 0.03` and `raw_response` P75 `< 0.85` -> **`'flat_background_expand_veto'`**.
4. **Single-Track Guard and Joint Overlap Splitting** (`active` mode only):
   - Non-positive duration fallback: if `cand_e - cand_s < 1`, reverts the track to `proposals[idx]['orig']`, recording `'non_positive_duration_fallback'` back into `records`, `track.ml_endpoint_records`, and `ml_endpoints.jsonl`.
   - Joint overlap split `_joint_overlap_split()`: for non-`coexisting` adjacent proposals with `le > rs`, searches `[lo_cut, hi_cut]` maximizing `log(pl) + log(1-pr)` prefix + `log(pr) + log(1-pl)` suffix, with probabilities clamped to `[0.02, 0.98]` (`eps=0.02` preventing saturated tail noise dominance).
   - **Non-aggression guard**: if rule boundaries did not overlap (`orig_le <= orig_rs`) and one side did not retreat (e.g. `rs <= orig_rs`), caps the neighbor's expansion at the other's rule boundary (`hi_cut = min(hi_cut, orig_rs)` / `lo_cut = max(lo_cut, orig_le)`); if `lo_cut > hi_cut`, reverts both tracks to rule boundaries and logs `'joint_overlap_revert_fallback'`.

---

## 8. Stage 7: Review Risk Radar, Fade Estimation, and Subtitle Export

### 8.1 Entry Modules and Core Functions
- `CLI/videocr/temporal_refinement.py`: `_assess_track_review_risk()`.
- `CLI/videocr/fade_estimation.py`: `FadeEstimate`, `estimate_track_fades()`, `_estimate_side_from_alpha()`, `_extract_alpha_control_points()`, `_estimate_side_from_profile()`, `estimate_fade()`.
- `CLI/videocr/ass_export.py`: `format_review_effect()`, `_frame_safe_cs()`, `_aligned_fade_in_start_cs()`, `_build_animation_tags()`, `render_ass()`.
- `CLI/videocr/video.py`: `Video.get_subtitles()`, `_merge_dual_zone_subtitles()`, `_get_subtitle_ms_times()`.

### 8.2 Review Risk Radar `_assess_track_review_risk()` and ASS `Effect` Hints
1. **Short residual fragment signal**: `(frame_span <= 2 or duration_ms <= 85.0)` and (`not verified` or missing template/stroke evidence on either end or `background_count == 0`) -> `'short_residual_fragment'` (`+1.0`).
2. **Rule-layer endpoint signals** (`open:` / `close:` per side; partially suppressed if `active` ML provides `ml_confident_fix` (applied, `risk < 0.35`, `llr >= 5.0`) or `ml_confirmed_rule` (unmoved, `div <= 1`, `risk < 0.45`)):
   - `R1` (`+1.0`): reached search window limit (`uncertain` or `video_or_window_limit`) away from the clip's outer 2 frames.
   - `R2` (`+0.90`): `stationary_partial_support` or `uncalibrated_background_plateau` with shift `>= 5` frames (when rejected frame is non-bg, or shift `>= 10`).
   - `R3` (`+0.85`): non-hard-cut-cliff boundary shifting `>= 22` frames, or `>= 10` frames with `bg_cnt <= 2`, window limit, or `max_vis_risk >= 0.65`.
   - `R4` (`+0.80`): `bg_cnt == 0` stopping at `ambiguous_shared_strokes` / `adjacent_track_competition` / `uncalibrated_background_plateau`.
   - `R5`: rule `visibility_profile` risk `>= 0.85` -> `visibility_high_risk` (`+0.80`), `>= 0.72` -> `visibility_moderate_risk` (`+0.45`).
3. **Active-ML signals** (only when `track.ml_endpoint_records` is attached in `active` mode, keeping `shadow == off` exact):
   - `M1` (`+0.85`): guardrail veto with `|ml_raw - final| >= 3` (referencing `ml_boundary.ML_GUARDRAIL_VETO_REASONS`: `('strong_stroke_shrink_veto', 'blank_stroke_expand_veto', 'flat_background_expand_veto', 'hard_cut_cliff_expand_veto', 'high_risk_fallback', 'non_positive_duration_fallback', 'joint_overlap_revert_fallback')`).
   - `M2` (`+0.80`): `fallback == 'below_llr_threshold'`, ML vs rule divergence `>= 4` frames, and `1.2 <= llr < 3.0` (`ml_llr_blocked_divergence`).
   - `M3`: `ml_risk_score >= 0.78` with divergence `>= 2` or rule shift `>= 3` or `bg_cnt < 2` -> `ml_high_risk` (`+0.80`); `>= 0.65` with divergence `>= 2` -> `ml_moderate_risk` (`+0.45`).
   - `M4` (`+0.80`): applied ML shift `>= 6` frames with `risk >= 0.45` or `bg_cnt < 2` (`ml_large_shift_uncertain`).
4. **Score threshold and ASS `Effect` output**:
   - `review_flag = (score >= 0.80)`.
   - Only when `ass_review_hints=True and subtitle_format=='ass' and refine_subtitle_tracks`, `format_review_effect()` writes into ASS `Effect`: `'short_residual_fragment'` -> `'待复核(短残句)'`; both `open:` and `close:` -> `'待复核(入场+出场)'`; only `open:` -> `'待复核(入场)'`; only `close:` -> `'待复核(出场)'`; fallback -> `'建议复核时间轴'`. Left empty `''` when disabled.

### 8.3 Fade Estimation `fade_estimation.py`
Runs only when `restore_fade_animation=True`, preferring ML `alpha_hat` and falling back to rule-based `TrackVisibilityProfile` if `'unknown'`:
1. **ML `alpha_hat` path `_estimate_side_from_alpha()`** (requires non-clip outer edge, length `>= 3`, `a_out <= max(0.10, a_edge + 0.04)`):
   - **Hard cut**: `a_edge >= 0.90 and a_out <= 0.08` -> `status='hard_cut', kind='hard_cut', duration_ms=0.0`.
   - **Stable plateau search** (up to 160 frames): first `alpha >= 0.96` or (`>= 0.92` with step diff `<= 0.015`), or peak plateau (`peak >= 0.45`, rise `>= 0.16`, reaching `peak - 0.025` flat). Requires `span >= 0.14`, no single drop `> 0.08`, total pullback `<= 0.25*span`.
   - **Single-frame fade** (`stable_idx == 1`) -> `kind='single_frame'`.
   - **Linear vs nonlinear control points `_extract_alpha_control_points()`**: for `>= 4`-frame ramps, measures max chord deviation; if `> 0.07`, extracts up to **2** piecewise control points `(pts_ms, alpha)` (2nd added when `>= 6` frames and deviation `> 0.07 * 0.85`) as `kind='nonlinear'`; otherwise `kind='slow_linear'` (`>= 550 ms`) or `'linear'`.
2. **Rule profile path `_estimate_side_from_profile()`**:
   - Uses `analyze_discrete_trend()` (Theil-Sen robust slope + `ease_in`/`ease_out`/`smoothstep` fitting), requiring `edge_fv.reliability >= 0.42` and `out_fv.visibility <= max(0.08, edge_fv.vis + 0.03)`.
   - Classifies `hard_cut` (`trend=='hard_cut', vis>=0.84, out<=0.08`), `single_frame` (`0.04<=edge<=0.78, next>=0.84, rel>=0.55`), and multi-frame `linear`/`slow_linear`/`nonlinear`/`crossfade` (`trend.reliability >= 0.55, span >= 0.16`).
3. **Plateau-less single-peak short cue fallback** (`estimate_track_fades()`): when both ends are `'unknown'`, length `>= 5` frames, and a clear interior peak (`>= 0.65`, `support >= 0.80`, both ends `<= 0.65*peak`, monotone sides) exists, generates `kind='no_plateau'` ramps.

### 8.4 SRT/ASS Export and Dual-Zone Merging
1. **Dual-zone merging** (`Video._generate_subtitles()`):
   - When `subtitle_format == 'ass'`, either zone has internal overlap, or alignments differ, keeps independent events sorted by `index_start` (ASS computes `\pos(x,y)` when alignments are shared to avoid overlap).
   - Otherwise (SRT with identical alignment and no same-zone overlap), `_merge_dual_zone_subtitles()` slices by union intervals, joins simultaneous lines with `\n`, and filters by `min_subtitle_duration_sec`.
2. **SRT export**: uses `_get_subtitle_ms_times()` (`visible_start/end` if present, else `frame_timestamps` minus `start_time_offset_ms`) formatted via `get_srt_timestamp_from_ms()` (`HH:MM:SS,mmm`).
3. **ASS quantization and animation branches** (`ass_export.py`):
   - **Frame-safe centiseconds `_frame_safe_cs()`**: `cs = max(0, math.floor((ms + 1e-4) / 10.0))`; when `time_base` is known and FFmpeg `int(pts * tick * 1000)` risks truncating below `cs * 10`, steps back to `cs - 1` if safe relative to `previous_ms`; enforces `base_end >= base_start + 1`.
   - **Unified fade-in start `_aligned_fade_in_start_cs()`**: for multi-frame fade-ins with known `prev_frame_ms`, extrapolates `t_zero` inside `(prev_frame_ms, start_ms]` and `>= prev_end_cs`, aligning Start centiseconds across animation branches while preserving hard cuts, 1-frame fades, and touching cuts.
   - **Three-way animation tag `_build_animation_tags()`**:
     - **Branch 1 (`\fad(t_in, t_out)`)**: all active transitions are multi-frame `linear`/`slow_linear` (`frame_count >= 2`) with reference frames, no encroachment, and libass edge-opacity error `<= 0.12` (in) / `<= 0.14` (out) with ratio `>= 0.55`.
     - **Branch 2 (piecewise `\alpha + \t`)**: either active transition is `nonlinear` with `control_points` or `midpoint`, emitting `\alpha&H..&` + 2–3 `\t(t_a,t_b,\alpha&H..&)` segments.
     - **Branch 3 (`\fade(a1, 0, a3, t1, t2, t3, t4)`)**: fallback preserving nonzero edge opacity (`max(8, _alpha_byte)`, max 245) and exact cut boundaries.

---

## 9. Stage 8: Diagnostic Logging and Offline Replay

### 9.1 Entry Modules and Core Functions
- `CLI/videocr/diagnostics.py`: `resolve_log_level()`, `DiagnosticLogger`, `inspect_managed_run()`, `cleanup_managed_runs()`, `_safe_rmtree_no_reparse()`.
- `CLI/videocr/log_query.py`: `list_runs()`, `query_run()`, `load_run_for_replay()`, `replay_run()`.

### 9.2 Log Levels, Directory Isolation, and Output Artifacts
- **Managed root**: `<log_root>/managed_runs/run_<YYYYMMDDTHHMMSS>_<hex8>/`. Protected by `.videocr_run.json` (`managed_by='videocr_diagnostics'`, `pid`, `process_create_time`), exclusive OS file lock `active.lock`, and symlink/junction checks; retains the latest **`3`** (`DEFAULT_RETENTION_COUNT`) finished managed runs on `finalize()`, degrading safely (`degraded=True`) on I/O errors.

| Artifact | `off` | `basic` | `enhanced` | `--refinement_debug` | Stage & Key Fields |
|---|---|---|---|---|---|
| `.videocr_run.json` / `active.lock` | — | ✓ | ✓ | — | Init / finalize; run ownership manifest & OS lock |
| `run_summary.json` | — | ✓ | ✓ | — | Stages 0/1/2/3/5/7 summary: env, GPU, video props, models, `effective_config`, `ml_boundary`, `counts`, `performance`, `export` |
| `events.jsonl` | — | ✓ | ✓ | — | Stage milestones (`ocr_failed`, `hayai_decisions_summary`, `rescue_completed`, etc.) |
| `subtitles.jsonl` | — | ✓ | ✓ | — | Stages 4/7: `cue_initial`, `split_event`, `merge_decision`, `deleted_event`, `track_lifecycle`, `dual_zone_segment`, `exported_subtitle` |
| `refinement_candidates.jsonl` | — | ✓ (key frames) | ✓ (full window) | — | Stage 5: `anchor_rejected`, `edge_decision`, `pair_competition`, `seam_decision`, `candidate_frame` (`accepted` / `accepted_then_overridden` / `rejected` / `computed_unused` / `uncomputed`) |
| `ml_endpoints.jsonl` | — | No curve (if ML on) | ✓ (with `ml_alpha_curve`) | — | Stage 6 (lazy open): `rule_boundary`, `ml_raw_boundary`, `ml_boundary`, `ml_shift_llr`, `ml_risk_score`, `fallback_reason`, `applied`, review fields |
| `observations.jsonl` | — | — | ✓ | — | Stages 1/2/3: `frame` (gate score/skip reason), `detection`, `ssim_group`, `recognition` (incl. `hayai_lines`) |
| `replay_state.json` | — | — | ✓ | — | End of Stage 3: serialized geometry, PTS, groups, and raw OCR outputs for offline replay |
| `detection_input/`, `detection_output/`, `recognition_input/` | — | — | ✓ | — | Stages 2/3; Hayai skips `recognition_input` JPGs and writes `hayai_lines/` PNGs + `decisions.jsonl` |
| `recognition_output/` | — | — | ✓ (PaddleOCR) | — | Stage 3 (PaddleOCR only; also written to a temp dir when logs are off but `--refinement_debug` is set) |
| Custom JSONL path | — | — | — | ✓ (standalone) | End of Stage 5 `_write_debug()`: `run`/`frame`/`recognition`/`track`/`visibility`/`boundary`/`response` |

### 9.3 Offline Replay (`log_query.py`)
- **Entry point**: resumes at **end of Stage 3 / start of Stage 4**.
- **Reused state** (from `enhanced` `replay_state.json` + `run_summary.json`): `validated_zones`, `frame_timestamps`, `source_pts`, `display_origin`, `time_base`, `terminal_ms`, `range_end_ms`, `empty_frames_meta`, `surviving_frames_meta`, `recognition_meta`, `ocr_outputs`; `load_run_for_replay()` and `replay_run()` also restore `boundary_model`, `boundary_model_path`, and `ass_review_hints` from `effective_config` (defaulting to `'off'` and `False` for older logs, with explicit overrides supported in `replay_run()`), reconstructing `Video`, `PipelineObservations`, and `pred_frames_zone1/2`.
- **Skipped stages**: skips Stages 1, 2, and 3 (initial decode, DET, grouping, line cropping, OCR, and Hayai `decide()`). **Note**: when boundary recovery is enabled, Stages 5/6 still read the source video (`video_path` or `--video`) via `WindowFrames`; `basic` logs cannot be replayed because `replay_state.json` is not saved.

---

## 10. Source vs. Legacy Documentation Audit Notes

The following version-evolution discrepancies were identified when auditing the source against earlier documentation (`docs/zh/cli.md`, `docs/zh/diagnostic-logging.md`, `ROADMAP.md`, etc.) and have been synchronized across the current docs:
1. **SSIM default & tight-box SSIM parameterization**: earlier `cli.md` / `zh/cli.md` listed `--ssim_threshold` as `94` and omitted `--tight_ssim_threshold`; current source (`CLI/videocr/frame_change.py`, `CLI/videocr_cli.py`) defaults `DEFAULT_SSIM_THRESHOLD = 90` and exposes Step 2b tight-box SSIM as `--tight_ssim_threshold` (default `80`, previously hardcoded `85`).
2. **ML boundary model & review hints**: `cli.md` / `zh/cli.md` now document `--boundary_model` (`off|shadow|active`, CLI auto-defaults to `active` when recovery is on and bundled weights exist), `--boundary_model_path`, `--ass_review_hints`, and GUI controls `--use_ml_boundary` / `--ass_review_hints`.
3. **GUI log default & `ml_endpoints.jsonl`**: earlier `diagnostic-logging.md` stated fresh GUI settings enable Enhanced mode; in current `VideOCR.py`, `get_default_settings()` defaults `--save_ocr_logs` to `False` (only migrating older INIs lacking both `--save_ocr_logs` and `--save_ocr_images` defaults to `True`), and `ml_endpoints.jsonl` + `run_summary.ml_boundary` have been added to the log inventory.
4. **ASS Effect label granularity**: `ROADMAP.md` (line 244) summarized the Effect text as `建议复核时间轴`, whereas `ass_export.py` `format_review_effect()` outputs `待复核(短残句)`, `待复核(入场+出场)`, `待复核(入场)`, `待复核(出场)`, and falls back to `建议复核时间轴` for other reasons.
5. **Frame cache cap**: `WindowFrames` LRU limit increased from `48 MB` -> `256 MB` -> `384 MB` in current source.

---

## Appendix: Scenario Mechanism Quick-Reference Matrix

### A. Hard Cut Scenarios

| Scenario | Trigger | Key Functions | Core Logic & Thresholds | Outcome / Fallback |
|---|---|---|---|---|
| **1. Static-bg 1-frame hard cut at start** | Frame 0 already shows clear subtitle or abrupt onset | `process_ssim_group()`, `pick_best()`, `StrokeTemplate.response()`, `_scan()`, `_estimate_side_from_alpha/profile()` | If batch `>= 2` frames, `pick_best()` skips frame 0; `build_template()` uses exterior `background_count`; `_scan()` stops on `level == 0` (`'visible_strokes_then_background'`) | Locked on exact first frame; ML `a_edge >= 0.90, a_out <= 0.08` -> `hard_cut`; at clip frame 0 with no exterior, `fade_in` stays `'unknown'` |
| **2. Standard hard cut** | Clean background followed immediately by full-opacity text | `_scan()`, `review_one_frame_boundaries()`, `_estimate_side_from_alpha/profile()` | 2B pre-check `r_in0 >= 0.48` skips as `'not_fade_slope'`; `fade_estimation` detects `a_edge >= 0.90` (`vis >= 0.84`) and exterior `<= 0.08` | `FadeEstimate(status='hard_cut', duration_ms=0.0)`; `ass_export.py` emits no `\fad`/`\fade` |
| **3. Late OCR on a true hard cut** | DET/gate misses 1–N frames right after cut-in | `_scan()`, `_is_hard_cut_exterior_subplateau()`, `MLBoundaryRefiner.refine_zone()` | Exterior pixels form full/strong plateau (`level == 2`), not a low cliff; `_scan()` tracks back to `level == 0`; ML applies expansion if `LLR >= 3.0` and non-blank/non-flat | Recovers all missed pre-OCR frames; expands window up to `1500 ms` if beyond `450 ms` |
| **4. Exterior static-texture cliff** | 3–12 frames of dark static texture/ghosting outside a hard cut before dropping to clean bg | `_is_hard_cut_exterior_subplateau()`, `MLBoundaryRefiner.refine_zone()`, `_assess_track_review_risk()` | Rule layer detects drop (`prev >= 0.85 & val <= 0.86 & drop >= 0.14` for `>=3` frames, or `val < 0.78 & drop >= 0.12` for `>=4` frames), flat `|Δ| <= 0.015`, then `level == 0` -> `'hard_cut_exterior_cliff'`; ML vetoes `'hard_cut_cliff_expand_veto'` | Stops cleanly at true hard-cut frame; ML cannot cross cliff; R3 exempts from false large-shift risk |

### B. Fade Scenarios

| Scenario | Trigger | Key Functions | Core Logic & Thresholds | Outcome / Fallback |
|---|---|---|---|---|
| **5. Regular linear fade** | Smooth ~100–500 ms monotone ramp at ends | `_scan()`, `review_one_frame_boundaries()`, `_estimate_side_from_alpha/profile()`, `_build_animation_tags()` | Weak `level == 1` allowed up to `78 ms`; 2B recovers faintest frame via Path A (`v_out >= max(0.018, 3.8*q_mad)`) or Path B; `ass_export` Branch 1 checks libass error `<= 0.12 / 0.14` | Emits zero-origin-aligned `\fad(t_in, t_out)` or falls back to Branch 3 `\fade(...)` |
| **6. Ultra-fast 1–2 frame fade** | Only 1 semi-transparent transition frame before plateau, or 2-frame fade | `_scan()`, `review_one_frame_boundaries()`, `_estimate_side_from_alpha()`, `ass_export.py` | 1-frame fade sets `trend.kind == 'single_frame'` or ML `stable_idx == 1`; Branch 1 rejects `frame_count < 2`; `_aligned_fade_in_start_cs()` keeps exact start frame | Uses Branch 3 `\fade(a1, 0, a3, t1, t2, t3, t4)` preserving nonzero edge alpha and cut safety |
| **7. Very slow fade (60fps long ramp)** | Fade exceeds `78 ms` budget (500–2800 ms) or outer samples are ramp-contaminated | `build_template()`, `_process_edges()`, `review_slow_fade_edges()`, `extract_endpoint_sequence()` | `build_template` trims contaminated prefix; `far_recalibration` probes `{560..1490} ms`; 2A computes `adaptive_budget` (`95..360 ms`) up to `2800 ms`; ML extends up to `256` frames | Recovers full slow fade as `'slow_linear'`; R1/R3 flags if hitting search limits |
| **8. Nonlinear ease-in / ease-out** | Opacity curve deviates clearly from linear | `analyze_discrete_trend()`, `_extract_alpha_control_points()`, `_build_animation_tags()` | Rule: `trans_frames >= 4`, midpoint dev `>= 0.11`, nonlinear RMSE `<= 0.085` and `< 0.65 * lin_rmse`; ML: chord deviation `> 0.07` extracts 1–2 control points | `ass_export` Branch 2 emits `\alpha&H..&` + 2–3 `\t(t_a, t_b, \alpha&H..&)` segments |
| **9. Scene cut during fade** | Background cuts while subtitle is still fading | `_scan()`, `review_slow_fade_edges()`, `review_one_frame_boundaries()`, `_diagnose_blank()` | `_frame_l1_diff(im, prev_im) > 38.0` (`> 42` in `_diagnose_blank`) triggers `'scene_cut_veto'`; `_scan()` halts on control spike or `level == 0` | Truncated at scene cut; animation falls back to `'unknown'` if plateau/exterior is invalidated |

### C. Neighbor and Transition Scenarios

| Scenario | Trigger | Key Functions | Core Logic & Thresholds | Outcome / Fallback |
|---|---|---|---|---|
| **10. Zero-gap seamless handover** | Cue A vanishes as Cue B immediately appears | `_resolve_pair()`, `_review_touching()`, `_joint_overlap_split()` | `_resolve_pair` finds optimal single split via `_ordered_boundary`; `_review_touching` uses high-contrast unique strokes (`[0.075, 0.65]` vs `<= 0.035`) for `±1` frame adjustment; ML splits with `eps=0.02` | Clean `A.end == B.start` handover; `ass_export` enforces `min_safe_cs >= prev_end_cs` |
| **11. Narrow 1–3 frame genuine blank** | Real text-free gap between Cue A and Cue B | `_resolve_pair()`, `_diagnose_blank()`, `review_one_frame_boundaries()` Pass 2, `MLBoundaryRefiner` | `_ordered_boundary` models `A*, blank*, B*`; 2B Pass 2 checks 1–2 frame gaps and never collapses a 2-frame gap in one pass; ML non-aggression guard blocks crossing rival rule boundary | Preserves real pause; only recovers 1 frame on unambiguous one-sided fade evidence |
| **12. Crossfade** | Cue B fades in while Cue A is still fading out | `_distinct_evidence()`, `_resolve_pair()`, `ml_boundary.py` | Only allowed (`'independent_crossfade'`) when `distinct.crossfade_ok` (`bg>=1`, `>=25%` unique blocks, cross-talk `<= 0.68`) and `>= 2` frames have `min(dx, dy) >= 0.21, min(x, y) >= 0.04` | Keeps true `A.end > B.start` overlap when distinct strokes prove coexistence; otherwise splits |
| **13. True two-line coexistence** | Two distinct lines in the same zone at different positions | `_bridge_anomalous_fragments()`, `refine_tracks()`, `_dedupe_overlapping_duplicate_tracks()`, `MLBoundaryRefiner` | Non-overlapping intermediate/coexisting tracks that are `verified` or have `_has_independent_text_evidence` (`>=2` `level==2` frames) join `coexisting` and skip competition/dedupe/ML split | Preserves concurrent overlap in time (dual zones are still recommended for independent long lines) |
| **14. Shared prefix / stroke interference** | Highly similar lines sharing many characters | `partition_candidates()`, `_reconcile_tentative_splits()`, `distinct_strokes()`, `_resolve_pair()`, `_retry_switch()` | `distinct_strokes()` removes shared pixels (`cos >= 0.57`); if insufficient unique pixels (`<16`/block or `<32` total) or det `< 0.20*xa*yb`, cuts at `b.original[0]` (`'ambiguous_shared_strokes'`); `'T'` retries at `±220/±385 ms` | Separates shared prefixes reliably; conservatively falls back and flags R4 `zero_bg_contested` if ambiguous |

### D. OCR Jitter and Artifacts

| Scenario | Trigger | Key Functions | Core Logic & Thresholds | Outcome / Fallback |
|---|---|---|---|---|
| **15. Short punctuation split** | Edge punctuation missed/varied during fade (`・鈴瑚?` vs `...鈴瑚?`), similarity `< 80%` | `utils.punctuation_stripped_body()`, `_coalesce_short_punctuation_tracks()` / `_merge_short_punctuation_subtitles()`, `_select_merged_punctuation_text()` | Stripped alphanumeric/kana/kanji body matches; effective non-overlapping duration `<= 300.0 ms` on one side; continuous (`left.end >= right.start`, or `gap_frames == 0` when recovery off); `punctuation_rects_compatible`; stroke continuity & no clear hard-cut punctuation switch (`< 0.68`) | Merged into one cue choosing best observed punctuated text without inventing text; protected from `_vote_covered_text` revert |
| **16. Small/large kana jitter** | `>= 4`-char Japanese line splits due to small-kana confusion (`っ`/`つ`, `ゃ`/`や`) | `_visual_identity()`, `_visual_key_folded()`, `_coalesce_tracks()`, `_merge_variants()` | Folds `ぁぃぅぇぉっゃゅょゎヵヶ` to large kana ONLY when stripped length `>= 4` (protecting `<4`-char cues); `'V'` also checks `_local_stability()` pixel similarity `>= 0.80` | `>= 4`-char splits merge automatically in `_coalesce_tracks` while short cues stay protected |
| **17. Fade-in shrink box mismatch** | Partial crop at fade edge shrinks DET box outside `_looks_alike()` width ratio `[0.72, 1.38]` | `_same_line_fade_box_overlap()`, `_merge_track_pair(..., prefer_wider_opening=True)` | Exact `_visual_key_folded` match, mutual bridging, high overlap (`>=70%` or `<=3f` fragment `>=50% & >=2f`), relaxed vertical/horizontal overlap (`>=0.35 / >=0.45`), prefers `>= 1.25x` wider full anchor | Merges fade-shrunk splits and keeps the wider unclipped template for accurate edge scanning |
| **18. Ultra-short residual / 1-frame artifact** | 1–2 frame or `<= 85 ms` low-support fragment or background false positive | `_assign_fragments()`, `_covered_fragments()`, `_bridge_anomalous_fragments()`, `_inspect_short()`, `_assess_track_review_risk()` | `<= 300 ms` covered fragments absorbed; `<= 150 ms` unverified anomalies absorbed; `'M'` deletes 1-frame moving background; surviving `<=2f`/`<=85ms` low-evidence cues trigger `short_residual_fragment` | False fragments absorbed; genuine ultra-short cues (`min_subtitle_duration=0`) preserved and marked `待复核(短残句)` in ASS |
| **19. Static high-texture bg pseudo-plateau** | Complex background continuously excites partial blocks or low response outside cue | `_scan()` (`stationary_partial_support`, `uncalibrated_background_plateau`), `_check_physical_shift_guardrail()`, `trim_zero_visibility_tail_plateau()` | 4 flat frames with `support < 0.65` (Hayai) or `value < 0.78` (`bg==0`); tail trim removes `1..4` trailing zero-visibility frames; ML rejects `cal_p75 < 0.03` flat expand; R2 flags suspicious shifts | Rule scan halts before pseudo-plateau; rare residual cases flagged by R2/R3 |

### E. Degradation and Edge Cases

| Scenario | Trigger | Key Functions | Core Logic & Thresholds | Outcome / Fallback |
|---|---|---|---|---|
| **20. VFR / duplicate PTS / nonzero start** | Variable frame rate, repeated PTS, or `container.start_time != 0` | `pyav_adapter.get_video_properties()`, `Video.run_ocr()`, `WindowFrames`, `refine_tracks()`, `_frame_safe_cs()` | Uses per-frame `PTS` and `WEAK_MS=78 ms`; disables initial seek when `observations` active (`display_origin`); `WindowFrames` falls back to `seekable=False` sequential reopen on duplicate PTS; decreasing PTS (`a > b`) aborts `refine_tracks()` to `_process_single_zone`; `_frame_safe_cs()` avoids FFmpeg centisecond underflow | Nonzero start offset subtracted cleanly on export; VFR & duplicate PTS work normally; only unordered PTS falls back |
| **21. Template calibration failure (`bg_count==0` / `< 2` valid blocks)** | No quiet background, dynamic background, or insufficient stroke blocks | `build_template()`, `_process_edges()`, `StrokeTemplate.response()`, `MLBoundaryRefiner.refine_zone()` | `< 2` valid blocks or uncovered line returns `None`; `clear_count < 2` without enough reproduced frames sets `template=None`; `bg_count < 2` or `nv < 3` enables `conservative=True`; ML `valid_count < 8` triggers `'insufficient_valid_frames'` | Keeps original OCR bounds (`verified=False`); low-bg templates tighten thresholds and trigger R4 `zero_bg_contested` |
| **22. Search window or clip boundary limit** | Fade `> 1500 ms` or cue touches frame `0` / final frame | `_scan()`, `_process_edges()`, `_estimate_side_from_alpha/profile()`, `_assess_track_review_risk()` | Hitting `lo` / `hi-1` sets `uncertain=True, reason='video_or_window_limit'` (expands up to `LIMIT_MS=1500 ms`); `fade_estimation` returns `'unknown'` at clip ends (`edge_f <= 0` or `>= total-1`); R1 flags mid-video window limits | Never fabricates animations beyond video boundaries; flags mid-video `1500 ms` cutoffs for manual review |
