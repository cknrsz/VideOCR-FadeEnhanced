# VideOCR-FadeEnhanced 端到端工程级 Workflow 技术文档

[English](workflow_detailed.en.md) · [新增功能](zh/features.md) · [工作原理](zh/architecture.md) · [命令行](zh/cli.md) · [Hayai](zh/hayai.md) · [诊断日志](zh/diagnostic-logging.md) · [实测](zh/benchmarks.md) · [局限](zh/known-limitations.md)

> **文档基准**：直接核实自当前工作树源码（`VideOCR.py`、`gui_services.py`、`CLI/videocr_cli.py`、`CLI/videocr/*.py`、`models/boundary_tcn_v1.npz`），不包含未经源码核实的推测。
> **时间轴基本约定**：全链路内部帧号为 **0-based**（区间表示 `[start, end_exclusive)`，最后可见帧为 `end_exclusive - 1`）；时间均基于 PyAV 解码帧的显示时间戳 **PTS（毫秒）**，并保留容器起始偏移 `start_time_offset_ms`，导出前再减去该偏移。

---

## 全局端到端主干流程图

```mermaid
flowchart TD
    S0["阶段 0: 入口与参数路由\nVideOCR.py / gui_services.py\nCLI/videocr_cli.py / api.py"]
    S1["阶段 1: 视频解码、PTS映射与变化门控\npyav_adapter.py / frame_change.py / video.py"]
    S2["阶段 2: DET检测、紧框分组与行裁图\nvideo.py / utils.py / line_crops.py / observations.py"]
    S3["阶段 3: OCR识别、Hayai决策与低分救援\nvideo.py / hayai.py / rescue.py / models.py"]

    R_SW{"refine_subtitle_tracks\n或 refinement_debug?"}
    LEG["传统直接路径\nVideo._process_single_zone\n(_merge_short_punctuation_subtitles +\n_dedupe_overlapping_duplicate_subtitles)"]

    S4["阶段 4: 初始轨迹构建与结构合并\ntemporal_refinement.py\n(partition_candidates / _coalesce_tracks /\n标点合并 / 重叠去重 / 碎片桥接)"]
    S5["阶段 5: 回看读帧、StrokeTemplate 与规则边界扫描\nrefinement_frames.py / stroke_template.py\nvisibility.py / temporal_refinement.py"]

    ML_SW{"boundary_model\noff | shadow | active"}
    S6["阶段 6: 1D-CNN 变长时序边界与透明度预测\nml_boundary.py / visibility.py\n(shadow 仅评估日志; active 联合切分+护栏)"]

    R_APPLY{"refine_subtitle_tracks\n== true?"}
    S7["阶段 7: 复核风险雷达、渐变估计与字幕导出\ntemporal_refinement.py / fade_estimation.py\nass_export.py / video.py"]
    S8["阶段 8: 诊断日志与离线回放\ndiagnostics.py / log_query.py"]

    S0 --> S1
    S1 -- "det_counter == 0: 提前返回空" --> S7
    S1 --> S2
    S2 -- "rec_counter == 0: 提前返回空" --> S7
    S2 --> S3
    S3 --> R_SW

    R_SW -- "False (均关闭)" --> LEG
    R_SW -- "True (任一开启)" --> S4
    S4 --> S5
    S5 --> ML_SW
    ML_SW -- "off 且无 callback" --> R_APPLY
    ML_SW -- "shadow / active" --> S6
    S6 --> R_APPLY

    R_APPLY -- "True (采纳精修结果)" --> S7
    R_APPLY -- "False (仅 --refinement_debug 分析)" --> LEG
    LEG --> S7

    S0 -. "初始化 run_dir & run_summary.json" .-> S8
    S1 -. "observations.jsonl (frame)" .-> S8
    S2 -. "observations.jsonl (detection, ssim_group)" .-> S8
    S3 -. "observations.jsonl (recognition), replay_state.json, decisions.jsonl" .-> S8
    S4 -. "subtitles.jsonl (cue_initial, split_event, merge_decision)" .-> S8
    S5 -. "refinement_candidates.jsonl, --refinement_debug" .-> S8
    S6 -. "ml_endpoints.jsonl, run_summary.ml_boundary" .-> S8
    S7 -. "subtitles.jsonl (exported_subtitle), finalize()" .-> S8
```

---

## 1. 阶段 0：入口与参数路由

### 1.1 入口模块与核心函数
- GUI 入口：`VideOCR.py`（`get_default_settings()`、`update_model_mode_controls()`、`update_fade_controls()`、`apply_diagnostic_log_args()`、`build_cli_command()`）及 `gui_services.py`（`installed_models()`、`gpu_runtime_available()`、`user_dir()`、`diagnostic_dir()`）。
- CLI 入口：`CLI/videocr_cli.py`（`main()`）。
- Python API 入口：`CLI/videocr/api.py`（`save_subtitles_to_file()`）。

### 1.2 GUI vs CLI vs API 关键默认参数对比

| 参数 / 开关 | GUI 默认 (`VideOCR.py`) | CLI 默认 (`videocr_cli.py`) | API 默认 (`api.py`) | 备注 |
|---|---|---|---|---|
| `--ocr_engine` | `paddleocr`（选 Lens 时为 `google_lens`） | `paddleocr` | `google_lens` | GUI 根据 `--rec_model` 下拉框自动决定 |
| `--det_model` | `installed_models()` 首个可用 | `None`（回退 `standard` 或 `server`） | `None` | 由 `--use_server_model` 兜底 |
| `--rec_model` | `installed_models()` 首个可用 | `None`（回退 `standard` 或 `server`） | `None` | 可选 `standard`/`server`/`manga`/`hayai` |
| `--use_gpu` | `GPU_RUNTIME_AVAILABLE`（存在 GPU 运行库为 `True`，仅 CPU 版为 `False` 且禁用） | `False` | `False` | CLI/API 内若 `is_cpu_only_paddleocr()` 为真则强制回退 `False` |
| `--frames_to_skip` | `1` (`DEFAULT_FRAMES_TO_SKIP`) | `1` | `1` | 采样周期 `modulo = frames_to_skip + 1` |
| `--frame_change_method` | `'block_mae'` (`DEFAULT_FRAME_CHANGE_METHOD`) | `'ssim'` | `'ssim'` | GUI 与 CLI 默认值不同 |
| `--ssim_threshold` | `90` (`DEFAULT_SSIM_THRESHOLD`) | `90` | `90` | 仅 `ssim` 模式有效 |
| `--block_size` / `--mae_threshold` | `8` / `2.5` | `8` / `2.5` | `8` / `2.5` | 仅 `block_mae` 模式有效 |
| `--tight_ssim_threshold` | 未暴露控件（沿用 CLI 默认 `80`） | `80` (`DEFAULT_TIGHT_BOX_SSIM_THRESHOLD`) | `80` | Step 2b 紧框分组阈值 |
| `--ocr_image_max_width` | `1500` (`DEFAULT_OCR_IMAGE_MAX_WIDTH`) | `720` | `720` | GUI 与 CLI 默认值不同 |
| `--max_merge_gap` | `0.2` (`DEFAULT_MAX_MERGE_GAP`) | `0.1` | `0.1` | 单位秒 |
| `--min_subtitle_duration` | `0` (`DEFAULT_MIN_SUBTITLE_DURATION`) | `0.2` | `0.2` | 单位秒 |
| `--refine_subtitle_tracks` | `False` | `False` (`nargs='?'`, `const=True`) | `False` | 边界恢复总开关 |
| `--use_ml_boundary` / `--boundary_model` | GUI 勾选框 `--use_ml_boundary=True`（仅恢复开启时启用） | `None`（恢复开启且有权重则自动 `'active'`，否则 `'off'`） | `'off'` | CLI 显式传参优先；GUI 当恢复关闭时不传 `--boundary_model` |
| `--restore_fade_animation` | `False` | `False` (`nargs='?'`, `const=True`) | `False` | 需同时满足 ASS + 恢复开启 |
| `--ass_review_hints` | `False` | `False` (`nargs='?'`, `const=True`) | `False` | 需同时满足 ASS + 恢复开启 |
| `--save_ocr_logs` / `--log_level` | 新配置 `--save_ocr_logs=False`，级联 `--log_level='enhanced'` | `log_level=None`（若 `--save_ocr_images=true` 则 `enhanced`，否则 `off`） | `log_level=None` | GUI 未勾选保存日志时传 `--log_level off`；旧 INI 迁移见下 |

### 1.3 参数/开关路由、隐式联动与覆盖优先级
1. **CPU-Only 运行时覆盖**：
   - `gui_services.gpu_runtime_available(APP_DIR)` 检查 `PaddleOCR-GPU-*` 与 `PaddleOCR-CPU-*` 目录下的 `paddleocr(.exe/.bin)`；仅存在 CPU 目录时返回 `False`，GUI 禁用 `--use_gpu` 复选框。
   - `utils.is_cpu_only_paddleocr(paddleocr_path)` 在目录名含 `"CPU"` 且不含 `"GPU"` 时返回 `True`，`save_subtitles_to_file()` 与 `Video.run_ocr()` 即使收到 `use_gpu=True` 也会打印提示并强制降级为 `use_gpu=False`。
   - `utils.perform_hardware_check()` 强制要求 CPU 支持 AVX+OSXSAVE/YMM；仅当 `use_gpu=True` 且文件夹名含 `GPU` 时才调用 `nvidia-smi` 检查驱动版本与计算能力（`CUDA-11.8`: CC `6.1..8.9` / Win 驱动 `451.22`；`CUDA-12.9`: CC `7.5..12.0` / Win 驱动 `527.41`）。
2. **Hayai 模式约束与联动**：
   - GUI `update_model_mode_controls()`：选 `hayai` 时锁定语言列表为 `['Japanese']`，若 DET 当前为 `standard`（索引 0 且 `DEFAULT_DET_MODEL=='standard'`）则自动切换 DET 为 `server`（索引 1），并禁用 `--conf_threshold` 与 `--use_angle_cls`。
   - 后端 `utils.resolve_model_dirs()` 与 `Video.run_ocr()` 强制校验：`ocr_engine == 'paddleocr'`、`lang in ('ja', 'japan')`、`not use_angle_cls`、且 DET 目录为 `PP-OCRv6_manga_det` 或 `PP-OCRv6_medium_det`；并由 `hayai.runtime()` 校验 `python/python.exe`、`worker.py`、`model/model.safetensors`、`model.json`、`siglip.json` 齐全，否则抛 `ValueError` / `FileNotFoundError`。
   - 环境变量 `VIDEOCR_HAYAI_HOME` 可覆盖 Hayai 运行目录；`VIDEOCR_LINE_MODE=single` 可关闭行级跨帧扩展与边缘扩框。
3. **Zone 选择覆盖优先级**：
   - `--use_fullframe=True` 时无条件丢弃 `--crop_x*` / `--crop_x2*`，强制构造单个全帧 Zone `[0, 0, width, height]`。
   - 仅填写部分 Zone 坐标（4 个字段未全填或全空）在 `videocr_cli.py` 直接抛 `ValueError`。
   - 非全帧且未填任何坐标时，默认注入底部三分之一：`y_start = 2 * height // 3, y_end = height`。
4. **恢复开关、ML 模型、动画与复核提示联动**：
   - `restore_fade_animation=True` 且（`subtitle_format != 'ass'` 或 `not refine_subtitle_tracks`）→ `api.py` / `Video.get_subtitles()` 直接抛 `ValueError`；GUI 在 `update_fade_controls()` 中于非 ASS 或未开启恢复时自动取消并禁用 `--restore_fade_animation` 与 `--ass_review_hints`。
   - `ass_review_hints=True` 在 `Video.get_subtitles()` 中按 `effective_review_hints = bool(ass_review_hints and subtitle_format == 'ass' and self.refine_subtitle_tracks)` 计算，SRT 或未开启恢复时静默禁用，不报错。
   - `CLI/videocr_cli.py` 中 `--boundary_model` 为 `None` 时：若 `--refine_subtitle_tracks` 为 `True` 且（提供 `--boundary_model_path` 或 `resolve_default_boundary_model_path()` 找到 `models/boundary_tcn_v1.npz`），自动设为 `'active'`，否则 `'off'`；显式传 `--boundary_model` 始终覆盖该自动判定。
   - `Video._generate_subtitles()` 进入 `refine_tracks()` 的前提是：`self.observations is not None and (self.refine_subtitle_tracks or self.refinement_debug is not None)`。仅传 `--refinement_debug` 而不开 `--refine_subtitle_tracks` 时，会跑完阶段 4–6 并写 debug JSONL，但最后丢弃 `proposal` 回退到传统路径 `_process_single_zone()`。
5. **内部恢复选项 `VIDEOCR_REFINEMENT` 字母开关**：
   - 默认值（`refine_tracks()`）：若 `observations.engine == 'hayai'` 为 `'ABHP'`，否则为 `'AB'`。设置环境变量 `VIDEOCR_REFINEMENT`（大写匹配）完全覆盖默认值：
     - `A`：`edge.aligned = True`，开启同源锚点到 seed 的内向连通与对齐校验。
     - `B`：启用 `_assign_fragments()`（有向图防环碎片吸收）和 `_covered_fragments()`（强全覆盖残句吸收），否则使用简化版邻域匹配（仅遍历 `items[i-4:i+5]`）且跳过 `_covered_fragments()`；`B` 或 `V` 启用 `_vote_covered_text()`。
     - `H`：对独立开头边界（不在 `preceding` 中且 `not internal`）启用 `_review_partial_onset()` 单行局部笔画同步复核。
     - `P`：仅在 `not paddle`（Hayai/Lens）时启用 `_diagnose_blank()` 对 1 帧空隙的实质采纳（否则即使传入 `want_diag_extras` 也只记录建议不改边界）。
     - `R`：在 `Video.run_ocr()` 末尾、`refine_subtitle_tracks=True` 时触发 `rescue.review()`。
     - `T`：在 `_retry_switch()` 中真正应用换句重拟合边界（否则仅当 `want_diag_extras` 时计算并记录 `suggest`）。
     - `V`：启用 `_merge_variants()` 跨短差异局部安定性合并，以及 `_vote_covered_text()` 中的前缀补全投票。
     - `M`：将 `_inspect_short()` 判为 `'background_motion'` 的单帧未验证轨直接删除。
     - `0`：跳过 `visibility.py` 二次复核与 `TrackVisibilityProfile` 构建（注：`elif ml_refiner is not None or ml_packet_callback is not None:` 分支仍会运行阶段 6 的 `MLBoundaryRefiner`，但因缺少 `visibility_profile`，动画估计将回退至 `_estimate()`）。
6. **二次可见度环境开关 `VIDEOCR_VISIBILITY`**：
   - 详见 `visibility.parse_visibility_config()`：`0` 全关；`BYPASS` 跳过 `review_slow_fade_edges`、`review_one_frame_boundaries`、`trim_zero_visibility_tail_plateau`（但仍构建 `TrackVisibilityProfile` 供动画估计，且不阻止 ML）；`NO_SLOW_FADE` / `NO_ONE_FRAME` 分别关闭 2A/2B；`WEAK_MS=<float>` 覆盖默认 `WEAK_MS = 78` ms。
7. **诊断日志开关路由**：
   - `diagnostics.resolve_log_level(log_level, save_ocr_images)`：显式 `log_level`（`off`/`basic`/`enhanced`）绝对优先；否则 `save_ocr_images=True` → `'enhanced'`，`False` → `'off'`。
   - GUI `VideOCR.py`：首次无 INI 时 `--save_ocr_logs=False`（传递 `--log_level off`）；若升级旧 INI 且旧 INI 既无 `--save_ocr_logs` 也无 `--save_ocr_images`，`migrate_log_settings()` 默认 `save_ocr_logs=True`（与 `--log_level enhanced`）。

---

## 2. 阶段 1：视频解码、PTS 映射与变化门控

### 2.1 入口模块与核心函数
- `CLI/videocr/pyav_adapter.py`：`get_video_properties()`、`Capture`（`read()`、`seek()`）。
- `CLI/videocr/video.py`：`Video.__init__()`、`Video.run_ocr()`（`producer_thread`、`worker_thread`、主消费循环）。
- `CLI/videocr/frame_change.py`：`max_block_mae()`、`_window_starts()`。

### 2.2 帧号约定、非零起点、VFR 与解码管线
1. **视频元信息探测**（`get_video_properties()`）：
   - 读取 `stream = container.streams.video[0]`，`sar = stream.sample_aspect_ratio or Fraction(1, 1)`，`coded_width = stream.width`，显示宽度 `width = int(stream.width * sar)`。
   - `start_time_offset_ms = container.start_time / 1000.0`（默认 `0.0`）；`duration_ms` 优先取 `container.duration / 1000.0`，否则取 `stream.duration * float(stream.time_base) * 1000.0`。
2. **Seek 与起始帧对齐**（`producer_thread`）：
   - `user_start_ms = get_ms_from_time_str(time_start)`，`target_start_ms = user_start_ms + start_time_offset_ms`；`target_end_ms = user_end_ms + start_time_offset_ms`（若指定 `time_end`）。
   - **关键分支**：当 `user_start_ms > 0` 时，仅当 `observations is None`（即未开启 Hayai、未开启恢复且未开 `--refinement_debug`）才调用 `v.seek(target_start_ms)` 快速跳转。一旦 `observations is not None`，**禁用 seek**，从头顺序解码，每跳过一帧 `timestamp_ms < target_start_ms` 的前置帧就递增 `observations.display_origin += 1`，保证片段内 0-based `current_index` 与全片原始显示序号 `display_index = current_index + display_origin` 精确对应。
3. **时间戳与末端终止时刻**：
   - `Capture.read()` 返回 `timestamp_ms = float(frame.pts * stream.time_base * 1000)`（`frame.pts is None` 时为 `0.0`）。
   - 范围内帧记录 `self.frame_timestamps[expected_index] = timestamp_ms`、`observations.source_pts[current_index] = raw_frame.pts`。
   - `observations.terminal_ms`：解码循环未超出 `target_end_ms` 时设为末帧 `timestamp_ms + raw_frame.duration * time_base * 1000`（无 duration 则为 `None`）；若因 `timestamp_ms > target_end_ms` 跳出，设为该超界帧的 `timestamp_ms`。
   - `self.avg_frame_duration_ms = (frame_timestamps[max_idx] - frame_timestamps[min_idx]) / (max_idx - min_idx)`（仅作无 `terminal_ms` 或末帧缺时长时的兜底）。
   - **VFR 与重复/乱序 PTS 回退**：在阶段 4 入口 `refine_tracks()`（`temporal_refinement.py:2895`）检查 `if not stamps or any(a > b for a, b in zip(stamps, stamps[1:]))`：若时间戳为空或出现逆序（PTS 严格倒退），立即终止边界恢复，记录 `skipped (reason='empty_or_unordered_pts')` 并返回 `None`，由 `Video._generate_subtitles()` 回退到旧流程 `_process_single_zone()`；若仅为相等的重复 PTS（`a == b`），`refine_tracks()` 仍可运行，但 `WindowFrames` 中 `self.seekable` 会变为 `False`（要求严格单调递增 `a < b`）。

### 2.3 Zone 裁剪、缩放、亮度滤波与变化门控
1. **Zone 坐标与缩放计算**（`Video.run_ocr()` 257–287 行）：
   - 对每个 Zone 对齐偶数像素（`& ~1`）：`crop_w`, `crop_h`, `crop_x`, `crop_y`。
   - 若 `ocr_image_max_width` 非 0 且 `crop_w > ocr_image_max_width`，`scale_ratio = ocr_image_max_width / crop_w`，但受 `min_required_ratio = 64 / min(crop_w, crop_h)` 下限保护（保证短边 ≥ 64 px，除非原裁剪本就更小）。最终宽高取偶数 `max(2, int(...) & ~1)`。
   - 若 `sample_aspect_ratio != 1`，将 `crop_x`/`crop_w` 除以 SAR 换算回编码像素坐标 `crop_x_coded` / `crop_w_coded`。
2. **FFmpeg 滤镜图**（`worker_thread`）：
   - 按 `current_index % (frames_to_skip + 1) == 0` 抽帧；未抽中帧直接向 `processed_queue` 放 `(current_index, timestamp_ms, None)`（记入 `frame_timestamps`，但跳过裁剪与门控，增强日志记录 `skip_reason='frames_to_skip'`）。
   - 对抽中帧执行 `buffer -> (2-zone 时 split) -> crop -> scale(flags=area:threads=1) -> format(rgb24)`；若设置 `brightness_threshold`（0..255），额外分支生成二值掩码 `lut(c0='255*gt(val,thresh)')` 并以 `blend(all_mode=multiply)` 将暗于阈值的像素归零。
3. **变化门控采样位置与判定**（`worker_thread` + 消费循环）：
   - `filter_frames = (frame_change_method == 'block_mae') or (ssim_threshold / 100 < 1)`。
   - 按 `subtitle_position` 截取横向采样带：`center` 取 `[0.35w, 0.65w]`（中 30%）、`left` 取 `[0, 0.30w]`、`right` 取 `[0.70w, w]`、`any` 取 `[0, w]`。
   - **首帧边界**：`prev_samples[zone_idx]` 初始为 `None`，**每个 Zone 抽中的第一帧必然无条件放行**（`gate_passed=True`）。
   - **Block MAE 分支**（`max_block_mae()`）：转灰度 `uint8` 裁剪，计算 `abs(current - previous)` 的二维积分图，窗口尺寸 `min(h, block_size) × min(w, block_size)`，步长 `stride = max(1, block_size // 2)`（且末尾强制对齐 `length - window`）。取所有窗口均值中的最大值 `mae`。判定：**`mae <= mae_threshold`（默认 `2.5`）→ 跳过**（`skip_reason='below_change_threshold'`），否则放行。
   - **SSIM 分支**：在 RGB24 采样带上调用 `fast_ssim.ssim(..., channels=3, data_range=255)`。判定：**`score > ssim_threshold / 100`（默认 `0.90`）→ 跳过**，否则放行。
   - **无帧通过兜底**：若全程 `det_counter == 0`，记录事件 `no_frames_passed_gate` 并直接返回（最终导出为空）。

---

## 3. 阶段 2：文本检测（DET）、紧框分组与代表帧挑选

### 3.1 入口模块与核心函数
- `CLI/videocr/video.py`：`Video.run_ocr()` Step 2 / Step 2b。
- `CLI/videocr/utils.py`：`grid_cols()`、`get_batch_limit()`、`prepare_stitch_batch()`、`unstitch_polygon()`、`get_line_rects()`、`are_rect_lists_similar()`、`process_ssim_group()`。
- `CLI/videocr/line_crops.py`：`source_zone()`、`rows()`、`_split()`、`_expand()`、`line_records()`、`export_lines()`。
- `CLI/videocr/observations.py`：`FrameObservation`、`RecognitionObservation`、`PipelineObservations`。

### 3.2 拼图检测（Stitched DET）与坐标还原
1. **拼图布局参数**：`MAX_STITCH_WIDTH = 1500`、`MAX_STITCH_HEIGHT = 1500`、`GRID_SPACING = 10`、`MAX_STITCH_COLS = 3`、`MAX_STITCH_ROWS = 10`。
   - 若 `--disable_stitching=True`，强制 `batch_limits[z] = 1`、`zone_cols[z] = 1`（单图直写 JPEG `quality=80`）。
   - 否则按 `cols = min(3, max(1, (1500 + 10) // (z['w'] + 10)))`、`rows = min(10, max(1, (1500 + 10) // (z['h'] + 10)))` 算出每张拼图容纳帧数 `cols * rows`。
2. **DET 模型调用**：
   - 调用 `paddleocr text_detection --input <det_stitched_dir> --model_dir <det_model_dir>`。
   - **Manga DET 特有参数**：当 `os.path.basename(self.det_model_dir) == "PP-OCRv6_manga_det"` 时追加 `--thresh 0.15 --box_thresh 0.25 --unclip_ratio 1.4`。
3. **坐标逆拼图还原**（`unstitch_polygon()`）：
   - 遍历拼图 `mapping` 中每个单元格 `[x, y, x+w, y+h]`，计算多边形外接矩形与单元格的交集；若交集宽高均 `>= 5 px`，裁剪并减去 `(m['x'], m['y'])` 生成局部矩形四顶点，写入 `temp_polys_dict[m['frame_idx']]`。
   - 若多边形未与任何单元格相交 ≥5 px（极少数跨格情况），按多边形中心与单元格中心欧氏距离最近分配至 `best_m`。
   - 若 `observations` 开启，将 `[{"poly": ..., "score": ..., "grid_poly": ...}]` 写入 `FrameObservation.detection`。

### 3.3 Step 2b 紧框分组与代表帧（Source）挑选
按 Zone 将所有 `parsed_detections` 按 `frame_idx` 升序排列：
1. **空检测过滤**：`not polys` 的帧计入 `empty_frames_meta`，`frames_empty_detection += 1`。
2. **矩形行聚合与空间分组**：
   - `get_line_rects(polys)` 将多边形转为 `[min_x, min_y, max_x, max_y]` 并按 `min_y` 升序合并垂直有重叠（`overlap_top < overlap_bottom`）的框。
   - `are_rect_lists_similar(current_union_rects, line_rects, tolerance=0.05)`：要求行数相等，且每行均满足宽差比、高差比、中心 X 差比、中心 Y 差比（均以 `max(dim1, dim2, 1)` 为分母）`<= 0.05`。满足则并入当前组并扩张 `current_union_rects`（取外包并集）；否则闭合当前组，开启新组。
3. **组内紧框 SSIM 细分**（`process_ssim_group()`）：
   - 按每批最多 `MAX_GRIDS_PER_CHUNK = 30` 张拼图 JPEG 并发解码。
   - 对组内每帧，按 `union_rects` 从拼图中裁取各行紧框图像 `current_crops`。
   - 与同批次前驱保留基准 `prev_crops` 逐行计算 `fast_ssim.ssim(..., data_range=255)`：若所有行均满足 `score > tight_box_ssim_ratio`（默认 `0.80`，即 `--tight_ssim_threshold=80`），归入同一连续相似批次 `current_similar_batch`；一旦任一行空裁或 `score <= tight_box_ssim_ratio`，立即结算当前批次并新开批次。
4. **代表帧（`source`）挑选策略**（`pick_best(batch)`）：
   - 基础选分最高帧：`best = max(batch, key=lambda x: x["det_score"])`。
   - **多帧分组避开首帧策略**：当 `len(batch) >= 2` 时，在 `batch[1:]`（排除首帧 `batch[0]`）中筛选 `det_score >= max_score - 0.05 and det_score >= 0.75` 的稳定内部帧；若存在，取其中位帧 `eligible[len(eligible) // 2]` 作为 `source_idx`。原因：硬切过渡首帧或渐变起帧常包含前一幕残留或极淡笔画，内部帧邻域完整且更清晰。
   - 输出项保留：`frame_idx = batch[0]["frame_idx"]`（该组起始帧号，用于后继区间承接），`source_idx = best["frame_idx"]`，`member_indices = tuple(成员帧号)`。若开启 `observations`，写入 `RecognitionObservation(start, source, members)` 并绑定成员帧 `group = event.start`。

### 3.4 Hayai 行级裁图与邻帧/笔画指标提取（`line_crops.py`）
当 `rec_model == 'hayai'` 时不写 `rec_image_*.jpg`，而是在 Step 3 开头通过 `export_lines()` 直接利用 `WindowFrames` 从原视频无损解码代表帧及其前后邻帧，生成 `hayai_lines/*.png` 与 `requests.jsonl`：
1. **双行粘连切分与行聚类**（`rows()`）：
   - `_split()`：当高 `>= 18 px` 且宽高比 `>= 1.6` 时，沿垂直方向计算 `_ink()` 绝对均值投影，在中间三分之一找谷值 `k`；若两侧平均强度 `floor > 5` 且谷值邻域最大 `<= 0.27 * floor`，一分为二。
   - 行聚类合并：按高度降序处理，允许横向间距 `gap <= 1.8 * h`、垂直对齐（重叠 `>= 0.55 * min_h` 或中心差 `<= 0.35 * h`）及小标点附着合并，再按自上而下 `row` 编号与左到右排序。
2. **跨帧宽度共识与邻帧相似度**（`line_records()`）：
   - 读取 `near_ids = {source - 1, source + 1}` 及 `peers`（同组内与 `source` 时间差 `<= 350 ms` 且最接近的最多 5 帧）。
   - 计算当前行核心框 `_ink()`（RGB 空间与四邻域偏移 `2 px` 均值的有符号高频差）的 `strength = sqrt(mean(ink^2))`，以及与 `near` 帧的余弦一致度 `neighbors = [_agreement(ink_source, ink_near)]`。
   - 若 `integrated=True`（默认，非 `VIDEOCR_LINE_MODE=single`），对与核心框 `_agreement >= 0.76` 且行框数相同、纵向偏差 `< 0.35*h`、横向偏差 `< 0.8*h` 且不贴边的 `peers`，收集至少 3 帧框后用 10%/90% 分位拓宽左右边界（记入 `reasons` `'stroke_consensus'`）。
3. **边缘微弱符号扩张与运动否决**（`_expand()`）：
   - 基础扩边：`dx = max(4, round(0.32*h))`、`dy = max(2, round(0.22*h))`（受限于同帧其他行中线边界）。
   - `_dots()` 检测外侧省略号/点列（高对比点簇数 `>= 2`、垂直方差小、宽比 `<= 2.6`）：若与 `near` 邻帧 `_agreement > 0.74` 则将点列纳入裁框并记 `'stable_edge_points'`，否则否决记 `'orphan_motion_veto'`。
   - `_adjacent_glyph()` 检测外侧单字/括号（色差 Euclidean `<= 52.0`、间距 `<= 0.55*h`、外留白 `>= 2 px`）：与 `near` 帧一致（`> 0.74`）则扩边记 `'adjacent_edge_glyph'`，否则记 `'adjacent_glyph_motion_veto'`。

---

## 4. 阶段 3：OCR 识别与过滤决策

### 4.1 入口模块与核心函数
- `CLI/videocr/video.py`：`Video.run_ocr()` Step 3。
- `CLI/videocr/models.py`：`PredictedFrames.__init__()`、`PredictedSubtitle`。
- `CLI/videocr/hayai.py`：`infer()`、`decide()`、`visible_dots()`、`partial_support()`、`attach()`、`recognize()`。
- `CLI/videocr/rescue.py`：`clusters()`、`review()`、`_paddle_batch()`。

### 4.2 三引擎调用与归一化差异

| 维度 | PaddleOCR (`paddleocr`) | Google Lens (`google_lens`) | Hayai (`rec_model == 'hayai'`) |
|---|---|---|---|
| 调用命令/进程 | `paddleocr ocr --input <rec_images_dir>` | `chrome-lens <rec_images_dir> <lang> --get-coords --oneline -q` | 独立子进程 `hayai/python/python.exe worker.py <job> cuda\|cpu` |
| 模型/参数 | 若 `PP-OCRv6_manga_det` 追加 `--text_det_thresh 0.15 --text_det_box_thresh 0.25 --text_det_unclip_ratio 1.4` | 仅需第一遍 DET 筛选 surviving 帧 | 接收阶段 2 导出的 `hayai_lines/*.png` 与 `requests.jsonl`，返回 `results.jsonl` |
| 词级置信度 | 浮点 `[0, 1]`，受 `--conf_threshold`（默认 `75` → `0.75`）过滤 | 无真值置信度，归一化后硬编码 `1.0` | `mean_logp`（解码器对数概率），不映射为 Paddle confidence，`PredictedFrames.confidence = None` |
| 多词拼接符 | 空格 `' '` | 无空格 `''`（使用 `word['separator']`） | 同行空格 `' '`（并按 `row` 索引聚行） |
| 繁转简 (`OpenCC('t2s')`) | `normalize_to_simplified_chinese` 且 `lang in ('ch','zh','zh-Hans')` 时生效 | 同左 | **不执行**（直接提前 `return`） |
| 无框/全过滤结果 | 框全为空：`confidence=100, text=''`；有词但全 `< conf_threshold`：`confidence=0, text=''` | 空识别：`confidence=100, text=''` | 未通过 `decide()`：`filtered_text=''`, `status='unconfirmed'` |

### 4.3 `hayai.decide()` 完整决策状态机

前置特征定义（对每个 `records` 行 `row`，归一化文本 `key = unicodedata.normalize("NFKC", raw["text"]).strip().casefold()`）：
- **硬前置拦截**（按顺序执行，命中即结束该行，不进入 `peers` 互证池）：
  1. `not key` → `decision = "empty_text"`（`accepted = False`）
  2. `raw["stop"] != "eos" or raw["special"] or raw["repetitive"]` → `decision = "decoder_warning"`
  3. `not key.strip(".・…⋯。") and not row["points"]` → `decision = "no_visible_points"`
- **互证与局域统计计算**（进入 `peers[zone, key]` 分组后）：
  - `agreement`（独立来源数 `independent_sources`）：同 Zone 同 `key` 且 `|other.pts_ms - row.pts_ms| <= 1200 ms` 且 `_same_line(other, row)`（垂直中心差 `<= 0.7 * max_h` 且横向交集 `>= 0.65 * max_w`）的去重 `source` 帧集合大小。
  - `near = max(row["neighbors"], default=0.0)`；`ambiguity = -(raw["mean_logp"] or 0.0)`。
  - `local`（400 ms 桶局部窗）：同 Zone、`|q.pts_ms - row.pts_ms| <= 400 ms` 且 `_same_line(q, row)` 的全部样本；`consistent = sum(_key(q) == key)`。
  - `clipped = (y <= 2 and row["crop"][1] <= 2)`；`uncertain = (consistent * 2 < len(local) or clipped or det_score < 0.55)`。
- **主判定分支（严格按 `if/elif` 优先级执行）**：
  1. **不稳定读数拦截**：`(uncertain and ambiguity > 0.16) or (ambiguity > 0.44 and consistent < 4)` → `decision = "unstable_reading"`（拒绝）。
  2. **顶部截断 ROI 拦截**：`clipped and ambiguity > 0.06 and (consistent < 3 or consistent < len(local) or (r - x) > 1.4 * len(key) * (b - y))` → `decision = "truncated_roi"`（拒绝，暂存供二轮复核）。
  3. **纯点/省略号像素验证拦截**：`not key.strip(".・…⋯。") and (ambiguity > 0.15 or not visible_dots(row))` → `decision = "point_shape_veto"`（`visible_dots()` 需在行裁图中找到 `>= 2` 个宽高比 `0.38..2.5`、Y 波动 `< 0.45 * mean_w`、间距均匀的独立点簇）。
  4. **过宽几何冲突拦截**：`(r - x) > max(2.4, 1.8 * len(key)) * (b - y) and ambiguity > 0.09` → `decision = "geometry_conflict"`（拒绝，暂存供二轮复核）。
  5. **四条放行通道**（满足任一即 `accepted = True`，按顺序赋 `decision`）：
     - `replicated`：`len(agreement) >= 2 and near > 0.44 and strength >= 3` → `decision = "independent"`
     - `clear`：`near > 0.83 and strength >= 4 and det_score >= 0.58` → `decision = "neighbor_strokes"`
     - `high_conf_single`：`det_score >= 0.75 and ambiguity <= 0.10 and strength >= 4 and near > 0.45` → `decision = "high_conf_single"`
     - `recall_fallback`：`det_score >= 0.55 and ambiguity <= 0.25 and near > 0.30` → `decision = "recall_fallback"`
  6. **兜底拒绝**：其余全部 → `decision = "unconfirmed"`。
- **第二轮冻结复核**（防止二轮恢复互相认证，要求首轮基础 `count >= 4 and independent_sources >= 4 and det_score >= 0.6`）：
  - 对 `"geometry_conflict"`：若 `count == total and len(key) >= 2 and mean_logp >= -0.25`，且在前后 `0 < |dt| <= 55 ms` 两侧均找到高度重叠（横向交集 `>= 0.8 * min_w`）的 `"independent"` 同 `key` 样本 → 改判 `accepted = True, decision = "bracketed_reading"`。
  - 对 `"truncated_roi"`：若同 `(zone, group, row)` 已有首轮通过行，且 `count >= 0.8 * total and mean_logp >= -0.1 and min(neighbors) > 0.85 and len(key) >= 3` → 改判 `accepted = True, decision = "confirmed_row_segment"`。

### 4.4 低分救援模块（`rescue.py`）
- **触发开关与前提**：仅当 `refine_subtitle_tracks=True` 且 `'R' in os.environ.get('VIDEOCR_REFINEMENT', '').upper()`；且 `observations.engine in ('paddleocr', 'hayai')` 且 `video.lang in ('ja', 'japan')` 时运行（在 `Video.run_ocr()` 末尾构建 `pred_frames_zone1/2` 之后）。
- **聚类条件（`clusters()`）**：在 `event.filtered_text == ''` 的失败组中，收集 `len(identity(text)) >= 2` 且含字母的词；Paddle 要求 `confidence >= 0.60`，Hayai 要求 `reason == 'unconfirmed' and not clipped and mean_logp >= -0.12 and det_score >= 0.55`。按同 `key` 且间隔 `<= 1500.001 ms`、垂直重叠 `>= 0.58`、水平重叠 `>= 0.52`、水平中心差 `<= 2*max_h` 聚类；要求簇内样本数 `>= 3` 且时间跨度 `>= 160 ms`。
- **成功救援条件（`review()`）**：
  - 不与已有相邻或重叠异文本冲突（允许单字子串）；若已有同 `key` 轨，仅当能扩展首尾 `> 2` 帧时才继续。
  - 用 `WindowFrames` 逐帧回读 `run` 首尾之间（包含被门控跳过的帧）全部显示帧，要求最清晰参考帧 `_ink().std() >= 6` 且**区间内每一帧** `_agreement >= 0.43`（连续存在）。
  - 选取清晰度 Top-5 帧：Paddle 路径调 `paddleocr text_recognition` 批量重识别，Hayai 直接复用候选词读数；要求与目标 `key` 一致的候选 `>= 3` 票，按众数替换对应 `PredictedFrames` 并标记 `event.status = 'recognized'`、`event.review`（`'attach'` 或 `'new'`）。
- **盲区**：对跨度 `< 160 ms` 或 `< 3` 个分组样本的短句、置信度 `< 0.60`（Paddle）或 `mean_logp < -0.12`（Hayai）、顶部 `clipped` 帧及非日语视频完全不触发救援。

---

## 5. 阶段 4：轨迹构建、去重与离散文本/结构合并

### 5.1 入口模块与核心函数
- `CLI/videocr/video.py`：`Video._generate_subtitles()`、`Video._process_single_zone(..., before_cleanup=True, split_candidates=True)`、`Video._merge_short_punctuation_subtitles()`、`Video._dedupe_overlapping_duplicate_subtitles()`。
- `CLI/videocr/temporal_refinement.py`：`partition_candidates()`、`refine_tracks()`、`_assign_fragments()`、`_reconcile_tentative_splits()`、`_coalesce_tracks()`、`_coalesce_short_punctuation_tracks()`、`_covered_fragments()`、`_bridge_anomalous_fragments()`、`_merge_variants()`、`_inspect_short()`、`_dedupe_overlapping_duplicate_tracks()`、`_vote_covered_text()`。

### 5.2 初始识别组到轨迹（Track）组装
1. **区间延拓**：`Video.run_ocr()` 末尾将各 Zone 非跳过采样结果按 `start_index` 排序，设 `frames[i].end_index = frames[i + 1].start_index - 1`，末组延拓至 `ocr_end - 1`（即每个事件继承直至下一采样识别组之前，或直到空检测组之前）。
2. **初始合并与切分**：`_process_single_zone(..., before_cleanup=True, split_candidates=True)` 先按 `gap_ms <= max_merge_gap * 1000` 且 `levenshtein_ratio(去空格) >= sim_threshold` 相邻合并为 `PredictedSubtitle`。随后调用 `partition_candidates()`：
   - 暴露内部真实空白（`frames[i].start_index > frames[i-1].end_index + 1`），切为不同 `switch_group`。
   - 对 PaddleOCR 引擎、左右置信度均 `>= 0.91`、`min(len(a), len(b)) >= 3` 且互不为子串的相似句内部跳变点，若两侧均有连续稳态或持续 `>= 100 ms`（且单侧稳定需 `min_conf >= 0.97`），切分并赋予同一 `_switch_group` 标记（记入 `split_event`）。
3. **转 Track 与清晰文本择优**：
   - `refine_tracks()` 将每个 `PredictedSubtitle` 包装为 `Track(subtitle, original=(index_start, index_end+1), start, end, baseline_text=text, switch_group=...)`。
   - 对 PaddleOCR 调用 `_choose_clear_text()`：仅用 `status == 'recognized'` 且 `confidence >= max(0.88, threshold)` 且含字母的帧重新众数/平均分投票正文（避免低置信边缘字污染）。

### 5.3 阶段 4 与阶段 5 交织的完整执行顺序（`refine_tracks()` 内部）
注意：`refine_tracks()` 先完成阶段 5 的模板构建、初始双向 `_scan()` 与扩窗（更新 `track.start/end` 与 `track.verified`），随后在 **合并阶段** 按以下**精确顺序**执行离散结构合并与去重：

1. **碎片吸收 `_assign_fragments()`**（`'B' in options` 时用有向图，否则邻域循环）：
   - 前提：碎片原始时长 `<= 300 ms`。
   - `_fragment_compatible()` 校验条件：
     - 宿主 `anchor.verified == True`，时间重叠占比 `>= 0.66`，`identity(fragment) != identity(anchor)`；若为 `>1` 位纯数字且不是宿主子串则拒绝。
     - 文本需满足 `text in full or SequenceMatcher.ratio >= 0.62`（或 `<=115 ms` 且长度 `<= max(2, len//2)` 且宿主边 `support >= 0.64` 且 `(level==2 or 纯数字 or 空)`；或 `<=65 ms` 且宿主 `level==2, support>=0.80, conf<0.95`）。
     - 碎片每一帧的 `event.source` 必须落入宿主某条边的 `accepted` 中，且所有框与宿主 `anchor.rects` 交并比（`_intersects`）`>= 0.32`；子串还需中心水平占比与文本位置一致（`|px - fraction| <= 0.42`）。
   - 有向图防环：互为候选的对保留给后续合并，非互指且无入度环则直接吸收到存活宿主（`_absorb(..., "fragment")`）；如遇环则保留帧数多/区间长/靠前者为 sink。
2. **试探切分回退 `_reconcile_tentative_splits()`**：
   - 针对同 `switch_group` 且两段均 `verified`、框相似（`_looks_alike`）的相邻轨：检查交界处是否互为 `level==2`；若 `_distinct_evidence()` 为 `None` 且两端锚点在对方框上的最小块响应均 `> 0.58`（无局部字符变化），说明只是 OCR 抖动，调用 `_merge_track_pair()` 还原为单轨。
3. **预桥接同视觉正文合并 `_coalesce_tracks(..., 'coalesce_pre_bridge')`**：
   - 相邻两轨 `_visual_identity(a) == _visual_identity(b)`（NFKC + casefold 去标点空白，将平/片假名 `へべぺ` 统一为 `ヘベペ`，**且仅当 `len(base) >= 4` 时将小假名 `ぁぃぅぇぉっゃゅょゎヵヶ` 折叠为大假名**，避免 `<4` 字短句误合）。
   - 分支 A（双方均 `verified` 且交叠或无缝 `last.end > track.start` 或互证接缝）：要求满足以下三个几何/视觉条件之一即可调用 `_merge_track_pair()` 合并：
     1. `_looks_alike()`：行数相等，每行高度中心差 `<= max(5, 0.65*h)`、水平中心差 `<= max(10, 0.22*w)`、宽比 `[0.72, 1.38]`（`merge_reason='looks_alike_overlap'`）。
     2. `_continuous_partial_line()`：仅 Hayai，单行，边缘裁去标点导致框变窄（高差+y差 `<= 0.42*h`、至少一侧对齐 `<= 0.32*h`、宽重叠 `>= 0.5`、最大边距差 `<= 1.5*h`）且跨缝每帧双方均 `level==2, support>=0.8`（`merge_reason='continuous_partial_line'`）。
     3. **同文本淡入缩框几何放宽 `_same_line_fade_box_overlap()`**（`merge_reason='same_text_high_overlap_fallback'`）：要求**保留标点并仅在 >=4 字折叠小假名**后完全一致（`_visual_key_folded(a) == _visual_key_folded(b)`，若标点不同则让渡给下一步标点合并）；双方存在相互桥接（`a.end >= b.original[0] and b.start <= a.original[1]`）；高重叠（重叠帧 `>= 2` 且重叠率 `>= 0.70`，或原短段 `<= 3` 帧且重叠 `>= 2` 帧、重叠率 `>= 0.50`）；并放宽空间容差（纵中心差 `<= max(12, 0.55*h_max)`、纵重叠 `>= 0.35*h_min`、高比 `>= 0.45`、横重叠 `>= 0.45*w_min`）。合并时启用 `prefer_wider_opening=True`，优先保留更早起点或面积增大 `>= 1.25×` 的完整大框锚点。
   - 分支 B（一方未验证，一方已验证）：若未验证碎片原始帧全被已验证轨对应边 `accepted` 覆盖，则直接吸收（`leading_fragment_absorbed` / `trailing_fragment_absorbed`）。
4. **预桥接标点变体短轨合并 `_coalesce_short_punctuation_tracks(..., 'short_punctuation_merge_pre_bridge')`**：
   - 计算 `body = utils.punctuation_stripped_body(text)`（按行 NFKC + `casefold()`，剥离 Unicode `P`/`Z`/`C` 类标点空白与 `⋯`/`~`，保留长音符 `ー`；**若不含任何字母数字则返回 `""` 并记录 `'pure_punctuation_protected'` 拒绝合并**）。
   - 仅当 `body_l == body_r` 时检查：
     - **时长上限**：计算剔除与对方原始区间重叠后的有效时长 `eff_dur_l_ms`、`eff_dur_r_ms`，至少一侧 `<= 300.0 ms`（`SHORT_PUNCT_MERGE_MAX_MS + 1e-4`）。
     - **时间连续**：`last.end >= track.start`（否则记 `'temporal_gap_between_tracks'` 拒绝）。
     - **空间兼容**（`utils.punctuation_rects_compatible()`）：行数相同；纵中心差 `<= max(6, 0.55*h)`；纵重叠 `>= 0.50*min_h`；高比 `>= 0.60`；横重叠 `>= 0.60*min_w`；至少一侧水平边对齐 `<= max(10, 0.45*h)` 或窄框被宽框包容（容差 `max(8, 0.35*h)`）；总宽差 `<= max(24, 3.5*h)`。
     - **视觉连续与硬切标点保护**：
       - 双方均已验证且有模板：接缝区每帧至少一侧 `level >= 1`；且调用 `_distinct_evidence()` 检查，若 `distinct.crossfade_ok` 为真或主侧在短侧锚点上的响应 `>= 0.68`（说明画面真实且清晰地从如「え？」切到「え！」），则以 `'distinct_punctuation_change_detected'` **拒绝合并**。
       - 一方未验证：需原 OCR 直接相邻或已验证边在探测帧上 `level >= 1`。
       - 双方均未验证：必须原 OCR 直接相邻（`last.original[1] == track.original[0]`）。
     - **合并后正文择优**（`_select_merged_punctuation_text()`）：按不重复 `source` 帧统计各观测文本的可靠来源数 `reliable_sources`（Paddle 要求 `conf >= max(0.88, threshold)`，Hayai 要求 `status == 'recognized'`）及证据分 `reliable_span + 2 * reliable_sources`。若存在可靠版本且前两名分差在 `max(2, round(0.25 * max_ev))` 内，优先选带标点的版本（`has_punct=True`，`min(punct_count, 4)`）；**绝不拼凑未观测文本**。同时在 `absorbed` 记录 `reason='short_punctuation_merge'`，以阻止后续 `_vote_covered_text()` 回退掉标点。
5. **强全覆盖残句吸收 `_covered_fragments()`**（仅 `'B' in options`）：
   - 针对时长 `<= 300 ms` 的未验证轨，若完全被相邻已验证轨覆盖且该边在碎片每帧上 `level==2, support>=0.80`，且同文同框或 Paddle 框内数字碎片，且 `_residual_switch()` 未检出独立残留笔画，则吸收为 `"strong_full_coverage"`。
6. **异常碎片桥接 `_bridge_anomalous_fragments()`**：
   - 跨越 1–3 个总时长 `<= 300 ms` 的中间碎片，若左右已验证轨间隔 `<= 300 ms`、同文本或同 `switch_group`、框相似、跨缝每帧双方均 `accepted` 且满足 `max(level)==2 or min(support)>=0.64`（异文还需 `_distinct_evidence()` 为 `None`），则合并左右轨；中间轨若与宿主框相交或无独立文字证据则被吸收，若在别处有独立文字证据则保留并加入 `coexisting`（真实双行共存集合！）。
   - 同时清理被邻轨 `level==2, support>=0.64` 完全覆盖且无独立文字证据、原始时长 `<= 150 ms` 的未验证背景误检。
7. **后桥接二次合并**：再依次执行 `_coalesce_tracks(..., 'coalesce_post_bridge')` 与 `_coalesce_short_punctuation_tracks(..., 'short_punctuation_merge_post_bridge')`。
8. **变体折叠 `_merge_variants()`**（仅 `'V' in options`）：
   - 针对同文本或仅限单个长音/大小假名/长短音表（`ゃや ゅゆ ょよ っつ ぁあ ぃい ぅう ぇえ ぉお ー一`）差异的已验证相邻轨（`host.end >= item.start` 且原间隔 `< 24` 帧），利用 `_local_stability()` 检查差异字符对应像素块在跨缝四帧 `_ink()` 相似度是否均 `>= 0.80`，是则合并。
9. **短噪声过滤 `_inspect_short()`**（`'M' in options` 删除 `'background_motion'`）：对 1 帧未验证轨在 `[-pad, pad]`（步长 2）内做背景平移匹配，若背景跟随移动且平移后框内对齐度大幅上升（`> max(0.58, still + 0.28)`），判为 `'background_motion'`。
10. **竞争切分后再次去重 `_dedupe_overlapping_duplicate_tracks(..., 'overlapping_duplicate_merge_post_pair')`**：
    - 在邻轨竞争（阶段 5）运行一轮之后执行，保护 `coexisting` 对不被误合并。
    - 触发：同区非共存两轨重叠比例 `>= 0.70`（或均无缝直接相邻且较短轨 `<= 3` 帧 `tiny_adjacent`）；正文经 `_overlap_text_equivalent()` 判定等价（精确相等 / 去标点等价 / NFD 去组合音标 `Mn` 如 `え゙` vs `え` 等价 / `len>=2` 且 `SequenceMatcher >= 0.85`）；且 `punctuation_rects_compatible()` 通过。以更长/已验证侧为主轨合并。
11. **传统关闭恢复路径**（`refine_subtitle_tracks=False`）：
    - 在 `_process_single_zone()` 中，仅经过初始相邻合并 → `finalize_text()` → `_merge_short_punctuation_subtitles()`（**要求 `gap_frames == 0` 直接相邻**且空间兼容且一侧 `<= 300 ms`） → `_dedupe_overlapping_duplicate_subtitles()`（要求重叠 `>= 70%`、`_overlap_text_equivalent`、空间兼容） → 按 `min_subtitle_duration_sec` 过滤与二次合并。

---

## 6. 阶段 5：回看读帧、StrokeTemplate 物理信号与规则层边界扫描

### 6.1 入口模块与核心函数
- `CLI/videocr/refinement_frames.py`：`matching_zones()`、`WindowFrames`。
- `CLI/videocr/stroke_template.py`：`build_template()`、`StrokeTemplate`、`StrokeResponse`、`distinct_strokes()`、`independent_levels()`。
- `CLI/videocr/temporal_refinement.py`：`_anchor()`、`_edge()`、`_observed_shifts()`、`_process_edges()`、`_scan()`、`_is_hard_cut_exterior_subplateau()`、`_review_partial_onset()`、`_resolve_pair()`、`_diagnose_blank()`、`_retry_switch()`、`_review_touching()`。
- `CLI/videocr/visibility.py`：`parse_visibility_config()`、`review_slow_fade_edges()`、`review_one_frame_boundaries()`、`build_track_profiles()`、`trim_zero_visibility_tail_plateau()`。

### 6.2 回看读帧缓存策略（`WindowFrames`）
1. **大画幅分辨率限制与坐标映射**（`matching_zones()`）：
   - 当全帧或大选区面积过大时，按 `factor = min(1., 1920/w, 1920/h, sqrt(460_000 / (w*h)))` 将分析网格面积压至约 `460,000 px` 以内；`_geometry()` 与 `_observed_shifts()` 自动按 `sx = target_w / ocr_w, sy = target_h / ocr_h` 映射所有 DET 框与位移。
2. **Seek vs 顺序读与 LRU 缓存**：
   - `seekable` 判定：`source_pts` 无 `None` 且严格单调递增（`a < b`）。
   - 请求 `read(indices, zones)` 按升序遍历 `index`：若目标帧未命中缓存，且 `index < self.current` 或（`seekable` 且 `index > self.current + 96`）时执行 `_seek(index)`；`seekable=True` 调用 FFmpeg `seek(pts, backward=True)`，否则直接重开容器从头顺序解码至目标帧（确保重复 PTS 或缺 PTS 帧按显示序号精准对齐）。
   - 缓存上限为 **`384 MB`**（`384 * 1024 * 1024` 字节），按 `OrderedDict` LRU 淘汰最久未用 `(zone, index)` RGB 数组。

### 6.3 `StrokeTemplate` 构建、定标与逐帧物理信号
1. **锚点选择 `_anchor()`**：
   - 在 `identity(frame.text) == identity(subtitle.text)` 且有几何框的已识别帧中，优先选择距边缘内侧约 `165 ms`（且不超过最近帧 `+ 360 ms`）的清晰帧：`score = conf - min(0.30, |dt - 165ms| / 1300)`。
   - 质量门槛：Paddle 要求 `conf >= max(threshold, 0.87 if len<=2 else 0.90)`（否则需 `conf >= threshold` 且存在 `>= 2` 个空间一致 `independent` 源）；Hayai 要求 `len(independent) >= 2` 或该行具有 `passed` 决策；单字词均要求互证。
2. **模板构建 `build_template()`**：
   - **空间滤波**：`_highpass()` 计算中心像素与半径 `radius = clamp(round(h/13), 1, 6)` 四邻域均值之有符号方向差，拼接 `(dx+dy)*0.5` 与 `(dx-dy)*0.35` 共 6 通道。
   - **前景筛选与背景估计**：在框外扩 `radius` 区域取 `energy >= max(18, quantile(0.66))` 的种子像素（至少 12 个）；用外侧背景帧 `exterior`（与种子点积比 `< 0.27` 者，最多取首中尾 3 帧）求中位数作为 `background`；再用与 `(seed - background)` 点积比 `>= 0.55` 的 `nearby` 帧求中位数得 `stable` 笔画特征。
   - **水平分块与对照通道**：按 `parts = clamp(round(w / max(9, h*0.8)), 2, 40)` 将每行切分为若干水平块（每块约 0.5–1 字），每块取高能量前 82% 分位像素（8–104 个）并按能量归一化为 `weights`。为每个笔画点构造 4 个对照偏移位置：左右各移 `max(2, int(0.32*h))`、行上下各外移 `radius + 1 + (y % 3)`，防止纯背景纹理或单侧边缘运动误触发。
   - **清晰帧定标（`clear_count`）与外侧静区定标（`background_count`）**：
     - 对 `nearby` 中与 `source_main` 中位 `> 0.55*source_main` 且 65% 块 `> 0.38*source_main` 的帧收集入 `raw_clear`，取中位数为 `template.clear`，计数 `clear_count`。
     - 对 `exterior` 中 `median(main - 0.22*clear) < 0` 的帧收集入 `bg`；若样本 `>= 4` 且整体呈单调递增超过 `0.085`（说明外侧已混入渐变尾巴），截选最安静的前缀簇（`<= min(level[:2]) + 0.045` 且至少 2 帧）重新计算 `background` 与 `noise = _mad(bg)`；若 `len >= 5` 则再取去线性趋势残差 MAD `× 1.35` 的较小值（抵消对手渐变斜率干扰）。
   - **有效块过滤与降级条件**：`scale = clear - background`，仅保留 `valid = (scale > 0.26) & (noise < 0.22 * scale)` 的块；若有效块 `< 2` 或未能覆盖所有行，返回 `None`；此外在 `_process_edges()` 中，若 `clear_count < 2` 且扫描窗内 `reproduced (level==2, support>=0.67, value>=0.23)` 帧数不足（有独立互证 `< 2` 否则 `< 3`），置 `template = None` 并记 `'insufficient_reproduced_strokes'` 降级回退。
3. **逐帧响应与级别判定 `StrokeTemplate.response()`**：
   - `blocks = (main - background) / max(0.25, clear - background)`；`value = median(blocks[valid])`；`control = max_ctrl_dir(median(|(neg - control_center)/scale|))`；`dynamic_noise = 4.0 * median(noise/scale)`。
   - 阈值：`conservative = (nv < 3 or background_count < 2)`；`strong = max(0.10 if not conservative else 0.16, dynamic_noise, 0.45 * control)`；`weak = max(0.025 if not conservative else 0.055, 0.5 * dynamic_noise, 0.28 * control)`。
   - `support`：有效块中满足 `blocks > max(weak, 2 * noise/scale)` 的比例；`spatial`：多行时要求所有行均至少有一个支持块。
   - `control_ok`：`value - 0.55 * control >= (0.025 if conservative else 0.012)`。
   - **`level` 分级**：
     - `level = 2`（强匹配）：`spatial and control_ok and value >= strong and support >= 0.50`
     - `level = 1`（弱匹配）：`spatial and control_ok and value >= weak and support >= 0.58 and (not conservative or value >= 0.025 + 0.85 * control)`
     - `level = 0`（不可见/背景）：其余情况。
   - 同时计算分块分布 `block_p25`、`block_p75`、`block_iqr`、`block_std`、`block_min` 供 ML 与复核使用。若 `level < 2` 且该帧存在 `observed_shifts`（全行平移幅度 `<= max(2, 0.19*h)`），尝试 `project_shifted()`，仅当平移后达到 `level == 2` 且 `value >= max(0.22, orig + 0.13)` 时采纳。

### 6.4 规则层双向扫描 `_scan()` 与扩窗重定标
1. **初始搜索窗**：`_edge()` 默认向外 `INITIAL_MS = 450 ms`，向内 `250 ms`；`near` 取距离 `anchor.source` 165 ms 内最多 3 个组内源帧补充 `±3, ±1, ±2` 共最多 6 帧；`outer` 取距原边 `> 165 ms` 的外侧样本均分采样最多 8 帧（短句 `< 12` 帧还会看另一端外侧 `0, 2, 4` 偏移帧）。
2. **远端背景重定标**（`_process_edges()` 572–605 行）：若无竞争且非 `internal`，且初扫向外观延拓超过 `140 ms` 后发现 `background_count < 4` 或相对噪声 `> 0.035`，则在距 `base` 外侧 `{560, 700, 880, 1080, 1260, 1430, 1490} ms`（受 `far_limit` 约束不跨入邻句）补采远点重建模板并重扫。
3. **分段扩窗**：若初扫停在搜索窗极限（`edge.uncertain == True`），以每次最多 `min(capacity, 20)` 帧向外扩窗至 `LIMIT_MS = 1500 ms`（有竞争时不超过对手 `anchor.source`）。
4. **`_scan()` 核心循环状态机**（从 `seed` 向外步进 `direction = -1` 或 `+1`）：
   - 先校验 `seed`：若 `anchor.source` 距 `base > 250 ms`，需在 `250 ms` 内找到 `level==2` 邻帧作 `seed`，否则拒扫记 `'anchor_outside_local_window'`。
   - 对每个步进帧 `i`：
     - `score is None` → 停止 (`'missing_frame'`)。
     - **零背景未定标平台拦截**（外侧且 `background_count == 0`、`score.value < 0.78`、`previous > score.value + 0.06`）：若连看 4 帧均 `< 0.78` 且极差 `ptp < 0.02` → 停止 (`'uncalibrated_background_plateau'`)。
     - **硬切外侧悬崖保护 `_is_hard_cut_exterior_subplateau()`**（外侧且 `score.level >= 1`）：
       - 悬崖跌落：`high_cliff`（`previous >= 0.85 and score.value <= 0.86 and drop >= 0.14`）或 `mid_cliff`（`score.value < 0.78 and drop >= 0.12`）；
       - 随后连续 `3..12` 帧（`high_cliff` 至少 3 帧，`mid_cliff` 至少 4 帧）死平坦（`|r.value - base_val| <= 0.015`）且随后一帧立即跌入 `level == 0` 背景 → 立即截断停止 (`'hard_cut_exterior_cliff'`)，防止把静态暗色背景纹理伪平台当成渐入/渐出。
     - **`stationary_partial_support`**（仅 `visual_only` 即 Hayai）：`support < 0.65` 且跌落 `> 0.08`，连续 4 帧均 `support < 0.65` 且 `ptp < 0.02` → 停止 (`'stationary_partial_support'`)。
     - **`level == 0` 处**：若位于原区间内部（`orig0 < i < orig1 - 1`）、紧邻强帧且前后帧均 `level==2, >=0.42`、当前帧 `>=0.02` 且帧间隔 `<= 55 ms`，允许跨过 1 帧单帧噪声；否则正常结束 (`'visible_strokes_then_background'`)。
     - **`level == 1` 弱匹配预算**：计算从最后强帧 `last_strong` 起跨过的 PTS 时间跨度 `end - begin`；仅允许在 `budget = max(WEAK_MS, 紧邻单帧时帧时长)`（默认 `WEAK_MS = 78 ms`）内停留，超时则停止 (`'weak_support_time_budget'`)；若弱匹配期间出现幅度反升 `score.value > previous + 0.02` → 停止 (`'weak_response_trend_reversed'`)。
     - 触达 `lo` / `hi - 1` 设 `uncertain = True`，`reason = 'video_or_window_limit'`。
5. **部分入场单行复核 `_review_partial_onset()`**（`'H' in options`、非 `preceding`、非 `internal`、Hayai 单行）：若起始帧块数 `<= 4`、支撑率 `<= 0.7`、最小块 `<= 0.01`，用 `_fine_onset()` 将行均分为 4 个竖条带，取第 2 弱条带（抗单处遮挡）在两帧清晰参考上的一致度，要求外侧全 `<= 0.006`、首帧 `>= 0.012` 且下一帧跳升 `>= +0.025`，最大裁剪不超过 `105 ms`，改写 `reason = 'synchronized_fine_strokes'`。

### 6.5 相邻轨迹竞争、交接与共存（`_resolve_pair`, `_diagnose_blank`, `_retry_switch`, `_review_touching`）
1. **双轨重叠竞争 `_resolve_pair()`**：
   - 若一侧无模板：截断有模板侧不越过无模板侧 `original`。
   - 异文竞争先算 `_distinct_evidence()`：通过 `distinct_strokes()` 剔除夹角余弦 `>= 0.57` 的共有像素（保留块内独有像素 `>= 16`、总像素 `>= 32`），建立 2×2 线性响应矩阵；要求 `xa > 0.15, yb > 0.15`、行列式 `det >= 0.20 * xa * yb` 且衰减率 `xb <= 0.72*xa, ya <= 0.72*yb`（及各自邻帧一致）。若异文但无法提取有效独立笔画，强制在原起点 `b.original[0]` 一刀切，置 `uncertain=True, reason='ambiguous_shared_strokes'`。
   - 逐帧投票与一维前缀和切分 `_ordered_boundary()`：综合主模板投票 `_vote()` 与解混后的独立分数 `min(x, dx - 0.055)`，加 `±0.015` 原始边界先验，用 `O(N)` 前缀和求出最优 `A* -> blank* -> B*` 双切点 `[lo+i, lo+j)`。
   - **交叉淡化（Crossfade）放行**：仅当 `distinct.crossfade_ok`（`bg_count>=1`、各自独有块 `>=2` 且占比 `>=25%`、互扰 `<= 0.68`）且存在连续 `>= 2` 帧满足 `min(dx, dy) >= 0.21` 且 `min(x, y) >= 0.04` 时，允许重叠 `a.end > b.start`，记 `'independent_crossfade'`；否则记 `'adjacent_track_competition'`。
2. **单帧空隙与困难换句**：
   - `_diagnose_blank()`（仅 Hayai 且 `'P' in options` 时实质改动）：对竞争留下的 1 帧空隙，若独有笔画 `here >= (0.04 if partial_at_edge else 0.055)`、比对手高 `> 0.03`、内帧继续上涨 `> 0.04`、无切镜（帧差 `<= 42`）且当前帧 `level==2, support>=0.80, dt<=55 ms`，将该帧归属胜出侧。
   - `_retry_switch()`（`'T' in options` 应用）：当 `ambiguous_shared_strokes` 或低背景 `<2` 或原轨 `<=2` 帧、且两轨各长 `>= 10` 帧时，在切点两侧各 `220 ms` 与 `385 ms` 重建两套局域模板；若两套完全一致地指出同一点切分（±2 帧内），则应用重切。
   - `_review_touching()`（默认始终执行）：针对精确零间隔相接（`a.end == b.start`）、文本相似度 `< 0.85` 的两轨，用 `independent_levels()` 在切点前后各 3 帧中选高对比（`strength >= 30`、自己稳定 `< 15%`、对侧静默 `< 12%`）的纯独有笔画，仅当一侧从清晰 `[0.70, 1.25]` 延续弱尾 `[0.075, 0.65]` 而对侧两帧均 `<= 0.035` 时，将分界平移 `±1` 帧。

### 6.6 二次可见度复核（`visibility.py`）
在 `vis_cfg.enabled and '0' not in options` 且 `not vis_cfg.bypass_only` 时运行：
1. **Stage 2A 慢渐变扩展 `review_slow_fade_edges()`**：
   - 触发条件：自由边界（`gap >= 4` 帧）、非 `'synchronized_fine_strokes'`、且（初扫止于 `'weak_support_time_budget'` / `'video_or_window_limit'` / `'uncalibrated_background_plateau'`，或 `uncertain`，或 `bg_count < 3`）。
   - 内侧斜坡校验：内侧连续至少 4 帧单调（`mono >= 0.80`）、中位步长 `[0.005, 0.11]`、中位支持 `>= 0.70`、边缘值 `< 0.45`。
   - 自适应预算 `adaptive_budget = clip(0.105 / slope_ms, 95, 360) ms`，向外分块（24 帧/批）扫描最多 `2800 ms`（止于切镜 L1 diff `> 38.0` 或连续 6 帧背景且无缓慢下降尾 `_falling_quiet_tail`）。用该静尾重新定标局部 `q_med_blk`、`q_mad`，再向外步进直到局部信号低于 `max(0.018, 2.8*q_mad)`、块正比例 `< 0.60`、斜率反转或弱段跨度超 `adaptive_budget`。成功扩展则记 `'adaptive_slow_fade_recovered'`。
2. **Stage 2B 单帧边缘复核 `review_one_frame_boundaries()`**：
   - **Pass 1（自由边界 `gap >= 3`）**：未由 2A 处理、非硬切（内 3 帧单调递增且 `v_in[0] < 0.45`、外 2–5 帧静背景 `|q_med| <= 0.025` 且帧间 L1 `<= 38.0`）。通过 **Path A**（低噪纯静背景 `v_out >= max(0.018, 3.8*q_mad)`、`sup_out >= 0.70`（`<=2` 块要求 `0.99`）且与线性外推误差 `<= max(0.045, 0.45*med_step)`）或 **Path B**（抗局部运动噪声的全行同步路径 `v_out >= 0.030, sync_out >= 0.75, gt0_out >= 0.85, med_step >= 0.050`）即可向外找回 1 帧（`'visibility_one_frame_recovered'`）。
   - **Pass 2（1–2 帧窄间隙竞争复核 `1 <= gap <= 2`）**：异文且双方 `bg_count >= 2`、有单侧候选支持 `level>=1, support>=0.85`（Paddle `>=0.90`）、无切镜且 `_distinct_evidence()` 满足 `own_f >= 0.030, rival_f <= 0.012, own_f - rival_f >= 0.032` 且向内严格单调上升；仅当**恰好一侧**通过时向外推 1 帧（绝不把 2 帧真空白一次吞为 0），记 `'visibility_contested_gap_recovered'`。
3. **Stage 6 插入位**：紧接在 2B 之后、构建 `TrackVisibilityProfile` 之前（`temporal_refinement.py:3184–3203`）。
4. **尾部零可见度平台裁剪 `trim_zero_visibility_tail_plateau()`**：
   - 在生成 `TrackVisibilityProfile` 之后，仅针对 `adjacent_track_competition` 或 `0 <= gap < 4` 的出场边缘，若尾部 `1..4` 帧校准可见度 `<= 1e-4`、原始响应平坦（步差 `<= 0.008`）且之前紧接 `visibility >= 0.04` 的真实可见帧，则裁剪回退该伪平台（`reason='zero_visibility_plateau_trimmed'`）。

---

## 7. 阶段 6：1D-CNN 变长时序边界精修与透明度预测

### 7.1 入口模块与核心函数
- `CLI/videocr/ml_boundary.py`：`MLBoundaryRefiner`、`NumpyDilatedTCN`、`OnnxDilatedTCN`、`decode_optimal_step()`、`compute_shift_llr()`、`compute_endpoint_risk()`、`_check_physical_shift_guardrail()`、`_joint_overlap_split()`、`resolve_default_boundary_model_path()`。
- `CLI/videocr/visibility.py`：`extract_endpoint_sequence()`、`compute_frame_motion_mae()`。

### 7.2 `off` / `shadow` / `active` 三档模式隔离与一致性保证
- **`off` 模式**：`MLBoundaryRefiner` 不被实例化（或直接返回 `[]`），零计算与零解码开销。
- **`shadow` 模式**：运行完整的特征提取、TCN 推理、解码与风险评估，输出 `ml_endpoints.jsonl` 与 `run_summary.ml_boundary`；**但严格不进入 `if self.mode == 'active'` 分支**：不修改 `track.start/end`，不挂载 `track.ml_endpoint_records`，不挂载 `track.ml_alpha_opening/closing`。因此 `_assess_track_review_risk()`、`estimate_track_fades()` 及最终导出与 `off` 模式**逐字节一致**。
- **`active` 模式**：执行单轨边界移动、`non_positive_duration_fallback`、邻轨重叠概率切分与物理护栏，并将结果及 `ml_alpha_opening/closing`、`ml_endpoint_records` 写回 `Track`。

### 7.3 动态毫秒切窗与 22+10 维物理特征组装（`extract_endpoint_sequence()`）
1. **变长切窗规则**：
   - 以规则层初拟边界 `boundary_frame`（`track.start` 或 `track.end - 1`）为 `pivot`。
   - **外侧长度 `out_len`**：从 `boundary_frame` 向外搜索 `W_out = 1000.0 ms`，夹紧至 `[12, 96]` 帧（若距视频首尾不足，受实际可用帧数上限截断，并保持 `min_out_frames=12` 下限逻辑）。
   - **内侧长度 `in_len`**：从 `boundary_frame` 向内搜索 `W_in = 2000.0 ms`，夹紧至 `[24, 160]` 帧。
   - **自适应延长**：在总长度 `< MAX_SEQ_LEN = 256` 下，以步长 16 帧（逆序读取时预取 64 帧以消除 FFmpeg 回溯 seek）分别向内延伸直到找到连续 5 帧稳定平台（`support>=0.65` 且 `min>=0.88` 或平坦 `min>=0.75, ptp<=0.08`），向外延伸直到找到连续 5 帧静背景（`|value|<=0.08, support<0.45`）。
   - **首尾镜像对齐**：统一按「外侧 `0..pivot-1` → `pivot` → 内侧 `pivot+1..L-1`」排列（入场帧号升序，出场帧号降序），越界无效位填 `-1` 且 `valid_mask = 0`。
2. **22 维逐帧特征 `X_seq`（`SEQ_CHANNEL_NAMES`）**：
   - `[0] valid_mask`、`[1] rel_time_s`（向内为正、向外为负，夹紧 `[-5, 5]`）、`[2] log_dt_ms = log1p(|dt| / 33.333)`、`[3] in_orig_ocr`（是否落在原始 OCR 区间内）。
   - 模板物理响应：`[4] raw_response`、`[5] calibrated_vis = (value - bg_base) / max(0.35, q80_inner - bg_base)`、`[6] control_response`、`[7] snr_margin = (value - 0.55*control) / max(noise, 0.01)`、`[8] block_support`、`[9] pos_block_frac`（`blocks > 0` 占比）、`[10..13] block_p25, block_p75, block_iqr, block_std`。
   - ROI 与背景运动特征（`compute_frame_motion_mae()` 使用 uint8 原地 `max-min` 与代数补集 `sum_bg = sum_whole - sum_roi` 加速）：`[14] roi_mae_prev`、`[15] roi_mae_next`、`[16] bg_mae_prev`、`[17] roi_bg_mae_ratio = roi_mae_prev / (bg_mae_prev + 0.004)`。
   - 竞争对手特征：`[18] rival_raw_resp`、`[19] rival_support`、`[20] rival_in_orig`、`[21] rival_exists_mask`。
3. **10 维静态特征 `X_meta`（`META_FIELD_NAMES`）**：
   - `is_opening`、`log1p(valid_block_count)`、`log1p(background_count)`、`log1p(clear_count)`、`log1p(scale_median)`、`clip(noise_median, 0, 2)`、`min(line_count, 3)/3`、`log1p(orig_dur_ms/1000)`、`log1p(neighbor_gap_ms/1000)`、`rival_spatial_iou`。
   - 复用区级只读缓存 `shared_resp_cache`（淘汰 `idx - 2` 以前轨迹）与 `zone_diff_cache`。

### 7.4 `boundary_tcn_v1.npz` 网络推理、解码与护栏
1. **模型结构与实测权重规格**（`NumpyDilatedTCN` + `models/boundary_tcn_v1.npz`）：
   - 通道数 `C = 64`、输入投影 `Conv1d(22 -> 64, k=1) + GELU`；FiLM 条件分支 `Linear(10 -> 64) + GELU + Linear(64 -> 128) -> (gamma, beta)`。
   - 5 个残差块，空洞率 `dilations = [1, 2, 4, 8, 16]`，卷积核 `k = 5`：每块 `DepthwiseConv1d(64, k=5, dilation=d) -> PointwiseConv1d(64 -> 64) -> LayerNorm(eps=1e-5) -> FiLM((1+gamma)*y + beta) -> GELU -> 残差相加并乘 valid_mask`。
   - 双输出头（Sigmoid）：`head_vis` → `p_vis [L]`；`head_alpha` → `alpha_hat [L]`；校准温度 `temperature = 1.2867`（写入 `.npz`）。支持 `.npz`（纯 NumPy float32）与 `.onnx`（ONNX Runtime 单线程 CPU）两种后端。
2. **Head 1 最优单激活段解码 `decode_optimal_step()`**：
   - 使用 O(L) **Kadane 算法**最大化单激活可见段 `[b, e)`（`b >= 1`）的遮罩对数似然和 `sum(m_t * log((p_t + eps)/(1 - p_t + eps)))`；若全序列无正增益段（如全 `p_vis <= 0.5`），回退至单调前缀/后缀最大分解码。
3. **贝叶斯置信门槛、风险分与单点否决链**（`MLBoundaryRefiner.refine_zone()`）：
   - `ml_shift_llr = compute_shift_llr(p_vis, valid_mask, pred_idx, pivot)`：移动区间 `[pred, pivot)` 或 `[pivot, pred)` 上的遮罩 log-odds 净增益（nats）。
   - `ml_risk_score = compute_endpoint_risk()`：综合 `0.50 * 局部±2帧二元熵 + 0.25 * (1 - exp(-|shift|/8)) + 0.25 * 非单调下跌惩罚`，再用温度 `T = 1.2867` 做 logit 缩放 Sigmoid。
   - **逐级否决门槛（命中任一即回退 `ml_boundary = rule_boundary`，写入 `fallback_reason`）**：
     1. `valid_count < 8` (`min_valid_frames`) → `'insufficient_valid_frames'`
     2. `pred_frame` 越界 → `'invalid_predicted_frame'`
     3. `ml_risk_score >= 0.92` (`max_fallback_risk`) → `'high_risk_fallback'`
     4. `pred_frame != rule_boundary and ml_shift_llr < 3.0` (`min_shift_llr`) → `'below_llr_threshold'`
     5. `pred_frame != rule_boundary and pred_idx < pivot and edge.reason == 'hard_cut_exterior_cliff'` → **`'hard_cut_cliff_expand_veto'`**（禁止向硬切外侧悬崖伪平台扩张）
     6. `_check_physical_shift_guardrail()`：
        - **向内收缩（`pred_idx > pivot`）**：若被删段内 `cal_vis` 中位数 `>= 0.65` 且 `raw_response` 中位数 `>= 0.65` 且 `block_support` 中位数 `>= 0.70` 且对手响应 `< 0.50` → **`'strong_stroke_shrink_veto'`**（保护强笔画不被误删）。
        - **向外扩张（`pred_idx < pivot`）**：若扩入段 `raw_response` P75 `< 0.04` 且 `block_support` 中位数 `< 0.25` → **`'blank_stroke_expand_veto'`**；若 `calibrated_vis` P75 `< 0.03` 且 `raw_response` P75 `< 0.85` → **`'flat_background_expand_veto'`**。
4. **单轨保护与联合重叠切分**（仅 `active` 模式）：
   - 单轨有效时长保护：若 `cand_e - cand_s < 1`，整轨回退至规则原区间 `proposals[idx]['orig']`（对未阻断或被收缩的侧写 `'non_positive_duration_fallback'`），并在 Step 3 将 `fallback_reason` 同步回写到 `records`、`track.ml_endpoint_records` 与 `ml_endpoints.jsonl`。
   - 邻轨重叠切分 `_joint_overlap_split()`：对非 `coexisting` 且 `le > rs` 的相邻提议区间，在 `[lo_cut, hi_cut]` 内搜索最优无重叠切点，使得左侧 `log(pl) + log(1-pr)` 前缀和 + 右侧 `log(pr) + log(1-pl)` 后缀和最大；概率钳位在 `[0.02, 0.98]`（`eps=0.02` 防止饱和区 tail noise 伪优势）。
   - **非侵占护栏**：若原始规则区间不重叠（`orig_le <= orig_rs`）且某侧未主动后退（如右侧 `rs <= orig_rs`），限制另一侧扩张边界不超过邻轨规则原界（`hi_cut = min(hi_cut, orig_rs)` / `lo_cut = max(lo_cut, orig_le)`）；若约束导致 `lo_cut > hi_cut` 无法切分，则将双方一同回退至各自规则原边界，并对被回退的移动端点写入 `'joint_overlap_revert_fallback'` 并同步至 `records` 与日志。

---

## 8. 阶段 7：复核风险雷达、渐变估计与字幕导出

### 8.1 入口模块与核心函数
- `CLI/videocr/temporal_refinement.py`：`_assess_track_review_risk()`。
- `CLI/videocr/fade_estimation.py`：`FadeEstimate`、`estimate_track_fades()`、`_estimate_side_from_alpha()`、`_extract_alpha_control_points()`、`_estimate_side_from_profile()`、`estimate_fade()`。
- `CLI/videocr/ass_export.py`：`format_review_effect()`、`_frame_safe_cs()`、`_aligned_fade_in_start_cs()`、`_build_animation_tags()`、`render_ass()`。
- `CLI/videocr/video.py`：`Video.get_subtitles()`、`_merge_dual_zone_subtitles()`、`_get_subtitle_ms_times()`。

### 8.2 复核风险雷达 `_assess_track_review_risk()` 与 ASS `Effect` 标记
1. **短残句直通信号**：`(frame_span <= 2 or duration_ms <= 85.0)` 且（`not verified` 或任一端缺模板/无笔画证据 或 `background_count == 0`）→ 触发 `'short_residual_fragment'`（权重 `+1.0`）。
2. **规则层端点信号**（按入/出场 `open:` / `close:` 分别判定；若 `active` ML 给出 `ml_confident_fix`（已应用、`risk < 0.35`、`llr >= 5.0`）或 `ml_confirmed_rule`（未移、`div <= 1`、`risk < 0.45`），则抑制部分规则怀疑）：
   - `R1`（`+1.0`）：触达搜索窗极限（`uncertain` 或 `video_or_window_limit`）且未贴近视频首尾 2 帧。
   - `R2`（`+0.90`）：`stationary_partial_support` 或 `uncalibrated_background_plateau` 且移动 `>= 5` 帧（且被拒帧非纯背景，或移动 `>= 10` 帧）。
   - `R3`（`+0.85`）：非硬切悬崖边界，移动 `>= 22` 帧；或移动 `>= 10` 帧且伴随低背景（`bg_cnt <= 2`）、窗极限或 `max_vis_risk >= 0.65`。
   - `R4`（`+0.80`）：`bg_cnt == 0` 且止于 `ambiguous_shared_strokes` / `adjacent_track_competition` / `uncalibrated_background_plateau`。
   - `R5`：规则层 `visibility_profile` 风险 `>= 0.85` 记 `visibility_high_risk` (`+0.80`)，`>= 0.72` 记 `visibility_moderate_risk` (`+0.45`)。
3. **Active ML 信号**（仅 `active` 模式存在 `track.ml_endpoint_records` 时触发，`shadow`/`off` 保持一致）：
   - `M1`（`+0.85`）：护栏否决且 `|ml_raw - final| >= 3`（直接引用 `ml_boundary.ML_GUARDRAIL_VETO_REASONS`：`('strong_stroke_shrink_veto', 'blank_stroke_expand_veto', 'flat_background_expand_veto', 'hard_cut_cliff_expand_veto', 'high_risk_fallback', 'non_positive_duration_fallback', 'joint_overlap_revert_fallback')`）。
   - `M2`（`+0.80`）：`fallback == 'below_llr_threshold'`、ML 与规则分歧 `>= 4` 帧且 `1.2 <= llr < 3.0`（记 `ml_llr_blocked_divergence`）。
   - `M3`：`ml_risk_score >= 0.78` 且（分歧 `>= 2` 或规则移 `>= 3` 或 `bg_cnt < 2`）记 `ml_high_risk` (`+0.80`)；`>= 0.65` 且分歧 `>= 2` 记 `ml_moderate_risk` (`+0.45`)。
   - `M4`（`+0.80`）：ML 应用移动 `>= 6` 帧且（`risk >= 0.45` 或 `bg_cnt < 2`），记 `ml_large_shift_uncertain`。
4. **总分阈值与 ASS `Effect` 输出**：
   - `review_flag = (score >= 0.80)`。
   - 仅当 `ass_review_hints=True and subtitle_format=='ass' and refine_subtitle_tracks` 时，由 `format_review_effect()` 向 ASS `Effect` 栏写入：含 `'short_residual_fragment'` → `'待复核(短残句)'`；同时含 `open:` 与 `close:` → `'待复核(入场+出场)'`；仅 `open:` → `'待复核(入场)'`；仅 `close:` → `'待复核(出场)'`；其余兜底 → `'建议复核时间轴'`。关闭时留空 `''`。

### 8.3 渐变估计 `fade_estimation.py`
仅当 `restore_fade_animation=True` 时执行，优先走 ML `alpha_hat` 分支，若返回 `'unknown'` 则回退至规则 `TrackVisibilityProfile` 分支：
1. **ML `alpha_hat` 路径 `_estimate_side_from_alpha()`**（前提：非视频首尾外缘、轨长 `>= 3`、外侧可见度 `a_out <= max(0.10, a_edge + 0.04)`）：
   - **硬切**：`a_edge >= 0.90 and a_out <= 0.08` → `status='hard_cut', kind='hard_cut', duration_ms=0.0`。
   - **向内找稳定平台**（最多 160 帧）：首次 `alpha >= 0.96` 或（`>= 0.92` 且帧差 `<= 0.015`）；若未满全不透明但峰值 `>= 0.45` 且升幅 `>= 0.16`，找达 `peak - 0.025` 且平坦处。要求升幅 `span >= 0.14` 且无单步跌落 `> 0.08` / 总回落 `<= 0.25*span`。
   - **单帧过渡**（`stable_idx == 1`）→ `kind='single_frame'`。
   - **多帧线性 vs 非线性控制点提取 `_extract_alpha_control_points()`**：对 `>= 4` 帧坡段连接首尾弦线，找最大垂直偏差；若最大偏差 `> 0.07`（`dev_threshold`），提取最多 **2 个**分段控制点 `(pts_ms, alpha)`（第二点在 `>= 6` 帧且偏差 `> 0.07 * 0.85` 时添加），输出 `kind='nonlinear'`；否则按时长 `>= 550 ms` 判为 `'slow_linear'` 或 `'linear'`。
2. **规则轮廓路径 `_estimate_side_from_profile()`**：
   - 依赖 `analyze_discrete_trend()`（用 Theil-Sen 稳健回归拟合斜率、检验 `ease_in`/`ease_out`/`smoothstep` 曲线）：要求 `edge_fv.reliability >= 0.42`、`out_fv.visibility <= max(0.08, edge_fv.vis + 0.03)`。
   - 同样区分 `hard_cut`（`trend=='hard_cut', vis>=0.84, out<=0.08`）、`single_frame`（`0.04<=edge<=0.78, next>=0.84, rel>=0.55`）与多帧 `linear`/`slow_linear`/`nonlinear`/`crossfade`（要求 `trend.reliability >= 0.55, span >= 0.16`）。
3. **无平台单峰短句兜底**（`estimate_track_fades()` 449–504 行）：若入/出场均为 `'unknown'` 且长度 `>= 5` 帧、存在 `>= 0.65` 且 `support >= 0.80` 的清晰内峰（首尾均 `<= 0.65*peak` 且单调），分别生成 `kind='no_plateau'` 的入/出场斜坡。

### 8.4 SRT 与 ASS 导出及双区合并
1. **双区合并策略**（`Video._generate_subtitles()` 1618–1630 行）：
   - `subtitle_format == 'ass'` 或任一区存在同区内部重叠或 Zone1/Zone2 对齐方式不同 → 保留独立事件并按 `index_start` 排序（ASS 共享对齐时自动计算多区 `\pos(x,y)` 防重影）。
   - 否则（SRT 且对齐相同且无同区重叠）→ `_merge_dual_zone_subtitles()` 按起止帧并集切片，同一时段合并文本为 `\n` 连接，并过滤 `< min_subtitle_duration_sec`。
2. **SRT 导出**：取 `_get_subtitle_ms_times()`（有 `visible_start/end` 则直接用，否则用 `frame_timestamps` 减去 `start_time_offset_ms`），经 `get_srt_timestamp_from_ms()` 截断/转毫秒 `HH:MM:SS,mmm`。
3. **ASS 量化与动画分支**（`ass_export.py`）：
   - **帧安全厘秒 `_frame_safe_cs()`**：`cs = max(0, math.floor((ms + 1e-4) / 10.0))`；若存在 `time_base` 且因浮点乘 `1000` 截断风险导致 `int(pts * tick * 1000) < cs * 10`，且上一帧不越界，则回退 `cs - 1`；强制 `base_end >= base_start + 1`。
   - **统一对齐淡入起点 `_aligned_fade_in_start_cs()`**：对多帧淡入且已知前一不可见帧 `prev_frame_ms` 时，按线性外推零透明时刻 `t_zero`，在 `(prev_frame_ms, start_ms]` 且 `>= prev_end_cs` 范围内计算一致的 `aligned_start_cs`，消除各动画分支间厘秒跳变；硬切、单帧渐变或紧贴切点保持 `base_start_cs`。
   - **三选一动画标签 `_build_animation_tags()`**：
     - **Branch 1 (`\fad(t_in, t_out)`)**：要求激活侧均为多帧 `linear`/`slow_linear`（`frame_count >= 2`）且存在对应参考帧、无越界且 libass 首尾帧实际渲染透明度与估计值误差 `<= 0.12`（入）/ `<= 0.14`（出）、比例 `>= 0.55`。
     - **Branch 2 (分段 `\alpha + \t`)**：任一激活侧为 `nonlinear` 且存在 `control_points` 或 `midpoint`，输出 `\alpha&H..&` + 2–3 段 `\t(t_a,t_b,\alpha&H..&)`。
     - **Branch 3 (`\fade(a1, 0, a3, t1, t2, t3, t4)`)**：兜底分支，保留边缘非零透明度（`max(8, _alpha_byte)`，最大 245）与精确硬切边界。

---

## 9. 阶段 8：诊断日志与离线回放机制

### 9.1 入口模块与核心函数
- `CLI/videocr/diagnostics.py`：`resolve_log_level()`、`DiagnosticLogger`、`inspect_managed_run()`、`cleanup_managed_runs()`、`_safe_rmtree_no_reparse()`。
- `CLI/videocr/log_query.py`：`list_runs()`、`query_run()`、`load_run_for_replay()`、`replay_run()`。

### 9.2 日志分级、目录隔离与各阶段落盘清单
- **受管目录**：`<log_root>/managed_runs/run_<YYYYMMDDTHHMMSS>_<hex8>/`。通过 `.videocr_run.json`（含 `managed_by='videocr_diagnostics'`、`pid`、`process_create_time`）+ OS 排他锁 `active.lock` + 重解析点/符号链接/Junction 拒绝检查保护安全，在 `finalize()` 时仅保留最近 **`3`**（`DEFAULT_RETENTION_COUNT`）次已结束的受管运行；I/O 失败自动降级（`degraded=True`）不中断主流程。

| 产物文件 | `off` | `basic` | `enhanced` | `--refinement_debug` | 写入阶段与核心字段 |
|---|---|---|---|---|---|
| `.videocr_run.json` / `active.lock` | — | ✓ | ✓ | — | 初始化/退出；运行身份锁与状态 |
| `run_summary.json` | — | ✓ | ✓ | — | 阶段 0/1/2/3/5/7 汇总：环境、GPU、视频属性、模型、`effective_config`、`ml_boundary`、`counts`、`performance`、`export` |
| `events.jsonl` | — | ✓ | ✓ | — | 全阶段里程碑事件（`ocr_failed`、`hayai_decisions_summary`、`rescue_completed` 等） |
| `subtitles.jsonl` | — | ✓ | ✓ | — | 阶段 4/7：`cue_initial`、`split_event`、`merge_decision`、`deleted_event`、`track_lifecycle`、`dual_zone_segment`、`exported_subtitle` |
| `refinement_candidates.jsonl` | — | ✓（关键帧） | ✓（全窗） | — | 阶段 5：`anchor_rejected`、`edge_decision`、`pair_competition`、`seam_decision`、`candidate_frame`（5 类状态：`accepted` / `accepted_then_overridden` / `rejected` / `computed_unused` / `uncomputed`） |
| `ml_endpoints.jsonl` | — | 仅无曲线（若开 ML） | ✓（含 `ml_alpha_curve`） | — | 阶段 6（懒打开）：每个端点的 `rule_boundary`、`ml_raw_boundary`、`ml_boundary`、`ml_shift_llr`、`ml_risk_score`、`fallback_reason`、`applied` |
| `observations.jsonl` | — | — | ✓ | — | 阶段 1/2/3：`frame`（门控分/跳过原因）、`detection`、`ssim_group`、`recognition`（含 `hayai_lines`） |
| `replay_state.json` | — | — | ✓ | — | 阶段 3 末：完整序列化视频几何/PTS/分组/OCR 原始输出，用于离线回放 |
| `detection_input/`、`detection_output/`、`recognition_input/` | — | — | ✓ | — | 阶段 2/3；Hayai 不生成 `recognition_input` JPG，而在 `hayai_lines/` 下落盘行 PNG 与 `decisions.jsonl` |
| `recognition_output/` | — | — | ✓（PaddleOCR） | — | 阶段 3（仅 PaddleOCR；即使关闭日志但开 `--refinement_debug` 也会写至临时目录读取 `dt_polys`） |
| 自定义 JSONL 路径 | — | — | — | ✓（独立） | 阶段 5 末 `_write_debug()` 写入：`run`/`frame`/`recognition`/`track`/`visibility`/`boundary`/`response` |

### 9.3 离线回放机制（`log_query.py`）
- **切入点**：从 **阶段 3 末 / 阶段 4 起点**切入。
- **复用的缓存**（来自 `enhanced` 模式 `replay_state.json` + `run_summary.json`）：`validated_zones`、`frame_timestamps`、`source_pts`、`display_origin`、`time_base`、`terminal_ms`、`range_end_ms`、`empty_frames_meta`、`surviving_frames_meta`、`recognition_meta`、`ocr_outputs`；同时 `load_run_for_replay()` 与 `replay_run()` 从 `effective_config` 恢复 `boundary_model`、`boundary_model_path` 与 `ass_review_hints`（兼容不含这些字段的旧日志，分别默认 `'off'` 与 `False`，并支持通过 `replay_run(..., boundary_model=..., ass_review_hints=...)` 显式覆写）。直接重建 `Video`、`PipelineObservations` 与 `pred_frames_zone1/2`。
- **跳过的步骤**：完全跳过阶段 1（首轮解码与变化门控）、阶段 2（DET 检测、拼图、紧框分组与行裁图）、阶段 3（OCR 模型推理与 Hayai `decide()`）。**注意**：若开启了边界恢复，阶段 5/6 仍需读取原视频（`video_path` 或 `--video` 覆盖路径）执行 `WindowFrames` 像素回读与特征提取；`basic` 日志因无 `replay_state.json` 不支持回放。

---

## 10. 现行源码与旧文档核对差异备忘

在核对当前源码与此前旧版文档（`docs/zh/cli.md`、`docs/zh/diagnostic-logging.md`、`ROADMAP.md` 等）时曾发现以下版本演进差异，均已在本文及对应中英文文档按源码口径同步修正：
1. **SSIM 默认值与紧框 SSIM 参数化**：`docs/zh/cli.md`（194 行）仍记载 `--ssim_threshold` 默认 `94` 且未收录 `--tight_ssim_threshold`；当前源码（`CLI/videocr/frame_change.py`、`CLI/videocr_cli.py`）已将 `DEFAULT_SSIM_THRESHOLD` 调为 `90`，并将 Step 2b 紧框 SSIM 从硬编码 `85` 抽离为 `--tight_ssim_threshold`（默认 `80`）。
2. **ML 边界模型与复核提示参数**：`docs/zh/cli.md` 与 `docs/ml_boundary_and_alpha_plan.md` 尚未全面更新 `--boundary_model`（`off|shadow|active`，CLI 开恢复且权重存在时自动默认 `active`）、`--boundary_model_path`、`--ass_review_hints` 及 GUI 对应控件 `--use_ml_boundary` 与 `--ass_review_hints`。
3. **GUI 日志默认与清单**：`docs/zh/diagnostic-logging.md`（11 行）称新 GUI 配置默认开启增强模式，但当前 `VideOCR.py:1333` `get_default_settings()` 中 `--save_ocr_logs` 默认为 `False`（仅当迁移无 `--save_ocr_logs` 且无 `--save_ocr_images` 的旧 INI 时才默认 `True`），且其目录清单（17–29 行）未列出新增的 `ml_endpoints.jsonl`。
4. **ASS Effect 复核文案细分**：`ROADMAP.md`（244 行）概括为写入 `建议复核时间轴`，实际 `ass_export.py` `format_review_effect()` 会按原因细分为 `待复核(短残句)`、`待复核(入场+出场)`、`待复核(入场)`、`待复核(出场)`，仅其余未知原因回退至 `建议复核时间轴`。
5. **Frame 缓存上限**：`WindowFrames` LRU 上限已由早期 `48 MB` → `256 MB` 提升至当前源码的 `384 MB`。

---

## 三、横向专项：典型场景机制速查矩阵

### A. 硬切类（Hard Cut）

| 场景 | 触发条件 | 经手函数 | 核心判定与阈值 | 最终结果 / 兜底 |
|---|---|---|---|---|
| **1. 静态背景单帧硬切首帧** | 第 0 帧即清晰字幕或无过渡单帧出现 | `process_ssim_group()`、`pick_best()`、`StrokeTemplate.response()`、`_scan()`、`_estimate_side_from_alpha/profile()` | 若分组 `>=2` 帧，`pick_best()` 避开首帧选内部帧；`build_template()` 需外侧 `background_count` 建静区；`_scan()` 至首帧前即遇 `level == 0` 背景（`'visible_strokes_then_background'`） | 精确锁在首帧；ML `a_edge >= 0.90, a_out <= 0.08` 判 `hard_cut`；若第 0 帧即为视频起点无外帧，`fade_in` 保持 `'unknown'` 不强加动画 |
| **2. 常规硬切** | 前帧全背景、下一帧高透明度直接出现或消失 | `_scan()`、`review_one_frame_boundaries()`、`_estimate_side_from_alpha/profile()` | 2B 预检 `r_in0 >= 0.48` 直接记 `'not_fade_slope'` 跳过不重解码；`fade_estimation` 检出 `a_edge >= 0.90`（或 `vis >= 0.84`）且外侧 `<= 0.08` | `FadeEstimate(status='hard_cut', duration_ms=0.0)`；`ass_export.py` 不写入 `\fad`/`\fade`，保留精准厘米秒截断 |
| **3. OCR 晚检的真硬切** | DET/门控漏掉硬切前 1–N 帧，使 OCR 起点滞后于实际出现帧 | `_scan()`、`_is_hard_cut_exterior_subplateau()`、`MLBoundaryRefiner.refine_zone()` | 外侧连续像素呈满幅或高稳定平台（`level == 2`）而非低幅悬崖，`_is_hard_cut_exterior_subplateau` 不误截断；`_scan()` 一路回溯到真正跌入 `level == 0` 为止；ML 若外扩段 `LLR >= 3.0` 且非空白/零校准平台则采纳 | 找回全部漏检硬切前帧；若跨度超出 `450 ms` 则自动分段扩窗至 `1500 ms` |
| **4. 硬切外侧背景纹理伪平台** | 字幕外侧背景持续呈 3–12 帧静态低幅纹理/暗字残影后突降至纯背景 | `_is_hard_cut_exterior_subplateau()`、`MLBoundaryRefiner.refine_zone()`、`_assess_track_review_risk()` | 规则层检测单帧跌落（`prev >= 0.85 & val <= 0.86 & drop >= 0.14` 维持 `>=3` 帧，或 `val < 0.78 & drop >= 0.12` 维持 `>=4` 帧）且平坦（`|Δ| <= 0.015`）后接 `level == 0` → 止于 `'hard_cut_exterior_cliff'`；ML 侧触发 `'hard_cut_cliff_expand_veto'` | 规则层停在悬崖前真硬切帧；ML 禁止外扩越过悬崖，且 R3 豁免不误报大位移风险 |

### B. 渐变类（Fade）

| 场景 | 触发条件 | 经手函数 | 核心判定与阈值 | 最终结果 / 兜底 |
|---|---|---|---|---|
| **5. 常规线性淡入淡出** | 首尾呈稳定单调递增/递减，持续约 100–500 ms | `_scan()`、`review_one_frame_boundaries()`、`_estimate_side_from_alpha/profile()`、`_build_animation_tags()` | 弱响应 `level == 1` 停留 `<= 78 ms`；2B 借 Path A（`v_out >= max(0.018, 3.8*q_mad)`）或 Path B 补回最淡第 1 帧；`ass_export` Branch 1 验证与 libass 误差 `<= 0.12 / 0.14` | 输出统一对齐零点的 `\fad(t_in, t_out)`；若起始透明度偏差大则转 Branch 3 `\fade(...)` |
| **6. 极快 1–2 帧渐变** | 仅 1 帧半透明过渡即达平台，或 2 帧渐变 | `_scan()`、`review_one_frame_boundaries()`、`_estimate_side_from_alpha()`、`ass_export.py` | 1 帧过渡时 `trend.kind == 'single_frame'` 或 ML `stable_idx == 1`；`ass_export` Branch 1 因 `frame_count < 2` 否决 `\fad`，`_aligned_fade_in_start_cs()` 保持原起帧不变 | 走 Branch 3 输出 `\fade(a1, 0, a3, t1, t2, t3, t4)`，保护首帧非零透明度及不外溢 |
| **7. 超慢淡入淡出（60fps 长斜坡）** | 渐变超 `78 ms` 预算（如 500–2800 ms）或外侧样本已被坡段污染 | `build_template()`、`_process_edges()`、`review_slow_fade_edges()`、`extract_endpoint_sequence()` | `build_template` 自动剔除单调污染前簇；`far_recalibration` 补采 `{560..1490} ms` 远背景；2A 计算内侧斜率并设 `adaptive_budget`（`95..360 ms`）向外扫最多 `2800 ms` 找 6 帧静尾重定标；ML 自动扩窗至 `256` 帧 | 还原完整长渐变并由 `_estimate_side_from_alpha` 归为 `'slow_linear'`；若触及搜索窗限制则由雷达 R1/R3 提示复核 |
| **8. 非线性缓入 / 缓出** | 透明度曲线明显偏离直线（如 `ease_in`/`ease_out`/`smoothstep`） | `analyze_discrete_trend()`、`_extract_alpha_control_points()`、`_build_animation_tags()` | 规则层：`trans_frames >= 4`、中点偏离 `>= 0.11`、非线性 RMSE `<= 0.085` 且 `< 0.65 * lin_rmse`；ML 层：弦线最大偏差 `> 0.07` 提取 1–2 个控制点 | 走 `ass_export` Branch 2 输出 `\alpha&H..&` + 2–3 段连续 `\t(t_a, t_b, \alpha&H..&)` |
| **9. 淡变期间发生镜头硬切** | 淡入/淡出尚未结束时画面背景突然切换 | `_scan()`、`review_slow_fade_edges()`、`review_one_frame_boundaries()`、`_diagnose_blank()` | `_frame_l1_diff(im, prev_im) > 38.0`（`_diagnose_blank` 为 `> 42`）触发 `'scene_cut_veto'` 立即中止外扩；`_scan()` 上背景突变使控制响应 `control` 飙升或 `level == 0` 停止 | 边界截断于切镜处，不跨越镜头错误延伸；动画估计若无稳定平台或外背景突变则退回 `'unknown'` |

### C. 邻轨与换句类（Neighbor & Transition）

| 场景 | 触发条件 | 经手函数 | 核心判定与阈值 | 最终结果 / 兜底 |
|---|---|---|---|---|
| **10. 零间隔无缝换句** | 句 A 消失瞬间句 B 紧接出现，原始/初扫有交叉或错 1 帧 | `_resolve_pair()`、`_review_touching()`、`_joint_overlap_split()` | `_resolve_pair` 用 `_ordered_boundary` 在共有与独有笔画上找单点切割；`_review_touching` 用 `independent_levels()`（高对比无干扰独有笔画），一侧 `[0.075, 0.65]` 对侧 `<= 0.035` 时微调 `±1` 帧；ML 联合切分以 `eps=0.02` 求最大联合似然切点 | 精确零间隙换句 `A.end == B.start`；`ass_export` 设 `min_safe_cs >= prev_end_cs` 防止两句在同 1 帧闪烁重叠 |
| **11. 1–3 帧极窄真空白** | 句 A 与句 B 间存在真实无字空白 | `_resolve_pair()`、`_diagnose_blank()`、`review_one_frame_boundaries()` Pass 2、`MLBoundaryRefiner` | `_ordered_boundary` 原生支持 `A*, blank*, B*` 三段；2B Pass 2 检查 1–2 帧空隙若双侧均有强单边证据（不把 2 帧一次抹平）；ML 联合切分在 `orig_le <= orig_rs` 时启用非侵占护栏，当两句均未后退时互不越过对方规则边界 | 真空白得以保留；仅当明确误漏 1 帧单边渐尾/起时才精确补回 1 帧 |
| **12. 交叉淡化（Crossfade）** | 句 A 淡出的同时句 B 已开始淡入，存在真重叠帧 | `_distinct_evidence()`、`_resolve_pair()`、`ml_boundary.py` | 仅当 `distinct.crossfade_ok`（`bg>=1`, 独有块 `>=25%`, 互扰 `<= 0.68`）且连续 `>= 2` 帧满足 `min(dx, dy) >= 0.21` 且 `min(x, y) >= 0.04` 放行 `'independent_crossfade'`；若同区按设计禁止非交叉重叠，ML `_joint_overlap_split` 会切分 | 满足严格独有笔画交叠条件时输出 `A.end > B.start` 真实交叠（记录 `crossfade` 状态）；否则按设计保守切分防止粘连 |
| **13. 真实双行共存** | 同 Zone 内两条不同字幕同时停留不同位置（如上方注释+下方对白） | `_bridge_anomalous_fragments()`、`refine_tracks()`、`_dedupe_overlapping_duplicate_tracks()`、`MLBoundaryRefiner` | 若中间/共存轨不与主轨框相交且具备 `verified` 或 `_has_independent_text_evidence`（`>=2` 帧复现 `level==2`），则成对加入 `coexisting` 集合；`_resolve_pair`、后置去重与 ML 重叠切分全程跳过 `coexisting` 对 | 保留真实双行共存在时间轴上的并发重叠（但若原未发生桥接而是单区独立长双行，仍可能受限于顺序单轨竞争，推荐用双 Zone 分离） |
| **14. 共享前缀 / 笔画干扰** | 两句文字高度相似或含大量共有汉字/假名（如「明天见」vs「明年见」） | `partition_candidates()`、`_reconcile_tentative_splits()`、`distinct_strokes()`、`_resolve_pair()`、`_retry_switch()` | `distinct_strokes()` 剥离余弦 `>= 0.57` 的共有笔画；若残余块不足（`<16` 像素/块或 `<32` 像素）或矩阵行列式 `< 0.20 * xa * yb`，记 `'ambiguous_shared_strokes'` 于 `b.original[0]` 暂切；`'T'` 开关下 `_retry_switch` 于 `±220/±385 ms` 重建局域模板复核 | 稳定区分共享前缀边界；无法提取独立笔画时保守回退原界并由雷达 R4 标记 `zero_bg_contested` |

### D. OCR 抖动与脏数据类（Noise & Artifacts）

| 场景 | 触发条件 | 经手函数 | 核心判定与阈值 | 最终结果 / 兜底 |
|---|---|---|---|---|
| **15. 标点变体拆段** | 淡入/淡出边缘少读/多读标点（如 `・鈴瑚?` vs `...鈴瑚?`）导致相似度低于 80% | `utils.punctuation_stripped_body()`、`_coalesce_short_punctuation_tracks()`（或 `_merge_short_punctuation_subtitles()`）、`_select_merged_punctuation_text()` | 去标点规范化正文一致且含字母数字；至少一侧非重叠有效时长 `<= 300.0 ms`；时间连续（恢复开：`left.end >= right.start`；关：`gap_frames == 0`）；空间 `punctuation_rects_compatible` 通过；恢复开启时还需接缝笔画连续且无满显异标点切换（`distinct.crossfade_ok` 且响应 `< 0.68`） | 合并为单轨，从实测读数中择优保留完整标点版本（不凭空生成），并保护不被 `_vote_covered_text` 回退 |
| **16. 日语大小假名交替抖动** | 长度 `>= 4` 字同句因小假名识别抖动（如 `っ`/`つ`、`ゃ`/`や`）分裂 | `_visual_identity()`、`_visual_key_folded()`、`_coalesce_tracks()`、`_merge_variants()` | `_visual_identity()` 与 `_visual_key_folded()` 当且仅当去标点长度 `>= 4` 时将 `ぁぃぅぇぉっゃゅょゎヵヶ` 折叠为大假名；短句（`<4` 字）不折叠以防语义反转；`V` 模式额外通过 `_local_stability()` 像素检验折叠单个变异 | `>=4` 字抖动在 `_coalesce_tracks` 自动合并（且短句受保护）；通过 `finalize_text` / 投票选出多数稳定字形 |
| **17. 淡入期缩框导致几何不匹配** | 淡入初/淡出末半截出现导致 DET 框面积缩小，`_looks_alike()` 宽比超出 `[0.72, 1.38]` | `_same_line_fade_box_overlap()`、`_merge_track_pair(..., prefer_wider_opening=True)` | 当 `_visual_key_folded` 完全一致且存在互桥与高重叠（`>=70%` 或 `<=3f` 碎片 `>=50%` 且 `>=2f`），放宽纵中心 `<= max(12, 0.55*h)`、纵重叠 `>= 0.35`、高比 `>= 0.45`、横重叠 `>= 0.45`；合并时按面积 `>= 1.25×` 优先换用宽框完整锚点 | 成功合并淡入缩框拆分轨，并保留宽框完整模板重新评估边界，避免残缺框吞字 |
| **18. 极短残句 / 1 帧残影 / 误识别** | 1–2 帧或 `<= 85 ms` 的低支持孤立读取、背景误检或首尾残字 | `_assign_fragments()`、`_covered_fragments()`、`_bridge_anomalous_fragments()`、`_inspect_short()`、`_assess_track_review_risk()` | `<= 300 ms` 残片且被邻轨强笔画覆盖则吸收为 `fragment` / `strong_full_coverage`；`<= 150 ms` 未验证异常点被已验证邻轨覆盖则吸收；`'M'` 下 1 帧背景跟随移动则剔除；若真实存在未吸收且 `<=2f` / `<=85ms` 低背景/无模板，触发雷达 `short_residual_fragment` | 假残句被吸收或过滤；真短句（`min_subtitle_duration` 为 0 时）得以保留并在 ASS 标 `待复核(短残句)` |
| **19. 静止高纹理背景伪平台** | 字幕消失后复杂背景纹理持续激发部分模板块或低幅响应 | `_scan()` 中的 `stationary_partial_support` / `uncalibrated_background_plateau`、`_check_physical_shift_guardrail()`、`trim_zero_visibility_tail_plateau()` | Hayai 连 4 帧 `support < 0.65` 且平稳 `ptp < 0.02` 截断；或 `bg == 0` 连 4 帧 `< 0.78` 平稳截断；`trim_zero_visibility_tail_plateau` 裁剪竞争/窄空隙尾部 `<= 4` 帧零可见度平坦尾巴；ML 护栏拒绝 `cal_p75 < 0.03` 平坦背景外扩；雷达 R2 标记可疑 | 规则层及时截断于进入伪平台之前；极少数遗留高幅度静态背景伪平台由雷达 R2/R3 标出复核 |

### E. 异常与降级类（Degradation & Edge Cases）

| 场景 | 触发条件 | 经手函数 | 核心判定与阈值 | 最终结果 / 兜底 |
|---|---|---|---|---|
| **20. VFR / 重复 PTS / 非零起点** | 可变帧率、多帧相同 PTS 或 `container.start_time != 0` | `pyav_adapter.get_video_properties()`、`Video.run_ocr()`、`WindowFrames`、`refine_tracks()`、`_frame_safe_cs()` | 全程基于每帧真实 `PTS` 计算时间间隔与 `WEAK_MS=78 ms`；`observations` 启用时禁用首部 seek 以记录 `display_origin`；`WindowFrames` 在重复 PTS 时降级 `seekable=False` 重开顺序读；若出现严格倒退 PTS（`a > b`）则 `refine_tracks()` 返回 `None`；`_frame_safe_cs()` 防 FFmpeg 浮点厘秒截断越界 | 非零起点偏移在导出时准确减去；VFR/重复 PTS 正常工作；仅逆序时间戳回退传统 `_process_single_zone` |
| **21. 模板定标失败（`bg_count==0` / 有效块 `< 2`）** | 全程无静背景、剧烈动态背景或短词字形块不足 | `build_template()`、`_process_edges()`、`StrokeTemplate.response()`、`MLBoundaryRefiner.refine_zone()` | `build_template` 有效块 `< 2` 或未覆盖全行返回 `None`；`clear_count < 2` 且复现不足置 `template=None`；`bg_count < 2` 或 `nv < 3` 时 `response()` 切换 `conservative=True`（提高 `strong`/`weak` 门槛）；ML `valid_count < 8` 触发 `'insufficient_valid_frames'` 回退 | 无法建模板时保留原始 OCR 边界并记 `verified=False`；低背景模板切换保守门槛并触发雷达 R4 `zero_bg_contested` |
| **22. 触达搜索窗或视频首尾极限** | 淡变超出 `1500 ms` 上限，或字幕跨越第 0 帧 / 末帧 | `_scan()`、`_process_edges()`、`_estimate_side_from_alpha/profile()`、`_assess_track_review_risk()` | `_scan()` 达 `lo` 或 `hi-1` 设 `uncertain=True, reason='video_or_window_limit'`，`_process_edges` 最多扩至 `LIMIT_MS=1500 ms`；`fade_estimation` 在视频首尾（`edge_f <= 0` 或 `>= total-1`）拒绝对外推，返回 `'unknown'`；`R1` 在非视频首尾的窗极限触达时触发雷达 | 不越界编造动画，在视频首尾安全截断；中途触及 `1500 ms` 搜索上限时标 `video_or_window_limit` 提醒人工复核 |
