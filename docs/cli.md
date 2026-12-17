# VideOCR-FadeEnhanced · Command-line guide

[中文](zh/cli.md) · [Features](features.md) · [Architecture](architecture.md) · [Hayai](hayai.md) · [Diagnostics](diagnostic-logging.md) · [Benchmarks](benchmarks.md) · [Limitations](known-limitations.md) · [Workflow](workflow_detailed.en.md)

From a prepared Windows portable directory use PowerShell and keep all helper programs and models alongside the CLI. Run `.\videocr-cli.exe -h` or `--help`. For source help see [environment setup](benchmarks.md) and [the parser](../CLI/videocr_cli.py). On Linux substitute `./videocr-cli.bin` and native paths. The Dockerfile is for local builds. Upstream images do not represent this fork. Enhanced Linux and container builds are unverified.

## Examples

Replace example.mp4 with a local file. Quote paths containing spaces. Use separate output names and existing writable parent folders. Times stay relative to the source. Keep a few extra seconds around problem cues because the starting point can affect grouping.

### English with defaults

```powershell
.\videocr-cli.exe --video_path "example.mp4"
```

### Chinese excerpt on GPU

```powershell
.\videocr-cli.exe --video_path "example.mp4" --output "sample.zh.srt" --lang ch --time_start 01:20 --time_end 01:50 --use_gpu true
```

### Horizontal Japanese with animated ASS

```powershell
.\videocr-cli.exe --video_path "example.mp4" --output "example.ja.ass" --subtitle_format ass --ocr_engine paddleocr --lang japan --det_model server --rec_model hayai --use_gpu true --crop_x 0 --crop_y 816 --crop_width 1920 --crop_height 264 --frame_change_method block_mae --block_size 8 --mae_threshold 2.5 --frames_to_skip 0 --ocr_image_max_width 1500 --min_subtitle_duration 0 --refine_subtitle_tracks true --restore_fade_animation true
```

### Two zones with separate alignment

```powershell
.\videocr-cli.exe --video_path "example.mp4" --output "zones.ass" --lang japan --crop_x 0 --crop_y 840 --crop_width 1920 --crop_height 240 --crop_x2 0 --crop_y2 0 --crop_width2 1920 --crop_height2 200 --subtitle_alignment bottom-center --subtitle_alignment2 top-center --subtitle_position any
```

### Online Japanese recognition

```powershell
.\videocr-cli.exe --video_path "example.mp4" --output "lens.srt" --ocr_engine google_lens --lang ja
```

### Inspect a boundary with enhanced logs

```powershell
.\videocr-cli.exe --video_path "example.mp4" --output "check.srt" --lang japan --time_start 02:10 --time_end 02:30 --frames_to_skip 0 --refine_subtitle_tracks true --refinement_debug "check.jsonl" --log_level enhanced --log_dir "VideOCR-logs"
```

The crop examples assume 1920×1080. Adjust all four coordinates per zone. The Japanese example keeps very short replies and can also keep false positives. To obtain timed SRT instead, change the suffix and omit both the explicit ASS format and animation switch. Lens sends images to Google. Use local recognition for sensitive footage.

## Options and defaults

Use `true` or `false`. Only the three recovery and ASS hint switches (`--refine_subtitle_tracks`, `--restore_fade_animation`, `--ass_review_hints`) accept a missing value, interpreted as true. CLI defaults are independent of GUI settings (for instance, both CLI and GUI default `--frames_to_skip` to `1` and `--ssim_threshold` to `90`, while the GUI defaults to `block_mae`, `ocr_image_max_width=1500`, `max_merge_gap=0.2`, and `min_subtitle_duration=0`).

| Option | Default | Meaning |
|---|---|---|
| `--video_path` | required | One local video |
| `--output` | subtitle.srt or subtitle.ass | File in the working directory unless a path is given |
| `--subtitle_format` | inferred | .ass selects ASS, otherwise SRT. Explicit srt or ass wins without renaming the file |
| `--time_start`, `--time_end` | 0:00, end of video | MM:SS or HH:MM:SS with optional fractional seconds. Start cannot exceed end |
| `--ocr_engine` | paddleocr | Local recognition or google_lens with local detection |
| `--lang` | en | [Engine codes](../CLI/videocr/lang_dictionaries.py). Paddle lowercases input, Lens is case-sensitive |
| `--det_model`, `--rec_model` | unset | standard, server or manga. REC also accepts hayai. Lens handles its own recognition |
| `--use_server_model` | false | Legacy switch. Each unspecified model uses standard or, if true, server. Explicit selections win individually |
| `--use_gpu` | false | Requires compatible binaries and drivers |
| `--use_angle_cls` | false | Paddle line orientation classification |
| `--conf_threshold` | 75 | Paddle REC confidence, integer 0–100 |
| `--use_fullframe` | false | Overrides both crops. Without crops the default is the bottom third |
| `--crop_x`, `--crop_y`, `--crop_width`, `--crop_height` | unset | Supply all four integer source pixels, top left origin, positive dimensions |
| `--crop_x2`, `--crop_y2`, `--crop_width2`, `--crop_height2` | unset | Same for zone two. Both zones share models and language |
| `--subtitle_position` | center | center, left or right sample 30% of the width. Use any to sample the entire region |
| `--subtitle_alignment`, `--subtitle_alignment2` | unset | Output placement per zone. Combine top, middle or bottom with left, center or right using a hyphen. Prefer ASS |
| `--frames_to_skip` | 1 | Nonnegative count between samples (both CLI and GUI default to 1). Zero still allows filtering and grouping |
| `--frame_change_method` | ssim | ssim or block_mae |
| `--ssim_threshold` | 90 | Integer 0–100. Higher retains more frames. 100 disables initial SSIM filtering |
| `--tight_ssim_threshold` | 80 | Integer 0–100. Step 2b tight-box SSIM threshold for recognition grouping |
| `--block_size` | 8 | Positive integer side length in pixels for block_mae |
| `--mae_threshold` | 2.5 | Finite 0–255. A block must exceed it. Lower retains more |
| `--brightness_threshold` | unset | Integer 0–255. Suppressing dark pixels may hide faint strokes |
| `--ocr_image_max_width` | 720 | Positive integer pixel limit. Increase for small text |
| `--disable_stitching` | false | Detect frames separately. Sampling still applies |
| `--sim_threshold` | 80 | Integer 0–100. Higher makes text merging stricter |
| `--max_merge_gap` | 0.1 | Nonnegative seconds between similar cues. Large values risk bridging pauses |
| `--min_subtitle_duration` | 0.2 | Nonnegative seconds |
| `--normalize_to_simplified_chinese` | true | Traditional to simplified for ch, zh and zh-Hans |
| `--post_processing` | false | Restore spaces for English, French, German, Italian, Spanish, Portuguese and non-Chinese portions of ch |
| `--refine_subtitle_tracks` | false | Revisit visible boundaries for SRT or ASS. Missing value implies true |
| `--boundary_model` | unset | `off`, `shadow` (diagnostic only), or `active`. When omitted and `--refine_subtitle_tracks true` is set, CLI defaults to `active` if `--boundary_model_path` or bundled `models/boundary_tcn_v1.npz` exists (otherwise `off`). Explicit values always override. GUI enables it by default when recovery is on |
| `--boundary_model_path` | unset | Optional path to `.npz` or `.onnx` weights for `--boundary_model` |
| `--restore_fade_animation` | false | Requires ASS and recovery, otherwise an error. Missing value implies true |
| `--ass_review_hints` | false | Write timeline review hints into ASS `Effect` column (effective only with ASS and boundary recovery; silently ignored otherwise). Missing value implies true |
| `--refinement_debug` | unset | Separate JSONL path distinct from input and output. Analysis only when recovery is off |
| `--log_level` | unset | off, basic or enhanced. Overrides the legacy image switch |
| `--log_dir` | unset | Overrides the legacy image directory |
| `--save_ocr_images` | false | If level omitted, true selects enhanced, otherwise off |
| `--ocr_images_output_dir` | ocr_images | Legacy log root |
| `--allow_system_sleep` | false | Permit sleep. In containers the wake lock is disabled |

Examples of Paddle / Lens language pairs include japan / ja, ch / zh-Hans, chinese_cht / zh-Hant, korean / ko and german / de.

[Hayai](hayai.md) requires paddleocr, japan, horizontal text, server or manga detection and angle classification off. Try a short run first. For missed replies check sampling, minimum duration and boxes. If nothing is detected, try full-frame sampling with position any. Hard cuts or uncertain edges can omit animation even when enabled. Parser errors typically exit with 2 and caught configuration errors with 1. Check the actual subtitles even after exit 0. For premature disappearance use [diagnostics](diagnostic-logging.md) with the same crop, engine, filtering and stitching settings.
