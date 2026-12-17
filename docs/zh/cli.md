# VideOCR-FadeEnhanced · 命令行版本（CLI）使用说明

[English](../cli.md) · [新增功能](features.md) · [工作原理](architecture.md) · [Hayai](hayai.md) · [诊断日志](diagnostic-logging.md) · [实测](benchmarks.md) · [局限](known-limitations.md) · [详尽流程](../workflow_detailed.md)

适用于 **当前增强版（1.7.0）**。命令和默认值以本项目的 Windows 便携版为准。命令行可以直接读取视频中的硬字幕，生成 SRT 或 ASS 文件，无需先打开图形界面。

## 使用说明

### Windows

完整解压便携包，在 `videocr-cli.exe` 所在目录打开 PowerShell。请保留同目录下的模型、辅助程序和 `hayai` 等文件夹。查看所有可用参数。

```powershell
.\videocr-cli.exe -h
```

以下示例假设视频已放在 `example.mp4`。请替换为自己的路径，并提前创建字幕输出目录。**请为输出指定独立的文件名**，避免覆盖已有字幕或原视频。相对路径从终端当前目录算起。

### Linux 与 Docker

如果使用 Linux 版本，在解压目录运行 `./videocr-cli.bin -h`。后面的示例可将 `.\videocr-cli.exe` 换成 `./videocr-cli.bin`，同时改用 Linux 路径。

Dockerfile 用于本地构建。上游镜像不代表增强版，Linux 和 Docker 增强功能本轮未验证。源码环境可从根目录运行 `python CLI/videocr_cli.py -h`，详见[环境说明](benchmarks.md)。

## 示例用法（Windows）

每条命令都可以单独运行。第一次建议先截取一小段时间试跑，确认文字、位置和时间轴都合适，再删除 `--time_start` 和 `--time_end` 处理整片。

### 1. 最简用法，提取英文字幕

```powershell
.\videocr-cli.exe --video_path "example.mp4"
```

仅 `--video_path` 必填。默认使用 CPU、本地 PaddleOCR 和画面下方三分之一区域，在当前目录生成 `subtitle.srt`。CLI 有自己的默认值，请将需要的设置直接写进命令。

### 2. 提取指定时间段内的中文字幕

```powershell
.\videocr-cli.exe --video_path "example.mp4" --output "sample.zh.srt" --lang ch --time_start 01:20 --time_end 01:50 --use_gpu true
```

只处理第 1 分 20 秒至第 1 分 50 秒。字幕时间仍对应原视频，适合直接载入原片校对。没有可用 GPU 时，把 `--use_gpu true` 改为 `--use_gpu false`。

### 3. 提取横排日语字幕，恢复首尾并导出动画 ASS

```powershell
.\videocr-cli.exe --video_path "example.mp4" --output "example.ja.ass" --subtitle_format ass --ocr_engine paddleocr --lang japan --det_model server --rec_model hayai --use_gpu true --crop_x 0 --crop_y 816 --crop_width 1920 --crop_height 264 --frame_change_method block_mae --block_size 8 --mae_threshold 2.5 --frames_to_skip 0 --ocr_image_max_width 1500 --min_subtitle_duration 0 --refine_subtitle_tracks true --restore_fade_animation true
```

本例按 **1920 × 1080** 视频底部 264 像素设置。其他分辨率或字幕位置请调整四个裁剪参数，也可以一起删掉，使用默认区域。最短时长设为 0 可以保留极短台词，也可能留下短暂误识别。

只要 SRT 时，把输出后缀改为 `.srt`，同时删除 `--subtitle_format ass` 和 `--restore_fade_animation true`。保留 `--refine_subtitle_tracks true` 仍能恢复首尾。

### 4. 分开提取画面顶部和底部的字幕

```powershell
.\videocr-cli.exe --video_path "example.mp4" --output "zones.ass" --lang japan --crop_x 0 --crop_y 840 --crop_width 1920 --crop_height 240 --crop_x2 0 --crop_y2 0 --crop_width2 1920 --crop_height2 200 --subtitle_alignment bottom-center --subtitle_alignment2 top-center --subtitle_position any
```

以 1920 × 1080 视频为例，区域 1 读取底部，区域 2 读取顶部。两区共用语言和模型。ASS 可以分别记录两区的字幕事件，适合两行同时出现的情况。裁剪坐标决定**从哪里读**，对齐参数决定**导出后在哪里显示**。

### 5. 使用 Google Lens 识别日语

```powershell
.\videocr-cli.exe --video_path "example.mp4" --output "lens.srt" --ocr_engine google_lens --lang ja
```

程序在本地检测文字，再将相关图像发送给 Google Lens 识别，需要联网。涉及隐私的视频请使用本地识别。

### 6. 保存日志，排查某句字幕为什么提前消失

```powershell
.\videocr-cli.exe --video_path "example.mp4" --output "check.srt" --lang japan --time_start 02:10 --time_end 02:30 --frames_to_skip 0 --refine_subtitle_tracks true --refinement_debug "check.jsonl" --log_level enhanced --log_dir "VideOCR-logs"
```

`check.srt` 是字幕，`check.jsonl` 单独记录边界判断。增强日志位于 `VideOCR-logs\managed_runs` 下的本次运行目录。复现已有问题时，请沿用原来的引擎、模型、区域、过滤和拼接设置，并给目标字幕前后留出几秒。改变片段起点也可能改变帧的分组。

## 性能说明与小贴士

- 先缩小识别区域，再尝试提高识别图像宽度。尽量包含完整笔画、标点和两侧余量。
- 想减少短句漏检，先试 `--frames_to_skip 0`。如果仍有遗漏，再检查帧过滤、最短时长和检测框。
- 启用边界恢复会回看原片。关闭拼接通常也会增加处理时间，建议用同一片段分别对照。
- 用 `true` 和 `false` 写开关，避免使用 `1`、`yes` 或中文。除下文注明的三个可省值开关（`--refine_subtitle_tracks`、`--restore_fade_animation`、`--ass_review_hints`）外，布尔参数都需要跟值。
- 路径含空格时请保留双引号。参数使用两个英文短横线，名称中的下划线也要保留。
- CLI 与 GUI 默认值相互独立：两者均默认 `--frames_to_skip 1`、`--ssim_threshold 90`，但 GUI 默认使用 `block_mae`、`--ocr_image_max_width 1500`、`--max_merge_gap 0.2`、`--min_subtitle_duration 0`。

## 命令行参数说明（CLI 版本）

### 输入、输出与时间范围

- `-h`、`--help`

  显示参数帮助并退出，无需提供视频。

- `--video_path`

  **必填**。输入一个本地视频文件的路径。每次调用处理一个视频。

- `--output`

  字幕文件路径。省略时默认写入 `subtitle.srt`，指定 `--subtitle_format ass` 时写入 `subtitle.ass`。输出目录须已存在且可写。

- `--subtitle_format`

  可选 `srt`、`ass`。省略时按输出文件名判断，`.ass` 使用 ASS，其余按 SRT 处理。显式指定格式时以参数为准，文件名不会自动改后缀。

- `--time_start` 和 `--time_end`

  开始时间默认 `0:00`，结束时间默认到片尾。支持 `MM:SS` 或 `HH:MM:SS`，秒可带小数，如 `00:01:23.500`。开始时间不能晚于结束时间。

### 引擎、语言与模型

- `--ocr_engine`

  `paddleocr`（默认）在本地处理，也用于搭配 Hayai。`google_lens` 在本地检测、联网识别。Hayai 应填在 `--rec_model` 后面。

- `--lang`

  默认 `en`。两种引擎的语言代码不同，Google Lens 代码区分大小写。完整列表见[语言代码表](../../CLI/videocr/lang_dictionaries.py)。

  | 语言 | PaddleOCR | Google Lens |
  |---|---|---|
  | 英语 | `en` | `en` |
  | 简体中文 | `ch` | `zh-Hans` |
  | 繁体中文 | `chinese_cht` | `zh-Hant` |
  | 日语 | `japan` | `ja` |
  | 韩语 | `korean` | `ko` |
  | 德语 | `german` | `de` |

- `--det_model`

  文字检测模型，负责找出文字所在的区域。可选 `standard`（标准）、`server`（服务端规格，本地运行）、`manga`（漫画、动画文字）。Google Lens 也使用本地检测。

- `--rec_model`

  文字识别模型，负责读出文字。可选 `standard`、`server`、`manga`、`hayai`。Google Lens 自行完成识别。Hayai v2.7 仅适用于横排日语，需同时使用 `--ocr_engine paddleocr --lang japan`，检测选 `server` 或 `manga`，关闭方向分类，并保留完整的 Hayai 运行目录。

- `--use_server_model`

  旧版模型选择开关，默认 `false`。未单独指定的检测或识别模型默认选 `standard`，设为 `true` 后改选 `server`。显式指定的 `--det_model`、`--rec_model` 各自优先。

- `--use_gpu`

  默认 `false`，使用 CPU。设为 `true` 启用 GPU，需要匹配的发行包、显卡和驱动。使用 GPU 便携包时也要显式开启。

- `--use_angle_cls`

  默认 `false`。开启 PaddleOCR 文字行方向分类，用于处理方向异常的文字。使用 Hayai 时保持关闭。

- `--conf_threshold`

  PaddleOCR 文字识别置信度门槛，整数 0 至 100，默认 `75`。提高可排除更多低分结果，也容易漏字。此值不控制 Hayai 或 Google Lens 的识别结果。

### 识别区域与字幕位置

- `--use_fullframe`

  默认 `false`。未指定裁剪区域时读取画面下方三分之一。设为 `true` 后读取整帧，忽略两组裁剪坐标。若帧过滤也需要观察整个选区，再加 `--subtitle_position any`。

- `--crop_x`、`--crop_y`、`--crop_width`、`--crop_height`

  第一区域的左上角横坐标、纵坐标、宽度和高度，默认均未设置。原点在画面左上角，向右、向下为正，单位为像素。每组必须同时提供四个整数，宽高应为正数，矩形应在画面内。

- `--crop_x2`、`--crop_y2`、`--crop_width2`、`--crop_height2`

  第二区域，默认未设置。写法与第一区域相同。只用一个区域时省略这一组。

- `--subtitle_position`

  控制首轮帧过滤观察的位置。`center`（默认）、`left`、`right` 分别取选区中间、左侧、右侧的 30% 宽度，`any` 取整个选区。该参数对 SSIM 和 Block MAE 都有效，不改变导出位置。

- `--subtitle_alignment` 和 `--subtitle_alignment2`

  分别指定两个区域的字幕显示位置，默认不手动指定。可选以下九种对齐方式。SRT 播放器可能忽略位置标签，需要固定位置时建议使用 ASS。

  | 位置 | 左对齐 | 居中 | 右对齐 |
  |---|---|---|---|
  | 顶部 | `top-left` | `top-center` | `top-right` |
  | 中部 | `middle-left` | `middle-center` | `middle-right` |
  | 底部 | `bottom-left` | `bottom-center` | `bottom-right` |

### 帧过滤与图像处理

- `--frames_to_skip`

  每处理一帧后跳过的帧数，非负整数，CLI 与 GUI 均默认 `1`，即隔一帧取一帧。设为 `0` 时不主动跳帧，后续过滤和分组仍然有效。

- `--frame_change_method`

  首轮帧过滤方式。`ssim`（默认）比较采样区域的整体结构，`block_mae` 关注变化最明显的小块，适合只有少数字符发生变化的情况。

- `--ssim_threshold`

  SSIM 阈值，整数 0 至 100，默认 `90`。相似度高于阈值时跳过该帧。数值越高，通常保留的帧越多。使用 `--frame_change_method ssim --ssim_threshold 100` 可关闭首轮相似帧过滤，后续仍可能合并相似画面。

- `--tight_ssim_threshold`

  Step 2b 紧框分组阶段的 SSIM 相似度阈值，整数 0 至 100，默认 `80`。同一矩形组内相邻帧各行文字紧框的 SSIM 均高于该值时合并为同一识别批次；等于或低于该值时切分新批次（调高可减少文字微变被合批漏认，调低可减少重复识别）。

- `--block_size`

  Block MAE 的方块边长，单位为像素，正整数，默认 `8`。小块更容易注意到细小变化，也更容易受到噪声影响。

- `--mae_threshold`

  Block MAE 的变化门槛，范围 0 至 255，默认 `2.5`，可用小数。最明显的小块变化量超过该值才通过。与 SSIM 的调节方向相反，**降低**这个值通常会保留更多帧。

- `--brightness_threshold`

  亮度门槛，整数 0 至 255，默认不启用。压暗不超过门槛的像素，适合尝试分离暗背景上的亮字。门槛太高会抹掉暗字和淡入淡出的微弱笔画。

- `--ocr_image_max_width`

  送入 OCR 的图像宽度上限，单位为像素，正整数，默认 `720`。小字被缩得太小时可适当提高，处理量也可能增加。裁剪坐标仍按原视频填写。

- `--disable_stitching`

  默认 `false`，允许把多帧拼成一张图进行检测。设为 `true` 后逐帧独立检测，可用于排查拼接造成的漏框。它不负责关闭跳帧或相似帧过滤。

### 字幕合并与文字处理

- `--sim_threshold`

  判断两段字幕文字是否相似的门槛，整数 0 至 100，默认 `80`。值越高，一般越难合并。容易把两句相近的台词合成一句时可以尝试提高。注意区分比较画面的 `--ssim_threshold`。

- `--max_merge_gap`

  相似字幕允许合并的最大时间间隔，单位为秒，默认 `0.1`，可填非负小数。调大可能跨过真实停顿。短标点变体另有检查规则，其 0.3 秒限制针对短片段自身的持续时间。

- `--min_subtitle_duration`

  字幕最短持续时间，单位为秒，默认 `0.2`，可填非负小数。需要保留短促回应时可试 `0`，同时留意短暂的误识别。

- `--normalize_to_simplified_chinese`

  默认 `true`，对 `ch`、`zh`、`zh-Hans` 的识别结果进行繁转简。希望保留原字形时设为 `false`。日语 Hayai 不使用这项转换。

- `--post_processing`

  默认 `false`。尝试补回丢失的单词间空格，适用于英语、法语、德语、意大利语、西班牙语、葡萄牙语等，也会处理 `ch` 中的非中文片段。不能用于自动校对日语错字。

### 边界恢复与动画

- `--refine_subtitle_tracks`

  默认 `false`。开启后利用清晰字幕的笔画回看原片，尝试找回漏掉的首尾帧、处理残句和复核换句。SRT 和 ASS 均可使用。单写参数名等同于 `true`。

- `--boundary_model`

  1D-CNN 边界与透明度联合模型模式，可选 `off`、`shadow`（仅运行推理与日志评估，不改字幕结果，输出与 `off` 逐字节一致）、`active`。默认未显式指定：当 `--refine_subtitle_tracks true` 且提供了 `--boundary_model_path` 或检测到内置权重 `models/boundary_tcn_v1.npz` 时，CLI 自动设为 `active`（否则 `off`）；显式传参始终优先（GUI 开启边界恢复时默认联动勾选 ML 边界判别，对应 `active`；直接调用 Python API 时默认 `'off'`）。

- `--boundary_model_path`

  默认未设置。可选传入自定义的 `.npz` 或 `.onnx` 权重文件路径供 `--boundary_model` 使用；省略时在 `shadow`/`active` 下优先查找内置 `models/boundary_tcn_v1.npz`。

- `--restore_fade_animation`

  默认 `false`。估计渐变时长，在有足够证据时写入 ASS 动画。单写参数名等同于 `true`。必须同时输出 ASS 并开启边界恢复，否则命令会报错。

- `--ass_review_hints`

  默认 `false`。对高风险边界与极短残句在 ASS `Effect` 栏写入复核提示（如 `待复核(入场)`、`待复核(出场)`、`待复核(入场+出场)`、`待复核(短残句)`、`建议复核时间轴`）。单写参数名等同于 `true`。仅在输出 ASS 且开启边界恢复时生效；输出 SRT 或关闭恢复时静默禁用（不报错）。

- `--refinement_debug`

  默认不写。指定一个独立的 JSONL 文件路径，逐行记录恢复判断。父目录必须已存在且可写，文件不能与输入视频或输出字幕相同。未开启边界恢复时只分析，不把恢复建议应用到字幕。

### 诊断日志与系统设置

- `--log_level`

  可选 `off`（关闭）、`basic`（基础）、`enhanced`（增强）。基础日志记录配置、处理决策和输出摘要，增强日志还包含逐帧信息、图像和回放数据。默认关闭，兼容旧图片开关的情况见下文。

- `--log_dir`

  诊断日志根目录，未指定时沿用 `--ocr_images_output_dir`。父目录须已存在且可写。每次运行在 `managed_runs` 下单独保存，自动管理的目录只保留最近三次已结束的运行。重要记录请及时另存。

- `--save_ocr_images`

  兼容旧版的图片开关，默认 `false`。未指定 `--log_level` 时，设为 `true` 会启用增强日志。显式指定日志级别时以该级别为准。PaddleOCR 可保存标注图，Hayai 保存文字行裁图，Google Lens 仅保存检测图。

- `--ocr_images_output_dir`

  旧版图片目录参数，默认 `ocr_images`。新命令建议配合 `--log_level` 使用 `--log_dir`，避免同时设置两套目录。

- `--allow_system_sleep`

  默认 `false`，处理时尝试阻止系统自动休眠。设为 `true` 后遵循系统的休眠设置。容器内不主动阻止休眠。

## 常见问题

| 现象 | 建议先检查 |
|---|---|
| 提示 `unrecognized arguments` | 在当前目录运行 `.\videocr-cli.exe -h`。检查是否调用了旧版，以及参数是否拼成 `--ocr_image_max_width` |
| 选择 Hayai 后提示语言或模型不支持 | 使用 `--ocr_engine paddleocr --lang japan --det_model server --rec_model hayai --use_angle_cls false` |
| 提示输出目录不存在 | 先创建父目录，再把完整的字幕文件名传给 `--output` |
| 导出了 ASS 但没有淡入淡出 | 检查两个恢复开关是否都已打开。硬切或渐变证据不足时，程序可能不写动画 |
| 画面里有字，结果却是空的 | 先核对时间和裁剪范围。可用短片段试 `--use_fullframe true --subtitle_position any --frames_to_skip 0`，再通过增强日志检查检测图 |
| 找不到日志 | 确认 `--log_level` 为 `basic` 或 `enhanced`，并检查指定根目录下的 `managed_runs` |

命令参数错误通常返回退出码 `2`，程序捕获的配置错误返回 `1`。在 PowerShell 中可于运行后立即查看 `$LASTEXITCODE`。退出码为 `0` 表示程序正常结束，仍应检查输出文件是否包含预期字幕。

## 相关说明

- [新增功能](features.md)
- [工作原理与示意图](architecture.md)
- [Hayai 使用说明](hayai.md)
- [诊断日志与离线排查](diagnostic-logging.md)
- [命令行入口源码](../../CLI/videocr_cli.py)
