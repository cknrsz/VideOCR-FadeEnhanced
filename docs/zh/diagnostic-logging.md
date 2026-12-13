# VideOCR-FadeEnhanced · 诊断日志

[English](../diagnostic-logging.md) · [新增功能](features.md) · [工作原理](architecture.md) · [命令行](cli.md) · [Hayai](hayai.md) · [实测](benchmarks.md) · [局限](known-limitations.md)

## 选择级别

- **关闭**（`--log_level off`）不建立受管目录。控制台与单独的 `--refinement_debug trace.jsonl` 不受影响。
- **基础**记录设置、环境、耗时、处理决策、主要边界候选和导出文本，不保存 OCR 图像。
- **增强**另存逐帧观测、详细测量、回放状态和可用图像。Paddle 可保存标注图，Lens 只有检测图，Hayai 保存文字行裁图。

新 GUI 配置默认开启增强模式。运行前核对预设的 Windows 目录，选择可写的私人目录。取消保存 OCR 日志会传入 off。旧 INI 的显式图片开关会被继承，包括关闭状态，缺少日志目录时沿用旧图片目录。

CLI 默认关闭，旧参数 `--save_ocr_images true` 会选增强。显式 `--log_level` 优先。`--log_dir` 优先于 `--ocr_images_output_dir`（默认 `ocr_images`）。

## 文件与保留

```text
<root>/managed_runs/run_<timestamp>_<id>/
  .videocr_run.json
  run_summary.json
  events.jsonl
  subtitles.jsonl
  refinement_candidates.jsonl
  observations.jsonl             (enhanced)
  replay_state.json              (enhanced)
  detection_input/ detection_output/
  recognition_input/ recognition_output/
  hayai_lines/ requests.jsonl, results.jsonl, decisions.jsonl, PNG
```

文件按引擎和处理阶段生成。先看摘要，再按字幕 ID 在 subtitles 追踪合并决策，最后查候选帧与观测。提议可能被拒绝，请核对实际采纳情况和导出时间。

受管清理通常保留最近三次已结束的运行。归属清单、锁和链接检查保护活动任务及无关目录。旧非受管归档不参与轮换。重要案例请提前另存，清理失败可能保留更多。

## 从源码根目录本地查询

```powershell
$env:PYTHONPATH = "CLI"
python -m videocr.log_query ocr_images --list
python -m videocr.log_query ocr_images --summary --sub-index 3 --boundary-proposals --frames-detail
python -m videocr.log_query ocr_images --frame 144 --rejected-merges
python -m videocr.log_query ocr_images --replay --video example.mp4
```

可指定具体运行目录避免默认选到最新记录。字幕编号从 1、原片帧号从 0 开始。回放依赖已保存状态，可能需要对应原片，无法替代重新检测。基础日志也可能泄露路径、硬件、时间和台词。分享片段前请在本地逐项检查 JSONL、图像和文件名。
