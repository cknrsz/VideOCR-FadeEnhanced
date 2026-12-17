# VideOCR-FadeEnhanced · 诊断日志

[English](../diagnostic-logging.md) · [新增功能](features.md) · [工作原理](architecture.md) · [命令行](cli.md) · [Hayai](hayai.md) · [实测](benchmarks.md) · [局限](known-limitations.md) · [详尽流程](../workflow_detailed.md)

## 选择级别

- **关闭**（`--log_level off`）不建立受管目录。控制台与单独的 `--refinement_debug trace.jsonl` 不受影响。
- **基础**记录设置、环境、耗时、处理决策、主要边界候选和导出文本，不保存 OCR 图像。
- **增强**另存逐帧观测、详细测量、回放状态和可用图像。Paddle 可保存标注图，Lens 只有检测图，Hayai 保存文字行裁图。

新 GUI 配置默认不勾选「保存 OCR 诊断日志」（传入 `--log_level off`），日志级别下拉框默认项为「增强模式」（勾选开关后生效）。运行前请核对预设的 Windows 目录，选择可写的私人目录。迁移旧 INI 时，显式存在的 `--save_ocr_images`（含关闭状态 `False`）会被继承，缺少 `--log_dir` 时沿用 `--ocr_images_output_dir`；仅当旧 INI 同时缺少 `--save_ocr_logs` 和 `--save_ocr_images` 时，迁移才默认开启日志（`enhanced`）。

CLI 默认关闭，旧参数 `--save_ocr_images true` 会选增强。显式 `--log_level` 优先。`--log_dir` 优先于 `--ocr_images_output_dir`（默认 `ocr_images`）。

## 文件与保留

```text
<root>/managed_runs/run_<timestamp>_<id>/
  .videocr_run.json
  run_summary.json
  events.jsonl
  subtitles.jsonl
  refinement_candidates.jsonl
  ml_endpoints.jsonl             (启用 ML 且评估端点时生成；仅增强模式含曲线)
  observations.jsonl             (enhanced)
  replay_state.json              (enhanced)
  detection_input/ detection_output/
  recognition_input/ recognition_output/
  hayai_lines/ requests.jsonl, results.jsonl, decisions.jsonl, PNG
```

文件按引擎和处理阶段生成。先看 `run_summary.json`（含 `ml_boundary` 汇总块：`mode`、`model_path`、`model_sha256`、`endpoints_evaluated`、`endpoints_applied`、`fallback_counts`、`review_flagged_cues`、`total_exported_cues`、`review_flagged_rate` 及 `ass_review_hints_enabled`），再按字幕 ID 在 `subtitles.jsonl` 追踪合并决策与复核状态，最后查 `refinement_candidates.jsonl`、`ml_endpoints.jsonl`（记录各端点的规则/ML 边界、`ml_shift_llr`、`ml_risk_score`、`fallback_reason`、`applied`、复核字段，增强模式另含 `ml_alpha_curve`）与 `observations.jsonl`。提议可能被拒绝或被物理护栏否决，请核对实际采纳情况和导出时间。

受管清理通常保留最近三次已结束的运行。归属清单、锁和链接检查保护活动任务及无关目录。旧非受管归档不参与轮换。重要案例请提前另存，清理失败可能保留更多。

## 从源码根目录本地查询

```powershell
$env:PYTHONPATH = "CLI"
python -m videocr.log_query ocr_images --list
python -m videocr.log_query ocr_images --summary --sub-index 3 --boundary-proposals --frames-detail
python -m videocr.log_query ocr_images --frame 144 --rejected-merges
python -m videocr.log_query ocr_images --replay --video example.mp4
```

可指定具体运行目录避免默认选到最新记录。字幕编号从 1、原片帧号从 0 开始。离线回放会从 `effective_config` 恢复 `boundary_model`、`boundary_model_path` 与 `ass_review_hints`（旧日志缺字段时默认 `'off'` 与 `False`），依赖已保存状态并可能需要对应原片，无法替代重新检测。基础日志也可能泄露路径、硬件、时间和台词。分享片段前请在本地逐项检查 JSONL、图像和文件名。
