# VideOCR-FadeEnhanced · Diagnostic logs

[中文](zh/diagnostic-logging.md) · [Features](features.md) · [Architecture](architecture.md) · [CLI](cli.md) · [Hayai](hayai.md) · [Benchmarks](benchmarks.md) · [Limitations](known-limitations.md) · [Workflow](workflow_detailed.en.md)

## Select a level

- **Off** (`--log_level off`) creates no managed run. Console output and separate `--refinement_debug trace.jsonl` remain independent.
- **Basic** records settings, environment, timings, decisions, key boundary candidates and exported text without saving OCR images.
- **Enhanced** adds per-frame observations, detailed measurements, replay state and available images. Paddle can produce annotated images. Lens has detection images only. Hayai stores line crops.

Fresh GUI settings leave **Save OCR Diagnostic Logs** unchecked by default (passing `--log_level off`), while the log level dropdown defaults to Enhanced once enabled. Check the preset Windows directory before processing and choose a writable private folder. In legacy INI migration, an explicit `--save_ocr_images` setting is inherited (including `false`), an existing `--ocr_images_output_dir` supplies a missing `--log_dir`, and only an older INI with neither `--save_ocr_logs` nor `--save_ocr_images` defaults to saving logs (`enhanced`).

CLI defaults to Off unless `--save_ocr_images true` selects Enhanced. Explicit `--log_level` wins. `--log_dir` overrides `--ocr_images_output_dir` (default `ocr_images`).

## Files and retention

```text
<root>/managed_runs/run_<timestamp>_<id>/
  .videocr_run.json
  run_summary.json
  events.jsonl
  subtitles.jsonl
  refinement_candidates.jsonl
  ml_endpoints.jsonl             (when boundary_model != off and endpoints evaluated; curve only in enhanced)
  observations.jsonl             (enhanced)
  replay_state.json              (enhanced)
  detection_input/ detection_output/
  recognition_input/ recognition_output/
  hayai_lines/ requests.jsonl, results.jsonl, decisions.jsonl, PNG
```

Files vary by engine and stage. Read `run_summary.json` first (including the `ml_boundary` summary block: `mode`, `model_path`, `model_sha256`, `endpoints_evaluated`, `endpoints_applied`, `fallback_counts`, `review_flagged_cues`, `total_exported_cues`, `review_flagged_rate`, and `ass_review_hints_enabled`), follow cue IDs and merge decisions in `subtitles.jsonl`, then inspect `refinement_candidates.jsonl`, `ml_endpoints.jsonl` (per-endpoint rule/ML boundaries, `ml_shift_llr`, `ml_risk_score`, `fallback_reason`, `applied`, `review_flagged`/`review_reasons`/`review_score`, plus `ml_alpha_curve` in enhanced mode), and `observations.jsonl`. A proposal may be rejected or vetoed by guardrails. Check the applied decision and exported time.

Managed cleanup normally keeps the latest three finished runs. Ownership manifests, locks and link checks protect active or unrelated folders. Old unmanaged archives are outside rotation. Copy important cases elsewhere before another run. Failed cleanup can leave more runs.

## Inspect locally from the source root

```powershell
$env:PYTHONPATH = "CLI"
python -m videocr.log_query ocr_images --list
python -m videocr.log_query ocr_images --summary --sub-index 3 --boundary-proposals --frames-detail
python -m videocr.log_query ocr_images --frame 144 --rejected-merges
python -m videocr.log_query ocr_images --replay --video example.mp4
```

Use a specific run directory to avoid selecting the latest. Cue numbers start at 1, source frames at 0. Replay restores `boundary_model`, `boundary_model_path`, and `ass_review_hints` from `effective_config` (defaulting to `off` / `false` for older logs), uses saved state, and may need the matching video. It cannot replace fresh detection. Even Basic may reveal paths, hardware, timing and dialogue. Review JSONL, images and filenames locally before sharing any excerpt.
