# VideOCR-FadeEnhanced · Diagnostic logs

[中文](zh/diagnostic-logging.md) · [Features](features.md) · [Architecture](architecture.md) · [CLI](cli.md) · [Hayai](hayai.md) · [Benchmarks](benchmarks.md) · [Limitations](known-limitations.md)

## Select a level

- **Off** (`--log_level off`) creates no managed run. Console output and separate `--refinement_debug trace.jsonl` remain independent.
- **Basic** records settings, environment, timings, decisions, key boundary candidates and exported text without saving OCR images.
- **Enhanced** adds per-frame observations, detailed measurements, replay state and available images. Paddle can produce annotated images. Lens has detection images only. Hayai stores line crops.

Fresh GUI settings enable Enhanced. Check the preset Windows directory before processing and choose a writable private folder. Clearing Save OCR logs passes Off. In legacy INI files an explicit image switch is inherited, including false, and an existing image directory supplies a missing log directory.

CLI defaults to Off unless `--save_ocr_images true` selects Enhanced. Explicit `--log_level` wins. `--log_dir` overrides `--ocr_images_output_dir` (default `ocr_images`).

## Files and retention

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

Files vary by engine and stage. Read the summary first, follow cue IDs and merge decisions in subtitles, then inspect candidate frames and observations. A proposal may be rejected. Check the applied decision and exported time.

Managed cleanup normally keeps the latest three finished runs. Ownership manifests, locks and link checks protect active or unrelated folders. Old unmanaged archives are outside rotation. Copy important cases elsewhere before another run. Failed cleanup can leave more runs.

## Inspect locally from the source root

```powershell
$env:PYTHONPATH = "CLI"
python -m videocr.log_query ocr_images --list
python -m videocr.log_query ocr_images --summary --sub-index 3 --boundary-proposals --frames-detail
python -m videocr.log_query ocr_images --frame 144 --rejected-merges
python -m videocr.log_query ocr_images --replay --video example.mp4
```

Use a specific run directory to avoid selecting the latest. Cue numbers start at 1, source frames at 0. Replay uses saved state and may need the matching video. It cannot replace fresh detection. Even Basic may reveal paths, hardware, timing and dialogue. Review JSONL, images and filenames locally before sharing any excerpt.
