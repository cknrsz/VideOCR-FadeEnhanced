# VideOCR-FadeEnhanced

## 1.7.0

Public Windows x64 CPU and GPU release (`v1.7.0`, skipping upstream tags `v1.0.0`–`v1.6.0`).

- Refine fade and hard-cut boundaries with a bundled variable-length 1D-CNN (`models/boundary_tcn_v1.npz`, `--boundary_model`, `--boundary_model_path`, GUI `--use_ml_boundary`) guarded by physical stroke checks, hard-cut exterior cliff protection, and non-aggression neighbor splitting.
- Estimate linear and nonlinear opacity curves (`alpha_hat`) with aligned fade-in start centiseconds and piecewise `\t(\alpha)` ASS export, plus optional ASS Effect timeline review hints (`--ass_review_hints`).
- Improve track merging and speed: high-overlap shrunk fade-box same-text merging, >=4-char Japanese kana size-variant folding, updated filtering defaults (`--ssim_threshold` default `90`, `--tight_ssim_threshold` default `80`, GUI `frames_to_skip=1`), 384 MB `WindowFrames` LRU cache, and vectorized visibility/projection computation.
- Expand diagnostics (`ml_endpoints.jsonl`, `run_summary.json` `ml_boundary` summary, enhanced log replay support for ML and review hints) and Hayai worker stage progress reporting.

See [measured cases](docs/benchmarks.md), [limitations](docs/known-limitations.md), and [third-party notices](THIRD_PARTY_NOTICES.md). Experimental refinement overrides are outside the standard configuration.

## 1.0.0 (unreleased)

VideOCR-FadeEnhanced starts its own version numbering at 1.0.0. The changes below are relative to upstream VideOCR 1.6.0.

- Recover visible endpoints for SRT and ASS using source frames, presentation timestamps and evidence from adjacent cues.
- Estimate fade curves and optionally export native ASS transitions. Protect abrupt cuts and review ambiguous handovers.
- Merge short punctuation variants under timing, text and position constraints, including with recovery off.
- Select maximum block MAE or SSIM for initial filtering. Choose detection and recognition models separately, including Manga and optional offline Hayai for horizontal Japanese.
- Inspect decisions through managed diagnostic logs and replay selected steps from enhanced logs. Retain legacy image and model options.

See [measured cases](docs/benchmarks.md) and [limitations](docs/known-limitations.md). Experimental refinement overrides are outside the standard configuration. Model redistribution and independent release infrastructure remain under review.
