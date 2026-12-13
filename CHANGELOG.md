# VideOCR-FadeEnhanced

## 1.0.0 (unreleased)

VideOCR-FadeEnhanced starts its own version numbering at 1.0.0. The changes below are relative to upstream VideOCR 1.6.0.

- Recover visible endpoints for SRT and ASS using source frames, presentation timestamps and evidence from adjacent cues.
- Estimate fade curves and optionally export native ASS transitions. Protect abrupt cuts and review ambiguous handovers.
- Merge short punctuation variants under timing, text and position constraints, including with recovery off.
- Select maximum block MAE or SSIM for initial filtering. Choose detection and recognition models separately, including Manga and optional offline Hayai for horizontal Japanese.
- Inspect decisions through managed diagnostic logs and replay selected steps from enhanced logs. Retain legacy image and model options.

See [measured cases](docs/benchmarks.md) and [limitations](docs/known-limitations.md). Experimental refinement overrides are outside the standard configuration. Model redistribution and independent release infrastructure remain under review.
