# VideOCR-FadeEnhanced · How does the program find the first and last visible frames?

[中文](zh/architecture.md) · [Features](features.md) · [CLI](cli.md) · [Hayai](hayai.md) · [Diagnostics](diagnostic-logging.md) · [Benchmarks](benchmarks.md) · [Limitations](known-limitations.md) · [Workflow](workflow_detailed.en.md)

Reading a line, locating its visible interval and estimating how quickly it appears are separate tasks. All indices start at zero.

![Tonight is visible on frames 1–8 but fully readable on 3–7](../Pictures/principles/en/frames.svg)

In this example frame 0 is background. A few strokes appear on frame 1. Frame 2 misses the start and reads only `night`. OCR reads the full word only on frames 3–7, and traces remain on frame 8. The visible interval is `[1, 9)`. Using recognition alone would lose both edges.

## Find representative images

Modules below live in [CLI/videocr](../CLI/videocr/video.py). PyAV decodes in display order. After time and region selection, sampling and change filtering reduce detection work. SSIM compares structure across a sample. In `frame_change.py`, an integral image of absolute luma differences gives the mean for each overlapping window. Windows advance by half a block (at least one pixel) and include the far edge. The largest mean must exceed the threshold.

![A question mark changes one small block](../Pictures/principles/en/blocks.svg)

The detector can process stitched frames. Coordinates map back to their regions. Similar tight crops (exceeding `--tight_ssim_threshold`, default `80`) are grouped and representatives go to recognition. Paddle reads locally, Lens sends images online and Hayai reads RGB line crops in a separate worker. `observations.py` distinguishes the actual representative from its group members. A repeated prediction from a single image supplies only one independent observation.

## Revisit the source

![Several matching strokes versus a single background highlight](../Pictures/principles/en/strokes.svg)

With recovery enabled, `refinement_frames.py` retrieves source frames (with a `384 MB` LRU RGB cache). `stroke_template.py` uses signed high-frequency contrast and orientation in local regions. Offsets and samples outside the line help reject background responses. `temporal_refinement.py` scans in both directions and limits weak evidence by elapsed time. Hard-cut exterior cliff protection (`_is_hard_cut_exterior_subplateau`) stops outward scans when a sudden drop enters a flat low-level background pseudo-plateau before hitting `level == 0`. Presentation timestamps and the stream time base preserve variable intervals and source offsets. The final visible frame is `end_exclusive - 1`.

![One word fades as the next takes its place](../Pictures/principles/en/handover.svg)

Neighboring templates can share strokes. The competition step separates their responses, searches for an ordered handover and checks for independent evidence before keeping overlap. A real gap can survive. See the [one-frame example](benchmarks.md). Short punctuation variants must agree in normalized body and location. At least one non-overlapping portion must be at most 300 ms. Recovery checks stroke continuity. With recovery off, only immediately adjacent fragments qualify.

The merged reading comes from observed text. A clear punctuation change can convey new meaning and should remain separate. Punctuation alone cannot establish identity.

## Refine boundaries and opacity with 1D-CNN

After rule-based scanning, competition, and visibility review, `ml_boundary.py` can run a ~133 KB variable-length dilated 1D-CNN (`NumpyDilatedTCN`, or optional `OnnxDilatedTCN`) in `off`, `shadow` (diagnostic logging only, byte-identical to `off`), or `active` mode. `extract_endpoint_sequence()` in `visibility.py` builds a millisecond-windowed sequence (`W_out=1000 ms`, `W_in=2000 ms`, up to `256` frames) of 22 per-frame physical/motion/rival channels plus 10 track metadata channels. Head 1 predicts per-frame visibility `p_vis`, decoded via `O(L)` Kadane optimal-step decoding (`decode_optimal_step`), while Head 2 predicts calibrated opacity `alpha_hat`.

To protect accurate rule boundaries, `active` mode enforces a multi-stage veto and guardrail chain: minimum valid frames (`>= 8`), calibrated risk cap (`< 0.92`), Bayesian shift log-likelihood gain (`min_shift_llr = 3.0`), hard-cut exterior cliff veto (`hard_cut_cliff_expand_veto`), physical stroke checks (`_check_physical_shift_guardrail` rejecting inward deletion of strong calibrated strokes or outward expansion into blank/flat backgrounds), and non-aggression joint overlap splitting (`_joint_overlap_split`).

## Estimate visibility, review hints and render

`visibility.py` compares a stable interior plateau with quiet exterior samples and checks trends, long fades and single-frame edges. A normalized response estimates visibility under local conditions. It is not a direct measurement of the authored alpha channel. `fade_estimation.py` prefers Head 2's `alpha_hat` curve when `active` ML is enabled (extracting up to two piecewise control points for nonlinear curves) and falls back to discrete visibility profiles, distinguishing estimated transitions, abrupt cuts and unknown edges.

`_assess_track_review_risk()` in `temporal_refinement.py` fuses short-fragment, rule-layer, and active-ML guardrail/risk signals (`score >= 0.80`). When `--ass_review_hints` is enabled (ASS + boundary recovery only), `format_review_effect()` in `ass_export.py` writes Chinese review hints (such as `待复核(入场)`, `待复核(出场)`, `待复核(入场+出场)`, `待复核(短残句)`, or `建议复核时间轴`) into the ASS `Effect` column.

![Starting fully transparent at the first visible frame hides that frame](../Pictures/principles/en/fade.svg)

ASS event times have centisecond precision. Transition offsets use milliseconds. In `ass_export.py`, multi-frame fade-in start centiseconds are unified across animation branches (`_aligned_fade_in_start_cs`). Multi-frame linear fades can use `\fad` when opacity and boundary checks pass. Nonlinear estimates can use piecewise `\t` with `\alpha` (0 opaque, 255 transparent). An explicit `\fade` preserves partially visible endpoints and 1-frame fades. Uncertain edges need no forced animation. Compare the source, internal indices, exported events and player output separately.
