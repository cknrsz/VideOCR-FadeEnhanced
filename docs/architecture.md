# VideOCR-FadeEnhanced · How does the program find the first and last visible frames?

[中文](zh/architecture.md) · [Features](features.md) · [CLI](cli.md) · [Hayai](hayai.md) · [Diagnostics](diagnostic-logging.md) · [Benchmarks](benchmarks.md) · [Limitations](known-limitations.md)

Reading a line, locating its visible interval and estimating how quickly it appears are separate tasks. All indices start at zero.

![Tonight is visible on frames 1–8 but fully readable on 3–7](../Pictures/principles/en/frames.svg)

In this example frame 0 is background. A few strokes appear on frame 1. Frame 2 misses the start and reads only `night`. OCR reads the full word only on frames 3–7, and traces remain on frame 8. The visible interval is `[1, 9)`. Using recognition alone would lose both edges.

## Find representative images

Modules below live in [CLI/videocr](../CLI/videocr/video.py). PyAV decodes in display order. After time and region selection, sampling and change filtering reduce detection work. SSIM compares structure across a sample. In `frame_change.py`, an integral image of absolute luma differences gives the mean for each overlapping window. Windows advance by half a block (at least one pixel) and include the far edge. The largest mean must exceed the threshold.

![A question mark changes one small block](../Pictures/principles/en/blocks.svg)

The detector can process stitched frames. Coordinates map back to their regions. Similar tight crops are grouped and representatives go to recognition. Paddle reads locally, Lens sends images online and Hayai reads RGB line crops in a separate worker. `observations.py` distinguishes the actual representative from its group members. A repeated prediction from a single image supplies only one independent observation.

## Revisit the source

![Several matching strokes versus a single background highlight](../Pictures/principles/en/strokes.svg)

With recovery enabled, `refinement_frames.py` retrieves source frames. `stroke_template.py` uses signed high-frequency contrast and orientation in local regions. Offsets and samples outside the line help reject background responses. `temporal_refinement.py` scans in both directions and limits weak evidence by elapsed time. Presentation timestamps and the stream time base preserve variable intervals and source offsets. The final visible frame is `end_exclusive - 1`.

![One word fades as the next takes its place](../Pictures/principles/en/handover.svg)

Neighboring templates can share strokes. The competition step separates their responses, searches for an ordered handover and checks for independent evidence before keeping overlap. A real gap can survive. See the [one-frame example](benchmarks.md). Short punctuation variants must agree in normalized body and location. At least one non-overlapping portion must be at most 300 ms. Recovery checks stroke continuity. With recovery off, only immediately adjacent fragments qualify.

The merged reading comes from observed text. A clear punctuation change can convey new meaning and should remain separate. Punctuation alone cannot establish identity.

## Estimate visibility and render

`visibility.py` compares a stable interior plateau with quiet exterior samples and checks trends, long fades and single-frame edges. A normalized response estimates visibility under local conditions. It is not a direct measurement of the authored alpha channel. `fade_estimation.py` distinguishes estimated transitions, abrupt cuts and unknown edges.

![Starting fully transparent at the first visible frame hides that frame](../Pictures/principles/en/fade.svg)

ASS event times have centisecond precision. Transition offsets use milliseconds. In `ass_export.py`, multi-frame linear fades can use `\fad` when opacity and boundary checks pass. An explicit `\fade` can preserve partially visible endpoints. Nonlinear estimates can use piecewise `\t` with `\alpha` (0 opaque, 255 transparent). Uncertain edges need no forced animation. Compare the source, internal indices, exported events and player output separately.
