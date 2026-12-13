# VideOCR-FadeEnhanced · What changed since upstream 1.6.0?

[中文](zh/features.md) · [Architecture](architecture.md) · [CLI](cli.md) · [Hayai](hayai.md) · [Diagnostics](diagnostic-logging.md) · [Benchmarks](benchmarks.md) · [Limitations](known-limitations.md)

The upstream GUI and CLI already provide PaddleOCR, Lens, two zones, SSIM, optional stitching, text merging and SRT. The main addition is checking the source for faint strokes after reading a clear line.

| Goal | Setting to try |
|---|---|
| Recover faint endpoints | Enable subtitle boundary recovery for SRT or ASS |
| Animate fades | Also select ASS and enable fade animation recovery |
| Detect tiny changes | Try Block MAE and include the text in the sampled area |
| Read stylized Japanese | Start with Server detection and Hayai recognition. Compare Manga if boxes are missing |
| Investigate a split or a missing frame | Enable enhanced diagnostics before processing |

## Recover the first and last visible strokes

Text can be readable for only part of its time on screen. Recovery compares strokes from clear frames against nearby source frames, including slow fades and closely spaced cues. It checks for genuine pauses, hard cuts, overlapping lines and short replies before moving a boundary or attaching a fragment. Extra decoding takes time. A line missed throughout detection usually cannot be recovered.

## Export animated ASS

Recovery alone adjusts timing. SRT carries no fade animation. ASS can also reproduce estimated transitions. A rendered approximation cannot uniquely recover the original author's opacity settings.

## Keep punctuation changes within one cue

Suppose the first 0.2 seconds of “Wait!” read as “Wait”. When timing, position and normalized text agree, the two readings can become one cue. At least one independent portion must last at most 300 ms. The rule works with recovery on or off and excludes punctuation-only text.

## Choose a filter and models

Block MAE looks for the largest local change. Motion behind the text can increase detection work. Try position `any` for moving subtitles. Manga offers separate PP-OCRv6 detection and recognition choices. Compare fonts on a short sample. [Hayai](hayai.md) reads batches of horizontal Japanese lines locally with Manga or Server detection. Names, kana and punctuation still need review. All three options work with recovery disabled.

## Inspect decisions

Choose a log level and folder in the GUI. Basic records decisions without images. Enhanced adds observations, images such as Hayai crops and data for partial replay. Save important runs separately as only three completed managed runs are normally retained. Fresh OCR requires the video and models. See [diagnostics](diagnostic-logging.md).
