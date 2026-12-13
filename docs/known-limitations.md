# VideOCR-FadeEnhanced · Known limitations

[中文](zh/known-limitations.md) · [Features](features.md) · [Architecture](architecture.md) · [CLI](cli.md) · [Hayai](hayai.md) · [Diagnostics](diagnostic-logging.md) · [Benchmarks](benchmarks.md)

- Complete detection misses, clipped strokes and changes lost to sampling can leave no reliable anchor. Try a wider crop, zero skipped frames and compare stitched and separate detection.
- Noise, moving outlines, long fades without a stable plateau, near-identical characters, repeated lines and same-position crossfades can confuse template competition. Review very short gaps and overlapping strokes manually. Weak evidence may leave the original endpoint unchanged.
- Punctuation may convey a real change. With recovery disabled the short-fragment rule has less visual evidence. Hayai may hallucinate text on texture. No model can reliably infer the exact Unicode punctuation from ambiguous pixels.
- Changing the clip start can change grouping. Check original PTS for variable rates and nonzero offsets. ASS rounding, fonts and player behavior affect visibility. SRT players may ignore alignment.
- GUI links and update checks target this fork repository, which currently has no published installer or release. Build scripts still fetch upstream runtime archives (`PaddleOCR-Standalone` and `Chrome-Lens-OCR`). Keep separate install folders and check the GUI log directory before use.
- Standard builds require [Kellenok’s PP-OCRv6_manga v0.3](../models/PP-OCRv6_manga/MODEL_CARD.md) (Apache-2.0). The original Paddle export commands are unavailable. The separate Hayai worker expects Windows Python. A full enhanced Linux or Docker build has not been validated.
