# VideOCR-FadeEnhanced · Evidence and reproduction

[中文](zh/benchmarks.md) · [Features](features.md) · [Architecture](architecture.md) · [CLI](cli.md) · [Hayai](hayai.md) · [Diagnostics](diagnostic-logging.md) · [Limitations](known-limitations.md)

## Recorded results, 2026-12-13

An earlier replay on a different video decoded, stitched and grouped source frames using archived detection and recognition. Of 20 manually marked visible endpoints, 10 matched exactly in the legacy pipeline and 20 after recovery. Mean absolute error fell from 1.05 frames (35 ms) to zero and maximum error from six frames to zero. Only three of 60 output endpoints had reliable animation estimates in that run. The other 57 were unknown. The original animation parameters were unavailable, so endpoint precision cannot establish fade accuracy.

- **Archived replay** of one horizontal Japanese video (12,082 frames, Manga DET, Hayai REC, recovery enabled) yielded 78 cues. All 31 manually checked endpoints matched exactly, mean absolute timestamp error 0 ms over those endpoints. All 48 positive gaps survived. This sample covers only selected endpoints. It reuses recognition results.
- **Earlier packaged CLI and source replay**, one 372-frame clip at 30 fps, Server DET and Hayai REC (GPU, SRT, centered crop x=0 y=816 w=1920 h=264, width cap 1500, Block MAE 8/2.5, skip 0, stitching on, similarity 80, merge gap 0.2 s, minimum duration 0). With recovery off, clip frame 144 was empty. With recovery on, the three spans were `[5,144)`, `[144,270)`, `[270,366)`. In a separate before/after comparison of the handover revision, FFmpeg/libass frame hashes on black over the first 10 seconds placed the first change at 144 instead of 145 and the second at 270 in both cases. Two reviews took about 0.25 s combined including reads, with no additional OCR calls.
- **Punctuation case**. One archived split became a single cue with recovery both on and off. A separate five-second GPU run (Server + Hayai, animated ASS) produced identical source and packaged output but did not reproduce the original split because grouping changed.

These are historical observations from private inputs. Full crop, filtering and stitching settings are unavailable for some comparisons. No matched upstream run, representative character error rate or end-to-end speed estimate is claimed. Diagrams are illustrative.

A separate GPU run on the 372-frame clip with Server + Hayai and animated ASS yielded byte-identical output across all three log levels. Basic used 68.8 KB and Enhanced 18.59 MB. Single runs took 33.262 and 27.142 seconds respectively, insufficient for a speed comparison.

## Public checks

Use an isolated Python environment from the repository root. The project metadata installs dependencies. The CLI module lives under CLI. Real extraction also requires matching standalone Paddle and support assets. The documented Hayai preparation targets Windows x64.

```sh
python -m pip install .
python -B CLI/videocr_cli.py -h
python -B -m unittest discover -s tests -v
```

On Windows in an existing environment, 83 tests passed with no skips or failures. GUI configuration, diagnostics and model selection use temporary or simulated inputs. Timing, handover, visibility and punctuation tests use synthetic observations or clips. PyAV needs an encoder such as libx264. Install FFmpeg with libass on PATH for rendering checks. One synthetic 30 fps test on gray at 320×120 requires relative signal between 10% and 25% on frame 144, above 95% on 145 and a clean background at 270. These are assertion bounds.

`tests/replay_fade_archive.py` is a separate research utility for matching video and OCR archives. Private inputs, GPU inference and full model runs are outside test discovery.
