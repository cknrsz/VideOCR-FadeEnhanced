[中文](README.md) | English

# VideOCR-FadeEnhanced

This version builds on [VideOCR](https://github.com/timminator/VideOCR) to improve support for **subtitles that fade in and out**. Even when the text is too faint to read as it appears or disappears, the program checks the original frames to locate the first and last visible strokes. This helps keep subtitles from appearing late or disappearing early.

## Download and installation

- **Windows users** can install directly from [GitHub Releases](https://github.com/cknrsz/VideOCR-FadeEnhanced/releases).
- **Linux and command-line users** can refer to the [CLI guide](docs/cli.md).

**GPU acceleration is strongly recommended.** If you don't have a dedicated GPU, you can also use Google Lens for online recognition. Detection still runs locally. Images for recognition are sent to Google Lens.

## How do I recover fades?

1. In Advanced Settings, enable **Recover subtitle boundaries (fades and missed frames)**. This adjusts start and end times for both SRT and ASS. With recovery off, timing works much as it does in the original version.
2. To make subtitles gradually appear and disappear as in the video, select **ASS** and enable **Restore fade animation (ASS only)**. The program estimates fade durations and writes native ASS animation tags automatically.

## How does it work?

After regular OCR finishes, the program revisits the source video frames, extracts a pixel-level stroke template for each subtitle, and tracks text visibility across frames to locate the true start and end frames. It also bundles a ~133 KB lightweight variable-length 1D-CNN (Temporal Convolutional Network, pure NumPy with millisecond CPU inference) paired with physical guardrails to jointly predict per-frame visibility probabilities and opacity curves, addressing both fade boundary offsets and ASS animation fitting.

## What else has improved?

- **Maximum block MAE (Block MAE)**. Alongside SSIM, you can now divide the image into small blocks and check the one that changed the most. This makes even a new question mark easier to detect. Small background changes can also trigger detection and increase processing time.
- **One new text detection model (DET) and two new text recognition models (REC)**. Detection locates text in the image and now includes Manga. Recognition reads the text and now includes Manga and Hayai. Hayai is for horizontal Japanese subtitles. Choose from the models you have prepared.

## Current limitations

- Frame-exact timing cannot be guaranteed in all cases, as background texture on the first fade-in frame strongly affects detection; however, when exporting ASS subtitles you can enable timeline review hints to flag cues whose timing may be uncertain (must be enabled manually).
- When full-frame OCR is enabled and multiple subtitles appear in different parts of the screen at once, they cannot yet be handled reliably.
- Further work will explore ways to improve accuracy.

[Features in detail](docs/features.md) · [How it works, illustrated](docs/architecture.md) · [Detailed workflow](docs/workflow_detailed.en.md)
