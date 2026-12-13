[中文](README.md) | English

# VideOCR-FadeEnhanced

This version builds on [VideOCR](https://github.com/timminator/VideOCR) to improve support for **subtitles that fade in and out**. Even when the text is too faint to read as it appears or disappears, the program checks the original frames to locate the first and last visible strokes. This helps keep subtitles from appearing late or disappearing early.

## Download and installation

- **Windows users** should be aware that this fork has no public installer yet.
- **Linux and command-line users** can refer to the [CLI guide](docs/cli.md).

**GPU acceleration is strongly recommended.** If you don't have a dedicated GPU, you can also use Google Lens for online recognition. Detection still runs locally. Images for recognition are sent to Google Lens.

## How do I recover fades?

1. In Advanced Settings, enable **subtitle boundary recovery (fades and missed detections)**. This adjusts start and end times for both SRT and ASS. With recovery off, timing works much as it does in the original version.
2. To make subtitles gradually appear and disappear as in the video, select **ASS** and enable **fade animation recovery (ASS only)**. The program estimates fade durations and writes native ASS animation tags automatically.

## What else has improved?

- **Maximum block MAE (Block MAE)**. Alongside SSIM, you can now divide the image into small blocks and check the one that changed the most. This makes even a new question mark easier to detect. Small background changes can also trigger detection and increase processing time.
- **One new text detection model (DET) and two new text recognition models (REC)**. Detection locates text in the image and now includes Manga. Recognition reads the text and now includes Manga and Hayai. Hayai is for horizontal Japanese subtitles. Choose from the models you have prepared.

[Features in detail](docs/features.md) · [How it works, illustrated](docs/architecture.md)
