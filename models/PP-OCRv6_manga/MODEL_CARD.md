# PP-OCRv6_manga v0.3

[Kellenok](https://huggingface.co/Kellenok/PP-OCRv6_manga) published this model under the [Apache License 2.0](LICENSE).
The source revision is [d65838996a00ef6b1c73ca3a700d7a8c5fbbef8a](https://huggingface.co/Kellenok/PP-OCRv6_manga/tree/d65838996a00ef6b1c73ca3a700d7a8c5fbbef8a).

## Distributed files

VideOCR-FadeEnhanced includes Paddle static inference exports for text detection (tiny DET) and recognition (small REC). Each directory contains a graph, parameters and configuration. These exports differ in format from the published training checkpoints and ONNX files. The original conversion commands are unavailable.

Matching weight bytes at multiple locations and all 19,053 recognition dictionary entries provide high confidence in this attribution. [SHA256SUMS](SHA256SUMS) identifies the six local export files. Paths are relative to the model root containing the det and rec directories. In packaged builds use the PaddleOCR support directory as that root.
