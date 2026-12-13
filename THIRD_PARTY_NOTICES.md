# Third-party notices for VideOCR-FadeEnhanced

This independent fork retains the [MIT license](LICENSE), Copyright (c) 2019 Yi Ge. Project lineage includes [apm1467/videocr](https://github.com/apm1467/videocr), [devmaxxing/videocr-PaddleOCR](https://github.com/devmaxxing/videocr-PaddleOCR) and [Tim Lodemann (timminator) / VideOCR](https://github.com/timminator/VideOCR). Preserve existing contributor and copyright notices. The MIT grant covers the project code under that license. Dependencies, model artifacts and media have separate terms.

## Models and source assets

- [PaddleOCR](https://github.com/PaddlePaddle/PaddleOCR) uses Apache-2.0. [PaddleOCR-Standalone](https://github.com/timminator/PaddleOCR-Standalone) is a separate distribution. Its support archives, weights, fonts and native libraries require individual checks.
- **PP-OCRv6_manga v0.3** by [Kellenok](https://huggingface.co/Kellenok/PP-OCRv6_manga) is licensed under [Apache-2.0](models/PP-OCRv6_manga/LICENSE). The [model card](models/PP-OCRv6_manga/MODEL_CARD.md) records the source revision, Paddle static inference format and attribution evidence. The historical conversion commands are unavailable.
- [Hayai OCR v2.7 Supernova by JustANormalTinkerer](https://huggingface.co/JustANormalTinkerer/hayai-ocr-v2.7-supernova) declares Apache-2.0 for the model repository including custom code. The optional preparation script uses revision `90fc61482c33858ee9ea227cd797f6fdff33345c`. [Google SigLIP2](https://huggingface.co/google/siglip2-base-patch16-naflex) supplies the [configuration](https://huggingface.co/google/siglip2-base-patch16-naflex/blob/b53b807d3a2d5e2b3911292f2d69e5341cdc064c/config.json). Weights and embedded Python are excluded from source control.
- For Apache-2.0 materials include the [license text](hayai/LICENSE-Apache-2.0.txt), preserve applicable attributions and NOTICE content and identify modified files. Review [the terms](https://www.apache.org/licenses/LICENSE-2.0) before redistribution.
- Upstream icons and other bundled images need provenance review. The diagrams are illustrative SVGs. Font references do not provide font redistribution rights. Check all bundled typefaces individually, including simfang.ttf.

## Runtime inventory and release checks

The following inventory describes a development environment and packaging inputs. Generate a complete bill of materials, license bundle and applicable source or relinking materials for each actual release.

| Component | Evidence and action |
|---|---|
| GUI | [PySimpleGUI](https://pypi.org/project/PySimpleGUI/) 6.5 and psgdnd 6.1 declare LGPLv3 in installed metadata. Review replacement and relinking rights after compilation. Include Python, Tcl/Tk and drag-and-drop notices. No direct Qt dependency identified. |
| Python | Embedded [CPython](https://docs.python.org/3/license.html) 3.12.10 requires PSF and incorporated notices. Check the main interpreter and Windows runtime separately. |
| Video | PyAV 19.0.2 declares BSD-3-Clause. Inspect each [FFmpeg build](https://www.ffmpeg.org/legal.html), including OpenCV video I/O, for LGPL/GPL, version and nonfree configuration. Nonfree builds cannot be redistributed. Supply applicable notices and corresponding source. |
| Image processing | [OpenCV](https://opencv.org/license/) 4.5+ uses Apache-2.0 for core code. Check embedded codecs separately. Installed simplejpeg 1.9.1 and Fast-SSIM 1.4.0 declare MIT. Review native JPEG and SIMD components. |
| Other dependencies | Installed OpenCC 1.4.2 declares Apache-2.0, PyTaskbar 0.9.0 and wordninja-enhanced 3.2.0 MIT. Check dictionaries, NumPy, psutil, cpuid, wakepy, notification libraries, Nuitka runtime and transitive components for each target. |
| Recognition | Review [Chrome-Lens-OCR](https://github.com/timminator/Chrome-Lens-OCR) and its bundled dependencies separately from online service terms. Images leave the device when Lens is selected. |
| Hayai | Check PyTorch 2.9.1+cu128, Transformers 5.5.4 and every locked wheel, including third-party notices and native DLLs. |
| NVIDIA | Check both CUDA families against their version-specific licenses including the [12.9 toolkit supplement](https://docs.nvidia.com/cuda/archive/12.9.1/pdf/EULA.pdf) and [cuDNN terms](https://docs.nvidia.com/cudnn/latest/reference/eula/). Confirm every redistributable by filename, version and use. Review profiling libraries independently. |

Existing portable builds have not been cleared for redistribution.
