# VideOCR-FadeEnhanced · Hayai OCR v2.7 Supernova

[中文](zh/hayai.md) · [Features](features.md) · [Architecture](architecture.md) · [CLI](cli.md) · [Diagnostics](diagnostic-logging.md) · [Benchmarks](benchmarks.md) · [Limitations](known-limitations.md)

[JustANormalTinkerer/hayai-ocr-v2.7-supernova](https://huggingface.co/JustANormalTinkerer/hayai-ocr-v2.7-supernova/tree/90fc61482c33858ee9ea227cd797f6fdff33345c) · Apache-2.0

## Recognition settings

Select PaddleOCR, Japanese, Manga or Server DET, Hayai REC and disable angle classification. Only horizontal Japanese is supported here. Paddle detects text once. Hayai reads original RGB line crops locally. Paddle confidence thresholds and global Chinese conversion do not apply. Paddle REC supports other languages and Lens sends images online. Neither requires this worker.

```powershell
.\videocr-cli.exe --video_path example.mp4 --output sample.srt --ocr_engine paddleocr --lang japan --det_model server --rec_model hayai --use_angle_cls false --use_gpu false --refine_subtitle_tracks true
```

## Prepare from source

From a clean source copy on Windows x64 with Python 3.12 and pip, run the following once online. The main CLI still needs Paddle detection and support files. An already prepared portable folder can run offline.

```powershell
py -3.12 hayai\prepare.py
```

The script pins the revision above. It verifies all nine files in `hayai/model.json` on download or reuse. The worker checks them again at startup. The main file is `hayai/model/model.safetensors` (633,564,960 bytes), SHA-256

`3d8c1971cfb7d2e6d8070041389673ceefed5dc597c9cefbc13be54f837f53cf`

`hayai/python/` contains embedded CPython 3.12.10 and wheels pinned by URL and hash in `hayai/requirements-win.lock`, including PyTorch 2.9.1+cu128 and Transformers 5.5.4. CPU uses FP32. GPU uses FP16 and needs a compatible NVIDIA driver. The Paddle CUDA 12.9 runtime is separate.

## Troubleshooting

- Point `VIDEOCR_HAYAI_HOME` at a complete hayai directory including worker, manifests, model and python. Preparation refuses to overwrite an existing python directory.
- Check connectivity and free space after a failed transfer. Retry in a clean copy if a checksum differs. Partial downloads use `.part`. Never bypass verification of executable model code.
- For CUDA errors try CPU. For missing lines inspect detector boxes and enhanced `hayai_lines/` crops. Generated punctuation, kana and names may be wrong.
- Recovery defaults to `VIDEOCR_REFINEMENT=ABHP` for Hayai and `AB` otherwise. H rechecks weak short-line starts. P reviews a one-frame gap after competition. `Hayai-Timing.cmd` explicitly sets ABHP for the launched process tree. Leave experimental overrides unset for comparisons.

Model code and weights follow the linked Apache-2.0 model card. Retain `hayai/LICENSE-Apache-2.0.txt`, attribution, applicable notices and change records. Runtime libraries have separate terms.
