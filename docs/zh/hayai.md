# VideOCR-FadeEnhanced · Hayai OCR v2.7 Supernova

[English](../hayai.md) · [新增功能](features.md) · [工作原理](architecture.md) · [命令行](cli.md) · [诊断日志](diagnostic-logging.md) · [实测](benchmarks.md) · [局限](known-limitations.md)

[JustANormalTinkerer/hayai-ocr-v2.7-supernova](https://huggingface.co/JustANormalTinkerer/hayai-ocr-v2.7-supernova/tree/90fc61482c33858ee9ea227cd797f6fdff33345c) · Apache-2.0

## 识别设置

选择 PaddleOCR、日语、Manga 或 Server 检测、Hayai 识别，关闭方向分类。本集成仅支持横排日语。Paddle 做一次检测，Hayai 离线读取原片 RGB 行图。不套用 Paddle 识别置信度或全局繁简替换。其他语言可用 Paddle 识别，Lens 会联网发送图像，两者均不需要此进程。

```powershell
.\videocr-cli.exe --video_path example.mp4 --output sample.srt --ocr_engine paddleocr --lang japan --det_model server --rec_model hayai --use_angle_cls false --use_gpu false --refine_subtitle_tracks true
```

## 从源码准备

在干净的源码副本根目录，用 Windows x64 Python 3.12 和 pip 联网执行一次。主程序仍需 Paddle 检测程序和支持文件。准备完整的便携目录可离线运行。

```powershell
py -3.12 hayai\prepare.py
```

脚本固定使用上方 revision。下载或复用时校验 `hayai/model.json` 所列 9 个文件，子进程启动时再次校验。主权重为 `hayai/model/model.safetensors`（633,564,960 字节），SHA-256 为

`3d8c1971cfb7d2e6d8070041389673ceefed5dc597c9cefbc13be54f837f53cf`

`hayai/python/` 包含嵌入式 CPython 3.12.10 和 `hayai/requirements-win.lock` 按 URL 与哈希锁定的依赖，包括 PyTorch 2.9.1+cu128 和 Transformers 5.5.4。CPU 用 FP32，GPU 用 FP16，需兼容的 NVIDIA 驱动。Paddle 的 CUDA 12.9 环境独立。

## 排查

- `VIDEOCR_HAYAI_HOME` 应指向包含 worker、清单、model 和 python 的完整 hayai 目录。脚本拒绝覆盖已有 python 目录。
- 下载失败检查网络和空间。校验不符时在新副本重试。未完成的下载使用 `.part`。模型包含可执行代码，不要绕过校验。
- CUDA 异常可试 CPU。缺行先查检测框和增强日志的 `hayai_lines/` 行图。生成的标点、假名、人名可能有误。
- 恢复时 Hayai 默认 `VIDEOCR_REFINEMENT=ABHP`，其他路径默认 `AB`。H 复核短行微弱入点，P 复核竞争后单帧空隙。`Hayai-Timing.cmd` 为本次进程树明确设置 ABHP。常规对比请勿额外设置实验变量。

模型代码和权重按上方模型卡采用 Apache-2.0。保留 `hayai/LICENSE-Apache-2.0.txt`、署名、适用的声明和改动记录。运行库另计。
