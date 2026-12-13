# VideOCR-FadeEnhanced · 已知限制

[English](../known-limitations.md) · [新增功能](features.md) · [工作原理](architecture.md) · [命令行](cli.md) · [Hayai](hayai.md) · [诊断日志](diagnostic-logging.md) · [实测](benchmarks.md)

- 整行漏检、笔画裁断或采样漏掉变化时，可能没有可靠锚点。可放宽裁区、跳帧设零，对比拼接与独立检测。
- 噪声、移动轮廓、缺乏稳定平台的长渐变、近形字、同文重复和同区交叉淡化会干扰模板竞争。极短空白和重叠笔画需人工复核，弱证据下可能保留原端点。
- 标点可能表示真实换句。关闭恢复时短片段规则缺少部分视觉证据。Hayai 可能把纹理读成文字，模糊像素无法可靠确定 Unicode 标点。
- 改变片段起点会影响分组。可变帧率和非零起点需核对原始 PTS。ASS 量化、字体和播放器会影响可见度。部分 SRT 播放器忽略位置。
- GUI 链接和更新检查已指向本分支仓库，当前尚未发布公开安装包或 Release。构建脚本仍会拉取上游运行库归档（`PaddleOCR-Standalone` 与 `Chrome-Lens-OCR`）。请使用独立的安装目录，并在运行前核对 GUI 日志目录。
- 标准构建需要 [Kellenok 的 PP-OCRv6_manga v0.3](../../models/PP-OCRv6_manga/MODEL_CARD.md)（Apache-2.0）。原始 Paddle 静态推理导出命令尚未找回。独立 Hayai 子进程依赖 Windows Python。尚未验证完整增强版 Linux 或 Docker 构建。
