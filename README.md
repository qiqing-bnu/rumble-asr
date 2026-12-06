# Rumble ASR

用 Rumble-2-Flash 在本地把音频/视频转成文字，纯 CPU 可跑，带网页界面。可选叠加 FunASR 做时间戳与说话人分离。

[中文](#中文说明) · [English](#english)

---

## 中文说明

### 功能

- **两种转写**：纯文本（`transcribe.py`）；带时间位置 + 说话人编号（`transcribe_diarized.py`，同时输出 `.txt` 和 `.srt`）。
- **智能分段**：切分音频时在静音处下刀，避免一句话被切断；转写后按句子重新组段，长停顿时另起一段。
- **网页界面**：两个本地 Web 页面，支持多选文件、实时进度、剩余时间、终止任务、文本预览与下载。
- **完全离线**：模型、依赖、ffmpeg 都可在本机，不联网也能转写。
- **格式覆盖**：wav / mp3 / m4a / flac / ogg / aac / opus，以及 mp4 / mkv / mov / avi / webm 等视频（自动抽取音轨）。

### 环境要求

- Windows 10 / 11（`.bat` 启动器与"终止任务"依赖 Windows 命令，其他平台需自行改造）
- Python 3.12
- 内存 8 GB 以上；有 GPU 可自动加速，没有也能跑（CPU 模式约为音频时长的 0.5–1 倍）

### 安装

```bash
git clone https://github.com/qiqing-bnu/rumble-asr.git
cd rumble-asr

python -m venv rumbleenv
rumbleenv\Scripts\activate

# 先装 CPU 版 torch，可省约 2 GB
pip install torch==2.15.0 --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
```

下载模型（约 1.3 GB，来自 ModelScope）：

```bash
python -c "from modelscope import snapshot_download; snapshot_download('Reson8/Rumble-2-Flash', local_dir='models/Rumble-2-Flash')"
```

国内网络建议加镜像：

```bash
pip install -r requirements.txt -i https://mirrors.aliyun.com/pypi/simple/
```

### 使用

**命令行**

```bash
# 纯文本
python transcribe.py "D:\录音.mp3" --language Chinese

# 时间戳 + 说话人
python transcribe_diarized.py "D:\访谈.mp4" --language Chinese
python transcribe_diarized.py "D:\访谈.mp4" --asr funasr --no-speaker
```

也可以直接双击 `transcribe.bat` / `transcribe_diarized.bat`，或把文件拖到它们上面。

**网页界面**

```bash
python web_server.py            # http://127.0.0.1:8765  纯文本
python web_server_diarized.py   # http://127.0.0.1:8766  时间戳 + 说话人
```

或双击 `start_web.bat` / `start_web_diarized.bat`，会自动打开浏览器。页面只监听 `127.0.0.1`，不要暴露到公网。

### 常用参数

| 参数 | 说明 |
|---|---|
| `--language Chinese` | 指定语言，省略则自动检测 |
| `--paragraph-chars 300` | 每段目标字数（默认 300） |
| `--no-paragraph` | 关闭分段，输出整段 |
| `--no-smart-split` | 关闭停顿吸附，按固定间隔硬切 |
| `--chunk-seconds 30` | 目标切分间隔 |
| `--no-digits` / `--filler` / `--no-verbatim` | 数字写汉字 / 保留语气词 / 保留重复词 |
| `--asr funasr` | 时间戳版跳过 Rumble，用 FunASR 直接转写，中文更快更准 |
| `--no-speaker` | 时间戳版只保留时间戳，不写说话人 |
| `--merge-gap 1200` | 时间戳版合并同一说话人的相邻句（毫秒） |
| `--device cpu` | 强制 CPU |

### 输出

结果统一写入 `output\`，文件名与源文件同名，重名时追加 `（1）（2）`，不覆盖。

```text
[00:00:01.110 --> 00:00:02.550] 说话人1：考察内部公平性，
[00:00:02.790 --> 00:00:05.070] 说话人1：外部竞争性以及员工的绩效表现。
```

### 关于 ffmpeg

视频转写需要 ffmpeg。查找顺序：

1. `<项目>\bin\ffmpeg\ffmpeg.exe`
2. `<项目上级>\ffmpeg\bin\ffmpeg.exe`
3. 虚拟环境内 `imageio-ffmpeg` 自带的静态版（**推荐，装依赖即有**）
4. 系统 `PATH` 中的 ffmpeg

启动时会打印 `FFmpeg: <路径> (来源)`。本仓库不附带 ffmpeg 二进制；如需自行安装，注意多数 Windows 预编译版是 GPLv3，二次分发需遵守其许可证。

### 已知限制

- 说话人编号是同一文件内的相对聚类结果，不是真实姓名，也无法跨文件保持一致。
- 1–2 秒的短句用 Rumble 时误识别偏多，中文内容建议 `--asr funasr`。
- 分段依据标点与停顿，不是语义理解，口语中的"啊、呃"可能落在段落边界。
- CPU 模式速度约为实时的 0.5–1 倍；4 分钟音频约 2–3 分钟。

### 隐私提示

转写结果可能包含个人信息或商业机密，`output\`、`web_uploads*\` 请勿提交到公开仓库（已在 `.gitignore` 中排除）。转写他人录音前请取得授权；涉及法律、医疗、合同等场景的文本需人工复核。

### 许可证

[Apache License 2.0](LICENSE)。第三方组件与模型许可见 [NOTICE](NOTICE)。

---

## English

### What it is

Local audio/video transcription powered by **Rumble-2-Flash**, running on CPU, with a small web UI. An optional FunASR pipeline adds timestamps and anonymous speaker labels.

### Features

- Plain text transcription, or timestamped text with speaker clustering (`.txt` + `.srt`).
- Silence-aware chunking plus sentence-based paragraphing, so sentences are not cut mid-way.
- Two local web UIs: multi-file upload, live progress and ETA, cancel, preview, download.
- Works fully offline once models are downloaded.
- Handles wav/mp3/m4a/flac/ogg/aac/opus and common video containers (audio track is extracted).

### Requirements

- Windows 10/11 (the `.bat` launchers and task cancellation use Windows commands)
- Python 3.12
- 8 GB RAM or more; CUDA GPU optional but not required

### Install

```bash
git clone https://github.com/qiqing-bnu/rumble-asr.git
cd rumble-asr
python -m venv rumbleenv
rumbleenv\Scripts\activate
pip install torch==2.15.0 --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
python -c "from modelscope import snapshot_download; snapshot_download('Reson8/Rumble-2-Flash', local_dir='models/Rumble-2-Flash')"
```

### Usage

```bash
python transcribe.py input.mp3 --language English
python transcribe_diarized.py interview.mp4 --language English
python web_server.py            # http://127.0.0.1:8765
python web_server_diarized.py   # http://127.0.0.1:8766
```

Results land in `output\`, named after the source file, with `(1)`, `(2)` … appended instead of overwriting.

You can also double-click `transcribe.bat` / `transcribe_diarized.bat`, or drop files onto them; `start_web.bat` / `start_web_diarized.bat` launch the two web UIs and open the browser.

### Notes

- Speaker labels are anonymous clusters within a single file, not real identities.
- Very short utterances (1–2 s) are noticeably less accurate with Rumble; prefer `--asr funasr` for Chinese.
- Paragraph breaks follow punctuation and pauses, not semantics.
- ffmpeg is optional: the bundled `imageio-ffmpeg` static build is used automatically. This repository ships no ffmpeg binaries; prebuilt Windows builds are commonly GPLv3, so respect that license if you redistribute them.
- The web UI binds to `127.0.0.1` only. Do not expose it to a network.

### Privacy

Transcripts may contain personal or confidential information. `output\` and `web_uploads*\` are git-ignored — keep it that way. Obtain consent before transcribing other people's recordings, and review machine output before using it in legal, medical or contractual contexts.

### License

[Apache License 2.0](LICENSE). See [NOTICE](NOTICE) for third-party components and model licenses.
