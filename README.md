# 🎵 LyricAlign 歌词对齐

**给它一首歌 + 准确歌词，自动把歌词逐字对齐到演唱上，生成卡拉OK字幕。**

做 MV、歌词视频、短视频字幕时，不用再手动一句一句卡时间：LyricAlign 先分离人声，再用 Whisper 强制对齐把每个字钉到它被唱出来的那一刻，输出三种格式：

| 格式 | 用途 |
|---|---|
| **ASS** | 卡拉OK逐字扫光字幕，剪映/Premiere/ffmpeg 烧录、播放器外挂 |
| **SRT** | 逐句字幕，通用性最强 |
| **LRC** | 逐字歌词（增强型），音乐播放器滚动歌词 |

全部**本地运行**，歌曲和歌词不上传任何服务器。没有显卡也能跑（CPU + small 模型）。

![界面截图](assets/screenshot.png)

> 界面：深色主题，选歌 → 粘歌词 → 点「开始对齐」，就这么简单。

## 功能

- 🎤 **人声分离**（可选）：Demucs 分离伴奏，伴奏再吵也能对齐准
- 🎯 **逐字强制对齐**：stable-ts + faster-whisper，不是按段落估算，是真对齐
- 🌏 **中文 / 英文 / 自动检测**演唱语言
- 🧩 歌词容错：自动忽略 `[Verse]`、`[Chorus]` 等段落标签和空行；个别字符对不上也不会整行错位
- 🖥️ **图形界面 + 命令行**两种用法，界面零额外依赖（tkinter）
- 📦 一次输出 ASS / SRT / LRC 三种格式

## 快速开始

### 环境要求

- Python 3.10+
- ffmpeg（推荐安装；没有也能跑，会用内置解码）
  - Windows：`winget install ffmpeg`
  - macOS：`brew install ffmpeg`
  - Linux：`sudo apt install ffmpeg`

### 安装

```bash
git clone https://github.com/xiaokeaiagent/lyric-align.git
cd lyric-align
pip install -r requirements.txt
```

> 依赖里包含 torch，体积较大（约 2GB），第一次安装请耐心等。
> 只想用 CPU 版可以先装 CPU 版 torch，体积小很多：
> `pip install torch torchaudio --index-url https://download.pytorch.org/whl/cpu`

### 图形界面

```bash
python lyric_align.py
```

1. ① 选择歌曲（mp3 / wav / flac / m4a…）
2. ② 粘贴准确歌词，一行一句（或导入歌词 txt）
3. ③ 选语言和模型（默认中文 + small），点「▶ 开始对齐」

第一次运行会自动下载对齐模型（small 约 500MB）和人声分离模型（约 80MB），需要联网；之后离线可用。

### 命令行

```bash
# 基本用法
python lyric_align.py 歌曲.mp3 --lyrics 歌词.txt

# 伴奏吵时先分离人声（更准，更慢）
python lyric_align.py 歌曲.mp3 --lyrics 歌词.txt --separate

# 英文歌 / 更大模型 / 指定输出目录
python lyric_align.py song.mp3 --lyrics lyrics.txt --language en --model medium --out-dir out
```

| 参数 | 说明 |
|---|---|
| `--lyrics` | 歌词 txt 文件（一行一句） |
| `--lyrics-text` | 直接传歌词文本 |
| `--language` | `zh` 中文 / `en` 英文 / `auto` 自动 |
| `--model` | `tiny` / `small`（默认）/ `medium` / `large-v3`，越大越准越慢 |
| `--separate` | 先用 Demucs 分离人声 |
| `--out-dir` | 字幕输出目录 |
| `--formats` | 输出格式，如 `ass,srt` |

## 效果

`examples/` 里有一首真实歌曲的对齐结果（《村口老槐树》）：

- `村口老槐树-歌词.txt` —— 输入歌词
- `村口老槐树.ass` —— 卡拉OK逐字字幕（唱到哪个字，哪个字变金色）
- `村口老槐树.srt` —— 逐句字幕
- `村口老槐树.lrc` —— 逐字歌词

第一句「夜班地铁又坐过了一站」对齐到 **20.86 秒**，与实际演唱起始一致；23 句逐句起始时间与人工核对结果对比，最大偏差 0.13 秒，平均偏差 0.03 秒。

把 ASS 烧进视频（竖屏示例）：

```bash
ffmpeg -i 视频.mp4 -vf "ass=村口老槐树.ass" -c:a copy 成品.mp4
```

## 模型怎么选

| 模型 | 大小 | 速度（CPU） | 适合 |
|---|---|---|---|
| tiny | ~75MB | 最快 | 快速试效果 |
| **small（默认）** | ~500MB | 一首歌 1~3 分钟 | 日常使用，中文够准 |
| medium | ~1.5GB | 慢几倍 | 咬字含糊、方言 |
| large-v3 | ~3GB | 很慢，建议显卡 | 追求极限精度 |

有 NVIDIA 显卡会自动用 GPU，速度快很多。

## Windows 一键启动（不用敲命令）

装好 Python 3.10+ 后，双击 **`启动LyricAlign.bat`**：第一次会自动建虚拟环境、装依赖（体积大，等一会儿），之后双击直接打开界面。

## GitHub 自动打包 Windows 版

仓库里带了 `.github/workflows/build-windows.yml`：把代码推上 GitHub 后，在 Actions 页手动运行 **Build Windows**，或打一个 `v1.0.0` 这样的 tag，GitHub 的 Windows 机器会自动打包 `LyricAlign-Windows.zip`（里面是 `LyricAlign.exe` 整个文件夹），不用自己在电脑上打包。打 tag 时还会自动建 Release 并把 zip 附上。

## 本地打包成 Windows exe

在 Windows 上双击 `build_windows.bat`，或手动运行：

```bat
pip install -r requirements.txt pyinstaller
pyinstaller --noconfirm --windowed --name LyricAlign ^
  --icon assets\icon.ico ^
  --add-data "assets;assets" ^
  --add-data "examples;examples" ^
  --collect-all stable_whisper ^
  --collect-all faster_whisper ^
  --collect-all demucs ^
  --collect-all torch ^
  --collect-all torchaudio ^
  --hidden-import stable_whisper ^
  --hidden-import faster_whisper ^
  lyric_align.py
```

产物在 `dist\LyricAlign\`，把整个文件夹压缩发给别人即可（带 torch 体积会比较大，这是正常的；模型仍在首次运行时自动下载）。
想要单文件 exe 把 `--windowed` 后面加上 `--onefile`，但启动会变慢，不推荐。

## 常见问题

**模型下载失败 / 很慢？**
模型从 Hugging Face 下载，国内网络可能需要代理。也可以先用 tiny 模型试通流程。

**对齐不准？**
1. 确认歌词和演唱完全一致（多一句少一句都会影响）；
2. 打开「先分离人声」；
3. 换 medium 模型。

**歌词里有 [Verse] 标签？**
不用删，程序会自动忽略段落标签和空行。

**提示没有 ffmpeg？**
装一个（见上），或忽略——程序会自动用内置解码，只是部分格式可能不支持。

## 原理

```
歌曲 ──► Demucs 分离人声（可选）──► 16kHz 解码
歌词 ─────────────────────────────► stable-ts 强制对齐（faster-whisper）
                                          │
                              词级时间戳展开到每个字
                                          │
                              ASS / SRT / LRC 三种字幕
```

## 致谢

- [stable-ts](https://github.com/jianfch/stable-ts) —— 强制对齐
- [faster-whisper](https://github.com/SYSTRAN/faster-whisper) —— Whisper 推理
- [Demucs](https://github.com/facebookresearch/demucs) —— 人声分离

## License

[MIT](LICENSE)
