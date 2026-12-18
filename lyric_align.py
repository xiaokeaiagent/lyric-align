#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
LyricAlign 歌词对齐
===================
给它一首歌 + 准确歌词，自动把歌词逐字对齐到演唱上，
输出 ASS 卡拉OK字幕 / SRT 逐句字幕 / LRC 逐字歌词。

原理：Demucs 分离人声（可选）→ stable-ts (faster-whisper) 强制对齐
      → 把词级时间戳展开到每个字 → 生成三种字幕格式。
全部本地运行，不上传任何数据。

用法：
  图形界面：  python lyric_align.py
  命令行：    python lyric_align.py 歌曲.mp3 --lyrics 歌词.txt
"""
from __future__ import annotations

import argparse
import difflib
import os
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import traceback
import wave
from dataclasses import dataclass, field
from pathlib import Path

APP_NAME = "LyricAlign 歌词对齐"
VERSION = "1.0.0"

LANGUAGES = {"中文": "zh", "英文": "en", "自动检测": None}
MODELS = ["tiny", "small", "medium", "large-v3"]


# ---------------------------------------------------------------- 数据结构
@dataclass
class CharTime:
    ch: str
    start: float
    end: float


@dataclass
class LineTime:
    text: str
    start: float
    end: float
    chars: list = field(default_factory=list)  # list[CharTime | None]，None=空格


class AlignError(Exception):
    """给用户看的中文错误。"""


# ---------------------------------------------------------------- 歌词处理
_TAG_RE = re.compile(r"^\s*[\[【(（].{0,30}[\]】)）]\s*$")


def parse_lyrics(raw: str) -> list[str]:
    """把用户粘贴/导入的歌词整理成行：去掉空行和 [Verse] 这类段落标签。"""
    lines = []
    for line in raw.replace("\r\n", "\n").replace("\r", "\n").split("\n"):
        line = line.strip()
        if not line:
            continue
        if _TAG_RE.match(line):  # [Verse] / [Chorus] / 【副歌】 等
            continue
        lines.append(line)
    return lines


# ---------------------------------------------------------------- 音频处理
def _run(cmd, log, desc):
    log(f"执行：{desc}")
    proc = subprocess.Popen(
        cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
        text=True, encoding="utf-8", errors="replace",
    )
    tail = []
    for line in proc.stdout:
        line = line.rstrip()
        if line:
            tail.append(line)
            tail = tail[-30:]
    proc.wait()
    if proc.returncode != 0:
        raise AlignError(f"{desc}失败。\n" + "\n".join(tail[-8:]))


def separate_vocals(audio: Path, workdir: Path, log) -> Path:
    """用 Demucs 分离人声，返回 vocals.wav 路径。"""
    try:
        import demucs  # noqa: F401
    except ImportError:
        raise AlignError(
            "没有安装 Demucs，无法分离人声。\n"
            "请先运行：pip install demucs\n"
            "或者取消勾选「分离人声」直接对齐（伴奏轻的歌也可以）。"
        )
    out = workdir / "separated"
    log("正在分离人声（Demucs，第一次运行会下载模型，约 80MB）……")
    _run(
        [sys.executable, "-m", "demucs", "--two-stems", "vocals",
         "-n", "htdemucs", "-o", str(out), str(audio)],
        log, "分离人声",
    )
    found = list(out.rglob("vocals.wav"))
    if not found:
        raise AlignError("分离人声完成但没找到 vocals.wav，请重试或取消分离人声。")
    log("人声分离完成。")
    return found[0]


def decode_to_16k(audio: Path, workdir: Path, log):
    """把音频解码成 16kHz 单声道 float32 numpy 数组（Whisper 的输入格式）。"""
    import numpy as np

    wav_path = workdir / "audio16k.wav"
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg:
        _run(
            [ffmpeg, "-y", "-v", "error", "-i", str(audio),
             "-ac", "1", "-ar", "16000", "-sample_fmt", "s16", str(wav_path)],
            log, "解码音频",
        )
        with wave.open(str(wav_path)) as w:
            raw = w.readframes(w.getnframes())
        return np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
    # 没有 ffmpeg 时用 faster-whisper 自带的解码（PyAV）
    try:
        from faster_whisper.audio import decode_audio
        return decode_audio(str(audio), sampling_rate=16000)
    except Exception as e:
        raise AlignError(
            "无法解码这个音频文件。\n"
            "请确认文件是正常的 MP3/WAV/FLAC/M4A，并建议安装 ffmpeg 后重试。\n"
            f"原始错误：{e}"
        )


# ---------------------------------------------------------------- 强制对齐
def load_model(model_name: str, log):
    try:
        import stable_whisper
    except ImportError:
        raise AlignError(
            "没有安装 stable-ts，无法对齐。\n"
            "请先运行：pip install -r requirements.txt"
        )
    device, compute = "cpu", "int8"
    try:
        import torch
        if torch.cuda.is_available():
            device, compute = "cuda", "float16"
    except Exception:
        pass
    log(f"正在加载模型 {model_name}（{device}，第一次运行会自动下载，请耐心等）……")
    try:
        model = stable_whisper.load_faster_whisper(
            model_name, device=device, compute_type=compute
        )
    except Exception as e:
        raise AlignError(
            f"模型 {model_name} 下载或加载失败。\n"
            "常见原因：网络不通（模型从 Hugging Face 下载，国内可能需要代理）、"
            "磁盘空间不足。\n"
            f"原始错误：{e}"
        )
    log("模型加载完成。")
    return model


def _align_score(data: dict) -> float:
    """对齐质量分：零时长词占比越高分越差（0=完美）。"""
    words = [w for seg in data.get("segments", []) for w in seg.get("words", [])
             if str(w.get("word", "")).strip()]
    if not words:
        return 1.0
    collapsed = sum(1 for w in words if float(w["end"]) - float(w["start"]) <= 0.041)
    return collapsed / len(words)


def align_lyrics(audio_np, lines: list[str], language, model, log) -> dict:
    """
    强制对齐。stable-ts 偶尔会把一整段压成零时长（对齐失败段），
    所以自动检测质量：不达标就换参数重试，取最好的一次，绝不把
    塌缩的时间戳直接交给用户。
    """
    text = "\n".join(lines)
    log("正在把歌词逐字对齐到演唱上……")
    attempts = [
        {},
        {"token_step": 200, "nonspeech_skip": None},
        {"original_split": True, "token_step": 200},
    ]
    best, best_score = None, 1.0
    for i, kwargs in enumerate(attempts):
        try:
            result = model.align(audio_np, text, language=language, **kwargs)
        except Exception as e:
            if best is None and i == len(attempts) - 1:
                raise AlignError(
                    f"对齐失败：{e}\n可以换一个模型或检查歌词是否与演唱一致。")
            log(f"第 {i + 1} 次对齐出错，换参数重试……")
            continue
        data = result.to_dict()
        score = _align_score(data)
        log(f"对齐质量检查：零时长占比 {score:.1%}"
            + ("，达标。" if score <= 0.05 else "，不达标，换参数重试……"))
        if score < best_score:
            best, best_score = data, score
        if score <= 0.05:
            break
    if best is None or best_score > 0.35:
        raise AlignError(
            "对齐质量太差（大量歌词没有对上时间）。\n"
            "请确认：1）歌词与演唱完全一致；2）打开「先分离人声」；"
            "3）换 medium 模型再试。")
    return best


# ---------------------------------------------------------------- 时间映射
def _expand_words(data: dict) -> list[CharTime]:
    """把对齐结果的词级时间戳按比例展开到每个字。"""
    chars: list[CharTime] = []
    for seg in data.get("segments", []):
        for w in seg.get("words", []):
            token = str(w.get("word", "")).strip()
            if not token:
                continue
            start, end = float(w["start"]), float(w["end"])
            if end <= start:
                end = start + 0.05 * len(token)
            step = (end - start) / len(token)
            for i, ch in enumerate(token):
                chars.append(CharTime(ch, start + i * step, start + (i + 1) * step))
    return chars


def map_to_lines(lines: list[str], aligned: list[CharTime], log) -> list[LineTime]:
    """
    把对齐出的逐字时间映射回用户歌词的每一行。
    对齐文本与歌词完全一致时直接对应；有个别差异（标点等）时用
    序列匹配对齐，缺失的字按相邻时间插值，绝不整行错位。
    """
    lyric_chars: list[str] = []
    owners: list[tuple[int, int]] = []  # (行号, 行内序号，含空格)
    for li, line in enumerate(lines):
        for ci, ch in enumerate(line):
            if ch != " ":
                lyric_chars.append(ch)
                owners.append((li, ci))

    aligned_text = [c.ch for c in aligned]
    times: list = [None] * len(lyric_chars)

    if lyric_chars == aligned_text:
        for i, c in enumerate(aligned):
            times[i] = (c.start, c.end)
    else:
        log("歌词与对齐结果有个别字符差异，正在做容错映射……")
        sm = difflib.SequenceMatcher(a=lyric_chars, b=aligned_text, autojunk=False)
        for tag, i1, i2, j1, j2 in sm.get_opcodes():
            if tag == "equal":
                for k in range(i2 - i1):
                    c = aligned[j1 + k]
                    times[i1 + k] = (c.start, c.end)
            elif tag == "replace":
                n, m = i2 - i1, j2 - j1
                for k in range(n):
                    c = aligned[j1 + min(m - 1, k * m // max(n, 1))]
                    times[i1 + k] = (c.start, c.end)
            # delete / insert：留空，稍后插值

    # 插值补齐缺失，并保证时间单调、时长为正
    last_end = 0.0
    for i in range(len(times)):
        if times[i] is None:
            nxt = next((times[j][0] for j in range(i + 1, len(times))
                        if times[j] is not None), last_end + 0.3)
            times[i] = (last_end, max(nxt, last_end + 0.05))
        s, e = times[i]
        s = max(s, last_end - 0.02)
        e = max(e, s + 0.03)
        times[i] = (s, e)
        last_end = e

    # 长音首字有时被 DTW 压成零时长（如副歌第一字拖长音），
    # 句首出现这种塌缩字时把起点往前找回，避免字幕晚半秒才出现。
    line_first = {owners[i][0]: i for i in range(len(owners) - 1, -1, -1)}
    for li, idx in line_first.items():
        s, e = times[idx]
        prev_end = times[idx - 1][1] if idx > 0 else 0.0
        if e - s <= 0.09 and s - prev_end > 0.5:
            # 首字被压得异常短（正常一字约 0.25 秒）：起点被推迟了，往前找回
            times[idx] = (max(prev_end + 0.1, s - 0.45), e)
        elif e - s > 1.2:
            # 首字被拉得异常长：起点被提前到了间奏里，按最长 0.8 秒收回
            times[idx] = (e - 0.8, e)

    result: list[LineTime] = []
    per_line: dict = {}
    for idx, (li, ci) in enumerate(owners):
        s, e = times[idx]
        per_line.setdefault(li, {})[ci] = CharTime(lines[li][ci], s, e)
    for li, line in enumerate(lines):
        items = [per_line.get(li, {}).get(ci) for ci in range(len(line))]
        real = [c for c in items if c is not None]
        if not real:
            continue
        result.append(LineTime(line, real[0].start, real[-1].end, items))
    if not result:
        raise AlignError("对齐结果为空：请检查歌词是否和这首歌对应、音频里是否有人声。")
    return result


# ---------------------------------------------------------------- 字幕输出
def _ass_ts(t: float) -> str:
    t = max(t, 0.0)
    h, m, s = int(t // 3600), int(t % 3600 // 60), t % 60
    return f"{h}:{m:02d}:{s:05.2f}"


def _srt_ts(t: float) -> str:
    t = max(t, 0.0)
    h, m = int(t // 3600), int(t % 3600 // 60)
    s, ms = int(t % 60), int(round((t % 1) * 1000))
    if ms == 1000:
        s, ms = s + 1, 0
    return f"{h:02d}:{m:02d}:{s:02d},{ms:03d}"


def _lrc_ts(t: float) -> str:
    t = max(t, 0.0)
    return f"{int(t // 60):02d}:{t % 60:05.2f}"


def write_ass(line_times: list[LineTime], path: Path, title: str):
    head = (
        "[Script Info]\n"
        f"Title: {title} - LyricAlign 歌词对齐\n"
        "ScriptType: v4.00+\n"
        "PlayResX: 1080\n"
        "PlayResY: 1920\n"
        "WrapStyle: 2\n"
        "ScaledBorderAndShadow: yes\n\n"
        "[V4+ Styles]\n"
        "Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, "
        "OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, "
        "ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, "
        "Alignment, MarginL, MarginR, MarginV, Encoding\n"
        "Style: Lyric,Microsoft YaHei,64,&H0000D7FF,&H00FFFFFF,&H99000000,"
        "&H66000000,-1,0,0,0,100,100,1,0,1,4,1.5,2,40,40,180,1\n\n"
        "[Events]\n"
        "Format: Layer, Start, End, Style, Name, MarginL, MarginR, "
        "MarginV, Effect, Text\n"
    )
    rows = []
    for i, lt in enumerate(line_times):
        nxt = line_times[i + 1].start if i + 1 < len(line_times) else lt.end + 1.0
        end = max(lt.end, min(lt.end + 0.45, nxt - 0.05))
        parts = [r"{\fad(120,180)}"]
        prev_end = lt.start
        for item in lt.chars:
            if item is None:
                parts.append(" ")
                continue
            gap = item.start - prev_end
            if gap > 0.03:  # 字间停顿也算进卡拉OK扫光节奏
                parts.append(r"{\kf" + str(max(1, round(gap * 100))) + r"}\h")
            k = max(1, round((item.end - item.start) * 100))
            parts.append(r"{\kf" + str(k) + "}" + item.ch)
            prev_end = item.end
        rows.append(
            f"Dialogue: 0,{_ass_ts(lt.start)},{_ass_ts(end)},Lyric,,0,0,0,,"
            + "".join(parts)
        )
    path.write_text(head + "\n".join(rows) + "\n", encoding="utf-8")


def write_srt(line_times: list[LineTime], path: Path):
    rows = []
    for i, lt in enumerate(line_times, 1):
        nxt = line_times[i].start if i < len(line_times) else lt.end + 1.0
        end = max(lt.end, min(lt.end + 0.45, nxt - 0.05))
        rows.append(f"{i}\n{_srt_ts(lt.start)} --> {_srt_ts(end)}\n{lt.text}\n")
    path.write_text("\n".join(rows), encoding="utf-8")


def write_lrc(line_times: list[LineTime], path: Path, title: str):
    rows = [f"[ti:{title}]", "[by:LyricAlign 歌词对齐]", ""]
    for lt in line_times:
        parts = [f"[{_lrc_ts(lt.start)}]"]
        for item in lt.chars:
            if item is None:
                parts.append(" ")
            else:
                parts.append(f"<{_lrc_ts(item.start)}>{item.ch}")
        parts.append(f"<{_lrc_ts(lt.end)}>")
        rows.append("".join(parts))
    path.write_text("\n".join(rows) + "\n", encoding="utf-8")


# ---------------------------------------------------------------- 主流程
def run_alignment(audio: Path, lyrics_raw: str, language, model_name: str,
                  separate: bool, out_dir: Path, formats=("ass", "srt", "lrc"),
                  log=print, progress=None) -> list[Path]:
    """
    完整流程：校验 → (分离人声) → 解码 → 加载模型 → 对齐 → 写字幕。
    progress(阶段序号, 阶段总数, 说明) 可选回调，给界面进度条用。
    返回生成的字幕文件路径列表。
    """
    def stage(i, total, msg):
        log(msg)
        if progress:
            progress(i, total, msg)

    if not audio.is_file():
        raise AlignError(f"找不到音频文件：{audio}\n请重新选择歌曲文件。")
    lines = parse_lyrics(lyrics_raw)
    if not lines:
        raise AlignError("歌词是空的。\n请粘贴准确歌词，或导入歌词 txt 文件（一行一句）。")
    out_dir.mkdir(parents=True, exist_ok=True)

    total = 5 if separate else 4
    with tempfile.TemporaryDirectory(prefix="lyricalign_") as td:
        workdir = Path(td)
        src = audio
        if separate:
            stage(1, total, "第 1 步：分离人声……")
            src = separate_vocals(audio, workdir, log)
        stage(total - 3, total, "解码音频……")
        audio_np = decode_to_16k(src, workdir, log)
        stage(total - 2, total, "加载对齐模型……")
        model = load_model(model_name, log)
        stage(total - 1, total, "逐字对齐中（CPU 上一首歌约 1~3 分钟）……")
        data = align_lyrics(audio_np, lines, language, model, log)
        aligned = _expand_words(data)
        if not aligned:
            raise AlignError("对齐没有得到任何时间戳：音频里可能没有人声，或歌词与歌曲不对应。")
        line_times = map_to_lines(lines, aligned, log)

    stage(total, total, "生成字幕文件……")
    title = audio.stem
    written = []
    writers = {"ass": write_ass, "srt": lambda lt, p, t: write_srt(lt, p),
               "lrc": write_lrc}
    for fmt in formats:
        if fmt not in writers:
            raise AlignError(f"不支持的输出格式：{fmt}（可选 ass / srt / lrc）")
        p = out_dir / f"{title}.{fmt}"
        writers[fmt](line_times, p, title)
        written.append(p)
        log(f"已生成：{p}")
    log(f"完成！共 {len(line_times)} 句，第一句 {line_times[0].start:.2f} 秒开始。")
    return written


# ---------------------------------------------------------------- 命令行
def cli(argv=None) -> int:
    ap = argparse.ArgumentParser(
        prog="lyric_align.py",
        description="LyricAlign 歌词对齐：歌曲 + 准确歌词 → ASS/SRT/LRC 逐字字幕",
    )
    ap.add_argument("audio", nargs="?",
                    help="歌曲文件（mp3/wav/flac/m4a…），不填则打开图形界面")
    ap.add_argument("--lyrics", help="歌词 txt 文件（一行一句）")
    ap.add_argument("--lyrics-text", help="直接传入歌词文本")
    ap.add_argument("--language", default="zh", choices=["zh", "en", "auto"],
                    help="演唱语言：zh 中文 / en 英文 / auto 自动（默认 zh）")
    ap.add_argument("--model", default="small", choices=MODELS,
                    help="对齐模型大小（默认 small，CPU 可跑）")
    ap.add_argument("--separate", action="store_true",
                    help="先用 Demucs 分离人声再对齐（伴奏吵时更准，但更慢）")
    ap.add_argument("--out-dir", default=".", help="字幕输出目录（默认当前目录）")
    ap.add_argument("--formats", default="ass,srt,lrc",
                    help="输出格式，逗号分隔（默认 ass,srt,lrc）")
    args = ap.parse_args(argv)

    if not args.audio:
        return gui()
    if args.lyrics:
        p = Path(args.lyrics)
        if not p.is_file():
            print(f"错误：找不到歌词文件 {p}", file=sys.stderr)
            return 2
        lyrics_raw = p.read_text(encoding="utf-8-sig", errors="replace")
    elif args.lyrics_text:
        lyrics_raw = args.lyrics_text
    else:
        print("错误：请用 --lyrics 指定歌词文件，或 --lyrics-text 直接传歌词。",
              file=sys.stderr)
        return 2
    language = None if args.language == "auto" else args.language
    formats = tuple(f.strip().lower() for f in args.formats.split(",") if f.strip())
    try:
        run_alignment(Path(args.audio), lyrics_raw, language, args.model,
                      args.separate, Path(args.out_dir), formats)
    except AlignError as e:
        print(f"\n出错了：{e}", file=sys.stderr)
        return 1
    return 0


# ---------------------------------------------------------------- 图形界面
def gui() -> int:
    try:
        import tkinter as tk
        from tkinter import filedialog, messagebox, ttk
    except ImportError:
        print("当前 Python 没有 tkinter，无法打开图形界面，请用命令行模式。",
              file=sys.stderr)
        return 1

    # 深色主题配色
    BG, CARD, CARD2 = "#14141f", "#1e1e2e", "#262640"
    FG, MUTED, ACCENT = "#f0f0f5", "#9a9ab0", "#7c5cff"
    FONT = ("Microsoft YaHei UI", 11)
    FONT_B = ("Microsoft YaHei UI", 11, "bold")

    root = tk.Tk()
    root.title(f"{APP_NAME} v{VERSION}")
    root.geometry("860x880")
    root.minsize(720, 640)
    root.configure(bg=BG)
    try:  # 图标（assets/icon.png，没有也不影响）
        base = Path(getattr(sys, "_MEIPASS", Path(__file__).parent))
        icon = base / "assets" / "icon.png"
        if icon.is_file():
            root.iconphoto(True, tk.PhotoImage(file=str(icon)))
    except Exception:
        pass

    style = ttk.Style(root)
    style.theme_use("clam")
    style.configure(".", background=BG, foreground=FG, font=FONT)
    style.configure("TLabel", background=CARD, foreground=FG)
    style.configure("Muted.TLabel", background=CARD, foreground=MUTED,
                    font=("Microsoft YaHei UI", 9))
    style.configure("TEntry", fieldbackground=CARD2, foreground=FG,
                    insertcolor=FG, borderwidth=0, padding=6)
    style.configure("TCombobox", fieldbackground=CARD2, foreground=FG,
                    background=CARD2, borderwidth=0, padding=4)
    style.map("TCombobox", fieldbackground=[("readonly", CARD2)],
              foreground=[("readonly", FG)])
    style.configure("TCheckbutton", background=CARD, foreground=FG)
    style.map("TCheckbutton", background=[("active", CARD)])
    style.configure("Ghost.TButton", background=CARD2, foreground=FG,
                    borderwidth=0, padding=(14, 7))
    style.map("Ghost.TButton", background=[("active", "#32325a")])
    style.configure("Accent.TButton", background=ACCENT, foreground="white",
                    font=("Microsoft YaHei UI", 13, "bold"),
                    borderwidth=0, padding=(28, 12))
    style.map("Accent.TButton", background=[("active", "#8f73ff"),
                                            ("disabled", "#44445e")])
    style.configure("Horizontal.TProgressbar", background=ACCENT,
                    troughcolor=CARD2, borderwidth=0, thickness=10)

    # ---- 渐变标题栏（Canvas 画蓝紫粉渐变） ----
    header = tk.Canvas(root, height=92, highlightthickness=0, bg=BG)
    header.pack(fill="x")

    def draw_header(_=None):
        header.delete("all")
        w = max(header.winfo_width(), 2)
        c1, c2, c3 = (0x2b, 0x2d, 0x6e), (0x7c, 0x5c, 0xff), (0xff, 0x5c, 0xa8)
        for x in range(w):
            t = x / w
            a, b, u = (c1, c2, t * 2) if t < 0.5 else (c2, c3, t * 2 - 1)
            col = "#%02x%02x%02x" % tuple(
                round(a[i] + (b[i] - a[i]) * u) for i in range(3))
            header.create_line(x, 0, x, 92, fill=col)
        header.create_text(28, 34, anchor="w", fill="white",
                           font=("Microsoft YaHei UI", 22, "bold"),
                           text="🎵 LyricAlign 歌词对齐")
        header.create_text(30, 66, anchor="w", fill="#e8e4ff",
                           font=("Microsoft YaHei UI", 10),
                           text="歌曲 + 准确歌词 → 逐字对齐的卡拉OK字幕 · 全本地运行，不上传")
    header.bind("<Configure>", draw_header)

    body = tk.Frame(root, bg=BG)
    body.pack(fill="both", expand=True, padx=18, pady=14)

    def card(title):
        outer = tk.Frame(body, bg=CARD, padx=16, pady=12,
                         highlightbackground="#2e2e48", highlightthickness=1)
        outer.pack(fill="x", pady=(0, 12))
        ttk.Label(outer, text=title, font=FONT_B).pack(anchor="w", pady=(0, 8))
        return outer

    out_var = tk.StringVar()

    # ---- 1. 歌曲 ----
    c1 = card("① 选择歌曲")
    row = tk.Frame(c1, bg=CARD)
    row.pack(fill="x")
    audio_var = tk.StringVar()
    ttk.Entry(row, textvariable=audio_var).pack(side="left", fill="x", expand=True)

    def pick_audio():
        p = filedialog.askopenfilename(
            title="选择歌曲",
            filetypes=[("音频", "*.mp3 *.wav *.flac *.m4a *.ogg *.aac"),
                       ("所有文件", "*.*")])
        if p:
            audio_var.set(p)
            if not out_var.get():
                out_var.set(str(Path(p).parent))

    ttk.Button(row, text="浏览…", style="Ghost.TButton",
               command=pick_audio).pack(side="left", padx=(8, 0))

    # ---- 2. 歌词 ----
    c2 = card("② 歌词（一行一句，粘贴或导入 txt）")
    lyrics_text = tk.Text(c2, height=6, bg=CARD2, fg=FG, insertbackground=FG,
                          relief="flat", font=FONT, padx=10, pady=8, wrap="word")
    lyrics_text.pack(fill="both", expand=True)
    lyrics_text.insert("1.0", "把准确歌词粘贴到这里，一行一句……")

    def clear_hint(_):
        if lyrics_text.get("1.0", "end").strip().startswith("把准确歌词"):
            lyrics_text.delete("1.0", "end")

    lyrics_text.bind("<FocusIn>", clear_hint)

    def import_lyrics():
        p = filedialog.askopenfilename(
            title="导入歌词",
            filetypes=[("文本", "*.txt *.lrc"), ("所有文件", "*.*")])
        if p:
            text = Path(p).read_text(encoding="utf-8-sig", errors="replace")
            text = re.sub(r"\[\d+:\d+[\d:.]*\]", "", text)  # 去掉 LRC 时间戳
            text = re.sub(r"<\d+:\d+[\d:.]*>", "", text)
            lyrics_text.delete("1.0", "end")
            lyrics_text.insert("1.0", text.strip())

    ttk.Button(c2, text="导入歌词文件…", style="Ghost.TButton",
               command=import_lyrics).pack(anchor="e", pady=(8, 0))

    # ---- 3. 选项 ----
    c3 = card("③ 选项")
    opt = tk.Frame(c3, bg=CARD)
    opt.pack(fill="x")
    lang_var = tk.StringVar(value="中文")
    model_var = tk.StringVar(value="small")
    sep_var = tk.BooleanVar(value=True)
    for label, var, values in (("演唱语言", lang_var, list(LANGUAGES)),
                               ("模型大小", model_var, MODELS)):
        ttk.Label(opt, text=label).pack(side="left")
        ttk.Combobox(opt, textvariable=var, values=values, width=10,
                     state="readonly").pack(side="left", padx=(6, 18))
    ttk.Checkbutton(opt, text="先分离人声（更准，更慢）",
                    variable=sep_var).pack(side="left")
    row2 = tk.Frame(c3, bg=CARD)
    row2.pack(fill="x", pady=(10, 0))
    ttk.Label(row2, text="输出目录").pack(side="left")
    ttk.Entry(row2, textvariable=out_var).pack(
        side="left", fill="x", expand=True, padx=(6, 8))

    def pick_out():
        p = filedialog.askdirectory(title="选择字幕输出目录")
        if p:
            out_var.set(p)

    ttk.Button(row2, text="浏览…", style="Ghost.TButton",
               command=pick_out).pack(side="left")
    ttk.Label(
        c3, style="Muted.TLabel",
        text="输出三种格式：ASS 卡拉OK逐字字幕 · SRT 逐句字幕 · LRC 逐字歌词。"
             "第一次运行会自动下载模型（small 约 500MB），请保持联网。",
    ).pack(anchor="w", pady=(8, 0))

    # ---- 开始 + 进度 + 日志 ----
    start_btn = ttk.Button(body, text="▶  开始对齐", style="Accent.TButton")
    start_btn.pack(pady=(2, 10))
    progress = ttk.Progressbar(body, mode="determinate", maximum=100)
    progress.pack(fill="x")
    status_var = tk.StringVar(value="就绪")
    tk.Label(body, textvariable=status_var, bg=BG, fg=MUTED,
             font=("Microsoft YaHei UI", 9)).pack(anchor="w", pady=(4, 6))
    log_text = tk.Text(body, height=5, bg="#10101a", fg="#b8b8d0",
                       insertbackground=FG, relief="flat",
                       font=("Consolas", 9), padx=10, pady=8, state="disabled")
    log_text.pack(fill="both", expand=True)

    def log(msg):
        def _append():
            log_text.configure(state="normal")
            log_text.insert("end", str(msg) + "\n")
            log_text.see("end")
            log_text.configure(state="disabled")
        root.after(0, _append)

    def on_progress(i, total, msg):
        def _upd():
            progress.configure(value=i / total * 100)
            status_var.set(msg)
        root.after(0, _upd)

    def worker():
        try:
            written = run_alignment(
                Path(audio_var.get().strip()),
                lyrics_text.get("1.0", "end"),
                LANGUAGES[lang_var.get()], model_var.get(), sep_var.get(),
                Path(out_var.get().strip() or "."),
                log=log, progress=on_progress,
            )
            root.after(0, lambda: progress.configure(value=100))
            root.after(0, lambda: status_var.set("完成 ✔"))
            names = "\n".join(str(p) for p in written)
            root.after(0, lambda: messagebox.showinfo(
                "对齐完成", f"字幕已生成：\n{names}"))
        except AlignError as e:
            log(f"出错：{e}")
            root.after(0, lambda: status_var.set("出错了，看日志"))
            root.after(0, lambda: messagebox.showerror("出错了", str(e)))
        except Exception:
            log(traceback.format_exc())
            root.after(0, lambda: messagebox.showerror(
                "出错了", "发生未知错误，详情见下方日志。"))
        finally:
            root.after(0, lambda: start_btn.configure(state="normal"))

    def start():
        if not audio_var.get().strip():
            messagebox.showwarning("还没选歌", "请先选择歌曲文件。")
            return
        if lyrics_text.get("1.0", "end").strip().startswith("把准确歌词"):
            messagebox.showwarning("还没填歌词", "请粘贴歌词，或导入歌词文件。")
            return
        start_btn.configure(state="disabled")
        progress.configure(value=0)
        threading.Thread(target=worker, daemon=True).start()

    start_btn.configure(command=start)
    root.mainloop()
    return 0


if __name__ == "__main__":
    sys.exit(cli())
