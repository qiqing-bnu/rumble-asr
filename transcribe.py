#!/usr/bin/env python3
"""Rumble-2-Flash local audio transcription CLI."""

import argparse
import re
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent
DEFAULT_MODEL = ROOT_DIR / "models" / "Rumble-2-Flash"
OUTPUT_DIR = ROOT_DIR / "output"
AUDIO_EXT = {".wav", ".mp3", ".m4a", ".flac", ".ogg", ".aac", ".opus"}
VIDEO_EXT = {".mp4", ".mkv", ".mov", ".avi", ".webm", ".m4v", ".flv", ".wmv"}
SAMPLE_RATE = 16000
CHUNK_SAMPLES = 30 * SAMPLE_RATE
SENT_SPLIT_RE = re.compile(r"(?<=[。！？；…!?;])|(?<=[.!?])\s+")


def _join(a: str, b: str) -> str:
    """Concatenate Chinese directly, but keep a space between Latin words."""
    if not a:
        return b
    if not b:
        return a
    if a[-1].isascii() and b[0].isascii() and a[-1].isalnum() and b[0].isalnum():
        return a + " " + b
    return a + b


def split_sentences(text: str):
    text = re.sub(r"\s+", " ", text).strip()
    if not text:
        return []
    return [p.strip() for p in SENT_SPLIT_RE.split(text) if p.strip()]


def wrap_sentences(text: str, max_chars: int):
    """Break one block of text into paragraph-sized pieces on sentence ends."""
    paras, cur = [], ""
    for sentence in split_sentences(text):
        if cur and len(cur) + len(sentence) > max_chars:
            paras.append(cur)
            cur = sentence
        else:
            cur = _join(cur, sentence)
    if cur:
        paras.append(cur)
    return paras


def _quiet_cut(audio, ideal: int, search_seconds: float, min_pause: float):
    """Find a cut point near `ideal` that sits inside a pause.

    Returns (cut_sample, pause_samples). Falls back to `ideal` when the
    neighbourhood has no clear silence (continuous speech, music, noise).
    """
    import numpy as np

    window = int(search_seconds * SAMPLE_RATE)
    lo = max(0, ideal - window)
    hi = min(len(audio), ideal + window)
    seg = audio[lo:hi]
    frame = int(0.02 * SAMPLE_RATE)
    n = len(seg) // frame
    if n < 5:
        return ideal, 0
    frames = seg[:n * frame].reshape(n, frame)
    rms = np.sqrt((frames ** 2).mean(axis=1) + 1e-12)
    median = float(np.median(rms))
    if median <= 1e-6:
        return ideal, 0
    quiet = rms < median * 0.35
    min_frames = max(1, int(min_pause * SAMPLE_RATE / frame))

    best_cut, best_pause = ideal, 0
    best_dist = None
    i = 0
    while i < n:
        if not quiet[i]:
            i += 1
            continue
        j = i
        while j + 1 < n and quiet[j + 1]:
            j += 1
        if j - i + 1 >= min_frames:
            centre = lo + int((i + j + 1) / 2 * frame)
            dist = abs(centre - ideal)
            if best_dist is None or dist < best_dist:
                best_dist = dist
                best_cut = centre
                best_pause = (j - i + 1) * frame
        i = j + 1
    return best_cut, best_pause


def plan_chunks(audio, chunk_seconds: float = 30.0, search_seconds: float = 8.0,
                min_pause: float = 0.35):
    """Split audio into chunks that start/end inside quiet gaps.

    Returns [(start, end, pause_samples_at_start)] so paragraph breaks can
    follow the real pauses.
    """
    total = len(audio)
    target = int(chunk_seconds * SAMPLE_RATE)
    if total <= target * 1.15:
        return [(0, total, 0)]
    bounds, pauses = [0], [0]
    pos = 0
    while total - pos > target * 1.15:
        cut, pause = _quiet_cut(audio, pos + target, search_seconds, min_pause)
        cut = min(total, max(cut, pos + int(target * 0.5)))
        bounds.append(cut)
        pauses.append(pause)
        pos = cut
    bounds.append(total)
    return [(bounds[i], bounds[i + 1], pauses[i]) for i in range(len(bounds) - 1)]


def build_document(parts, max_chars: int, paragraph: bool = True):
    """Turn per-chunk texts into the final transcript (paragraphs when asked)."""
    if not paragraph:
        text = ""
        for part, _pause in parts:
            text = _join(text, part)
        return text
    paras = []
    for part, pause in parts:
        pieces = wrap_sentences(part, max_chars)
        if not pieces:
            continue
        # Short pause and room left -> keep flowing in the current paragraph.
        if paras and pause < 1200 and len(paras[-1]) + len(pieces[0]) <= max_chars * 1.2:
            paras[-1] = _join(paras[-1], pieces.pop(0))
        paras.extend(pieces)
    merged = []
    for para in paras:
        if merged and len(para) < 40 and len(merged[-1]) + len(para) <= max_chars:
            merged[-1] = _join(merged[-1], para)
        else:
            merged.append(para)
    return "\n\n".join(merged)


def fmt_clock(seconds: float) -> str:
    """Compact elapsed/remaining duration, e.g. 2分10秒 or 35秒."""
    seconds = max(0, int(round(seconds)))
    m, s = divmod(seconds, 60)
    h, m = divmod(m, 60)
    if h:
        return f"{h}小时{m}分{s}秒"
    if m:
        return f"{m}分{s}秒"
    return f"{s}秒"


def fmt_min_sec(seconds: float) -> str:
    """Always 'X分Y秒' for the completion message."""
    seconds = max(0, int(round(seconds)))
    m, s = divmod(seconds, 60)
    return f"{m}分{s:02d}秒"


def unique_output(stem: str, suffix: str = ".txt") -> Path:
    """Return a non-colliding path in output/, adding (1), (2), ... before suffix."""
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    candidate = OUTPUT_DIR / f"{stem}{suffix}"
    index = 1
    while candidate.exists():
        candidate = OUTPUT_DIR / f"{stem}（{index}）{suffix}"
        index += 1
    return candidate


def parse_args():
    p = argparse.ArgumentParser(description="Transcribe audio with Rumble-2-Flash")
    p.add_argument("audio", nargs="+", help="Audio file path(s), URL(s), or a folder")
    p.add_argument("--model", default=str(DEFAULT_MODEL), help="Local model directory")
    p.add_argument("--language", default=None,
                   help="Force language by English name, e.g. Chinese, English. Omit to auto-detect")
    p.add_argument("--output", default=None, help="Output .txt path (only for a single input)")
    p.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    p.add_argument("--max-new-tokens", type=int, default=512)
    p.add_argument("--digits", action="store_true", default=True, help="Write numbers as digits (default)")
    p.add_argument("--no-digits", dest="digits", action="store_false")
    p.add_argument("--filler", action="store_true", help="Keep filler words such as um/uh")
    p.add_argument("--no-verbatim", action="store_true", help="Collapse repeated words")
    p.add_argument("--no-paragraph", dest="paragraph", action="store_false",
                   help="Write one continuous block instead of paragraphs")
    p.add_argument("--paragraph-chars", type=int, default=300,
                   help="Preferred paragraph length in characters (default 300)")
    p.add_argument("--no-smart-split", dest="smart_split", action="store_false",
                   help="Cut at fixed 30s marks instead of at quiet gaps")
    p.add_argument("--chunk-seconds", type=float, default=30.0,
                   help="Target chunk length before snapping to a pause (default 30)")
    return p.parse_args()


def expand_inputs(items):
    files = []
    for item in items:
        path = Path(item)
        if path.is_dir():
            files.extend(sorted(f for f in path.iterdir()
                                if f.suffix.lower() in AUDIO_EXT | VIDEO_EXT))
        else:
            files.append(path)
    return files


def media_to_wav(media: Path, tmp_dir: Path) -> Path:
    """Decode the audio track of any media file to 16 kHz mono WAV for Rumble."""
    from ffmpeg_util import ffmpeg_exe
    out = tmp_dir / (media.stem + ".wav")
    cmd = [ffmpeg_exe(), "-nostdin", "-v", "error", "-y",
           "-i", str(media), "-vn", "-ac", "1", "-ar", "16000",
           "-c:a", "pcm_s16le", str(out)]
    subprocess.run(cmd, check=True)
    return out


def load_audio(media: Path, tmp_dir: Path):
    """Return float32 mono 16 kHz samples from an audio or video file."""
    import librosa
    path = media if media.suffix.lower() == ".wav" else media_to_wav(media, tmp_dir)
    audio, _ = librosa.load(str(path), sr=SAMPLE_RATE, mono=True)
    return audio


def load_model(args):
    import torch
    try:
        from transformers import AutoProcessor, AutoModelForMultimodalLM
        model_cls = AutoModelForMultimodalLM
    except ImportError:
        from transformers import AutoProcessor, Qwen3ASRForConditionalGeneration as model_cls

    device = args.device
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"

    dtype = torch.float16 if device == "cuda" else torch.float32
    processor = AutoProcessor.from_pretrained(args.model, local_files_only=True)
    model = model_cls.from_pretrained(args.model, dtype=dtype, local_files_only=True).to(device)
    model.eval()
    return processor, model, device


def transcribe_one(audio, processor, model, device, args):
    import torch

    options = {
        "language": args.language,
        "digits": args.digits,
        "filler": args.filler,
        "verbatim": not args.no_verbatim,
    }
    options = {k: v for k, v in options.items() if v is not None}

    audio_input = str(audio) if isinstance(audio, Path) else audio
    try:
        inputs = processor.apply_transcription_request(
            audio=audio_input, return_tensors="pt", **options)
    except TypeError:
        inputs = processor.apply_transcription_request(audio=audio_input, **options)
    inputs = inputs.to(device, dtype=model.dtype)

    with torch.inference_mode():
        output = model.generate(**inputs, max_new_tokens=args.max_new_tokens)
    generated = output[:, inputs["input_ids"].shape[-1]:]

    try:
        text = processor.decode(generated, return_format="transcription_only")[0]
    except (TypeError, ValueError):
        text = processor.batch_decode(generated, skip_special_tokens=True)[0]

    # When language is auto-detected some versions prepend "language <Name><asr_text>".
    text = re.sub(r"^\s*language\s+[A-Za-z]+\s*<asr_text>\s*", "", text)
    text = re.sub(r"^\s*<asr_text>\s*", "", text)
    return text.strip()


def main():
    args = parse_args()
    files = expand_inputs(args.audio)
    if not files:
        sys.exit("No audio files found.")
    if args.output and len(files) > 1:
        sys.exit("--output can only be used with a single audio file.")

    processor, model, device = load_model(args)
    print(f"Model: {args.model}\nDevice: {device}\n", flush=True)
    try:
        from ffmpeg_util import ffmpeg_exe, ffmpeg_source
        print(f"FFmpeg: {ffmpeg_exe()} ({ffmpeg_source()})", flush=True)
    except Exception as exc:
        print(f"FFmpeg: 不可用（{exc}）", flush=True)

    with tempfile.TemporaryDirectory(prefix="rumble_media_") as td:
        for media in files:
            file_start = time.perf_counter()
            audio = load_audio(media, Path(td))
            if args.smart_split:
                chunks = plan_chunks(audio, args.chunk_seconds)
            else:
                chunks = [(s, min(s + CHUNK_SAMPLES, len(audio)), 0)
                          for s in range(0, len(audio), CHUNK_SAMPLES)]
            total_chunks = max(1, len(chunks))
            done = 0
            chunk_start = time.perf_counter()

            def report_progress():
                elapsed = time.perf_counter() - chunk_start
                pct = done / total_chunks * 100
                if done:
                    remain = fmt_clock(elapsed / done * (total_chunks - done))
                else:
                    remain = "计算中"
                print(f"\r[转写进度] {pct:5.1f}% ({done}/{total_chunks} 段) | "
                      f"已用时 {fmt_clock(elapsed)} | 预计剩余 {remain}",
                      end="", flush=True)

            report_progress()
            parts = []
            for start, end, pause in chunks:
                part = transcribe_one(audio[start:end], processor, model, device, args)
                done += 1
                report_progress()
                if part:
                    parts.append((part, pause))
            print(flush=True)
            text = build_document(parts, max(60, args.paragraph_chars), args.paragraph)
            out = Path(args.output) if args.output else unique_output(media.stem)
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_text(text + "\n", encoding="utf-8")
            elapsed_total = time.perf_counter() - file_start
            print(f"[{media.name}] -> {out}\n{text}\n", flush=True)
            print(f"已完成【{media.name}】的文字转录，共耗时{fmt_min_sec(elapsed_total)}", flush=True)


if __name__ == "__main__":
    main()
