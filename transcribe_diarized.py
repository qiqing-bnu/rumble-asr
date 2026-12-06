#!/usr/bin/env python3
"""Transcription with timestamps and anonymous speaker labels.

Text comes from Rumble-2-Flash (default); timestamps and speaker ids come from
FunASR FSMN-VAD + CAM++ clustering. Use --asr funasr to skip Rumble entirely.
"""

import argparse
import subprocess
import tempfile
import time
from pathlib import Path

import numpy as np
import soundfile as sf

from transcribe import (DEFAULT_MODEL, OUTPUT_DIR, load_model, transcribe_one,
                        fmt_clock, fmt_min_sec)

AUDIO_EXT = {".wav", ".mp3", ".m4a", ".flac", ".ogg", ".aac", ".opus"}
VAD_MODEL = "iic/speech_fsmn_vad_zh-cn-16k-common-pytorch"
SPK_MODEL = "iic/speech_campplus_sv_zh-cn_16k-common"


def parse_args():
    p = argparse.ArgumentParser(description="Diarized transcript with timestamps")
    p.add_argument("media", help="Audio or video file")
    p.add_argument("--model", default=str(DEFAULT_MODEL), help="Rumble-2-Flash model dir")
    p.add_argument("--language", default=None, help="e.g. Chinese, English; omit to detect")
    p.add_argument("--asr", choices=["rumble", "funasr"], default="rumble")
    p.add_argument("--speakers", type=int, default=None, help="Hint for expected speaker count")
    p.add_argument("--merge-gap", type=int, default=0, help="Merge same-speaker sentences closer than this (ms)")
    p.add_argument("--output", default=None, help="Output .txt path")
    p.add_argument("--srt", default=None, help="Output .srt path")
    p.add_argument("--device", default="cpu", choices=["cpu", "cuda"])
    p.add_argument("--max-new-tokens", type=int, default=512)
    p.add_argument("--digits", action="store_true", default=True)
    p.add_argument("--no-digits", dest="digits", action="store_false")
    p.add_argument("--filler", action="store_true")
    p.add_argument("--no-verbatim", action="store_true")
    p.add_argument("--no-speaker", dest="speaker", action="store_false",
                   help="Omit 说话人N labels; keep timestamps only")
    return p.parse_args()


def to_wav(media: Path, tmp: Path) -> Path:
    if media.suffix.lower() == ".wav":
        return media
    from ffmpeg_util import ffmpeg_exe
    out = tmp / "audio.wav"
    cmd = [ffmpeg_exe(), "-nostdin", "-v", "error", "-y",
           "-i", str(media), "-vn", "-ac", "1", "-ar", "16000",
           "-c:a", "pcm_s16le", str(out)]
    subprocess.run(cmd, check=True)
    return out


def get_segments(wav: Path, speakers: int | None, device: str):
    from funasr import AutoModel
    from funasr.utils.postprocess_utils import rich_transcription_postprocess

    model = AutoModel(
        model="iic/SenseVoiceSmall",
        vad_model=VAD_MODEL,
        spk_model=SPK_MODEL,
        punc_model="ct-punc",
        hub="ms",
        device=device,
        disable_pbar=True,
        disable_update=True,
    )
    kwargs = {"batch_size_s": 300}
    if speakers:
        kwargs["oracle_num"] = speakers
    result = model.generate(input=str(wav), **kwargs)[0]
    segs = []
    for s in result.get("sentence_info", []):
        text = s.get("sentence") or s.get("text") or ""
        try:
            text = rich_transcription_postprocess(text)
        except Exception:
            pass
        text = text.strip()
        # Skip silence/music-only VAD chunks; otherwise Rumble may hallucinate on them.
        if not text or "nospeech" in text.lower():
            continue
        segs.append({
            "start": int(s.get("start", 0)),
            "end": int(s.get("end", 0)),
            "spk": int(s.get("spk", 0)),
            "text": text,
        })
    return segs


def unique_output_pair(stem: str):
    """Return (txt, srt) paths in output/, both sharing the same (n) suffix."""
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    txt = OUTPUT_DIR / f"{stem}.diarized.txt"
    srt = txt.with_suffix(".srt")
    index = 1
    while txt.exists() or srt.exists():
        txt = OUTPUT_DIR / f"{stem}（{index}）.diarized.txt"
        srt = txt.with_suffix(".srt")
        index += 1
    return txt, srt


def merge_segments(segs, gap_ms: int):
    merged = []
    for s in segs:
        if merged and merged[-1]["spk"] == s["spk"] and s["start"] - merged[-1]["end"] <= gap_ms:
            prev = merged[-1]
            prev["end"] = s["end"]
            if s["text"]:
                prev["text"] = (prev["text"] + s["text"]).strip()
        else:
            merged.append(dict(s))
    return merged


def clock(ms: int, sep: str = ".") -> str:
    h, rem = divmod(int(ms), 3_600_000)
    m, rem = divmod(rem, 60_000)
    s, frac = divmod(rem, 1000)
    return f"{h:02d}:{m:02d}:{s:02d}{sep}{frac:03d}"


def main():
    args = parse_args()
    media = Path(args.media).resolve()
    if not media.is_file():
        raise SystemExit(f"File not found: {media}")

    if args.output or args.srt:
        txt_out = Path(args.output).resolve() if args.output else media.with_suffix(".diarized.txt")
        srt_out = Path(args.srt).resolve() if args.srt else txt_out.with_suffix(".srt")
    else:
        txt_out, srt_out = unique_output_pair(media.stem)
    txt_out.parent.mkdir(parents=True, exist_ok=True)

    file_start = time.perf_counter()
    done = 0
    total = 1
    phase_start = time.perf_counter()

    def report_progress():
        elapsed = time.perf_counter() - phase_start
        pct = done / total * 100
        remain = fmt_clock(elapsed / done * (total - done)) if done else "计算中"
        print(f"\r[转写进度] {pct:5.1f}% ({done}/{total} 句) | "
              f"已用时 {fmt_clock(elapsed)} | 预计剩余 {remain}",
              end="", flush=True)

    with tempfile.TemporaryDirectory(prefix="rumble_diarize_") as td:
        try:
            from ffmpeg_util import ffmpeg_exe, ffmpeg_source
            print(f"FFmpeg: {ffmpeg_exe()} ({ffmpeg_source()})", flush=True)
        except Exception as exc:
            print(f"FFmpeg: 不可用（{exc}）", flush=True)
        wav = to_wav(media, Path(td))
        print("Detecting speech segments and speakers (ModelScope models, first run downloads)...", flush=True)
        segs = get_segments(wav, args.speakers, args.device)
        if not segs:
            raise SystemExit("No speech segments detected.")

        if args.asr == "rumble":
            processor, model, device = load_model(args)
            audio, sr = sf.read(wav, dtype="float32", always_2d=False)
            total = len(segs)
            done = 0
            phase_start = time.perf_counter()
            report_progress()
            for s in segs:
                pad = int(0.08 * sr)
                lo = max(0, int(s["start"] / 1000 * sr) - pad)
                hi = min(len(audio), int(s["end"] / 1000 * sr) + pad)
                if hi <= lo:
                    continue
                s["text"] = transcribe_one(audio[lo:hi], processor, model, device, args)
                done += 1
                report_progress()
            print(flush=True)
        else:
            done = total = 1
            report_progress()
            print(flush=True)

        segs = merge_segments([s for s in segs if s["text"]], args.merge_gap)
        lines = []
        if args.speaker:
            lines.append("# 说话人编号为匿名编号，仅表示本文件中的相对身份\n")
        for s in segs:
            label = f"说话人{s['spk'] + 1}：" if args.speaker else ""
            lines.append(f"[{clock(s['start'])} --> {clock(s['end'])}] {label}{s['text']}")
        txt_out.write_text("\n".join(lines) + "\n", encoding="utf-8")

        srt_lines = []
        for i, s in enumerate(segs, 1):
            label = f"说话人{s['spk'] + 1}：" if args.speaker else ""
            srt_lines.extend([
                str(i),
                f"{clock(s['start'], ',')} --> {clock(s['end'], ',')}",
                f"{label}{s['text']}",
                "",
            ])
        srt_out.write_text("\n".join(srt_lines), encoding="utf-8")

    elapsed_total = time.perf_counter() - file_start
    print(f"Done: {txt_out}\n      {srt_out}", flush=True)
    body = [l for l in lines if not l.startswith("# ")]
    for line in body[:5]:
        print(line, flush=True)
    print(f"已完成【{media.name}】的文字转录，共耗时{fmt_min_sec(elapsed_total)}", flush=True)


if __name__ == "__main__":
    main()
