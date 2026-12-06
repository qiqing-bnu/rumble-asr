#!/usr/bin/env python3
"""Locate an ffmpeg executable for the Rumble transcription tools.

Lookup order (first existing wins):
  1. <project>/bin/ffmpeg/ffmpeg.exe      - bundled copy, makes the project self-contained
  2. <parent>/ffmpeg/bin/ffmpeg.exe       - sibling portable install (C:\\Portable Program\\ffmpeg)
  3. imageio_ffmpeg bundled binary        - static build inside the virtualenv
  4. ffmpeg on PATH
"""

import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parent
BUNDLED = ROOT / "bin" / "ffmpeg" / "ffmpeg.exe"
SIBLING = ROOT.parent / "ffmpeg" / "bin" / "ffmpeg.exe"

_cached = None


def ffmpeg_exe() -> str:
    """Return the path of the ffmpeg executable to use."""
    global _cached
    if _cached:
        return _cached
    for candidate in (BUNDLED, SIBLING):
        if candidate.is_file():
            _cached = str(candidate)
            return _cached
    try:
        import imageio_ffmpeg
        _cached = imageio_ffmpeg.get_ffmpeg_exe()
        return _cached
    except Exception:
        pass
    found = shutil.which("ffmpeg")
    if found:
        _cached = found
        return _cached
    raise RuntimeError(
        "未找到 ffmpeg：请把 ffmpeg.exe 放到 bin\\ffmpeg\\ 下，或安装 imageio-ffmpeg。"
    )


def ffmpeg_source() -> str:
    """Human-readable description of where the executable came from."""
    exe = Path(ffmpeg_exe())
    if exe == BUNDLED:
        return "项目内置 (bin/ffmpeg)"
    if exe == SIBLING:
        return "Portable Program/ffmpeg"
    if "imageio_ffmpeg" in str(exe):
        return "imageio-ffmpeg 静态版"
    return "系统 PATH"


if __name__ == "__main__":
    print(ffmpeg_exe())
    print(ffmpeg_source())
