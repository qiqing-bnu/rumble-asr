#!/usr/bin/env python3
"""Local web UI backend for transcribe_diarized.py.

Same design as web_server.py, but for the timestamp/speaker version:
- progress is reported per sentence (句) instead of per chunk (段)
- each job produces a .diarized.txt plus a matching .srt
- output paths are announced with "Done: <txt>" instead of "[file] -> <txt>"
"""

import json
import os
import queue
import re
import socket
import subprocess
import sys
import threading
import time
import uuid
import webbrowser
from collections import deque
from pathlib import Path

from flask import Flask, Response, jsonify, request, send_from_directory

from version import __version__

ROOT = Path(__file__).resolve().parent
SCRIPT = ROOT / "transcribe_diarized.py"
WEB_DIR = ROOT / "web"
PAGE = "index_diarized.html"
UPLOAD_DIR = ROOT / "web_uploads_diarized"
WEB_DIR.mkdir(exist_ok=True)
UPLOAD_DIR.mkdir(exist_ok=True)

PORT = 8766

app = Flask(__name__, static_folder=None)
VERSION = __version__


@app.after_request
def no_store_html(resp):
    if resp.mimetype == "text/html":
        resp.headers["Cache-Control"] = "no-store, max-age=0"
    return resp

PROGRESS_RE = re.compile(
    r"\[转写进度\]\s*([\d.]+)%\s*\((\d+)/(\d+)\s*(句|段)\)\s*\|\s*"
    r"已用时\s*(\S+)\s*\|\s*预计剩余\s*(.+)"
)
DONE_RE = re.compile(r"已完成【(.+?)】的文字转录，共耗时(.+)")
DONE_PATH_RE = re.compile(r"^Done:\s*(.+?\.txt)\s*$")

NOISE_PREFIXES = (
    "20", "[INFO]", "[WARNING]", "[DEBUG]", "[ERROR]", "[2026",
    "Model:", "Device:", "FFmpeg:", "Loading", "download models", "ckpt",
    "Prefix", "funasr version", "rtf_avg",
)
ERROR_HINTS = (
    "No speech segments", "File not found", "Traceback", "SystemExit",
    "Error", "error", "Exception", "failed",
)

state = {
    "running": False,
    "current_file": "",
    "percent": 0.0,
    "done_chunks": 0,
    "total_chunks": 0,
    "unit": "句",
    "elapsed": "0秒",
    "remaining": "计算中",
    "total_time": "",
    "preview": "",
    "results": [],
    "message": "就绪",
    "terminated": False,
    "version": VERSION,
}
lock = threading.Lock()
listeners = []
recent_lines = deque(maxlen=40)


def public_state():
    with lock:
        return {k: v for k, v in state.items()
                if k != "proc" and not k.startswith("_")}


def broadcast():
    snap = public_state()
    for q in list(listeners):
        try:
            q.put_nowait(snap)
        except queue.Full:
            pass


def reset_state():
    with lock:
        state.update({
            "running": True,
            "current_file": "",
            "percent": 0.0,
            "done_chunks": 0,
            "total_chunks": 0,
            "unit": "句",
            "elapsed": "0秒",
            "remaining": "计算中",
            "total_time": "",
            "preview": "",
            "results": [],
            "message": "正在启动转写...",
            "terminated": False,
        })


def read_result(path, retries=3, limit=200000):
    """Read the transcript text; skip the leading comment line."""
    text = ""
    for attempt in range(retries):
        try:
            text = Path(path).read_text(encoding="utf-8", errors="replace")
            break
        except Exception:
            if attempt == retries - 1:
                return ""
            time.sleep(0.3)
    lines = text.splitlines()
    if lines and lines[0].startswith("# "):
        lines = lines[1:]
    return "\n".join(lines).strip()[:limit]


def handle_line(line):
    line = line.strip()
    if not line:
        return
    m = PROGRESS_RE.search(line)
    if m:
        with lock:
            state["percent"] = float(m.group(1))
            state["done_chunks"] = int(m.group(2))
            state["total_chunks"] = int(m.group(3))
            state["unit"] = m.group(4)
            state["elapsed"] = m.group(5)
            state["remaining"] = m.group(6).strip()
            state["message"] = "转写中"
        broadcast()
        return
    m = DONE_PATH_RE.match(line)
    if m:
        with lock:
            state["last_out"] = m.group(1)
            state["message"] = "文件已完成，正在写出结果"
        broadcast()
        return
    m = DONE_RE.search(line)
    if m:
        name = m.group(1)
        with lock:
            out = state.get("last_out", "")
        text = read_result(out) if out else ""
        token_txt = uuid.uuid4().hex
        token_srt = uuid.uuid4().hex
        srt = str(Path(out).with_suffix(".srt")) if out else ""
        with lock:
            state["total_time"] = m.group(2).strip()
            state["preview"] = text
            state["results"].append({
                "name": name,
                "text_path": out,
                "srt_path": srt,
                "total_time": state["total_time"],
                "chars": len(text),
                "download": "/api/download/" + token_txt + "/" + Path(name).stem + ".txt",
                "srt_download": "/api/download/" + token_srt + "/" + Path(name).stem + ".srt",
                "download_token": token_txt,
            })
            state.setdefault("_downloads", {})[token_txt] = out
            state.setdefault("_downloads", {})[token_srt] = srt
            state["message"] = "已完成 " + name
        broadcast()
        return
    if line.startswith("Detecting speech segments"):
        with lock:
            state["message"] = "正在检测语音段与说话人（首次运行会下载模型）"
        broadcast()
        return
    # FunASR/ModelScope write their own log lines to stdout; keep them out of the UI.
    if line.startswith(NOISE_PREFIXES):
        return
    if any(hint in line for hint in ERROR_HINTS):
        with lock:
            state["message"] = line[:200]
        broadcast()


def reader(proc):
    buf = ""
    try:
        while True:
            ch = proc.stdout.read(1)
            if not ch:
                break
            if ch in "\r\n":
                if buf.strip():
                    recent_lines.append(buf.strip())
                    handle_line(buf)
                buf = ""
            else:
                buf += ch
        if buf.strip():
            recent_lines.append(buf.strip())
            handle_line(buf)
    except Exception as exc:
        with lock:
            state["message"] = "读取输出失败: " + str(exc)[:160]
        broadcast()


def waiter(proc):
    code = proc.wait()
    with lock:
        state["running"] = False
        if not state["terminated"]:
            if code == 0:
                state["percent"] = 100.0
                state["message"] = "全部完成"
            else:
                detail = ""
                for line in reversed(list(recent_lines)):
                    if line.startswith("[转写进度]") or line.startswith(NOISE_PREFIXES):
                        continue
                    detail = line[:200]
                    break
                state["message"] = f"转写失败（退出代码 {code}）" + (f"：{detail}" if detail else "")
        state["proc"] = None
    broadcast()


@app.route("/")
def index():
    return send_from_directory(WEB_DIR, PAGE)


@app.route("/favicon.ico")
def favicon():
    return "", 204


@app.route("/api/upload", methods=["POST"])
def upload():
    saved = []
    for item in request.files.getlist("files"):
        name = Path(item.filename or "").name
        if not name:
            continue
        target = UPLOAD_DIR / name
        item.save(target)
        saved.append({"path": str(target), "name": name, "size": target.stat().st_size})
    return jsonify({"ok": bool(saved), "files": saved})


@app.route("/api/start", methods=["POST"])
def start():
    if state.get("running"):
        return jsonify({"ok": False, "error": "已有任务在运行"}), 409
    data = request.get_json(silent=True) or {}
    paths = data.get("paths") or []
    if not paths:
        return jsonify({"ok": False, "error": "没有待转写的文件"}), 400
    cmd = [sys.executable, str(SCRIPT)] + [str(p) for p in paths]
    language = (data.get("language") or "").strip()
    if language:
        cmd += ["--language", language]
    asr = (data.get("asr") or "").strip()
    if asr in ("rumble", "funasr"):
        cmd += ["--asr", asr]
    merge_gap = data.get("mergeGap")
    if isinstance(merge_gap, (int, float)) and merge_gap > 0:
        cmd += ["--merge-gap", str(int(merge_gap))]
    speakers = data.get("speakers")
    if isinstance(speakers, (int, float)) and speakers > 0:
        cmd += ["--speakers", str(int(speakers))]
    if data.get("withSpeaker") is False:
        cmd += ["--no-speaker"]
    env = os.environ.copy()
    env["PYTHONUNBUFFERED"] = "1"
    env["MODELSCOPE_CACHE"] = str(ROOT / "modelscope_cache")
    try:
        proc = subprocess.Popen(
            cmd, cwd=str(ROOT), env=env,
            stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
            bufsize=1, text=True, encoding="utf-8", errors="replace",
            creationflags=getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0),
        )
    except Exception as exc:
        return jsonify({"ok": False, "error": str(exc)}), 500
    with lock:
        state["proc"] = proc
    recent_lines.clear()
    reset_state()
    with lock:
        names = [Path(p).name for p in paths]
        state["current_file"] = names[0] if len(names) == 1 else f"{names[0]} 等 {len(names)} 个文件"
    broadcast()
    threading.Thread(target=reader, args=(proc,), daemon=True).start()
    threading.Thread(target=waiter, args=(proc,), daemon=True).start()
    return jsonify({"ok": True})


@app.route("/api/stop", methods=["POST"])
def stop():
    proc = state.get("proc")
    if not proc or not state.get("running"):
        return jsonify({"ok": False, "error": "当前没有运行中的任务"})
    try:
        subprocess.run(["taskkill", "/PID", str(proc.pid), "/T", "/F"],
                       capture_output=True, timeout=15)
    except Exception:
        try:
            proc.terminate()
        except Exception:
            pass
    with lock:
        state["terminated"] = True
        state["running"] = False
        state["message"] = "任务已终止"
    broadcast()
    return jsonify({"ok": True})


@app.route("/api/clear-cache", methods=["POST"])
def clear_cache():
    if state.get("running"):
        return jsonify({"ok": False, "error": "任务运行中，无法清理缓存"}), 409
    removed = 0
    errors = []
    for item in UPLOAD_DIR.iterdir():
        try:
            if item.is_file() or item.is_symlink():
                item.unlink()
                removed += 1
            elif item.is_dir():
                import shutil
                shutil.rmtree(item)
                removed += 1
        except Exception as exc:
            errors.append(f"{item.name}: {exc}")
    return jsonify({"ok": True, "removed": removed, "errors": errors})


@app.route("/api/text/<token>")
def api_text(token):
    with lock:
        path = state.get("_downloads", {}).get(token)
    if not path or not Path(path).is_file():
        return jsonify({"ok": False, "error": "结果文件不存在"}), 404
    return jsonify({"ok": True, "text": read_result(path, limit=10 ** 7)})


@app.route("/api/state")
def api_state():
    return jsonify(public_state())


@app.route("/api/events")
def events():
    q = queue.Queue(maxsize=100)
    listeners.append(q)

    def generate():
        try:
            yield "data: " + json.dumps(public_state(), ensure_ascii=False) + "\n\n"
            while True:
                try:
                    snap = q.get(timeout=20)
                    yield "data: " + json.dumps(snap, ensure_ascii=False) + "\n\n"
                except queue.Empty:
                    yield ": keepalive\n\n"
        finally:
            if q in listeners:
                listeners.remove(q)

    return Response(generate(), mimetype="text/event-stream",
                    headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})


@app.route("/api/download/<token>/<filename>")
def download(token, filename):
    with lock:
        path = state.get("_downloads", {}).get(token)
    if not path or not Path(path).is_file():
        return "Not found", 404
    return send_from_directory(Path(path).parent, Path(path).name, as_attachment=True,
                               download_name=filename)


def port_in_use(port, host="127.0.0.1"):
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.settimeout(0.6)
        return s.connect_ex((host, port)) == 0


if __name__ == "__main__":
    URL = f"http://127.0.0.1:{PORT}"
    NO_BROWSER = bool(os.environ.get("RUMBLE_NO_BROWSER"))
    if port_in_use(PORT):
        print(f"已有界面在运行：{URL}", flush=True)
        if not NO_BROWSER:
            try:
                webbrowser.open(URL)
            except Exception:
                pass
        sys.exit(0)
    print(f"Web UI (时间戳版): {URL}", flush=True)
    if not NO_BROWSER:
        threading.Timer(1.2, lambda: webbrowser.open(URL)).start()
    app.run(host="127.0.0.1", port=PORT, threaded=True, use_reloader=False)
