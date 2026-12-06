#!/usr/bin/env python3
"""Local web UI backend for transcribe.py.

Serves the page, accepts multi-file uploads, runs transcribe.py as a child
process, parses its live progress lines, and streams state to the browser.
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
SCRIPT = ROOT / "transcribe.py"
WEB_DIR = ROOT / "web"
UPLOAD_DIR = ROOT / "web_uploads"
WEB_DIR.mkdir(exist_ok=True)
UPLOAD_DIR.mkdir(exist_ok=True)

app = Flask(__name__, static_folder=None)
VERSION = __version__


@app.after_request
def no_store_html(resp):
    if resp.mimetype == "text/html":
        resp.headers["Cache-Control"] = "no-store, max-age=0"
    return resp

PROGRESS_RE = re.compile(
    r"\[转写进度\]\s*([\d.]+)%\s*\((\d+)/(\d+)\s*段\)\s*\|\s*"
    r"已用时\s*(\S+)\s*\|\s*预计剩余\s*(.+)"
)
DONE_RE = re.compile(r"已完成【(.+?)】的文字转录，共耗时(.+)")
FILE_RE = re.compile(r"^\[(.+?)\]\s*->\s*(.+)$")

state = {
    "running": False,
    "current_file": "",
    "percent": 0.0,
    "done_chunks": 0,
    "total_chunks": 0,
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
            "elapsed": "0秒",
            "remaining": "计算中",
            "total_time": "",
            "preview": "",
            "results": [],
            "message": "正在启动转写...",
            "terminated": False,
        })


def read_result(path, retries=3, limit=200000):
    """Read the transcript text; retry briefly in case the file is still flushing."""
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
            state["elapsed"] = m.group(4)
            state["remaining"] = m.group(5).strip()
            state["message"] = "转写中"
        broadcast()
        return
    m = FILE_RE.match(line)
    if m:
        with lock:
            state["current_file"] = m.group(1)
            state["last_out"] = m.group(2).strip()
            state["message"] = "文件已完成，正在写出结果"
        broadcast()
        return
    m = DONE_RE.search(line)
    if m:
        name = m.group(1)
        with lock:
            out = state.get("last_out", "")
        text = read_result(out) if out else ""
        token = uuid.uuid4().hex
        with lock:
            state["total_time"] = m.group(2).strip()
            state["preview"] = text
            state["results"].append({
                "name": name,
                "text_path": out,
                "total_time": state["total_time"],
                "chars": len(text),
                "download": "/api/download/" + token + "/" + Path(name).stem + ".txt",
                "download_token": token,
            })
            state.setdefault("_downloads", {})[token] = out
            state["message"] = "已完成 " + name
        broadcast()
        return
    if line.startswith("Model:") or line.startswith("Device:") or line.startswith("Loading weights") or line.startswith("FFmpeg:"):
        return
    with lock:
        if not state.get("current_file"):
            state["message"] = line[:160]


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
                    if not line.startswith("[转写进度]") and not line.startswith("Loading weights"):
                        detail = line[:200]
                        break
                state["message"] = f"转写失败（退出代码 {code}）" + (f"：{detail}" if detail else "")
        state["proc"] = None
    broadcast()


@app.route("/")
def index():
    return send_from_directory(WEB_DIR, "index.html")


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
    if data.get("digits") is False:
        cmd += ["--no-digits"]
    if data.get("noFiller") is False:
        cmd += ["--filler"]
    if data.get("mergeRepeat") is False:
        cmd += ["--no-verbatim"]
    if data.get("paragraph") is False:
        cmd += ["--no-paragraph"]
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
    PORT = 8765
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
    print(f"Web UI: {URL}", flush=True)
    if not NO_BROWSER:
        threading.Timer(1.2, lambda: webbrowser.open(URL)).start()
    app.run(host="127.0.0.1", port=PORT, threaded=True, use_reloader=False)
