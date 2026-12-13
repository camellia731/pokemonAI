"""Serve the local Champions browser dashboard."""

from __future__ import annotations

import argparse
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import shutil
from threading import Timer
from urllib.parse import parse_qs, urlsplit
from uuid import uuid4
import webbrowser

import cv2
import numpy as np

from .recording import LOG_FORMATS
from .session import BrowserFrames, PROFILE_KEYS, Session


STATIC = Path(__file__).with_name("static")
FILES = {"/": ("index.html", "text/html; charset=utf-8"),
         "/app.js": ("app.js", "text/javascript; charset=utf-8"),
         "/style.css": ("style.css", "text/css; charset=utf-8")}


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *_):
        pass

    def send(self, content, content_type, status=HTTPStatus.OK, *, filename=None):
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(content)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        if filename:
            self.send_header("Content-Disposition", f'attachment; filename="{filename}"')
        self.send_header("Content-Security-Policy",
                         "default-src 'self'; media-src 'self' blob:; form-action 'none'; "
                         "frame-ancestors 'none'; style-src 'self' 'unsafe-inline'")
        self.end_headers()
        self.wfile.write(content)

    def json(self, value, status=HTTPStatus.OK):
        self.send(json.dumps(value, ensure_ascii=False).encode("utf-8"), "application/json; charset=utf-8", status)

    @property
    def session(self):
        return self.server.session

    def local_request(self, write=False):
        host = self.headers.get("Host")
        port = self.server.server_port
        expected = {f"127.0.0.1:{port}", f"localhost:{port}"}
        origin = self.headers.get("Origin")
        if host not in expected or (write and origin not in {f"http://{name}" for name in expected}):
            self.json({"error": "ローカルアプリの画面から操作してください"}, HTTPStatus.FORBIDDEN)
            return False
        return True

    def do_GET(self):
        if not self.local_request():
            return
        parsed = urlsplit(self.path)
        path = parsed.path
        if path in FILES:
            file, content_type = FILES[path]
            self.send((STATIC / file).read_bytes(), content_type)
        elif path == "/api/state":
            self.json(self.session.status())
        elif path == "/api/parties":
            id_ = parse_qs(parsed.query).get("id", [None])[0]
            try:
                self.json(self.session.get_parties(id_))
            except ValueError as error:
                self.json({"error": str(error)}, HTTPStatus.NOT_FOUND)
        elif path == "/api/fields":
            self.json(PROFILE_KEYS)
        elif path in ("/api/recordings", "/api/recording-image", "/api/recording-export", "/api/recording-log"):
            query = parse_qs(parsed.query)
            identifier = query.get("id", [None])[0]
            try:
                if path == "/api/recordings":
                    self.json(self.session.get_recordings(identifier))
                elif path == "/api/recording-image":
                    self.send(self.session.recording_attachment(identifier, query.get("name", [""])[0]), "image/jpeg")
                elif path == "/api/recording-log":
                    format_ = query.get("format", ["txt"])[0]
                    if format_ not in LOG_FORMATS:
                        self.json({"error": "棋譜の形式は TXT または JSON を指定してください"}, HTTPStatus.BAD_REQUEST)
                        return
                    self.send(self.session.recording_log(identifier, format_), LOG_FORMATS[format_],
                              filename=f"champions-{identifier}.{format_}")
                else:
                    self.send(self.session.recording_attachment(identifier), "application/zip",
                              filename=f"champions-{identifier}.zip")
            except (OSError, ValueError):
                self.json({"error": "対戦記録または根拠画像が見つかりません"}, HTTPStatus.NOT_FOUND)
        elif path == "/api/names":
            query = parse_qs(parsed.query)
            kind = query.get("kind", [""])[0]
            names = self.session.analysis.lexicon.labels.get(kind, {})
            self.json([{"id": key, "name": name} for key, name in names.items()])
        elif path in ("/api/frame", "/api/frozen"):
            with self.session.lock:
                frame = self.session.frame_jpg if path == "/api/frame" else self.session.frozen_jpg
            self.send(frame, "image/jpeg", HTTPStatus.OK if frame else HTTPStatus.NOT_FOUND)
        else:
            self.json({"error": "指定された画面がありません"}, HTTPStatus.NOT_FOUND)

    def do_POST(self):
        if not self.local_request(write=True):
            return
        try:
            length = int(self.headers.get("Content-Length", "0"))
            if urlsplit(self.path).path == "/api/upload":
                self.upload(length)
                return
            if self.path == "/api/browser-frame":
                self.browser_frame(length)
                return
            if not 0 < length <= 64_000:
                raise ValueError("入力が空か大きすぎます")
            body = json.loads(self.rfile.read(length))
            if not isinstance(body, dict):
                raise ValueError("入力を確認してください")
            self.json(self.dispatch(body))
        except (ValueError, KeyError, TypeError, OSError) as error:
            self.json({"error": str(error)}, HTTPStatus.BAD_REQUEST)

    def upload(self, length):
        query = parse_qs(urlsplit(self.path).query)
        suffix = query.get("type", ["mp4"])[0]
        if suffix not in ("mp4", "mkv", "mov", "webm") or not 0 < length <= 2 * 1024 ** 3:
            raise ValueError("2GB以下のMP4、MKV、MOV、WebMを選択してください")
        uploads = self.session.directory / "uploads"
        uploads.mkdir(exist_ok=True)
        path = uploads / f"{uuid4().hex}.{suffix}"
        try:
            with path.open("xb") as file:
                while length:
                    block = self.rfile.read(min(length, 1024 * 1024))
                    if not block:
                        raise ValueError("録画の読み込みが中断されました")
                    file.write(block)
                    length -= len(block)
            self.json({"file": path.name})
        except BaseException:
            path.unlink(missing_ok=True)
            raise

    def browser_frame(self, length):
        token = self.headers.get("X-Champions-Capture")
        if self.headers.get("Content-Type") != "image/jpeg" or not token or not 0 < length <= 750_000:
            raise ValueError("共有した映像を受信できません")
        data = np.frombuffer(self.rfile.read(length), dtype=np.uint8)
        image = cv2.imdecode(data, cv2.IMREAD_COLOR)
        if image is None or max(image.shape[:2]) > 2000:
            raise ValueError("共有映像のフレームを読み取れません")
        self.session.browser_frame(token, image)
        self.json({"ok": True})

    def dispatch(self, body):
        session = self.session
        if self.path == "/api/start":
            mode = body["mode"]
            if mode == "browser":
                target = BrowserFrames()
            elif mode == "replay":
                name = body["file"]
                if name != Path(name).name:
                    raise ValueError("録画ファイルを選択してください")
                target = session.directory / "uploads" / name
                if not target.is_file():
                    raise ValueError("録画ファイルが見つかりません")
            else:
                raise ValueError("入力を選択してください")
            session.start((mode, target), body["version"], float(body.get("start", 0)))
            if mode == "browser":
                return {"capture": target.token}
        elif self.path == "/api/stop":
            session.stop(body.get("capture"))
        elif self.path == "/api/pause":
            with session.lock:
                if not session.source or session.source[0] != "replay":
                    raise ValueError("再生中の録画がありません")
                if session.paused.is_set():
                    session.paused.clear()
                else:
                    session.paused.set()
        elif self.path == "/api/team":
            session.register(body["paste"])
        elif self.path == "/api/parties":
            return {"party": session.update_parties(body)}
        elif self.path == "/api/recordings":
            return session.edit_recording(body)
        elif self.path == "/api/freeze":
            return {"frame": session.freeze(body.get("raw", False))}
        elif self.path == "/api/calibrate":
            session.calibration(body)
        elif self.path == "/api/correct":
            session.correction(int(body["id"]), body["key"], body["value"], match=body.get("match"))
        elif self.path == "/api/resolve":
            session.resolve_gap(body["key"], match=body.get("match"))
        else:
            raise ValueError("指定された操作がありません")
        return {"ok": True}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--data", type=Path, default=Path(__file__).with_name("local"))
    parser.add_argument("--checkpoint", type=Path, help="Poke-Zero checkpoint for recommendations")
    parser.add_argument("--tesseract", default=None)
    parser.add_argument("--no-browser", action="store_true")
    options = parser.parse_args()
    tesseract = options.tesseract or shutil.which("tesseract")
    if not tesseract:
        candidates = (
            options.data / "tesseract" / "tesseract.exe",
            Path("C:/Program Files/Tesseract-OCR/tesseract.exe"),
        )
        tesseract = next((str(path) for path in candidates if path.is_file()), None)
    session = Session(options.data.resolve(), tesseract, checkpoint=options.checkpoint)
    with ThreadingHTTPServer(("127.0.0.1", options.port), Handler) as server:
        server.session = session
        url = f"http://127.0.0.1:{server.server_port}"
        print(f"Champions Live at {url}", flush=True)
        if not options.no_browser:
            Timer(.2, webbrowser.open, args=(url,)).start()
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass
        finally:
            session.stop()
            session.worker_pool.shutdown(cancel_futures=True)
            session.ocr.close()


if __name__ == "__main__":
    main()
