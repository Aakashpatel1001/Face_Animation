import io
import json
import os
import sys
import types
from email.parser import BytesParser
from email.policy import default
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlparse

import numpy as np
from PIL import Image

from .config import (
    BASE_DIR,
    CAM_D,
    FIREWORK_START,
    IMG_EXT,
    T_FACE_FORMED,
    T_FACE_START,
    T_LAUNCH,
    T_SPHERE_FORMED,
    T_SPHERE_START,
    WARM,
)
from .portrait import build_ordered_portrait

INDEX_PATH = os.path.join(BASE_DIR, "templates", "index.html")
MAX_UPLOAD_BYTES = 25 * 1024 * 1024


def _parse_multipart_fields(content_type, body):
    """Parse multipart/form-data into form fields dict and ('photo' filename, bytes)."""
    raw = (
        f"Content-Type: {content_type}\r\nMIME-Version: 1.0\r\n\r\n".encode("latin-1")
        + body
    )
    msg = BytesParser(policy=default).parsebytes(raw)
    if not msg.is_multipart():
        return {}, None, None

    fields = {}
    filename, payload = None, None
    for part in msg.iter_parts():
        if part.get_content_disposition() != "form-data":
            continue
        name = part.get_param("name", header="content-disposition")
        if name == "photo":
            filename = part.get_filename()
            payload = part.get_payload(decode=True)
        elif name:
            data = part.get_payload(decode=True)
            if data is not None:
                fields[name] = data.decode("utf-8", errors="replace").strip()
    return fields, filename, payload


VALID_COLORS = ("warm", "photo", "white", "cyber", "ice", "sunset", "emerald", "rainbow", "custom")
VALID_BGS = ("auto", "strong", "center", "circle", "keep")


def _parse_args_from_fields(fields):
    color = fields.get("color", "warm")
    if color not in VALID_COLORS:
        color = "warm"

    bg = fields.get("bg", "auto")
    if bg not in VALID_BGS:
        bg = "auto"

    custom_color = (fields.get("custom_color", "#ffb88c") or "#ffb88c").strip()

    try:
        drones = int(fields.get("drones", 8500))
    except ValueError:
        drones = 8500
    drones = max(2000, min(14000, drones))

    try:
        dark_cut = float(fields.get("dark_cut", 16.0))
    except ValueError:
        dark_cut = 16.0
    dark_cut = max(0.0, min(60.0, dark_cut))

    invert = fields.get("invert", "").lower() in ("1", "true", "on", "yes")
    text = (fields.get("text", "") or "").strip()[:32] or None

    return types.SimpleNamespace(
        drones=drones,
        text=text,
        color=color,
        custom_color=custom_color,
        bg=bg,
        dark_cut=dark_cut,
        invert=invert,
    )


class ReusableThreadingHTTPServer(ThreadingHTTPServer):
    allow_reuse_address = True
    daemon_threads = True


class FaceAnimationHandler(BaseHTTPRequestHandler):
    def log_message(self, format, *args):
        super().log_message(format, *args)
        sys.stderr.flush()

    def _send_json(self, code, payload):
        data = json.dumps(payload, separators=(",", ":")).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(data)

    def do_HEAD(self):
        parsed = urlparse(self.path)
        if parsed.path in ("/", "/index.html", "/health"):
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8" if parsed.path != "/health" else "application/json")
            self.end_headers()
            return
        self.send_error(404, "Not Found")

    def do_GET(self):
        parsed = urlparse(self.path)
        if parsed.path == "/health":
            self._send_json(200, {"ok": True})
            return

        if parsed.path == "/favicon.ico":
            self.send_response(204)
            self.end_headers()
            return

        if parsed.path not in ("/", "/index.html"):
            self.send_error(404, "Not Found")
            return

        with open(INDEX_PATH, "rb") as f:
            html = f.read()
        self.send_response(200)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(html)))
        self.end_headers()
        self.wfile.write(html)

    def do_POST(self):
        parsed = urlparse(self.path)
        if parsed.path != "/upload":
            self.send_error(404, "Not Found")
            return

        content_type = self.headers.get("Content-Type", "")
        if "multipart/form-data" not in content_type:
            self._send_json(400, {"error": "Expected multipart/form-data upload"})
            return

        try:
            length = int(self.headers.get("Content-Length", "0"))
        except ValueError:
            self._send_json(400, {"error": "Invalid Content-Length"})
            return

        if length <= 0 or length > MAX_UPLOAD_BYTES:
            self._send_json(400, {"error": "File is empty or exceeds 25 MB limit"})
            return

        body = self.rfile.read(length)
        fields, filename, payload = _parse_multipart_fields(content_type, body)
        if not filename or not payload:
            self._send_json(400, {"error": "No image file received"})
            return

        ext = os.path.splitext(os.path.basename(filename))[1].lower()
        if ext not in IMG_EXT:
            self._send_json(400, {"error": "Unsupported image format"})
            return

        try:
            with Image.open(io.BytesIO(payload)) as img:
                img.verify()
        except Exception:
            self._send_json(400, {"error": "Invalid or corrupted image file"})
            return

        args = _parse_args_from_fields(fields)
        try:
            face, face_col, face_bri = build_ordered_portrait(io.BytesIO(payload), args)
        except Exception as exc:
            self._send_json(400, {"error": f"Could not process image: {exc}"})
            return

        pts = np.round(face, 4).ravel().tolist()
        col = np.clip(np.round(face_col * 255), 0, 255).astype(np.uint8).ravel().tolist()
        bri = np.round(face_bri, 3).tolist()

        self._send_json(
            200,
            {
                "ok": True,
                "filename": os.path.basename(filename),
                "count": int(len(face)),
                "pts": pts,
                "col": col,
                "bri": bri,
                "config": {
                    "T_LAUNCH": T_LAUNCH,
                    "T_SPHERE_START": T_SPHERE_START,
                    "T_SPHERE_FORMED": T_SPHERE_FORMED,
                    "T_FACE_START": T_FACE_START,
                    "T_FACE_FORMED": T_FACE_FORMED,
                    "FIREWORK_START": FIREWORK_START,
                    "CAM_D": CAM_D,
                    "WARM": WARM.tolist(),
                },
            },
        )


def serve(host="127.0.0.1", port=8000):
    server = ReusableThreadingHTTPServer((host, port), FaceAnimationHandler)
    print(f"Face Animation Web UI running at http://{host}:{port}", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopping server...", flush=True)
    finally:
        server.server_close()
