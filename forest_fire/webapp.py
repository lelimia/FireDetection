"""Local web server for image, video, and camera detection."""

import argparse
import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import cv2
import numpy as np

from forest_fire.inference import Detector

WEB = Path(__file__).parent / "web"
MAX_IMAGE_BYTES = 8 * 1024 * 1024


def make_handler(detector):
    lock = threading.Lock()

    class Handler(BaseHTTPRequestHandler):
        def respond(self, status, data, content_type):
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self):
            if self.path == "/model.onnx":
                self.respond(200, Path("models/forest-fire.onnx").read_bytes(), "application/octet-stream")
                return
            files = {"/": ("index.html", "text/html; charset=utf-8"),
                     "/app.js": ("app.js", "text/javascript; charset=utf-8"),
                     "/style.css": ("style.css", "text/css; charset=utf-8"),
                     "/browser-detector.js": ("browser-detector.js", "text/javascript; charset=utf-8"),
                     "/session-history.js": ("session-history.js", "text/javascript; charset=utf-8")}
            if self.path not in files:
                self.respond(404, b"Not found", "text/plain")
                return
            name, mime = files[self.path]
            self.respond(200, (WEB / name).read_bytes(), mime)

        def do_POST(self):
            if self.path != "/detect":
                self.respond(404, b"Not found", "text/plain")
                return
            try:
                length = int(self.headers.get("Content-Length", "0"))
                if not 0 < length <= MAX_IMAGE_BYTES:
                    raise ValueError("Image must be between 1 byte and 8 MB")
                data = self.rfile.read(length)
                frame = cv2.imdecode(np.frombuffer(data, dtype=np.uint8), cv2.IMREAD_COLOR)
                if frame is None:
                    raise ValueError("Unable to decode image")
                with lock:
                    detections = detector.predict(frame)
                payload = {"width": frame.shape[1], "height": frame.shape[0], "detections": [
                    {"label": item.label, "confidence": item.confidence, "box": item.xyxy}
                    for item in detections
                ]}
                self.respond(200, json.dumps(payload).encode(), "application/json")
            except (ValueError, OverflowError) as error:
                self.respond(400, json.dumps({"error": str(error)}).encode(), "application/json")
            except Exception:
                self.respond(500, b'{"error":"Detection failed. Check the server output."}',
                             "application/json")
                raise

    return Handler


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", type=Path, default=Path("models/forest-fire.onnx"))
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()
    detector = Detector(args.weights)
    server = ThreadingHTTPServer(("127.0.0.1", args.port), make_handler(detector))
    print(f"Open http://127.0.0.1:{server.server_port}", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
