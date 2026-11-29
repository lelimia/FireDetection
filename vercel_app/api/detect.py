"""Run the fire and smoke ONNX detector in a Vercel Python function."""
import json
from http.server import BaseHTTPRequestHandler
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort

session = None


def predict(frame):
    global session
    if session is None:
        options = ort.SessionOptions()
        options.intra_op_num_threads = 2
        session = ort.InferenceSession(str(Path(__file__).with_name("model.onnx")),
                                       sess_options=options, providers=["CPUExecutionProvider"])
    height, width = frame.shape[:2]
    scale = min(640 / width, 640 / height)
    resized_w, resized_h = round(width * scale), round(height * scale)
    left, top = (640 - resized_w) // 2, (640 - resized_h) // 2
    resized = cv2.resize(frame, (resized_w, resized_h), interpolation=cv2.INTER_LINEAR)
    image = np.full((640, 640, 3), 114, dtype=np.uint8)
    image[top:top + resized_h, left:left + resized_w] = resized
    tensor = np.ascontiguousarray(image[:, :, ::-1].transpose(2, 0, 1)[None], dtype=np.float32) / 255
    output = session.run(None, {session.get_inputs()[0].name: tensor})[0][0].T
    detections = []
    for class_id, (name, threshold) in enumerate((("smoke", .30), ("fire", .35))):
        rows = output[output[:, 4 + class_id] >= threshold]
        if not len(rows):
            continue
        boxes = np.column_stack((rows[:, 0] - rows[:, 2] / 2, rows[:, 1] - rows[:, 3] / 2,
                                 rows[:, 2], rows[:, 3]))
        indices = cv2.dnn.NMSBoxes(boxes.tolist(), rows[:, 4 + class_id].tolist(), threshold, .7)
        for index in np.asarray(indices).flatten():
            x, y, w, h = boxes[index]
            box = [max(0, min(width, round((x - left) / scale))),
                   max(0, min(height, round((y - top) / scale))),
                   max(0, min(width, round((x + w - left) / scale))),
                   max(0, min(height, round((y + h - top) / scale)))]
            detections.append({"label": name, "confidence": float(rows[index, 4 + class_id]),
                               "box": box})
    return {"width": width, "height": height, "detections": detections}


class handler(BaseHTTPRequestHandler):
    def do_POST(self):
        try:
            length = int(self.headers.get("Content-Length", "0"))
            if not 0 < length <= 4 * 1024 * 1024:
                raise ValueError("Image must be between 1 byte and 4 MB")
            frame = cv2.imdecode(np.frombuffer(self.rfile.read(length), dtype=np.uint8), cv2.IMREAD_COLOR)
            if frame is None:
                raise ValueError("Unable to decode image")
            result = predict(frame)
            status = 200
        except ValueError as error:
            result, status = {"error": str(error)}, 400
        except Exception:
            result, status = {"error": "Detection failed. Please try again."}, 500
        data = json.dumps(result).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Cache-Control", "no-store")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)
