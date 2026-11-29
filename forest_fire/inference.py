"""Two-class detection and per-class confirmation over a rolling frame window."""

from collections import deque
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from ultralytics import YOLO

from forest_fire import CLASSES


@dataclass(frozen=True)
class Detection:
    label: str
    confidence: float
    xyxy: tuple[int, int, int, int]


class Detector:
    def __init__(
        self,
        weights: Path,
        *,
        imgsz: int | None = None,
        device: str = "cpu",
        smoke_conf: float = 0.30,
        fire_conf: float = 0.35,
    ):
        self.thresholds = {"smoke": smoke_conf, "fire": fire_conf}
        if any(not 0 < value <= 1 for value in self.thresholds.values()):
            raise ValueError("Confidence thresholds must be within (0, 1]")
        self.options = {"conf": min(self.thresholds.values()), "device": device, "verbose": False}
        if imgsz is not None:
            if imgsz < 32 or imgsz % 32:
                raise ValueError("Image size must be a positive multiple of 32")
            self.options["imgsz"] = imgsz
        if weights.suffix.lower() not in {".pt", ".onnx"}:
            raise ValueError("Expected a .pt or .onnx fire-and-smoke checkpoint")
        self.model = YOLO(str(weights.resolve(strict=True)), task="detect")

    def predict(self, frame: np.ndarray) -> list[Detection]:
        result, = self.model.predict(frame, **self.options)
        if set(result.names.values()) != set(CLASSES) or len(result.names) != len(CLASSES):
            raise ValueError(f"Checkpoint must expose fire and smoke classes. Found {result.names}")
        detections = []
        if result.boxes is not None:
            for x1, y1, x2, y2, confidence, class_id in result.boxes.data.cpu().tolist():
                label = result.names[int(class_id)]
                if confidence >= self.thresholds[label]:
                    detections.append(Detection(label, confidence, tuple(map(round, (x1, y1, x2, y2)))))
        return detections


class FrameConfirmation:
    def __init__(self, hits: int = 3, window: int = 5):
        if not 1 <= hits <= window:
            raise ValueError("Frame confirmation requires 1 <= hits <= window")
        self.hits = hits
        self.history: deque[set[str]] = deque(maxlen=window)

    def update(self, detections: list[Detection]) -> tuple[str, ...]:
        self.history.append({detection.label for detection in detections})
        return tuple(
            label for label in CLASSES if sum(label in frame for frame in self.history) >= self.hits
        )
