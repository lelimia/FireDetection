"""Read images, videos, and local cameras and write annotated media."""

import math
from collections import Counter
from contextlib import nullcontext
from dataclasses import dataclass, field
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Protocol

import cv2
import numpy as np

from forest_fire.inference import Detection, FrameConfirmation

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff"}
IMAGE_OUTPUT_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp"}
COLORS = {"smoke": (200, 140, 35), "fire": (30, 75, 240)}
WINDOW = "Forest fire detection"


class Predictor(Protocol):
    def predict(self, frame: np.ndarray) -> list[Detection]:
        ...


@dataclass
class MediaSummary:
    frames: int = 0
    detections: Counter = field(default_factory=Counter)
    confirmed_frames: Counter = field(default_factory=Counter)


def annotate(
    frame: np.ndarray, detections: list[Detection], confirmed: tuple[str, ...]
) -> np.ndarray:
    canvas = frame.copy()
    height, width = canvas.shape[:2]
    scale = max(0.4, min(0.8, width / 1000))
    for detection in detections:
        x1, y1, x2, y2 = detection.xyxy
        color = COLORS[detection.label]
        left, right = sorted((max(0, min(x1, width - 1)), max(0, min(x2, width - 1))))
        top, bottom = sorted((max(0, min(y1, height - 1)), max(0, min(y2, height - 1))))
        caption = f"{detection.label} {detection.confidence:.0%}"
        (text_width, text_height), baseline = cv2.getTextSize(
            caption, cv2.FONT_HERSHEY_SIMPLEX, scale, 1
        )
        text_bottom = max(top, text_height + baseline + 3)
        text_left = min(left, max(0, width - text_width - 4))
        cv2.rectangle(canvas, (left, top), (right, bottom), color, 2)
        cv2.rectangle(
            canvas,
            (text_left, text_bottom - text_height - baseline - 3),
            (min(width - 1, text_left + text_width + 4), text_bottom),
            color,
            -1,
        )
        cv2.putText(
            canvas, caption, (text_left + 2, text_bottom - baseline), cv2.FONT_HERSHEY_SIMPLEX,
            scale, (255, 255, 255), 1, cv2.LINE_AA,
        )
    if confirmed:
        caption = "Confirmed: " + ", ".join(confirmed)
        (text_width, text_height), baseline = cv2.getTextSize(
            caption, cv2.FONT_HERSHEY_SIMPLEX, scale, 1
        )
        top = max(0, height - text_height - baseline - 8)
        cv2.rectangle(canvas, (0, top), (text_width + 12, height - 1), (28, 28, 28), -1)
        cv2.putText(
            canvas, caption, (6, height - baseline - 4), cv2.FONT_HERSHEY_SIMPLEX,
            scale, (255, 255, 255), 1, cv2.LINE_AA,
        )
    return canvas


def run_media(
    source: Path | int,
    detector: Predictor,
    *,
    output: Path | None = None,
    show: bool = False,
    hits: int = 3,
    window: int = 5,
    max_frames: int | None = None,
) -> MediaSummary:
    if isinstance(source, Path) and not source.is_file():
        raise FileNotFoundError(f"Input media does not exist: {source}")
    if isinstance(source, int) and source < 0:
        raise ValueError("Camera index must be non-negative")
    if max_frames is not None and max_frames < 1:
        raise ValueError("Frame limit must be positive")
    image = isinstance(source, Path) and source.suffix.lower() in IMAGE_EXTENSIONS
    if output is not None:
        if output.exists():
            raise FileExistsError(f"Output already exists: {output}")
        extensions = IMAGE_OUTPUT_EXTENSIONS if image else {".mp4"}
        if output.suffix.lower() not in extensions:
            raise ValueError(f"Output extension must be one of {sorted(extensions)}")
        output.parent.mkdir(parents=True, exist_ok=True)
    confirmation = FrameConfirmation(hits, window)
    location = TemporaryDirectory(dir=output.parent) if output is not None else nullcontext()
    with location as temporary:
        staging = Path(temporary) / output.name if output is not None else None
        summary = process_media(source, detector, staging, show, confirmation, max_frames, image)
        if staging is not None:
            output.hardlink_to(staging)
        return summary


def process_media(
    source: Path | int,
    detector: Predictor,
    output: Path | None,
    show: bool,
    confirmation: FrameConfirmation,
    max_frames: int | None,
    image: bool,
) -> MediaSummary:
    summary = MediaSummary()

    def process(frame: np.ndarray) -> np.ndarray:
        detections = detector.predict(frame)
        confirmed = () if image else confirmation.update(detections)
        summary.frames += 1
        summary.detections.update(item.label for item in detections)
        summary.confirmed_frames.update(confirmed)
        return annotate(frame, detections, confirmed) if show or output is not None else frame

    if image:
        frame = cv2.imread(str(source))
        if frame is None:
            raise ValueError(f"Cannot decode image: {source}")
        canvas = process(frame)
        if output is not None and not cv2.imwrite(str(output), canvas):
            raise OSError(f"Cannot write image: {output}")
        if show:
            try:
                cv2.imshow(WINDOW, canvas)
                cv2.waitKey(0)
            finally:
                cv2.destroyAllWindows()
        return summary

    capture = cv2.VideoCapture(source if isinstance(source, int) else str(source))
    writer = None
    try:
        if not capture.isOpened():
            raise OSError(f"Cannot open video or camera: {source}")
        while max_frames is None or summary.frames < max_frames:
            ok, frame = capture.read()
            if not ok:
                if isinstance(source, int) or summary.frames == 0:
                    raise OSError(f"Cannot read frames from {source}")
                break
            canvas = process(frame)
            if output is not None:
                height, width = canvas.shape[:2]
                if height % 2 or width % 2:
                    canvas = cv2.copyMakeBorder(
                        canvas, 0, height % 2, 0, width % 2, cv2.BORDER_CONSTANT
                    )
            if output is not None and writer is None:
                height, width = canvas.shape[:2]
                fps = capture.get(cv2.CAP_PROP_FPS)
                if not math.isfinite(fps) or fps <= 0:
                    fps = 30.0
                writer = cv2.VideoWriter(
                    str(output), cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height)
                )
                if not writer.isOpened():
                    raise OSError(f"Cannot create video: {output}")
            if writer is not None:
                writer.write(canvas)
            if show:
                cv2.imshow(WINDOW, canvas)
                if (cv2.waitKey(1) & 0xFF) in {ord("q"), 27}:
                    break
    finally:
        capture.release()
        if writer is not None:
            writer.release()
        if show:
            cv2.destroyAllWindows()
    return summary
