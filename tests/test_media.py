from pathlib import Path

import cv2
import numpy as np
import pytest

from forest_fire.inference import Detection
from forest_fire.media import annotate, run_media

FIRE = Detection("fire", .9, (6, 24, 45, 50))


class ExampleDetector:
    def predict(self, frame):
        return [FIRE]


def test_annotate_preserves_input():
    frame = np.zeros((64, 64, 3), dtype=np.uint8)
    edited = annotate(frame, [FIRE], ("fire",))
    assert edited.any()
    assert not frame.any()
    assert edited.shape == frame.shape


@pytest.mark.integration
def test_image_decode_annotate_and_save(tmp_path):
    source = tmp_path / "still.png"
    output = tmp_path / "output" / "still.png"
    assert cv2.imwrite(str(source), np.zeros((64, 64, 3), dtype=np.uint8))
    result = run_media(source, ExampleDetector(), output=output)
    assert result.frames == 1
    assert result.detections == {"fire": 1}
    assert not result.confirmed_frames
    assert cv2.imread(str(output)).any()
    with pytest.raises(FileExistsError):
        run_media(source, ExampleDetector(), output=output)


@pytest.mark.integration
def test_video_decoding_confirmation_and_output(tmp_path):
    source = tmp_path / "input.mp4"
    writer = cv2.VideoWriter(str(source), cv2.VideoWriter_fourcc(*"mp4v"), 12, (64, 64))
    assert writer.isOpened()
    try:
        for _ in range(5):
            writer.write(np.zeros((64, 64, 3), dtype=np.uint8))
    finally:
        writer.release()
    output = tmp_path / "output.mp4"
    result = run_media(source, ExampleDetector(), output=output, hits=2, window=4, max_frames=3)
    assert result.frames == 3
    assert result.detections == {"fire": 3}
    assert result.confirmed_frames == {"fire": 2}
    capture = cv2.VideoCapture(str(output))
    try:
        assert capture.get(cv2.CAP_PROP_FPS) == pytest.approx(12)
        assert capture.get(cv2.CAP_PROP_FRAME_COUNT) == 3
        success, frame = capture.read()
        assert success and frame.any()
    finally:
        capture.release()


def test_camera_preview_quits_and_closes(monkeypatch):
    import forest_fire.media as media

    released = []
    shown = []

    class Camera:
        def __init__(self, source):
            assert source == 0

        def isOpened(self):
            return True

        def read(self):
            return True, np.zeros((64, 64, 3), dtype=np.uint8)

        def release(self):
            released.append("camera")

    monkeypatch.setattr(media.cv2, "VideoCapture", Camera)
    monkeypatch.setattr(media.cv2, "imshow", lambda name, frame: shown.append(name))
    monkeypatch.setattr(media.cv2, "waitKey", lambda delay: ord("q"))
    monkeypatch.setattr(media.cv2, "destroyAllWindows", lambda: released.append("preview"))
    assert run_media(0, ExampleDetector(), show=True).frames == 1
    assert shown == [media.WINDOW]
    assert released == ["camera", "preview"]


@pytest.mark.parametrize(
    "source, options, message",
    [
        (Path("missing.png"), {}, "does not exist"),
        (-1, {}, "non-negative"),
        (0, {"max_frames": 0}, "positive"),
        (0, {"output": Path("record.avi")}, "extension"),
    ],
)
def test_media_invalid_arguments(source, options, message):
    with pytest.raises((ValueError, FileNotFoundError), match=message):
        run_media(source, ExampleDetector(), **options)


def test_corrupt_input_leaves_no_output(tmp_path):
    source = tmp_path / "corrupt.jpg"
    source.write_bytes(b"bad image")
    output = tmp_path / "result.png"
    with pytest.raises(ValueError, match="decode"):
        run_media(source, ExampleDetector(), output=output)
    assert not output.exists()


def test_annotation_keeps_caption_inside_right_edge(monkeypatch):
    positions = []

    def observe(frame, caption, origin, *args):
        positions.append(origin)

    monkeypatch.setattr(cv2, "putText", observe)
    frame = np.zeros((64, 64, 3), dtype=np.uint8)
    annotate(frame, [Detection("fire", .9, (60, 20, 63, 40))], ())
    (width, _), _ = cv2.getTextSize("fire 90%", cv2.FONT_HERSHEY_SIMPLEX, .4, 1)
    assert len(positions) == 1
    assert positions[0][0] + width < frame.shape[1]
