from types import SimpleNamespace

import numpy as np
import pytest
import torch

from forest_fire.inference import Detection, Detector, FrameConfirmation


def test_frame_confirmation_counts_frames_and_expires():
    confirmation = FrameConfirmation(hits=2, window=3)
    smoke = Detection("smoke", .8, (1, 2, 10, 11))
    fire = Detection("fire", .9, (4, 2, 12, 11))
    assert confirmation.update([smoke, smoke, fire]) == ()
    assert confirmation.update([smoke]) == ("smoke",)
    assert confirmation.update([fire]) == ("smoke", "fire")
    assert confirmation.update([]) == ()
    with pytest.raises(ValueError, match="hits"):
        FrameConfirmation(4, 3)


def test_detector_thresholds_and_checkpoint_classes(tmp_path, monkeypatch):
    import forest_fire.inference as inference

    weights = tmp_path / "weights.pt"
    weights.touch()
    prediction = SimpleNamespace(
        names={0: "fire", 1: "smoke"},
        boxes=SimpleNamespace(data=torch.tensor(
            [[5.3, 6, 16.7, 16, .4, 0], [1, 2, 3, 4, .4, 1], [8, 9, 10, 11, .8, 0]]
        )),
    )
    call = {}

    def predict(frame, **options):
        call.update(options)
        return [prediction]

    monkeypatch.setattr(inference, "YOLO", lambda *args, **kwargs: SimpleNamespace(predict=predict))
    detector = Detector(weights, smoke_conf=.3, fire_conf=.5, imgsz=320)
    detections = detector.predict(np.zeros((20, 20, 3), dtype=np.uint8))
    assert [detection.label for detection in detections] == ["smoke", "fire"]
    assert detections[0].xyxy == (1, 2, 3, 4)
    assert call == {"conf": .3, "device": "cpu", "verbose": False, "imgsz": 320}
    prediction.boxes = None
    assert not detector.predict(np.zeros((20, 20, 3), dtype=np.uint8))
    prediction.names = {0: "person"}
    with pytest.raises(ValueError, match="expose fire and smoke"):
        detector.predict(np.zeros((20, 20, 3), dtype=np.uint8))


@pytest.mark.parametrize(
    "suffix, options, message",
    [
        (".bad", {}, "checkpoint"),
        (".pt", {"imgsz": 31}, "multiple of 32"),
        (".pt", {"smoke_conf": float("nan")}, "Confidence"),
        (".onnx", {}, "No such file"),
    ],
)
def test_invalid_detector_configuration(tmp_path, suffix, options, message):
    with pytest.raises((ValueError, FileNotFoundError), match=message):
        Detector(tmp_path / f"weights{suffix}", **options)
