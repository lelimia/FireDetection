import json
from pathlib import Path

import pytest
import torch
from PIL import Image, ImageDraw

from forest_fire.inference import Detector
from forest_fire.training import (
    dataset_config,
    evaluate_detector,
    export_detector,
    resolve_device,
    train_detector,
)


def test_resolve_device(monkeypatch):
    assert resolve_device("cpu") == "cpu"
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    assert resolve_device("auto") == "0"
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: True)
    assert resolve_device("auto") == "mps"
    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: False)
    assert resolve_device("auto") == "cpu"


def test_data_config_checks_classes(tmp_path):
    data = tmp_path / "data.yaml"
    data.write_text("names: [fire, smoke]\n")
    with pytest.raises(ValueError, match="class order"):
        dataset_config(data)


@pytest.fixture
def tiny_data(tmp_path):
    root = tmp_path / "dataset"
    for split in ("train", "val", "test"):
        images = root / "images" / split
        labels = root / "labels" / split
        images.mkdir(parents=True)
        labels.mkdir(parents=True)
        for index in range(4):
            image = Image.new("RGB", (64, 64), (15, 45, 35))
            draw = ImageDraw.Draw(image)
            draw.rectangle((14, 14, 50, 50), fill=["#aaaabb", "#ed4b1d"][index % 2])
            image.save(images / f"{index}.png")
            (labels / f"{index}.txt").write_text(f"{index % 2} .5 .5 .56 .56\n")
    data = root / "data.yaml"
    data.write_text("train: images/train\nval: images/val\ntest: images/test\nnames: [smoke, fire]\n")
    return data


@pytest.mark.integration
def test_train_evaluate_and_export_tiny_detector(tiny_data, tmp_path):
    import cv2
    import onnx

    run = tmp_path / "run"
    weights = train_detector(
        tiny_data, run, weights="yolo11n.yaml", device="cpu",
        epochs=1, imgsz=64, batch=2, workers=0,
    )
    assert weights == run / "weights/best.pt"
    with pytest.raises(FileExistsError, match="already exists"):
        train_detector(tiny_data, run)
    with pytest.raises(ValueError, match="already finished"):
        train_detector(tiny_data, run, resume=True)
    report = tmp_path / "report.json"
    result = evaluate_detector(
        weights, tiny_data, report, device="cpu", imgsz=64, batch=2, workers=0,
    )
    assert json.loads(report.read_text()) == result
    assert result["images"] == 4
    assert set(result["classes"]) == {"smoke", "fire"}
    assert 0 <= result["overall"]["map50_95"] <= 1
    assert result["classes"]["smoke"]["instances"] == 2
    exported = export_detector(weights, 64)
    assert exported == weights.with_suffix(".onnx")
    onnx.checker.check_model(str(exported))
    frame = cv2.imread(str(tiny_data.parent / "images/test/0.png"))
    assert isinstance(Detector(exported).predict(frame), list)
    with pytest.raises(FileExistsError, match="already exists"):
        export_detector(weights, 64)


def test_resume_requires_checkpoint(tiny_data, tmp_path):
    with pytest.raises(FileNotFoundError, match="No checkpoint"):
        train_detector(tiny_data, tmp_path / "missing", resume=True)


def test_training_rejects_invalid_split(tiny_data):
    with pytest.raises(ValueError, match="val or test"):
        evaluate_detector(tiny_data, tiny_data, Path("unused.json"), split="train")


@pytest.mark.integration
def test_resume_after_checkpoint(tiny_data, tmp_path, monkeypatch):
    import forest_fire.training as training

    run = tmp_path / "interrupted"
    actual_yolo = training.YOLO

    class SimulatedInterruption(Exception):
        pass

    def stop_after_save(trainer):
        assert trainer.last.is_file()
        raise SimulatedInterruption()

    def interruptible_model(*args, **kwargs):
        model = actual_yolo(*args, **kwargs)
        model.add_callback("on_model_save", stop_after_save)
        return model

    with monkeypatch.context() as patch:
        patch.setattr(training, "YOLO", interruptible_model)
        with pytest.raises(SimulatedInterruption):
            train_detector(
                tiny_data, run, weights="yolo11n.yaml", device="cpu",
                epochs=2, imgsz=64, batch=2, workers=0, adapt_domain=True,
            )

    result = train_detector(tiny_data, run, device="cpu", resume=True)
    assert result == run / "weights/best.pt"
    assert len((run / "results.csv").read_text().splitlines()) == 3
