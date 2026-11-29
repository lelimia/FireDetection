"""Transfer learning, held-out evaluation, and portable checkpoint export."""

import json
from pathlib import Path

import torch
import yaml
from ultralytics import YOLO
from ultralytics.data.utils import check_det_dataset

from forest_fire import CLASSES


def resolve_device(device: str) -> str:
    if device != "auto":
        return device
    if torch.cuda.is_available():
        return "0"
    return "mps" if torch.backends.mps.is_available() else "cpu"


def dataset_config(data: Path) -> Path:
    data = data.resolve(strict=True)
    names = yaml.safe_load(data.read_text(encoding="utf-8"))["names"]
    if isinstance(names, dict):
        names = [names[index] for index in range(len(names))]
    if list(names) != list(CLASSES):
        raise ValueError(f"Expected dataset class order {CLASSES}, found {names!r}")
    # Resolve the data roots before passing them to the trainer. The prepared YAML
    # deliberately uses paths relative to itself so it can move between machines.
    check_det_dataset(str(data), autodownload=False)
    return data


def train_detector(
    data: Path,
    run: Path,
    *,
    weights: str = "yolo11s.pt",
    device: str = "auto",
    epochs: int = 75,
    imgsz: int = 832,
    batch: int = 8,
    workers: int = 2,
    patience: int = 15,
    seed: int = 42,
    resume: bool = False,
    adapt_domain: bool = False,
) -> Path:
    data = dataset_config(data)
    run = run.resolve()
    last = run / "weights" / "last.pt"
    if resume:
        if not last.is_file():
            raise FileNotFoundError(f"No checkpoint to resume at {last}")
        model = YOLO(str(last), task="detect")
        if model.ckpt.get("optimizer") is None:
            raise ValueError(f"The run already finished. Use {last} as weights for a new run.")
        model.train(resume=True, data=str(data), device=resolve_device(device))
    else:
        if run.exists():
            raise FileExistsError(f"Training run already exists: {run}")
        model = YOLO(weights, task="detect")
        fine_tuning = {}
        if adapt_domain:
            fine_tuning = {
                "freeze": 10,
                "optimizer": "AdamW",
                "lr0": 0.0003,
                "nbs": 16,
                "warmup_epochs": 0.5,
                "mosaic": 0.0,
                "scale": 0.25,
            }
        model.train(
            data=str(data),
            device=resolve_device(device),
            epochs=epochs,
            imgsz=imgsz,
            batch=batch,
            workers=workers,
            patience=patience,
            seed=seed,
            project=str(run.parent),
            name=run.name,
            exist_ok=False,
            save_period=-1,
            close_mosaic=min(5, max(1, epochs // 5)),
            fliplr=0.5,
            hsv_h=0.015,
            hsv_s=0.35,
            hsv_v=0.3,
            cache=False,
            **fine_tuning,
        )
    best = Path(model.trainer.best)
    if not best.is_file():
        raise RuntimeError(f"Training completed without a checkpoint at {best}")
    return best


def evaluate_detector(
    weights: Path,
    data: Path,
    report: Path,
    *,
    split: str = "test",
    device: str = "auto",
    imgsz: int = 832,
    batch: int = 8,
    workers: int = 2,
) -> dict:
    data = dataset_config(data)
    weights = weights.resolve(strict=True)
    if split not in {"val", "test"}:
        raise ValueError("Evaluation split must be val or test")
    report = report.resolve()
    if report.exists():
        raise FileExistsError(f"Evaluation report already exists: {report}")
    model = YOLO(str(weights), task="detect")
    image_count = []
    model.add_callback("on_val_end", lambda validator: image_count.append(validator.seen))
    metrics = model.val(
        data=str(data),
        split=split,
        device=resolve_device(device),
        imgsz=imgsz,
        batch=batch,
        workers=workers,
        project=str(report.parent),
        name=f"{report.stem}_plots",
        plots=True,
    )
    report_data = {
        "weights": str(weights),
        "dataset": str(data),
        "split": split,
        "image_size": imgsz,
        "images": image_count[0],
        "overall": {
            "precision": float(metrics.box.mp),
            "recall": float(metrics.box.mr),
            "map50": float(metrics.box.map50),
            "map50_95": float(metrics.box.map),
        },
        "classes": {},
        "speed_ms_per_image": {key: float(value) for key, value in metrics.speed.items()},
    }
    for index, class_id in enumerate(metrics.box.ap_class_index):
        precision, recall, map50, map50_95 = metrics.box.class_result(index)
        report_data["classes"][CLASSES[class_id]] = {
            "precision": float(precision),
            "recall": float(recall),
            "map50": float(map50),
            "map50_95": float(map50_95),
            "instances": int(metrics.nt_per_class[class_id]),
        }
    report.parent.mkdir(parents=True, exist_ok=True)
    with report.open("x", encoding="utf-8") as file:
        json.dump(report_data, file, indent=2, allow_nan=False)
        file.write("\n")
    return report_data


def export_detector(weights: Path, imgsz: int) -> Path:
    weights = weights.resolve(strict=True)
    output = weights.with_suffix(".onnx")
    if output.exists():
        raise FileExistsError(f"ONNX export already exists: {output}")
    model = YOLO(str(weights), task="detect")
    exported = model.export(format="onnx", imgsz=imgsz, device="cpu", simplify=False, opset=17)
    return Path(exported)
