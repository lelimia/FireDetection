"""Prepare the Pyro-SDIS v2.0 validation split for an independent smoke benchmark."""

import json
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory

import yaml

from forest_fire import CLASSES
from forest_fire.dataset import IMAGE_EXTENSIONS, normalized_boxes, valid_image


def prepare_wildfire_validation(source: Path, output: Path) -> Path:
    try:
        from pyarrow.parquet import ParquetFile
    except ImportError as error:
        raise RuntimeError("Install the benchmark extra to read Pyro-SDIS Parquet") from error

    output = output.resolve()
    if output.exists():
        raise FileExistsError(f"Dataset output already exists: {output}")
    parquet = ParquetFile(source)
    output.parent.mkdir(parents=True, exist_ok=True)
    counts = Counter(original=parquet.metadata.num_rows)
    cameras = set()

    with TemporaryDirectory(dir=output.parent) as staging:
        root = Path(staging) / "dataset"
        images = root / "images" / "val"
        labels = root / "labels" / "val"
        images.mkdir(parents=True)
        labels.mkdir(parents=True)
        columns = ["image", "image_name", "annotations", "partner", "camera"]
        for batch in parquet.iter_batches(batch_size=16, columns=columns):
            for row in batch.to_pylist():
                data = row["image"]["bytes"]
                suffix = Path(row["image_name"]).suffix.lower()
                if data is None or suffix not in IMAGE_EXTENSIONS or not valid_image(data):
                    counts["unreadable_images"] += 1
                    continue
                annotation = row["annotations"]
                boxes, changes = normalized_boxes(annotation, {0: 0})
                counts["invalid_boxes"] += changes["invalid"]
                counts["clipped_boxes"] += changes["clipped"]
                if not boxes and annotation.strip():
                    counts["unusable_labels"] += 1
                    continue
                stem = f"pyro-{counts['kept']:05d}"
                (images / f"{stem}{suffix}").write_bytes(data)
                (labels / f"{stem}.txt").write_text(
                    "\n".join(boxes) + "\n" if boxes else "", encoding="utf-8"
                )
                cameras.add((row["partner"], row["camera"]))
                counts["kept"] += 1
                counts["smoke_boxes"] += len(boxes)
                counts["background"] += not boxes
        if not counts["kept"] or not counts["smoke_boxes"]:
            raise ValueError("Pyro-SDIS validation must include usable smoke annotations")
        counts["cameras"] = len(cameras)
        config = {"train": None, "val": "images/val", "names": list(CLASSES)}
        (root / "data.yaml").write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")
        manifest = {"source": source.name, "split": "val", "counts": dict(counts)}
        (root / "dataset.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
        root.rename(output)
    return output / "data.yaml"
