"""Build a fire-and-smoke fine-tuning dataset with camera-level holdouts."""

import json
import random
from collections import Counter
from pathlib import Path
from shutil import copyfile
from tempfile import TemporaryDirectory

import yaml

from forest_fire import CLASSES
from forest_fire.dataset import IMAGE_EXTENSIONS, normalized_boxes, valid_image


def camera_key(row: dict) -> tuple[str, str]:
    return row["partner"], row["camera"]


def select_camera_frames(sources, excluded, rng, train_limit, val_limit):
    candidates = []
    for source in sources:
        metadata = source.read(columns=["partner", "camera"]).to_pylist()
        candidates.append(metadata)
    cameras = sorted({camera_key(row) for rows in candidates for row in rows} - excluded)
    if len(cameras) < 2:
        raise ValueError("Need at least two cameras outside the benchmark split")
    rng.shuffle(cameras)
    validation = set(cameras[:max(1, len(cameras) // 5)])
    selection = {"train": [], "val": []}
    for shard, rows in enumerate(candidates):
        for index, row in enumerate(rows):
            key = camera_key(row)
            if key not in excluded:
                split = "val" if key in validation else "train"
                selection[split].append((shard, index))
    for split, limit in [("train", train_limit), ("val", val_limit)]:
        rng.shuffle(selection[split])
        selection[split] = set(selection[split][:limit])
    return selection


def prepare_adaptation(
    dfire: Path,
    train_files: list[Path],
    benchmark: Path,
    output: Path,
    *,
    seed: int = 42,
) -> Path:
    from pyarrow.parquet import ParquetFile

    output = output.resolve()
    if output.exists():
        raise FileExistsError(f"Dataset output already exists: {output}")
    sources = [ParquetFile(path) for path in train_files]
    external = ParquetFile(benchmark).read(columns=["partner", "camera"]).to_pylist()
    excluded = {camera_key(row) for row in external}
    rng = random.Random(seed)
    selection = select_camera_frames(sources, excluded, rng, train_limit=700, val_limit=160)
    selected = {frame: split for split, frames in selection.items() for frame in frames}
    counts = {"train": Counter(), "val": Counter()}
    camera_groups = {"train": set(), "val": set()}
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as temporary:
        root = Path(temporary) / "dataset"
        for split, limit in [("train", 640), ("val", 256)]:
            images = root / "images" / split
            labels = root / "labels" / split
            images.mkdir(parents=True)
            labels.mkdir(parents=True)
            original_images = sorted((dfire / "images" / split).iterdir())
            rng.shuffle(original_images)
            for image in original_images[:limit]:
                copyfile(image, images / f"dfire-{image.name}")
                source_label = dfire / "labels" / split / f"{image.stem}.txt"
                copyfile(source_label, labels / f"dfire-{image.stem}.txt")
                counts[split]["dfire_images"] += 1
            if not counts[split]["dfire_images"]:
                raise ValueError(f"No D-Fire images in {split}")

        columns = ["image", "image_name", "annotations", "partner", "camera"]
        for shard, source in enumerate(sources):
            index = 0
            for batch in source.iter_batches(batch_size=16, columns=columns):
                for row in batch.to_pylist():
                    split = selected.get((shard, index))
                    stem = f"pyro-{shard}-{index}"
                    index += 1
                    if split is None:
                        continue
                    data = row["image"]["bytes"]
                    suffix = Path(row["image_name"]).suffix.lower()
                    lines, _ = normalized_boxes(row["annotations"], {0: 0})
                    if not lines and row["annotations"].strip():
                        continue
                    if data is None or suffix not in IMAGE_EXTENSIONS or not valid_image(data):
                        continue
                    (root / "images" / split / f"{stem}{suffix}").write_bytes(data)
                    labels = root / "labels" / split / f"{stem}.txt"
                    labels.write_text("\n".join(lines) + "\n" if lines else "", encoding="utf-8")
                    camera_groups[split].add(camera_key(row))
                    counts[split]["wildfire_images"] += 1
                    counts[split]["wildfire_background"] += not lines

        for split, groups in camera_groups.items():
            if not groups:
                raise ValueError(f"No usable wildfire camera images in {split}")
            counts[split]["wildfire_cameras"] = len(groups)
        config = {"train": "images/train", "val": "images/val", "names": list(CLASSES)}
        (root / "data.yaml").write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")
        manifest = {
            "seed": seed,
            "dfire": dfire.name,
            "wildfire_shards": [path.name for path in train_files],
            "wildfire_benchmark_cameras_excluded": len(excluded),
            "splits": {split: dict(values) for split, values in counts.items()},
        }
        (root / "dataset.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
        root.rename(output)
    return output / "data.yaml"
