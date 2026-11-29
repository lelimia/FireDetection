"""Prepare the official D-Fire splits from the documented Kaggle ZIP layout."""

import hashlib
import json
import math
import random
from collections import Counter
from pathlib import Path, PurePosixPath
from tempfile import TemporaryDirectory
from zipfile import ZipFile

import cv2
import numpy as np
import yaml

from forest_fire import CLASSES

SPLITS = ("test", "val", "train")
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png"}
EXPECTED_SIZES = {"train": 14122, "val": 3099, "test": 4306}


def normalized_boxes(label: str, class_ids: dict[int, int]) -> tuple[list[str], Counter]:
    """Remap class IDs, clip boxes to image bounds, and count unusable rows."""
    boxes = []
    changes = Counter()
    for row in label.splitlines():
        if not row.strip():
            continue
        fields = row.split()
        try:
            class_id, *coordinates = fields
            mapped = class_ids[int(class_id)]
            x, y, width, height = map(float, coordinates)
        except (ValueError, KeyError):
            changes["invalid"] += 1
            continue
        if not all(map(math.isfinite, (x, y, width, height))) or min(width, height) <= 0:
            changes["invalid"] += 1
            continue
        left, top = x - width / 2, y - height / 2
        right, bottom = x + width / 2, y + height / 2
        clipped = max(0.0, left), max(0.0, top), min(1.0, right), min(1.0, bottom)
        left_clipped, top_clipped, right_clipped, bottom_clipped = clipped
        width_clipped = right_clipped - left_clipped
        height_clipped = bottom_clipped - top_clipped
        if min(width_clipped, height_clipped) < 1e-6:
            changes["invalid"] += 1
            continue
        if any(abs(a - b) > 1e-6 for a, b in zip((left, top, right, bottom), clipped)):
            changes["clipped"] += 1
        values = (
            (left_clipped + right_clipped) / 2,
            (top_clipped + bottom_clipped) / 2,
            width_clipped,
            height_clipped,
        )
        boxes.append(f"{mapped} " + " ".join(f"{value:.10f}" for value in values))
    return boxes, changes


def archive_members(archive: ZipFile) -> tuple[dict[int, int], dict[str, list[tuple[str, str]]]]:
    """Check class order and match each original image to its annotation."""
    metadata = yaml.safe_load(archive.read("data.yaml"))
    names = metadata["names"]
    if isinstance(names, dict):
        names = [names[index] for index in range(len(names))]
    if sorted(names) != sorted(CLASSES):
        raise ValueError(f"Expected these D-Fire classes: {CLASSES}. Found {names!r}")
    class_ids = {index: CLASSES.index(name) for index, name in enumerate(names)}
    result = {split: [] for split in SPLITS}
    names_in_zip = set(archive.namelist())
    stems = set()
    for member in sorted(names_in_zip):
        parts = PurePosixPath(member).parts
        if len(parts) != 4 or parts[0] != "data" or parts[1] not in SPLITS:
            continue
        _, split, directory, filename = parts
        image_path = PurePosixPath(filename)
        if directory != "images" or image_path.suffix.lower() not in IMAGE_EXTENSIONS:
            continue
        if any(character in filename for character in ("\\", ":", "\x00")):
            raise ValueError(f"Unsupported image filename: {filename!r}")
        stem_key = (split, image_path.stem.casefold())
        if stem_key in stems:
            raise ValueError(f"Duplicate image stem: {member}")
        stems.add(stem_key)
        label = f"data/{split}/labels/{image_path.stem}.txt"
        if label not in names_in_zip:
            raise ValueError(f"Missing annotation for {member}")
        result[split].append((member, label))
    for split, pairs in result.items():
        if not pairs:
            raise ValueError(f"No image/label pairs found in data/{split}")
    return class_ids, result


def valid_image(data: bytes) -> bool:
    if not data or (data.startswith(b"\xff\xd8") and b"\xff\xd9" not in data[-64:]):
        return False
    image = cv2.imdecode(np.frombuffer(data, dtype=np.uint8), cv2.IMREAD_COLOR)
    return image is not None and min(image.shape[:2]) >= 10


def prepare_dataset(
    source: Path,
    output: Path,
    *,
    limits: dict[str, int] | None = None,
    seed: int = 42,
    require_full_archive: bool = True,
) -> Path:
    """Write a movable YOLO dataset with held-out splits protected from exact duplicates."""
    limits = limits or {}
    if any(split not in SPLITS or count < 1 for split, count in limits.items()):
        raise ValueError("Dataset limits must name a split and be positive")
    output = output.resolve()
    if output.exists():
        raise FileExistsError(f"Dataset output already exists: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    seen: dict[bytes, str] = {}
    manifest = {"archive": source.name, "seed": seed, "limits": limits, "splits": {}}
    with ZipFile(source) as archive, TemporaryDirectory(dir=output.parent) as staging:
        class_ids, members = archive_members(archive)
        sizes = {split: len(pairs) for split, pairs in members.items()}
        if require_full_archive and sizes != EXPECTED_SIZES:
            raise ValueError(f"Expected D-Fire split sizes {EXPECTED_SIZES}. Found {sizes}")
        root = Path(staging) / "dataset"
        rng = random.Random(seed)
        for split in SPLITS:
            pairs = members[split]
            if split in limits:
                rng.shuffle(pairs)
            images = root / "images" / split
            labels = root / "labels" / split
            images.mkdir(parents=True)
            labels.mkdir(parents=True)
            counts = Counter(original=len(pairs))
            for image_member, label_member in pairs:
                selected = split not in limits or counts["kept"] < limits[split]
                if split == "train" and not selected:
                    break
                data = archive.read(image_member)
                digest = hashlib.sha256(data).digest()
                if digest in seen:
                    counts[f"duplicate_of_{seen[digest]}"] += 1
                    continue
                seen[digest] = split
                if not selected:
                    continue
                label_text = archive.read(label_member).decode("utf-8-sig")
                boxes, changes = normalized_boxes(label_text, class_ids)
                counts["invalid_boxes"] += changes["invalid"]
                counts["clipped_boxes"] += changes["clipped"]
                if not boxes and label_text.strip():
                    counts["unusable_labels"] += 1
                    continue
                if not valid_image(data):
                    counts["unreadable_images"] += 1
                    continue
                (images / PurePosixPath(image_member).name).write_bytes(data)
                text = "\n".join(boxes) + "\n" if boxes else ""
                (labels / PurePosixPath(label_member).name).write_text(text, encoding="utf-8")
                for class_id, name in enumerate(CLASSES):
                    counts[f"{name}_boxes"] += sum(box.startswith(f"{class_id} ") for box in boxes)
                counts["background"] += not boxes
                counts["kept"] += 1
            if counts["kept"] == 0:
                raise ValueError(f"No usable images in {split}")
            manifest["splits"][split] = dict(counts)
        config = {split: f"images/{split}" for split in reversed(SPLITS)}
        config["names"] = list(CLASSES)
        (root / "data.yaml").write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")
        (root / "dataset.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
        root.rename(output)
    return output / "data.yaml"
