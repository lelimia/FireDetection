import json
import random

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from test_dataset import image_bytes

from forest_fire.adaptation import camera_key, prepare_adaptation, select_camera_frames


@pytest.fixture
def camera_part(tmp_path):
    parquet = tmp_path / "train.parquet"
    rows = [
        {
            "partner": "service",
            "camera": camera,
            "annotations": "0 .5 .5 .3 .3",
            "image": {"bytes": image_bytes("blue"), "path": None},
            "image_name": "image.png",
        }
        for camera in ("A", "B", "C", "D", "E")
        for _ in range(2)
    ]
    pq.write_table(pa.Table.from_pylist(rows), parquet)
    return parquet


def test_select_camera_frames(camera_part):
    source = pq.ParquetFile(camera_part)
    frames = select_camera_frames(
        [source], {("service", "A")}, random.Random(42), train_limit=8, val_limit=4,
    )
    keys = source.read(columns=["partner", "camera"]).to_pylist()
    train_cameras = {camera_key(keys[index]) for _, index in frames["train"]}
    val_cameras = {camera_key(keys[index]) for _, index in frames["val"]}
    assert train_cameras and val_cameras
    assert train_cameras.isdisjoint(val_cameras)
    assert ("service", "A") not in train_cameras | val_cameras
    with pytest.raises(ValueError, match="at least two cameras"):
        select_camera_frames(
            [source], train_cameras | val_cameras, random.Random(42), train_limit=8, val_limit=4,
        )


@pytest.mark.integration
def test_mixes_dfire_and_disjoint_camera_frames(tmp_path, camera_part):
    dfire = tmp_path / "dfire"
    for split in ("train", "val"):
        images = dfire / "images" / split
        labels = dfire / "labels" / split
        images.mkdir(parents=True)
        labels.mkdir(parents=True)
        (images / "fire.png").write_bytes(image_bytes("red"))
        (labels / "fire.txt").write_text("1 .5 .5 .3 .5\n")

    benchmark = tmp_path / "excluded.parquet"
    pq.write_table(pa.Table.from_pylist([{"partner": "service", "camera": "A"}]), benchmark)
    output = tmp_path / "mixed"
    result = prepare_adaptation(dfire, [camera_part], benchmark, output)
    assert result == output / "data.yaml"
    for split in ("train", "val"):
        assert (output / "labels" / split / "dfire-fire.txt").read_text().startswith("1")
        assert any((output / "images" / split).glob("pyro-*.png"))
        assert not (output / "images" / split / "pyro-0-0.png").exists()
        assert not (output / "images" / split / "pyro-0-1.png").exists()
    assert not (output / "images/test").exists()
    manifest = json.loads((output / "dataset.json").read_text())
    assert manifest["wildfire_benchmark_cameras_excluded"] == 1
    assert manifest["splits"]["val"]["wildfire_cameras"] == 1
    with pytest.raises(FileExistsError):
        prepare_adaptation(dfire, [camera_part], benchmark, output)
