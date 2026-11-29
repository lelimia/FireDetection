import json

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import yaml
from test_dataset import image_bytes

from forest_fire.wildfire import prepare_wildfire_validation


@pytest.mark.integration
def test_prepare_smoke_benchmark(tmp_path):
    parquet = tmp_path / "val.parquet"
    dataset = [
        {"image": {"bytes": data, "path": None}, "image_name": name,
         "annotations": annotation, "partner": "fire service", "camera": camera}
        for data, name, annotation, camera in [
            (image_bytes("blue"), "a.png", "0 .5 .8 .4 .6", "camera A"),
            (image_bytes("green"), "b.png", "", "camera B"),
            (b"bad image", "c.png", "", "camera C"),
            (image_bytes("black"), "d.png", "1 .5 .5 .3 .4", "camera D"),
        ]
    ]
    pq.write_table(pa.Table.from_pylist(dataset), parquet)
    output = tmp_path / "benchmark"
    path = prepare_wildfire_validation(parquet, output)
    config = yaml.safe_load(path.read_text())
    assert config["train"] is None
    assert config["val"] == "images/val"
    assert config["names"] == ["smoke", "fire"]
    assert len(list((output / "images/val").glob("*.png"))) == 2
    assert not (output / "labels/val/pyro-00001.txt").read_text()
    counts = json.loads((output / "dataset.json").read_text())["counts"]
    assert counts["kept"] == counts["cameras"] == 2
    assert counts["background"] == counts["smoke_boxes"] == counts["unusable_labels"] == 1
    assert counts["unreadable_images"] == counts["clipped_boxes"] == 1
    with pytest.raises(FileExistsError):
        prepare_wildfire_validation(parquet, output)
