import json
from io import BytesIO
from zipfile import ZipFile

import pytest
import yaml
from PIL import Image

from forest_fire.dataset import archive_members, normalized_boxes, prepare_dataset, valid_image


def image_bytes(color):
    output = BytesIO()
    Image.new("RGB", (24, 20), color).save(output, format="PNG")
    return output.getvalue()


def test_normalized_boxes_clips_invalid_boxes_and_remaps_classes():
    boxes, changes = normalized_boxes(
        "0 .95 .5 .3 .5\n1 .1 .2 .1 .2\n2 .5 .5 .2 .2\n1 nan 0 1 1\n"
        "1 .5 .5 -1 1\n1 2 2 .1 .1\n0 1 1\n\n",
        {0: 1, 1: 0},
    )
    assert [line.split()[0] for line in boxes] == ["1", "0"]
    assert list(map(float, boxes[0].split()[1:])) == pytest.approx([.9, .5, .2, .5])
    assert changes == {"clipped": 1, "invalid": 5}


@pytest.mark.parametrize("data, expected", [(image_bytes("blue"), True), (b"garbage", False)])
def test_valid_image(data, expected):
    assert valid_image(data) is expected


@pytest.fixture
def dataset_archive(tmp_path):
    archive = tmp_path / "fixture.zip"
    shared = image_bytes("red")
    with ZipFile(archive, "w") as file:
        file.writestr("data.yaml", "names: {0: fire, 1: smoke}\n")
        for split, stem, data, label in [
            ("test", "shared", shared, "0 .5 .5 .3 .3"),
            ("val", "shadow", image_bytes("gray"), ""),
            ("train", "shared", shared, "0 .5 .5 .3 .3"),
            ("train", "smoke", image_bytes("orange"), "1 .6 .5 .2 .3"),
            ("train", "bad", b"not an image", "0 .4 .5 .2 .2"),
            ("train", "broken_label", image_bytes("pink"), "1 .4 .5 -2 .2"),
        ]:
            file.writestr(f"data/{split}/images/{stem}.png", data)
            file.writestr(f"data/{split}/labels/{stem}.txt", label)
    return archive


@pytest.mark.integration
def test_prepare_dataset(dataset_archive, tmp_path):
    output = tmp_path / "prepared"
    config = prepare_dataset(dataset_archive, output, require_full_archive=False)
    data = yaml.safe_load(config.read_text())
    assert data["names"] == ["smoke", "fire"]
    assert (output / data["test"] / "shared.png").is_file()
    assert (output / "labels/val/shadow.txt").read_text() == ""
    assert not (output / data["train"] / "shared.png").exists()
    assert (output / "labels/train/smoke.txt").read_text().startswith("0 ")
    counts = json.loads((output / "dataset.json").read_text())["splits"]["train"]
    assert counts["kept"] == counts["duplicate_of_test"] == 1
    assert counts["unreadable_images"] == counts["unusable_labels"] == 1
    assert counts["smoke_boxes"] == 1
    with pytest.raises(FileExistsError):
        prepare_dataset(dataset_archive, output, require_full_archive=False)


def test_prepare_rejects_wrong_archive_and_bad_limits(dataset_archive, tmp_path):
    output = tmp_path / "prepared"
    with pytest.raises(ValueError, match="split sizes"):
        prepare_dataset(dataset_archive, output)
    with pytest.raises(ValueError, match="positive"):
        prepare_dataset(dataset_archive, output, limits={"train": 0})
    assert not output.exists()


def test_archive_requires_annotations(tmp_path):
    with ZipFile(tmp_path / "missing.zip", "w") as archive:
        archive.writestr("data.yaml", "names: [smoke, fire]")
        archive.writestr("data/train/images/a.png", b"")
        with pytest.raises(ValueError, match="Missing annotation"):
            archive_members(archive)
