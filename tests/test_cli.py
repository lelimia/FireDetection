from pathlib import Path
from types import SimpleNamespace

import pytest

from forest_fire.cli import main, positive_int


def test_argument_validation(capsys):
    assert positive_int("4") == 4
    for arguments, message in [
        (["detect"], "one of the arguments"),
        (["detect", "--camera", "0", "--source", "a.jpg"], "not allowed"),
        (["train", "--data", "a.yaml", "--run", "run", "--epochs", "0"], "positive"),
    ]:
        with pytest.raises(SystemExit) as error:
            main(arguments)
        assert error.value.code == 2
        assert message in capsys.readouterr().err


def test_prepare_cli_reports_missing_archive(tmp_path, capsys):
    with pytest.raises(SystemExit) as error:
        main(["prepare", "--archive", "missing.zip", "--out", str(tmp_path / "out")])
    assert error.value.code == 1
    assert "missing.zip" in capsys.readouterr().err


def test_prepare_cli_passes_selection(monkeypatch, capsys):
    import forest_fire.cli as cli

    def prepare(archive, out, *, limits, seed):
        assert archive == Path("dataset.zip")
        assert out == Path("dataset")
        assert limits == {"train": 5, "val": 3}
        assert seed == 10
        return out / "data.yaml"

    monkeypatch.setattr(cli, "prepare_dataset", prepare)
    assert main([
        "prepare", "--archive", "dataset.zip", "--out", "dataset",
        "--train-limit", "5", "--val-limit", "3", "--seed", "10",
    ]) == 0
    assert capsys.readouterr().out.strip() == "dataset/data.yaml"


def test_detect_cli_camera_and_report(monkeypatch, capsys):
    import forest_fire.inference as inference
    import forest_fire.media as media

    marker = object()
    monkeypatch.setattr(inference, "Detector", lambda *args, **kwargs: marker)

    def run(source, detector, **options):
        assert source == 0
        assert detector is marker
        assert options["show"]
        assert options["max_frames"] == 3
        return SimpleNamespace(frames=3, detections={"smoke": 2}, confirmed_frames={})

    monkeypatch.setattr(media, "run_media", run)
    assert main(["detect", "--camera", "0", "--max-frames", "3"]) == 0
    assert '"smoke": 2' in capsys.readouterr().out


@pytest.mark.parametrize(
    "command, tail, handler, expected",
    [
        ("train", ["--run", "run"], "train_detector", "best.pt"),
        ("evaluate", ["--weights", "best.pt", "--report", "test.json"], "evaluate_detector", {}),
        ("export", ["--weights", "best.pt"], "export_detector", "best.onnx"),
    ],
)
def test_model_command_routing(monkeypatch, capsys, command, tail, handler, expected):
    import forest_fire.training as training

    arguments = [command, *tail]
    if command != "export":
        arguments.extend(["--data", "data.yaml", "--batch", "2", "--device", "cpu"])

    def execute(*args, **kwargs):
        if command != "export":
            assert Path("data.yaml") in args
            assert kwargs["device"] == "cpu"
            assert kwargs["batch"] == 2
        elif command == "export":
            assert args[0] == Path("best.pt")
        return expected

    monkeypatch.setattr(training, handler, execute)
    assert main(arguments) == 0
    assert capsys.readouterr().out.strip() == str(expected)
