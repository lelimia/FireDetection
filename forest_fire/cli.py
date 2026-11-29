"""Command line interface for dataset preparation, training, and detection."""

import argparse
import json
from pathlib import Path

from forest_fire.dataset import SPLITS, prepare_dataset


def positive_int(value: str) -> int:
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("Value must be positive")
    return number


def training_options(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--device", default="auto", help="auto, cpu, mps, or CUDA device index")
    parser.add_argument("--imgsz", type=positive_int, default=832)
    parser.add_argument("--batch", type=positive_int, default=8)
    parser.add_argument("--workers", type=int, default=2)


def parser_for_cli() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="forest-fire", description=__doc__)
    subcommands = parser.add_subparsers(dest="command", required=True)

    prepare = subcommands.add_parser("prepare", help="Prepare a D-Fire Kaggle ZIP")
    prepare.add_argument("--archive", type=Path, required=True)
    prepare.add_argument("--out", type=Path, required=True)
    prepare.add_argument("--seed", type=int, default=42)
    for split in SPLITS:
        prepare.add_argument(f"--{split}-limit", type=positive_int)

    wildfire = subcommands.add_parser(
        "prepare-wildfire", help="Prepare the Pyro-SDIS v2.0 smoke validation set"
    )
    wildfire.add_argument("--parquet", type=Path, required=True)
    wildfire.add_argument("--out", type=Path, required=True)

    adapt = subcommands.add_parser(
        "prepare-adaptation", help="Mix D-Fire and Pyro-SDIS with camera holdouts"
    )
    adapt.add_argument("--dfire", type=Path, required=True)
    adapt.add_argument("--wildfire-train", type=Path, nargs="+", required=True)
    adapt.add_argument("--wildfire-benchmark", type=Path, required=True)
    adapt.add_argument("--out", type=Path, required=True)

    train = subcommands.add_parser("train", help="Fine-tune a YOLO11 detector")
    training_options(train)
    train.add_argument("--run", type=Path, required=True)
    train.add_argument("--weights", default="yolo11s.pt")
    train.add_argument("--epochs", type=positive_int, default=75)
    train.add_argument("--patience", type=positive_int, default=15)
    train.add_argument("--seed", type=int, default=42)
    train.add_argument("--resume", action="store_true")
    train.add_argument("--adapt-domain", action="store_true", help="Freeze the pretrained backbone")

    evaluate = subcommands.add_parser("evaluate", help="Measure held-out detection performance")
    training_options(evaluate)
    evaluate.add_argument("--weights", type=Path, required=True)
    evaluate.add_argument("--report", type=Path, required=True)
    evaluate.add_argument("--split", choices=("val", "test"), default="test")

    export = subcommands.add_parser("export", help="Export a trained checkpoint to ONNX")
    export.add_argument("--weights", type=Path, required=True)
    export.add_argument("--imgsz", type=positive_int, default=832)

    detect = subcommands.add_parser("detect", help="Detect fire and smoke in an image, video, or camera")
    source = detect.add_mutually_exclusive_group(required=True)
    source.add_argument("--source", type=Path, help="Local image or video path")
    source.add_argument("--camera", type=int, help="Local camera index, usually 0")
    detect.add_argument("--weights", type=Path, default=Path("models/forest-fire.onnx"))
    detect.add_argument("--out", type=Path, help="Annotated image or MP4 destination")
    detect.add_argument("--show", action="store_true", help="Preview and press Q or Esc to quit")
    detect.add_argument("--device", default="cpu")
    detect.add_argument("--imgsz", type=positive_int, help="Override the checkpoint image size")
    detect.add_argument("--smoke-conf", type=float, default=0.30)
    detect.add_argument("--fire-conf", type=float, default=0.35)
    detect.add_argument("--hits", type=positive_int, default=3)
    detect.add_argument("--window", type=positive_int, default=5)
    detect.add_argument("--max-frames", type=positive_int)
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = parser_for_cli()
    args = parser.parse_args(argv)
    try:
        if args.command == "prepare":
            limits = {
                split: limit for split in SPLITS
                if (limit := getattr(args, f"{split}_limit")) is not None
            }
            result = prepare_dataset(args.archive, args.out, limits=limits, seed=args.seed)
        elif args.command == "prepare-wildfire":
            from forest_fire.wildfire import prepare_wildfire_validation

            result = prepare_wildfire_validation(args.parquet, args.out)
        elif args.command == "prepare-adaptation":
            from forest_fire.adaptation import prepare_adaptation

            result = prepare_adaptation(
                args.dfire, args.wildfire_train, args.wildfire_benchmark, args.out,
            )
        elif args.command == "detect":
            from forest_fire.inference import Detector
            from forest_fire.media import run_media

            detector = Detector(
                args.weights, imgsz=args.imgsz, device=args.device,
                smoke_conf=args.smoke_conf, fire_conf=args.fire_conf,
            )
            summary = run_media(
                args.source if args.camera is None else args.camera,
                detector,
                output=args.out,
                show=args.show or (args.camera is not None and args.out is None),
                hits=args.hits, window=args.window, max_frames=args.max_frames,
            )
            result = {
                "frames": summary.frames,
                "detections": dict(summary.detections),
                "confirmed_frames": dict(summary.confirmed_frames),
            }
        else:
            from forest_fire.training import evaluate_detector, export_detector, train_detector

            if args.command == "export":
                result = export_detector(args.weights, args.imgsz)
            else:
                options = {
                    "imgsz": args.imgsz, "batch": args.batch, "device": args.device,
                    "workers": args.workers,
                }
                if args.command == "train":
                    result = train_detector(
                        args.data, args.run, weights=args.weights, epochs=args.epochs,
                        patience=args.patience, seed=args.seed, resume=args.resume,
                        adapt_domain=args.adapt_domain, **options,
                    )
                else:
                    result = evaluate_detector(
                        args.weights, args.data, args.report, split=args.split, **options
                    )
    except (OSError, RuntimeError, ValueError) as error:
        parser.exit(1, f"forest-fire: {error}\n")
    print(json.dumps(result, indent=2) if isinstance(result, dict) else result)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
