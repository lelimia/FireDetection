# Forest Fire Detection

Detect **smoke** and **fire** with bounding boxes on an image, a video, or a live webcam feed. The bundled YOLOv8n model starts from a published D-Fire checkpoint and was fine-tuned with D-Fire and wildfire camera frames. The Colab workflow trains YOLO11s on the full D-Fire dataset.

## Public deployment

The `vercel_app` directory contains the public website and a Python function that runs the ONNX model. In Vercel, set the project root directory to `vercel_app`, then deploy. Images and video frames are sent to the function for detection. Live camera frames are processed in the browser using WebGPU when available and WebAssembly otherwise. A browser requests permission before accessing the camera. The detection rate depends on the device and browser. History retains confirmed fire and smoke throughout each session and saves a downloadable snapshot in browser storage when a detection is confirmed. Clearing browser storage removes this history.

## Web application

Start the local server from the project directory and open the address shown in the terminal.

```sh
source .venv/bin/activate
forest-fire-web
```

Choose an image, video, or live camera in the browser. The video and camera controls analyze frames sequentially and show confirmed detections after three hits in five frames. The server uses the bundled ONNX model and runs on your computer. Press Ctrl+C to stop it.

## Run locally

Use Python 3.12. A virtual environment is already available on the development machine at `.venv`. Use these commands to install on another machine.

```sh
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[train,test]'
```

The following commands use the bundled ONNX checkpoint at `models/forest-fire.onnx`.

```sh
forest-fire detect --source photo.jpg --out outputs/photo.jpg
forest-fire detect --source footage.mp4 --out outputs/footage.mp4
forest-fire detect --camera 0
forest-fire detect --camera 0 --show --out outputs/camera.mp4
```

Press **Q** or **Esc** to close a preview. On macOS, allow camera access for the terminal or editor that launches the command. Use `--camera 1` to select a second camera. The video export contains the processed frames and omits audio. Use `--weights /path/to/best.pt` to run a PyTorch checkpoint, or pass a different ONNX path.

Video and camera frames display detections immediately. The **Confirmed** label appears when the same class is detected in at least 3 of the most recent 5 processed frames. The CLI prints box counts and the number of confirmed frames per class. Use `--smoke-conf`, `--fire-conf`, `--hits`, and `--window` to change these thresholds.

## Measured performance

The bundled checkpoint came from a three-epoch fine-tuning run using 640 D-Fire training images
and 635 wildfire images from 100 cameras. Checkpoint selection used a 416-image validation set.
The 88 cameras in the Pyro-SDIS benchmark were excluded from both fine-tuning and validation.

| Benchmark | Images | mAP50 | mAP50–95 |
| --- | ---: | ---: | ---: |
| D-Fire official test at 640 px | 4,306 | 0.731 | 0.399 |
| Pyro-SDIS smoke at 640 px | 1,129 | 0.282 | 0.099 |

On Pyro-SDIS, fine-tuning increased smoke mAP50 from 0.146 to 0.282 at 640 px.
D-Fire test mAP50 was 0.783 for smoke and 0.679 for fire. An exploratory run at 960 px
raised Pyro-SDIS smoke mAP50 to 0.345. The bundled ONNX graph uses 640 px. Use the local
PyTorch checkpoint with `--weights models/forest-fire.pt --imgsz 960` for the larger input.
[Per-class metrics, training details, and model checksum](reports/benchmarks.json).

The bundled weights inherit the upstream AGPL-3.0 license. [Source checkpoint](https://huggingface.co/rabahdev/fire-smoke-yolov8n/tree/13017fe8af477c25f5298d168e2dfede4b000753).

## Train on Colab Pro

Open [Train on Colab](notebooks/train_colab.ipynb) in Google Colab and select a GPU runtime. The notebook uses YOLO11s at 832 px, early stopping, and a persistent run directory in Google Drive. It runs the tests before training and saves the best checkpoint, held-out metrics, plots, and ONNX export. It includes a CPU inference check for the exported graph.

For a local checkout, create the source ZIP that the notebook reads.

```sh
git archive --format=zip -o forest-fire-source.zip HEAD
```

Place `forest-fire-source.zip` in `MyDrive/ForestFireDetection` and run the notebook cells. If that folder already contains `Smoke-Fire-Detection-YOLO.zip`, the notebook copies it to the runtime. Otherwise, it downloads the archive from Kaggle. If you already have a repository URL that Colab can clone, set `PROJECT_GIT_URL` in the notebook instead of uploading the source ZIP.

The [D-Fire project](https://gaia-solutions-on-demand.github.io/DFireDataset/) links to the original annotations and the [Kaggle archive](https://www.kaggle.com/datasets/sayedgamal99/smoke-fire-detection-yolo). The archive contains 21,527 images across the original training, validation, and test splits. Preparation keeps background images, fixes boxes that extend outside the frame, and drops exact duplicate image bytes while giving test and validation priority over training.

### Equivalent CLI

```sh
forest-fire prepare --archive ../Smoke-Fire-Detection-YOLO.zip --out data/dfire
forest-fire train --data data/dfire/data.yaml --run runs/dfire-yolo11s --device 0
forest-fire evaluate --data data/dfire/data.yaml --weights runs/dfire-yolo11s/weights/best.pt \
  --report runs/dfire-yolo11s/test.json --device 0
forest-fire export --weights runs/dfire-yolo11s/weights/best.pt
```

Use `--device mps` for Apple Silicon training or `--device cpu` for CPU training. Use `--resume` with the same `--run` and `--data` after an interrupted run has written its first checkpoint. Reduce `--batch` if the GPU runs out of memory.

D-Fire includes general fire and smoke scenes. Benchmark scores describe that dataset. Measuring early detection in a forest requires independent camera footage split by camera and incident, with long stretches of background footage for estimating false alarms per camera-hour. Use this as a student prototype with human review.

### Benchmark on wildfire camera images

Pyro-SDIS v2.0 contains wildfire smoke from fixed cameras and background images that
previously triggered false positives. Its validation split labels smoke, so this benchmark
reports smoke metrics. Compare it separately from D-Fire's two-class test score.

```sh
python -m pip install -e '.[benchmark]'
mkdir -p data/sources
curl -fL 'https://huggingface.co/datasets/pyronear/pyro-sdis/resolve/v2.0/data/val-00000-of-00001.parquet' \
  -o data/sources/pyro-sdis-v2-val.parquet
forest-fire prepare-wildfire --parquet data/sources/pyro-sdis-v2-val.parquet --out data/pyro-sdis-val
forest-fire evaluate --data data/pyro-sdis-val/data.yaml --split val \
  --weights runs/dfire-yolo11s/weights/best.pt --report runs/dfire-yolo11s/wildfire-smoke.json
```

### Fine-tune with wildfire camera frames

Use an existing two-class detector as a starting point and keep the Pyro-SDIS benchmark
cameras out of training. The adaptation dataset uses D-Fire's official train and validation
splits for both classes. The eligible Pyro-SDIS training cameras are divided between
training and validation before frame sampling. The adaptation run uses a low learning
rate and freezes the first ten pretrained layers. Use `--device 0` on Colab.

This run starts from a published D-Fire YOLOv8n checkpoint pinned to a specific revision.
[Checkpoint model card](https://huggingface.co/rabahdev/fire-smoke-yolov8n/tree/13017fe8af477c25f5298d168e2dfede4b000753).

```sh
python -m pip install -e '.[train,benchmark]'
mkdir -p data/sources models
curl -fL 'https://huggingface.co/rabahdev/fire-smoke-yolov8n/resolve/13017fe8af477c25f5298d168e2dfede4b000753/best.pt' \
  -o models/dfire-yolov8n-source.pt

for shard in 0 1 2; do
  curl -fL "https://huggingface.co/datasets/pyronear/pyro-sdis/resolve/v2.0/data/train-0000${shard}-of-00003.parquet" \
    -o "data/sources/pyro-sdis-v2-train-part-${shard}.parquet"
done

forest-fire prepare --archive ../Smoke-Fire-Detection-YOLO.zip --out data/local \
  --train-limit 1600 --val-limit 500 --test-limit 1000
forest-fire prepare-adaptation --dfire data/local \
  --wildfire-train data/sources/pyro-sdis-v2-train-part-*.parquet \
  --wildfire-benchmark data/sources/pyro-sdis-v2-val.parquet --out data/adaptation
forest-fire train --data data/adaptation/data.yaml --run runs/camera-yolov8n \
  --weights models/dfire-yolov8n-source.pt --adapt-domain --device mps --epochs 3 \
  --imgsz 512 --batch 8 --workers 0
```

## Tests

```sh
ruff check .
python -m pytest -m 'not integration'
python -m pytest -m integration
```

Unit tests cover dataset checks, detection thresholds, temporal confirmation, camera handling, and CLI routing. Integration tests exercise ZIP preparation, image and MP4 output, and actual CPU training, held-out evaluation, ONNX export, and ONNX Runtime inference using a tiny dataset.

## Upstream sources

- [D-Fire data, attribution, and citation](https://github.com/gaia-solutions-on-demand/DFireDataset)
- [Ultralytics YOLO11 models](https://docs.ultralytics.com/models/yolo11/)
- [Ultralytics licensing](https://www.ultralytics.com/license)
- [Pyro-SDIS wildfire camera dataset](https://huggingface.co/datasets/pyronear/pyro-sdis)
