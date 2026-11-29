import json
import subprocess
from pathlib import Path

import cv2
import numpy as np
import onnxruntime
import pytest

SCRIPT = r'''
const fs = require('fs');
global.document = {createElement: () => ({getContext: () => ({})})};
require('./vercel_app/public/browser-detector.js');
const values = JSON.parse(fs.readFileSync(0, 'utf8'));
const result = BrowserDetector.postprocess({dims: values.dims, data: values.data}, values.width, values.height);
process.stdout.write(JSON.stringify(result));
'''


def run_postprocess(data, dims, width, height):
    payload = json.dumps({'data': data, 'dims': dims, 'width': width, 'height': height})
    result = subprocess.run(['node', '-e', SCRIPT], input=payload, text=True,
                            capture_output=True, check=True)
    return json.loads(result.stdout)


def test_postprocessing_thresholds_and_suppression():
    result = run_postprocess(
        [320, 320, 320, 320, 100, 100, 100, 100, .9, .8, .1, .1],
        [1, 6, 2], 640, 640,
    )
    assert len(result['detections']) == 1
    assert result['detections'][0]['label'] == 'smoke'
    assert result['detections'][0]['box'] == [270, 270, 370, 370]


@pytest.mark.integration
def test_browser_postprocessing_matches_server_model():
    from forest_fire.inference import Detector

    path = Path('data/dfire/images/test/WEB10766.jpg')
    if not path.exists():
        pytest.skip('Local D-Fire sample is unavailable')
    image = cv2.imread(str(path))
    resized = cv2.resize(image, (640, 360))
    padded = np.full((640, 640, 3), 114, dtype=np.uint8)
    padded[140:500] = resized
    tensor = np.ascontiguousarray(padded[:, :, ::-1].transpose(2, 0, 1)[None], dtype=np.float32) / 255
    session = onnxruntime.InferenceSession('models/forest-fire.onnx', providers=['CPUExecutionProvider'])
    output = session.run(None, {session.get_inputs()[0].name: tensor})[0]
    actual = run_postprocess(output.flatten().tolist(), list(output.shape), 640, 360)['detections']
    expected = Detector(Path('models/forest-fire.onnx')).predict(image)
    assert sorted((x['label'], round(x['confidence'], 2)) for x in actual) == sorted(
        (x.label, round(x.confidence, 2)) for x in expected
    )
