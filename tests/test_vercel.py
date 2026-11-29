import importlib.util
from pathlib import Path

import cv2
import numpy as np
import pytest

spec = importlib.util.spec_from_file_location('vercel_detector', 'vercel_app/api/detect.py')
detector = importlib.util.module_from_spec(spec)
spec.loader.exec_module(detector)


def test_empty_image_produces_valid_output():
    result = detector.predict(np.zeros((64, 96, 3), dtype=np.uint8))
    assert result['width'] == 96
    assert result['height'] == 64
    assert all(item['label'] in {'fire', 'smoke'} for item in result['detections'])


@pytest.mark.integration
def test_onnx_inference_matches_original_on_sample():
    from forest_fire.inference import Detector

    image_path = Path('data/dfire/images/test/WEB10766.jpg')
    if not image_path.is_file():
        pytest.skip('Local D-Fire sample is unavailable')
    image = cv2.imread(str(image_path))
    actual = detector.predict(image)['detections']
    expected = Detector(Path('models/forest-fire.onnx')).predict(image)
    assert sorted((x['label'], round(x['confidence'], 2)) for x in actual) == sorted(
        (x.label, round(x.confidence, 2)) for x in expected
    )
