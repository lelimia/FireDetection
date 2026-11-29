import json
import threading
import urllib.error
import urllib.request
from http.server import ThreadingHTTPServer

import cv2
import numpy as np
import pytest

from forest_fire.inference import Detection, Detector
from forest_fire.webapp import make_handler


@pytest.fixture
def server():
    class ExampleDetector:
        def predict(self, frame):
            assert frame.shape == (32, 40, 3)
            return [Detection('fire', .8, (2, 3, 20, 25))]

    httpd = ThreadingHTTPServer(('127.0.0.1', 0), make_handler(ExampleDetector()))
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    yield f'http://127.0.0.1:{httpd.server_port}'
    httpd.shutdown()
    thread.join()
    httpd.server_close()


def test_pages_and_error_handling(server):
    assert b'Forest Watch' in urllib.request.urlopen(server).read()
    assert b'getUserMedia' in urllib.request.urlopen(server + '/app.js').read()
    assert b'postprocess' in urllib.request.urlopen(server + '/browser-detector.js').read()
    response = urllib.request.urlopen(server + '/model.onnx')
    assert response.headers['Content-Type'] == 'application/octet-stream'
    assert len(response.read()) > 1_000_000
    request = urllib.request.Request(server + '/detect', data=b'bad', method='POST')
    with pytest.raises(urllib.error.HTTPError) as error:
        urllib.request.urlopen(request)
    assert error.value.code == 400
    assert 'decode' in error.value.read().decode()


@pytest.mark.integration
def test_http_detection(server):
    success, image = cv2.imencode('.jpg', np.zeros((32, 40, 3), dtype=np.uint8))
    assert success
    request = urllib.request.Request(server + '/detect', data=image.tobytes(), method='POST')
    result = json.load(urllib.request.urlopen(request))
    assert result == {'width': 40, 'height': 32, 'detections': [
        {'label': 'fire', 'confidence': .8, 'box': [2, 3, 20, 25]}]}


@pytest.mark.integration
def test_real_model_over_http():
    from pathlib import Path

    detector = Detector(Path('models/forest-fire.onnx'))
    httpd = ThreadingHTTPServer(('127.0.0.1', 0), make_handler(detector))
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    try:
        image = np.zeros((64, 64, 3), dtype=np.uint8)
        success, encoded = cv2.imencode('.jpg', image)
        assert success
        request = urllib.request.Request(f'http://127.0.0.1:{httpd.server_port}/detect',
                                         data=encoded.tobytes(), method='POST')
        result = json.load(urllib.request.urlopen(request))
        assert result['width'] == result['height'] == 64
        assert isinstance(result['detections'], list)
    finally:
        httpd.shutdown()
        thread.join()
        httpd.server_close()
