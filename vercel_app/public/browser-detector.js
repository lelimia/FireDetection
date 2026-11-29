/* Browser inference for the two-class YOLOv8 ONNX checkpoint. */
(function (root) {
  const SIZE = 640;
  const THRESHOLDS = [0.30, 0.35];
  const NAMES = ['smoke', 'fire'];
  const inputCanvas = document.createElement('canvas');
  inputCanvas.width = SIZE; inputCanvas.height = SIZE;
  const inputContext = inputCanvas.getContext('2d', {willReadFrequently: true});
  let pending = null;

  function intersectionOverUnion(a, b) {
    const intersection = Math.max(0, Math.min(a[2], b[2]) - Math.max(a[0], b[0])) *
      Math.max(0, Math.min(a[3], b[3]) - Math.max(a[1], b[1]));
    const area = box => Math.max(0, box[2] - box[0]) * Math.max(0, box[3] - box[1]);
    return intersection / (area(a) + area(b) - intersection || 1);
  }

  function postprocess(output, width, height) {
    const [batch, channels, count] = output.dims;
    if (batch !== 1 || channels !== 6) throw new Error('Unexpected model output shape');
    const data = output.data;
    const scale = Math.min(SIZE / width, SIZE / height);
    const left = Math.floor((SIZE - Math.round(width * scale)) / 2);
    const top = Math.floor((SIZE - Math.round(height * scale)) / 2);
    const result = [];
    for (let cls = 0; cls < 2; cls++) {
      const candidates = [];
      for (let i = 0; i < count; i++) {
        const confidence = data[(4 + cls) * count + i];
        if (confidence < THRESHOLDS[cls]) continue;
        const x = data[i], y = data[count + i], w = data[2 * count + i], h = data[3 * count + i];
        candidates.push({confidence, box: [x - w / 2, y - h / 2, x + w / 2, y + h / 2]});
      }
      candidates.sort((a, b) => b.confidence - a.confidence);
      const kept = [];
      for (const candidate of candidates.slice(0, 3000)) {
        if (kept.some(previous => intersectionOverUnion(candidate.box, previous.box) > .7)) continue;
        kept.push(candidate);
        if (kept.length >= 300) break;
      }
      for (const item of kept) {
        const box = item.box.map((coordinate, index) => {
          const value = (coordinate - (index % 2 ? top : left)) / scale;
          return Math.round(Math.max(0, Math.min(index % 2 ? height : width, value)));
        });
        result.push({label: NAMES[cls], confidence: item.confidence, box});
      }
    }
    return {width, height, detections: result};
  }

  function prepare(source, width, height) {
    const scale = Math.min(SIZE / width, SIZE / height);
    const resizedWidth = Math.round(width * scale), resizedHeight = Math.round(height * scale);
    const left = Math.floor((SIZE - resizedWidth) / 2), top = Math.floor((SIZE - resizedHeight) / 2);
    inputContext.fillStyle = 'rgb(114,114,114)';
    inputContext.fillRect(0, 0, SIZE, SIZE);
    inputContext.drawImage(source, left, top, resizedWidth, resizedHeight);
    const pixels = inputContext.getImageData(0, 0, SIZE, SIZE).data;
    const plane = SIZE * SIZE, values = new Float32Array(plane * 3);
    for (let i = 0; i < plane; i++) {
      values[i] = pixels[i * 4] / 255;
      values[plane + i] = pixels[i * 4 + 1] / 255;
      values[2 * plane + i] = pixels[i * 4 + 2] / 255;
    }
    return values;
  }

  function loadRuntime() {
    if (root.ort) return Promise.resolve();
    return new Promise((resolve, reject) => {
      const script = document.createElement('script');
      script.src = 'https://cdn.jsdelivr.net/npm/onnxruntime-web@1.22.0/dist/ort.webgpu.min.js';
      script.onload = resolve;
      script.onerror = () => reject(new Error('Unable to load browser inference runtime'));
      document.head.append(script);
    });
  }

  async function create() {
    await loadRuntime();
    root.ort.env.wasm.wasmPaths = 'https://cdn.jsdelivr.net/npm/onnxruntime-web@1.22.0/dist/';
    root.ort.env.wasm.numThreads = 1;
    let session, backend;
    if (navigator.gpu) {
      try {
        session = await root.ort.InferenceSession.create('/model.onnx', {executionProviders: ['webgpu']});
        const warmup = new root.ort.Tensor('float32', new Float32Array(3 * SIZE * SIZE), [1, 3, SIZE, SIZE]);
        await session.run({[session.inputNames[0]]: warmup});
        backend = 'GPU';
      } catch (error) { session = null; console.warn('GPU inference unavailable', error); }
    }
    if (!session) {
      session = await root.ort.InferenceSession.create('/model.onnx', {executionProviders: ['wasm']});
      backend = 'CPU';
    }
    return {
      backend,
      async predict(source, width, height) {
        const tensor = new root.ort.Tensor('float32', prepare(source, width, height), [1, 3, SIZE, SIZE]);
        const output = await session.run({[session.inputNames[0]]: tensor});
        return postprocess(output[session.outputNames[0]], width, height);
      },
    };
  }

  root.BrowserDetector = {
    get() {
      if (!pending) pending = create().catch(error => { pending = null; throw error; });
      return pending;
    },
    postprocess,
    intersectionOverUnion,
  };
})(globalThis);
