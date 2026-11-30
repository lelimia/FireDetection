const $ = id => document.getElementById(id);
const video = $('video'), canvas = $('canvas'), ctx = canvas.getContext('2d');
const file = $('file');
let mode = 'image', stream = null, url = null, running = false, generation = 0, history = [], image = null;
let lastResult = null, activeSession = null, savedSummary = null;
let previewFrame = null, scanSamples = [], lastResultAt = 0, cameraDetector = null;
const historyKey = 'forest-watch-history-v1';
function readHistory() {
  try { const items = JSON.parse(localStorage.getItem(historyKey) || '[]'); return Array.isArray(items) ? items : []; }
  catch { return []; }
}
function renderHistory() {
  const body = $('history-body'); body.replaceChildren();
  const records = readHistory();
  if (!records.length) { const row = body.insertRow(); const cell = row.insertCell(); cell.colSpan = 5; cell.className = 'empty-history'; cell.textContent = 'No detections yet.'; return; }
  for (const record of records.slice(0, 20)) {
    const row = body.insertRow();
    row.insertCell().textContent = record.source;
    const badge = document.createElement('span'); badge.className = `badge${record.result === 'No detection' ? ' clear' : ''}`; badge.textContent = record.result; row.insertCell().append(badge);
    row.insertCell().textContent = record.confidence === null ? '—' : `${Math.round(record.confidence * 100)}%`;
    row.insertCell().textContent = new Date(record.time).toLocaleString();
    const snapshotCell = row.insertCell();
    if (typeof record.snapshot === 'string' && record.snapshot.startsWith('data:image/jpeg;base64,')) {
      const link = document.createElement('a'); link.href = record.snapshot;
      link.download = `forest-watch-${record.id}.jpg`; link.textContent = 'Download';
      link.className = 'snapshot-link'; snapshotCell.append(link);
    } else snapshotCell.textContent = '—';
  }
}
function recordResult() {
  if (!activeSession) return;
  const record = DetectionHistory.toRecord(activeSession);
  if (!record) return;
  if (activeSession.snapshot) record.snapshot = activeSession.snapshot;
  const summary = JSON.stringify([record.result, record.confidence, !!record.snapshot]);
  if (summary === savedSummary) return;
  const records = readHistory().filter(item => item.id !== record.id);
  records.unshift(record);
  try {
    localStorage.setItem(historyKey, JSON.stringify(records.slice(0, 20)));
    savedSummary = summary;
  } catch {
    if (record.snapshot) {
      delete record.snapshot;
      try { localStorage.setItem(historyKey, JSON.stringify(records.slice(0, 20))); savedSummary = summary; }
      catch { $('result-note').textContent = 'Unable to save history in this browser.'; return; }
    } else { $('result-note').textContent = 'Unable to save history in this browser.'; return; }
  }
  renderHistory();
}
$('clear-history').onclick = () => { try { localStorage.removeItem(historyKey); savedSummary = null; } catch {} renderHistory(); };
renderHistory();
function status(message) { $('status').textContent = message; }
function reset() {
  recordResult(); generation++; running = false; video.pause();
  if (previewFrame !== null) cancelAnimationFrame(previewFrame);
  previewFrame = null; scanSamples = []; $('fps').textContent = '—';
  if (stream) stream.getTracks().forEach(track => track.stop());
  lastResult = null; activeSession = null; savedSummary = null; stream = null; if (url) URL.revokeObjectURL(url); url = null;
  video.removeAttribute('src'); video.srcObject = null; image = null; history = [];
  file.value = ''; $('empty').style.display = ''; canvas.style.display = 'none';
  $('start').disabled = true; $('stop').disabled = false; $('stop-camera').hidden = true; $('choose').disabled = false; $('download').disabled = true;
  $('fire').textContent = $('smoke').textContent = '—'; $('live').textContent = 'WAITING FOR INPUT'; $('live').className = 'result-banner'; $('count').textContent = $('confidence').textContent = $('elapsed').textContent = '—';
  $('result-note').textContent = 'Results will appear here after analysis.'; status('Ready');
}
function setMode(next) {
  reset(); mode = next;
  document.querySelectorAll('.tab').forEach(button => button.classList.toggle('active', button.dataset.mode === mode));
  $('empty-title').textContent = mode === 'camera' ? 'Connect Camera' : mode === 'image' ? 'Upload Image' : 'Upload Video';
  $('empty-text').textContent = mode === 'camera' ? 'Your browser will ask for camera access' : mode === 'image' ? 'JPG, PNG, or WEBP' : 'Choose a video from your device';
  $('choose').textContent = mode === 'camera' ? 'Start Camera' : 'Choose File';
  $('formats').textContent = mode === 'camera' ? 'Camera access required' : mode === 'image' ? 'Supported: JPG, PNG, WEBP' : 'Supported: browser-compatible video';
  $('start').textContent = '▶   Run Detection';
  file.accept = mode === 'image' ? 'image/*' : 'video/*';
}
document.querySelectorAll('.tab').forEach(button => button.addEventListener('click', () => setMode(button.dataset.mode)));
document.querySelectorAll('[data-nav]').forEach(button => button.addEventListener('click', () => { setMode(button.dataset.nav); document.querySelector('#home').scrollIntoView(); }));
$('choose').onclick = async () => {
  if (mode !== 'camera') { file.click(); return; }
  if (stream || $('choose').disabled) return;
  const token = generation;
  $('choose').disabled = true;
  $('stop-camera').hidden = false;
  status('Connecting camera…');
  let requestedStream;
  try {
    requestedStream = await navigator.mediaDevices.getUserMedia({video: {frameRate: {ideal: 30}}, audio: false});
    if (token !== generation || mode !== 'camera') {
      requestedStream.getTracks().forEach(track => track.stop());
      return;
    }
    stream = requestedStream;
    video.srcObject = stream;
    await video.play();
    if (token !== generation || stream !== requestedStream) return;
    $('empty').style.display = 'none'; canvas.style.display = 'block';
    drawFrame(video); startPreview(); $('start').disabled = false; status('Camera connected');
  } catch (error) {
    if (requestedStream) requestedStream.getTracks().forEach(track => track.stop());
    if (token !== generation) return;
    stream = null;
    video.srcObject = null;
    $('choose').disabled = false;
    $('stop-camera').hidden = true;
    status('Camera unavailable'); $('result-note').textContent = error.message;
  }
};

function drawFrame(source) {
  const width = source.videoWidth || source.naturalWidth, height = source.videoHeight || source.naturalHeight;
  const scale = Math.min(1, 1280 / width, 1280 / height);
  canvas.width = Math.round(width * scale); canvas.height = Math.round(height * scale);
  ctx.drawImage(source, 0, 0, canvas.width, canvas.height);
}
function drawBoxes(context, detections, width) {
  for (const item of detections) {
    const [x1, y1, x2, y2] = item.box;
    const color = item.label === 'fire' ? '#ff4630' : '#ffd34e';
    context.strokeStyle = color; context.lineWidth = Math.max(2, width / 400);
    context.strokeRect(x1, y1, x2 - x1, y2 - y1);
    context.font = `bold ${Math.max(14, width / 48)}px sans-serif`;
    const label = `${item.label} ${Math.round(item.confidence * 100)}%`;
    const labelWidth = context.measureText(label).width + 10;
    const left = Math.max(0, Math.min(x1, width - labelWidth)), top = Math.max(0, y1 - 25);
    context.fillStyle = color; context.fillRect(left, top, labelWidth, 25);
    context.fillStyle = '#1d1110'; context.fillText(label, left + 5, top + 18);
  }
}
function startPreview() {
  function render() {
    if (!stream || mode !== 'camera') { previewFrame = null; return; }
    if (video.readyState >= 2) {
      drawFrame(video);
      if (lastResult && performance.now() - lastResultAt < 2000) drawBoxes(ctx, lastResult.detections, canvas.width);
    }
    previewFrame = requestAnimationFrame(render);
  }
  if (previewFrame === null) previewFrame = requestAnimationFrame(render);
}
async function loadFile() {
  if (!file.files.length) return;
  const selected = file.files[0];
  if (url) URL.revokeObjectURL(url); url = URL.createObjectURL(selected);
  try {
    if (mode === 'image') { image = new Image(); image.src = url; await image.decode(); drawFrame(image); }
    else { video.src = url; await new Promise((resolve, reject) => { video.onloadeddata = resolve; video.onerror = reject; }); drawFrame(video); }
    $('empty').style.display = 'none'; canvas.style.display = 'block'; $('start').disabled = false; status('Media ready');
  } catch { status('Cannot open media'); }
}
file.onchange = loadFile;
const drop = $('drop');
drop.addEventListener('dragover', event => { event.preventDefault(); drop.classList.add('dragging'); });
drop.addEventListener('dragleave', () => drop.classList.remove('dragging'));
drop.addEventListener('drop', event => { event.preventDefault(); drop.classList.remove('dragging'); if (mode !== 'camera' && event.dataTransfer.files.length) { file.files = event.dataTransfer.files; loadFile(); } });
async function analyze(token) {
  const started = performance.now();
  let result;
  if (mode === 'camera') {
    result = await cameraDetector.predict(video, canvas.width, canvas.height);
  } else {
    const blob = await new Promise(resolve => canvas.toBlob(resolve, 'image/jpeg', .85));
    if (!blob) throw new Error('Unable to capture frame');
    const response = await fetch('/detect', {method: 'POST', headers: {'Content-Type': 'image/jpeg'}, body: blob});
    result = await response.json();
    if (!response.ok) throw new Error(result.error);
  }
  if (token !== generation) return;
  lastResult = result; lastResultAt = performance.now();
  DetectionHistory.updateSession(activeSession, result.detections, mode === 'image');
  if (!activeSession.snapshot && Object.keys(activeSession.confirmed).length) {
    try {
      const snapshot = document.createElement('canvas');
      const factor = Math.min(1, 480 / canvas.width);
      snapshot.width = Math.round(canvas.width * factor); snapshot.height = Math.round(canvas.height * factor);
      const snapshotContext = snapshot.getContext('2d');
      snapshotContext.scale(factor, factor);
      snapshotContext.drawImage(mode === 'camera' ? video : canvas, 0, 0, canvas.width, canvas.height);
      drawBoxes(snapshotContext, result.detections, canvas.width);
      activeSession.snapshot = snapshot.toDataURL('image/jpeg', .65);
    } catch { /* Continue recording the detection summary if a snapshot cannot be captured. */ }
  }
  recordResult();
  $('count').textContent = result.detections.length;
  $('confidence').textContent = result.detections.length ? `${Math.round(Math.max(...result.detections.map(item => item.confidence)) * 100)}%` : '—';
  const finished = performance.now();
  $('elapsed').textContent = `${Math.round(finished - started)} ms`;
  if (mode === 'camera') {
    scanSamples.push(finished);
    while (scanSamples.length > 1 && finished - scanSamples[0] > 3000) scanSamples.shift();
    const seconds = (finished - scanSamples[0]) / 1000;
    $('fps').textContent = seconds > 0 ? `${((scanSamples.length - 1) / seconds).toFixed(1)} fps` : 'Measuring…';
  }
  if (mode !== 'camera') drawBoxes(ctx, result.detections, canvas.width);
  const labels = new Set(result.detections.map(d => d.label)); history.push(labels); if (history.length > 5) history.shift();
  for (const label of ['fire','smoke']) {
    const items = result.detections.filter(d => d.label === label);
    $(label).textContent = items.length ? `${Math.round(Math.max(...items.map(d => d.confidence)) * 100)}%` : 'Not detected';
  }
  const confirmed = ['fire','smoke'].filter(label => history.filter(frame => frame.has(label)).length >= 3);
  const detected = mode === 'image' ? [...labels] : confirmed;
  $('live').textContent = detected.length ? `${detected.join(' + ').toUpperCase()} DETECTED` : mode === 'image' ? 'NO DETECTION' : 'MONITORING';
  $('live').className = `result-banner ${detected.length ? 'alert' : mode === 'image' ? 'clear' : ''}`;
  $('result-note').textContent = mode === 'image' ? `${result.detections.length} detection(s) in this image.` : confirmed.length ? `Confirmed: ${confirmed.join(', ')}.` : 'No class confirmed in the recent frames.';
  $('download').disabled = false;
}
$('start').onclick = async () => {
  recordResult();
  const token = ++generation;
  activeSession = DetectionHistory.createSession(mode === 'camera' ? 'Live Camera' : mode === 'video' ? 'Video' : 'Image', globalThis.crypto.randomUUID(), Date.now());
  savedSummary = null; history = [];
  running = true; $('start').disabled = true; $('stop').disabled = false; status('Analyzing');
  try {
    if (mode === 'camera') {
      status('Loading detection model…');
      cameraDetector = await BrowserDetector.get();
      if (token !== generation) return;
      status(`Analyzing on ${cameraDetector.backend}`);
    }
    if (mode === 'video') await video.play();
    do {
      if (mode === 'video') { if (video.ended) break; drawFrame(video); }
      await analyze(token);
      if (mode === 'image' || !running || token !== generation) break;
      if (mode === 'video') await new Promise(resolve => setTimeout(resolve, 150));
    } while (running && token === generation);
    if (token === generation) { recordResult(); running = false; status('Analysis complete'); $('start').disabled = false; $('stop').disabled = mode !== 'camera'; }
  } catch (error) { if (token === generation) { running = false; status('Analysis failed'); $('result-note').textContent = error.message; $('start').disabled = false; } }
};
$('stop-camera').onclick = () => { reset(); status('Camera stopped'); };
$('stop').onclick = () => { reset(); };
$('download').onclick = () => { const link = document.createElement('a'); link.download = 'forest-watch.png'; link.href = canvas.toDataURL('image/png'); link.click(); };
