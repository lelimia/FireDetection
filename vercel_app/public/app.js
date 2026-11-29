const $ = id => document.getElementById(id);
const video = $('video'), canvas = $('canvas'), ctx = canvas.getContext('2d');
const file = $('file');
let mode = 'image', stream = null, url = null, running = false, generation = 0, history = [], image = null;
function status(message) { $('status').textContent = message; }
function reset() {
  generation++; running = false; video.pause();
  if (stream) stream.getTracks().forEach(track => track.stop());
  stream = null; if (url) URL.revokeObjectURL(url); url = null;
  video.removeAttribute('src'); video.srcObject = null; image = null; history = [];
  file.value = ''; $('empty').style.display = ''; canvas.style.display = 'none';
  $('start').disabled = true; $('stop').disabled = true; $('download').disabled = true;
  $('fire').textContent = $('smoke').textContent = '—'; $('live').textContent = 'WAITING';
  $('result-note').textContent = 'Results will appear here after analysis.'; status('Ready');
}
function setMode(next) {
  reset(); mode = next;
  document.querySelectorAll('.tab').forEach(button => button.classList.toggle('active', button.dataset.mode === mode));
  $('empty-title').textContent = mode === 'camera' ? 'Connect your camera' : `Choose ${mode === 'image' ? 'an image' : 'a video'} to analyze`;
  $('empty-text').textContent = mode === 'camera' ? 'Your browser will ask for camera access' : mode === 'image' ? 'JPG, PNG, or WEBP' : 'Choose a video from your device';
  $('choose').textContent = mode === 'camera' ? 'Start camera' : `Choose ${mode}`;
  $('start').textContent = mode === 'image' ? 'Analyze image' : 'Start analysis';
  file.accept = mode === 'image' ? 'image/*' : 'video/*';
}
document.querySelectorAll('.tab').forEach(button => button.addEventListener('click', () => setMode(button.dataset.mode)));
$('choose').onclick = async () => {
  if (mode !== 'camera') { file.click(); return; }
  try {
    stream = await navigator.mediaDevices.getUserMedia({video: true, audio: false});
    video.srcObject = stream; await video.play(); $('empty').style.display = 'none'; canvas.style.display = 'block';
    drawFrame(video); $('start').disabled = false; $('stop').disabled = false; status('Camera connected');
  } catch (error) { status('Camera unavailable'); $('result-note').textContent = error.message; }
};
function drawFrame(source) {
  const width = source.videoWidth || source.naturalWidth, height = source.videoHeight || source.naturalHeight;
  const scale = Math.min(1, 1280 / width, 1280 / height);
  canvas.width = Math.round(width * scale); canvas.height = Math.round(height * scale);
  ctx.drawImage(source, 0, 0, canvas.width, canvas.height);
}
file.onchange = async () => {
  if (!file.files.length) return;
  const selected = file.files[0];
  if (url) URL.revokeObjectURL(url); url = URL.createObjectURL(selected);
  try {
    if (mode === 'image') { image = new Image(); image.src = url; await image.decode(); drawFrame(image); }
    else { video.src = url; await new Promise((resolve, reject) => { video.onloadeddata = resolve; video.onerror = reject; }); drawFrame(video); }
    $('empty').style.display = 'none'; canvas.style.display = 'block'; $('start').disabled = false; status('Media ready');
  } catch { status('Cannot open media'); }
};
async function analyze(token) {
  const blob = await new Promise(resolve => canvas.toBlob(resolve, 'image/jpeg', .85));
  const response = await fetch('/detect', {method: 'POST', headers: {'Content-Type': 'image/jpeg'}, body: blob});
  const result = await response.json(); if (!response.ok) throw new Error(result.error);
  if (token !== generation) return;
  for (const item of result.detections) {
    const [x1,y1,x2,y2] = item.box, color = item.label === 'fire' ? '#ff7858' : '#88c8ea';
    ctx.strokeStyle = color; ctx.lineWidth = Math.max(2, canvas.width / 400); ctx.strokeRect(x1,y1,x2-x1,y2-y1);
    ctx.font = `bold ${Math.max(14, canvas.width / 48)}px sans-serif`;
    const label = `${item.label} ${Math.round(item.confidence * 100)}%`, width = ctx.measureText(label).width + 10;
    const left = Math.min(x1, canvas.width - width), top = Math.max(0, y1 - 25);
    ctx.fillStyle = color; ctx.fillRect(left, top, width, 25); ctx.fillStyle = '#102c24'; ctx.fillText(label, left + 5, top + 18);
  }
  const labels = new Set(result.detections.map(d => d.label)); history.push(labels); if (history.length > 5) history.shift();
  for (const label of ['fire','smoke']) {
    const items = result.detections.filter(d => d.label === label);
    $(label).textContent = items.length ? `${Math.round(Math.max(...items.map(d => d.confidence)) * 100)}%` : 'Not detected';
  }
  const confirmed = ['fire','smoke'].filter(label => history.filter(frame => frame.has(label)).length >= 3);
  $('live').textContent = mode === 'image' ? 'ANALYZED' : confirmed.length ? 'CONFIRMED' : 'MONITORING';
  $('result-note').textContent = mode === 'image' ? `${result.detections.length} detection(s) in this image.` : confirmed.length ? `Confirmed: ${confirmed.join(', ')}.` : 'No class confirmed in the recent frames.';
  $('download').disabled = false;
}
$('start').onclick = async () => {
  const token = ++generation; running = true; $('start').disabled = true; $('stop').disabled = false; status('Analyzing');
  try {
    if (mode === 'video') await video.play();
    do {
      if (mode !== 'image') { if (video.ended) break; drawFrame(video); }
      await analyze(token);
      if (mode === 'image' || !running || token !== generation) break;
      await new Promise(resolve => setTimeout(resolve, 150));
    } while (running && token === generation);
    if (token === generation) { running = false; status('Analysis complete'); $('start').disabled = false; $('stop').disabled = mode !== 'camera'; }
  } catch (error) { if (token === generation) { running = false; status('Analysis failed'); $('result-note').textContent = error.message; $('start').disabled = false; } }
};
$('stop').onclick = () => { reset(); };
$('download').onclick = () => { const link = document.createElement('a'); link.download = 'forest-watch.png'; link.href = canvas.toDataURL('image/png'); link.click(); };
