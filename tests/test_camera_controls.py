import subprocess

import pytest


@pytest.mark.integration
def test_stop_camera_ends_stream_and_cancels_pending_requests():
    script = r'''
const assert = require('node:assert/strict');
const fs = require('node:fs');
const vm = require('node:vm');
const elements = new Map();
function element(id) {
  if (!elements.has(id)) elements.set(id, {
    id, disabled: false, hidden: id === 'stop-camera', style: {}, textContent: '',
    classList: {toggle(){}, add(){}, remove(){}},
    addEventListener(type, callback) { this['on' + type] = callback; },
    replaceChildren(){}, insertRow(){return {insertCell(){return {}}}},
    pause(){}, async play(){}, removeAttribute(){},
    getContext(){return {drawImage(){}, strokeRect(){}, fillRect(){}, fillText(){}, measureText(){return {width: 20}}}},
    click(){if (!this.disabled && this.onclick) return this.onclick({preventDefault(){}})},
    scrollIntoView(){},
  });
  return elements.get(id);
}
const tabs = ['image', 'video', 'camera'].map(mode => ({dataset:{mode}, classList:{toggle(){}},
  addEventListener(type, callback){this.click = callback}}));
global.document = {
  getElementById: element,
  querySelectorAll(selector){return selector === '.tab' ? tabs : []},
  querySelector(){return {scrollIntoView(){}}},
  createElement(){return element('temp')},
};
global.localStorage = {getItem(){return null}, setItem(){}, removeItem(){}};
global.requestAnimationFrame = () => 1;
global.cancelAnimationFrame = () => {};
let resolveCamera, stops = 0;
const camera = {getTracks(){return [{stop(){stops++}}]}};
Object.defineProperty(globalThis, 'navigator', {value:{mediaDevices:{getUserMedia(){return new Promise(resolve => {resolveCamera = resolve})}}}, configurable:true});
vm.runInThisContext(fs.readFileSync('vercel_app/public/session-history.js', 'utf8'));
vm.runInThisContext(fs.readFileSync('vercel_app/public/app.js', 'utf8'));
(async () => {
  tabs[2].click();
  const pending = element('choose').click();
  assert.equal(element('stop-camera').hidden, false);
  element('stop-camera').click();
  resolveCamera(camera);
  await pending;
  assert.equal(stops, 1, 'a camera granted after cancellation must be stopped');
  assert.equal(element('stop-camera').hidden, true);
  assert.equal(element('status').textContent, 'Camera stopped');
  const start = element('choose').click();
  resolveCamera(camera);
  await start;
  assert.equal(element('stop-camera').hidden, false);
  assert.equal(element('start').disabled, false);
  element('stop-camera').click();
  assert.equal(stops, 2, 'stop must release the active camera');
  assert.equal(element('stop-camera').hidden, true);
  assert.equal(element('choose').disabled, false);
  assert.equal(element('start').disabled, true);
  console.log('camera controls passed');
})().catch(error => {console.error(error); process.exitCode = 1});
'''
    result = subprocess.run(['node', '-e', script], text=True, capture_output=True, check=True)
    assert 'camera controls passed' in result.stdout


def test_stop_camera_button_is_in_both_interfaces():
    for path in ['vercel_app/public/index.html', 'forest_fire/web/index.html']:
        with open(path) as file:
            html = file.read()
        assert 'id="stop-camera"' in html
        assert 'Stop Camera' in html
