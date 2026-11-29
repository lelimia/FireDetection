import subprocess

import pytest


def run_node(source):
    return subprocess.run(['node', '-e', source], check=True, text=True, capture_output=True)


def test_confirmed_history_survives_clear_final_frame():
    run_node('''
      const assert = require('node:assert/strict');
      require('./vercel_app/public/session-history.js');
      const session = DetectionHistory.createSession('Live Camera', 'one', 123);
      assert.equal(DetectionHistory.toRecord(session), null);
      const fire = {label: 'fire', confidence: .9};
      const smoke = {label: 'smoke', confidence: .8};
      for (let i = 0; i < 3; i++) DetectionHistory.updateSession(session, [fire, smoke], false);
      DetectionHistory.updateSession(session, [], false);
      DetectionHistory.updateSession(session, [], false);
      const record = DetectionHistory.toRecord(session);
      assert.equal(record.result, 'Fire + Smoke detected');
      assert.equal(record.confidence, .9);
      assert.equal(record.time, 123);
    ''')


def test_image_and_unconfirmed_camera_history():
    run_node('''
      const assert = require('node:assert/strict');
      require('./vercel_app/public/session-history.js');
      const frame = [{label:'smoke', confidence:.72}];
      const image = DetectionHistory.createSession('Image', 'a', 1);
      DetectionHistory.updateSession(image, frame, true);
      assert.equal(DetectionHistory.toRecord(image).result, 'Smoke detected');
      const camera = DetectionHistory.createSession('Live Camera', 'b', 2);
      DetectionHistory.updateSession(camera, frame, false);
      DetectionHistory.updateSession(camera, [], false);
      assert.equal(DetectionHistory.toRecord(camera).result, 'No detection');
    ''')


@pytest.mark.integration
def test_session_summaries_replace_existing_record():
    run_node('''
      const assert = require('node:assert/strict');
      require('./vercel_app/public/session-history.js');
      const session = DetectionHistory.createSession('Video', 'video-1', 42);
      const records = [];
      function save() {
        const record = DetectionHistory.toRecord(session);
        const retained = records.filter(item => item.id !== record.id);
        records.splice(0, records.length, record, ...retained);
      }
      DetectionHistory.updateSession(session, [], false); save();
      const smoke = {label:'smoke', confidence:.8};
      for (let i = 0; i < 3; i++) DetectionHistory.updateSession(session, [smoke], false);
      save();
      DetectionHistory.updateSession(session, [], false); save();
      assert.equal(records.length, 1);
      assert.equal(records[0].result, 'Smoke detected');
      assert.equal(records[0].confidence, .8);
    ''')
