/* Aggregate detection results for one image, video, or camera session. */
(function (root) {
  function createSession(source, id, time) {
    return {source, id, time, frames: [], confirmed: {}, analyzed: false};
  }

  function updateSession(session, detections, isImage) {
    session.analyzed = true;
    const frame = {};
    for (const item of detections) {
      if (item.label !== 'fire' && item.label !== 'smoke') continue;
      if (!Number.isFinite(item.confidence)) continue;
      frame[item.label] = Math.max(frame[item.label] || 0, item.confidence);
    }
    session.frames.push(frame);
    if (session.frames.length > 5) session.frames.shift();
    for (const label of ['fire', 'smoke']) {
      const scores = session.frames.map(item => item[label]).filter(value => value !== undefined);
      if ((isImage && scores.length) || (!isImage && scores.length >= 3)) {
        session.confirmed[label] = Math.max(session.confirmed[label] || 0, ...scores);
      }
    }
  }

  function toRecord(session) {
    if (!session.analyzed) return null;
    const labels = Object.keys(session.confirmed);
    return {
      id: session.id,
      source: session.source,
      result: labels.length ? labels.map(label => label[0].toUpperCase() + label.slice(1)).join(' + ') + ' detected' : 'No detection',
      confidence: labels.length ? Math.max(...labels.map(label => session.confirmed[label])) : null,
      time: session.time,
    };
  }

  root.DetectionHistory = {createSession, updateSession, toRecord};
})(globalThis);
