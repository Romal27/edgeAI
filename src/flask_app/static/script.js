// ── Clock ────────────────────────────────────────────────────────
function updateClock() {
  document.getElementById('clock').textContent = new Date().toTimeString().slice(0, 8);
}
setInterval(updateClock, 1000);
updateClock();

// ── Fetch live sensor + posture data ─────────────────────────────
function fetchStatus() {
  fetch('/api/status')
    .then(res => res.json())
    .then(data => {
      updatePosture(data);
      updateTemps(data);
      updatePir(data);
      updateImu(data);
      updateAws(data);
      updateMonitoringButton(data);
      checkAlertConditions(data);
    })
    .catch(() => {
      const badge = document.getElementById('system-status');
      if (badge) {
        badge.textContent = '● OFFLINE';
        badge.style.color = 'var(--danger)';
      }
    });
}

function updatePosture(data) {
  const postureEl = document.getElementById('posture-value');
  const confEl    = document.getElementById('confidence-value');

  postureEl.className = 'kpi-value';
  let label = data.posture_status || 'NORMAL';

  if (!data.person_detected) {
    label = 'NO PERSON DETECTED';
    postureEl.style.color = 'var(--text-muted)';
  } else if (data.ankle_egress) {
    label = 'ANKLE EGRESS 🚨';
    postureEl.classList.add('posture-legs');
    postureEl.style.color = 'var(--danger)';
  } else if (data.wrist_reach) {
    label = 'WRIST REACH ⚠️';
    postureEl.classList.add('posture-sitting');
    postureEl.style.color = 'var(--warning)';
  } else {
    label = 'NORMAL ✅';
    postureEl.classList.add('posture-normal');
    postureEl.style.color = 'var(--success)';
  }
  postureEl.textContent = label;

  const conf = typeof data.confidence === 'number' ? data.confidence : 0;
  confEl.textContent = `Confidence: ${(conf * 100).toFixed(0)}%`;
}

function updateTemps(data) {
  const bodyTemp = Number(data.body_temp) || 0;
  const roomTemp = Number(data.room_temp) || 0;
  const humidity = Number(data.humidity)  || 0;

  document.getElementById('body-temp-value').textContent = `${bodyTemp.toFixed(1)}°C`;
  const tempStatus = document.getElementById('temp-status');
  tempStatus.textContent = bodyTemp > 38.5 ? '⚠ Fever Detected' : 'Normal';
  tempStatus.style.color = bodyTemp > 38.5 ? 'var(--danger)' : 'var(--success)';
  document.getElementById('btemp-status').textContent = `${bodyTemp.toFixed(1)}°C`;

  document.getElementById('room-temp-value').textContent = `${roomTemp.toFixed(1)}°C`;
  document.getElementById('humidity-value').textContent  = `Humidity: ${humidity.toFixed(0)}%`;
  document.getElementById('rtemp-status').textContent    = `${roomTemp.toFixed(1)}°C`;
}

function updatePir(data) {
  const pirEl = document.getElementById('pir-value');
  pirEl.textContent     = data.pir_motion ? 'Motion Detected' : 'No Motion';
  pirEl.style.color     = data.pir_motion ? 'var(--warning)' : 'var(--success)';
  document.getElementById('pir-status').textContent = data.pir_motion ? 'Motion!' : 'Clear';
}

function updateImu(data) {
  const mag = Number(data.imu_magnitude) || 0;
  const sub = document.getElementById('imu-sub');
  if (sub) sub.textContent = `IMU: ${mag.toFixed(2)} g`;
  const imu = document.getElementById('imu-status');
  if (imu) imu.textContent = `${mag.toFixed(2)} g`;
}

function updateAws(data) {
  const dot = document.getElementById('aws-dot');
  const txt = document.getElementById('aws-status');
  if (!dot || !txt) return;
  if (data.aws_connected) {
    dot.classList.remove('red', 'yellow');
    dot.classList.add('green');
    txt.textContent = 'Connected';
  } else {
    dot.classList.remove('green');
    dot.classList.add('red');
    txt.textContent = 'Offline';
  }
}

function updateMonitoringButton(data) {
  const btn = document.getElementById('toggle-btn');
  if (!btn) return;
  btn.textContent = data.monitoring_active ? '⏹ Stop Monitoring' : '▶ Start Monitoring';
}

function checkAlertConditions(data) {
  if (data.ankle_egress) {
    addAlert('CRITICAL', 'Ankle Egress — patient may be leaving bed', data.confidence);
  }
  if (data.wrist_reach) {
    addAlert('WARNING', 'Wrist Rail-Reach detected', data.confidence);
  }
  const bodyTemp = Number(data.body_temp) || 0;
  if (bodyTemp > 38.5) {
    addAlert('WARNING', `Fever detected — body temp ${bodyTemp.toFixed(1)}°C`, '--');
  }
  const imu = Number(data.imu_magnitude) || 0;
  if (imu > 2.0) {
    addAlert('WARNING', 'Sudden movement detected (IMU)', '--');
  }
}

// ── Alert log ────────────────────────────────────────────────────
let alertCount = 0;
const recentAlerts = new Set();

function addAlert(severity, description, confidence) {
  const key = `${severity}-${description}`;
  if (recentAlerts.has(key)) return;
  recentAlerts.add(key);
  setTimeout(() => recentAlerts.delete(key), 10000);

  const tbody = document.getElementById('alert-tbody');
  const emptyRow = tbody.querySelector('.empty-row');
  if (emptyRow) emptyRow.remove();

  alertCount++;
  document.getElementById('alert-count').textContent =
    `${alertCount} alert${alertCount > 1 ? 's' : ''}`;

  const now = new Date().toTimeString().slice(0, 8);
  const confDisplay = typeof confidence === 'number'
    ? `${(confidence * 100).toFixed(0)}%`
    : confidence;
  const row = document.createElement('tr');
  row.innerHTML = `
    <td>${now}</td>
    <td class="severity-${severity.toLowerCase()}">${severity}</td>
    <td>${description}</td>
    <td>${confDisplay}</td>
  `;
  tbody.insertBefore(row, tbody.firstChild);
  if (tbody.children.length > 10) tbody.lastChild.remove();
}

// ── Caregiver controls ───────────────────────────────────────────
function toggleMonitoring() {
  fetch('/api/toggle', { method: 'POST' })
    .then(res => res.json())
    .then(data => updateMonitoringButton(data));
}

function triggerAlert() {
  fetch('/api/alert', { method: 'POST' })
    .then(res => res.json())
    .then(() => addAlert('MANUAL', 'Manual alert triggered by caregiver', '--'));
}

// ── Start polling every 3s ──────────────────────────────────────
setInterval(fetchStatus, 3000);
fetchStatus();
