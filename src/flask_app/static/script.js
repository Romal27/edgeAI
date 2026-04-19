// ── Clock ────────────────────────────────────────────────────────
function updateClock() {
  document.getElementById('clock').textContent = new Date().toTimeString().slice(0, 8);
}
setInterval(updateClock, 1000);
updateClock();

// ── Fetch live sensor data ───────────────────────────────────────
function fetchStatus() {
  fetch('/api/status')
    .then(res => res.json())
    .then(data => {
      // Posture
      const postureEl = document.getElementById('posture-value');
      postureEl.textContent = data.posture;
      postureEl.className = 'kpi-value';
      if (data.posture === 'Sleeping Flat') postureEl.classList.add('posture-normal');
      else if (data.posture === 'Sitting Up') postureEl.classList.add('posture-sitting');
      else if (data.posture === 'Legs Over Edge') postureEl.classList.add('posture-legs');

      document.getElementById('confidence-value').textContent =
        `Confidence: ${(data.confidence * 100).toFixed(0)}%`;

      // Temperatures
      const bodyTemp = data.body_temp;
      document.getElementById('body-temp-value').textContent = `${bodyTemp}°C`;
      const tempStatus = document.getElementById('temp-status');
      tempStatus.textContent = bodyTemp > 38.5 ? '⚠ Fever Detected' : 'Normal';
      tempStatus.style.color = bodyTemp > 38.5 ? 'var(--danger)' : 'var(--success)';
      document.getElementById('btemp-status').textContent = `${bodyTemp}°C`;
      document.getElementById('room-temp-value').textContent = `${data.room_temp}°C`;
      document.getElementById('humidity-value').textContent = `Humidity: ${data.humidity}%`;
      document.getElementById('rtemp-status').textContent = `${data.room_temp}°C`;

      // PIR
      const pirEl = document.getElementById('pir-value');
      pirEl.textContent = data.pir_motion ? 'Motion Detected' : 'No Motion';
      pirEl.style.color = data.pir_motion ? 'var(--warning)' : 'var(--success)';
      document.getElementById('pir-status').textContent = data.pir_motion ? 'Motion!' : 'Clear';

      // Egress alerts from Pi inference
      if (data.ankle_egress) {
        addAlert('CRITICAL', 'Ankle Egress — patient may be leaving bed', data.confidence);
      }
      if (data.wrist_reach) {
        addAlert('WARNING', 'Wrist Rail-Reach detected', data.confidence);
      }
      if (data.posture === 'Legs Over Edge') {
        addAlert('CRITICAL', 'Legs Over Edge detected', data.confidence);
      }
      if (bodyTemp > 38.5) {
        addAlert('WARNING', `Fever detected — body temp ${bodyTemp}°C`, 1.0);
      }

      // Monitoring button state
      const btn = document.getElementById('toggle-btn');
      if (data.monitoring_active) {
        btn.textContent = '⏹ Stop Monitoring';
      } else {
        btn.textContent = '▶ Start Monitoring';
      }
    })
    .catch(() => {
      document.getElementById('system-status').textContent = '● OFFLINE';
      document.getElementById('system-status').style.color = 'var(--danger)';
    });
}

// ── Alert log ────────────────────────────────────────────────────
let alertCount = 0;
const recentAlerts = new Set(); // prevent duplicate alerts in same poll

function addAlert(severity, description, confidence) {
  const key = `${severity}-${description}`;
  if (recentAlerts.has(key)) return;
  recentAlerts.add(key);
  setTimeout(() => recentAlerts.delete(key), 10000); // allow re-alert after 10s

  const tbody = document.getElementById('alert-tbody');
  const emptyRow = tbody.querySelector('.empty-row');
  if (emptyRow) emptyRow.remove();

  alertCount++;
  document.getElementById('alert-count').textContent =
    `${alertCount} alert${alertCount > 1 ? 's' : ''}`;

  const now = new Date().toTimeString().slice(0, 8);
  const confDisplay = typeof confidence === 'number' ? `${(confidence * 100).toFixed(0)}%` : confidence;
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

// ── Toggle monitoring ────────────────────────────────────────────
function toggleMonitoring() {
  fetch('/api/toggle', { method: 'POST' })
    .then(res => res.json())
    .then(data => {
      const btn = document.getElementById('toggle-btn');
      btn.textContent = data.monitoring_active ? '⏹ Stop Monitoring' : '▶ Start Monitoring';
    });
}

// ── Manual alert ─────────────────────────────────────────────────
function triggerAlert() {
  fetch('/api/alert', { method: 'POST' })
    .then(res => res.json())
    .then(() => addAlert('MANUAL', 'Manual alert triggered by caregiver', '--'));
}

// ── Start polling every 3s ────────────────────────────────────────
setInterval(fetchStatus, 3000);
fetchStatus();
