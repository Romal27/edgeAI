// Live clock
function updateClock() {
  const now = new Date();
  document.getElementById('clock').textContent = now.toTimeString().slice(0, 8);
}
setInterval(updateClock, 1000);
updateClock();

// Fetch live data from Flask API every 3 seconds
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
      else if (data.posture === 'Legs Over Edge') {
        postureEl.classList.add('posture-legs');
        addAlert('CRITICAL', 'Legs Over Edge detected', data.confidence);
      }

      document.getElementById('confidence-value').textContent = `Confidence: ${(data.confidence * 100).toFixed(0)}%`;

      // Temperatures
      const bodyTemp = data.body_temp;
      document.getElementById('body-temp-value').textContent = `${bodyTemp}°C`;
      document.getElementById('temp-status').textContent = bodyTemp > 38.5 ? '⚠ Fever Detected' : 'Normal';
      document.getElementById('temp-status').style.color = bodyTemp > 38.5 ? 'var(--danger)' : 'var(--success)';
      document.getElementById('btemp-status').textContent = `${bodyTemp}°C`;

      document.getElementById('room-temp-value').textContent = `${data.room_temp}°C`;
      document.getElementById('humidity-value').textContent = `Humidity: ${data.humidity}%`;
      document.getElementById('rtemp-status').textContent = `${data.room_temp}°C`;

      // PIR
      const pirEl = document.getElementById('pir-value');
      pirEl.textContent = data.pir_motion ? 'Motion Detected' : 'No Motion';
      pirEl.style.color = data.pir_motion ? 'var(--warning)' : 'var(--success)';
      document.getElementById('pir-status').textContent = data.pir_motion ? 'Motion!' : 'Clear';
    });
}

// Alert log
let alertCount = 0;
function addAlert(severity, description, confidence) {
  const tbody = document.getElementById('alert-tbody');
  const emptyRow = tbody.querySelector('.empty-row');
  if (emptyRow) emptyRow.remove();

  alertCount++;
  document.getElementById('alert-count').textContent = `${alertCount} alert${alertCount > 1 ? 's' : ''}`;

  const now = new Date().toTimeString().slice(0, 8);
  const row = document.createElement('tr');
  row.innerHTML = `
    <td>${now}</td>
    <td class="severity-${severity.toLowerCase()}">${severity}</td>
    <td style="font-family:var(--font)">${description}</td>
    <td>${(confidence * 100).toFixed(0)}%</td>
  `;
  tbody.insertBefore(row, tbody.firstChild);

  // Keep max 10 rows
  if (tbody.children.length > 10) tbody.lastChild.remove();
}

// Toggle monitoring
function toggleMonitoring() {
  fetch('/api/toggle', { method: 'POST' })
    .then(res => res.json())
    .then(() => {
      const btn = document.getElementById('toggle-btn');
      const isActive = btn.textContent.includes('Stop');
      btn.textContent = isActive ? '▶ Start Monitoring' : '⏹ Stop Monitoring';
      btn.style.color = isActive ? 'var(--success)' : 'var(--primary)';
    });
}

// Manual alert
function triggerAlert() {
  fetch('/api/alert', { method: 'POST' })
    .then(res => res.json())
    .then(() => addAlert('WARNING', 'Manual alert triggered by caregiver', 1.0));
}

// Start polling
setInterval(fetchStatus, 3000);
fetchStatus();