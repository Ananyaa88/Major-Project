// Realtime alert dashboard client.
// Connects to the backend WebSocket, renders alerts, updates stats,
// handles filtering, acknowledgement, sound and desktop notifications.

const RISK_LABEL = { high: "High Risk", medium: "Medium Risk", low: "Low Risk" };

const el = {
  list: document.getElementById("alertList"),
  empty: document.getElementById("emptyState"),
  feedCount: document.getElementById("feedCount"),
  statTotal: document.getElementById("statTotal"),
  statAck: document.getElementById("statAck"),
  statHigh: document.getElementById("statHigh"),
  statMedium: document.getElementById("statMedium"),
  statLow: document.getElementById("statLow"),
  modeText: document.getElementById("modeText"),
  modePill: document.getElementById("modePill"),
  connText: document.getElementById("connText"),
  connPill: document.getElementById("connPill"),
  toast: document.getElementById("toast"),
  notifBtn: document.getElementById("notifBtn"),
  soundToggle: document.getElementById("soundToggle"),
};

let alerts = [];           // newest-first
let filter = "all";
let connected = false;
let ws = null;

// -------------------------------------------------------------- WebSocket

function connect() {
  const proto = location.protocol === "https:" ? "wss" : "ws";
  const url = `${proto}://${location.host}/ws/alerts`;
  ws = new WebSocket(url);

  ws.onopen = () => {
    connected = true;
    el.connText.textContent = "live";
    el.connPill.classList.remove("offline");
  };

  ws.onmessage = (ev) => {
    const msg = JSON.parse(ev.data);
    if (msg.type === "history") {
      alerts = msg.data;
      render();
      updateStats();
    } else if (msg.type === "alert") {
      alerts.unshift(msg.data);
      if (alerts.length > 200) alerts.pop();
      render();
      updateStats();
      onNewAlert(msg.data);
    } else if (msg.type === "ack") {
      const a = alerts.find((x) => x.id === msg.data.id);
      if (a) a.acknowledged = true;
      render();
    }
  };

  ws.onclose = () => {
    connected = false;
    el.connText.textContent = "reconnecting…";
    el.connPill.classList.add("offline");
    setTimeout(connect, 2500);
  };

  ws.onerror = () => ws.close();
}

// -------------------------------------------------------------- rendering

function riskClass(r) { return r; }

function fmtTime(iso) {
  const d = new Date(iso);
  return d.toLocaleString(undefined, {
    month: "short", day: "2-digit",
    hour: "2-digit", minute: "2-digit", second: "2-digit",
  });
}

function detSummary(detections) {
  if (!detections || !detections.length) return "";
  const counts = {};
  detections.forEach((d) => {
    const k = d.class_name.charAt(0).toUpperCase() + d.class_name.slice(1);
    counts[k] = (counts[k] || 0) + 1;
  });
  return Object.entries(counts)
    .map(([k, v]) => (v > 1 ? `${k} ×${v}` : k))
    .join(" · ");
}

function alertCard(a) {
  const card = document.createElement("div");
  card.className = `alert-card ${riskClass(a.risk)}${a.acknowledged ? " acknowledged" : ""}`;
  card.dataset.risk = a.risk;
  card.dataset.id = a.id;

  const conf = Math.round((a.confidence || 0) * 100);
  card.innerHTML = `
    <span class="risk-badge ${a.risk}">
      <span class="pip"></span>${RISK_LABEL[a.risk]}
    </span>
    <div class="alert-body">
      <div class="alert-title">${escapeHtml(a.title)}</div>
      <div class="alert-msg">${escapeHtml(a.message)}</div>
      <div class="alert-meta">
        <span class="chip">🕒 ${fmtTime(a.timestamp)}</span>
        <span class="chip">📍 ${escapeHtml(a.zone)}</span>
        <span class="chip">📷 ${escapeHtml(a.source)}</span>
        ${detSummary(a.detections) ? `<span class="chip">🎯 ${escapeHtml(detSummary(a.detections))}</span>` : ""}
      </div>
    </div>
    <div class="alert-actions">
      <div class="confidence">
        ${conf}% conf.
        <div class="confidence-bar"><i style="width:${conf}%"></i></div>
      </div>
      <button class="ack-btn ${a.acknowledged ? "done" : ""}" data-id="${a.id}">
        ${a.acknowledged ? "✓ Acknowledged" : "Acknowledge"}
      </button>
    </div>
  `;
  card.querySelector(".ack-btn").addEventListener("click", () => acknowledge(a.id));
  return card;
}

function render() {
  const filtered = filter === "all" ? alerts : alerts.filter((a) => a.risk === filter);
  el.list.innerHTML = "";
  if (!filtered.length) {
    el.list.appendChild(el.empty);
    el.empty.style.display = "block";
  } else {
    el.empty.style.display = "none";
    filtered.forEach((a) => el.list.appendChild(alertCard(a)));
  }
  el.feedCount.textContent = filtered.length;
}

function updateStats() {
  const counts = { high: 0, medium: 0, low: 0 };
  let ack = 0;
  alerts.forEach((a) => { counts[a.risk]++; if (a.acknowledged) ack++; });
  el.statTotal.textContent = alerts.length;
  el.statHigh.textContent = counts.high;
  el.statMedium.textContent = counts.medium;
  el.statLow.textContent = counts.low;
  el.statAck.textContent = `${ack} acknowledged`;
}

// -------------------------------------------------------------- actions

async function acknowledge(id) {
  try {
    await fetch(`/api/alerts/${id}/ack`, { method: "POST" });
  } catch (e) { /* WS will still reflect the ack */ }
}

let toastTimer = null;
function showToast(a) {
  el.toast.innerHTML = `<b>${RISK_LABEL[a.risk]}</b>${escapeHtml(a.title)}`;
  el.toast.classList.add("show");
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => el.toast.classList.remove("show"), 5000);
}

function beep() {
  if (!el.soundToggle.checked) return;
  try {
    const ctx = new (window.AudioContext || window.webkitAudioContext)();
    const osc = ctx.createOscillator();
    const gain = ctx.createGain();
    osc.connect(gain); gain.connect(ctx.destination);
    osc.type = "sine";
    osc.frequency.setValueAtTime(880, ctx.currentTime);
    osc.frequency.exponentialRampToValueAtTime(440, ctx.currentTime + 0.25);
    gain.gain.setValueAtTime(0.18, ctx.currentTime);
    gain.gain.exponentialRampToValueAtTime(0.001, ctx.currentTime + 0.3);
    osc.start(); osc.stop(ctx.currentTime + 0.3);
  } catch (e) { /* audio not available */ }
}

function onNewAlert(a) {
  if (a.risk === "high") {
    beep();
    showToast(a);
    if (Notification.permission === "granted") {
      new Notification(RISK_LABEL[a.risk], {
        body: a.message,
        tag: a.id,
      });
    }
  }
}

// -------------------------------------------------------------- misc

function escapeHtml(s) {
  return String(s ?? "").replace(/[&<>"']/g, (c) => ({
    "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;",
  }[c]));
}

// Filter buttons
document.querySelectorAll(".filter-btn").forEach((btn) => {
  btn.addEventListener("click", () => {
    document.querySelectorAll(".filter-btn").forEach((b) => b.classList.remove("active"));
    btn.classList.add("active");
    filter = btn.dataset.filter;
    render();
  });
});

// Clear feed (local view only; history stays on the server)
document.getElementById("clearBtn").addEventListener("click", () => {
  alerts = [];
  render();
  updateStats();
});

// Desktop notifications
el.notifBtn.addEventListener("click", async () => {
  if (!("Notification" in window)) return;
  const perm = await Notification.requestPermission();
  el.notifBtn.textContent =
    perm === "granted" ? "Notifications on" :
    perm === "denied" ? "Notifications blocked" : "Enable alerts";
});

// Pull detector status + stats on load, then poll stats periodically.
async function refreshStatus() {
  try {
    const s = await fetch("/api/status").then((r) => r.json());
    el.modeText.textContent = s.detector || s.mode;
  } catch (e) { /* server not up yet */ }
  try {
    const st = await fetch("/api/stats").then((r) => r.json());
    if (alerts.length === 0 && st.total) {
      // hydrate from server if we connected before history arrived
    }
  } catch (e) { /* ignore */ }
}

refreshStatus();
setInterval(refreshStatus, 15000);
connect();
