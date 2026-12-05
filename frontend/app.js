// WildGuard — Realtime alert dashboard client
// WebSocket feed · rendering · stats · sidebar · donut · sector bars · notifications

const RISK_LABEL = { high: "High Risk", medium: "Medium Risk", low: "Low Risk" };

const HUMAN_CLS   = new Set(["poacher","human","person","people","man","hunter"]);
const WEAPON_CLS  = new Set(["weapon","gun","rifle","knife","bow"]);
const ANIMAL_CLS  = new Set(["elephant","tiger","deer","leopard","animal","rhino","boar","bear","zebra","giraffe","bird"]);
const VEHICLE_CLS = new Set(["vehicle","car","truck","motorcycle","bike"]);

function detCategory(name) {
  const n = name.toLowerCase();
  if (n === "poacher" || n === "human" || HUMAN_CLS.has(n)) return "human";
  if (WEAPON_CLS.has(n))  return "weapon";
  if (ANIMAL_CLS.has(n))  return "animal";
  if (VEHICLE_CLS.has(n)) return "vehicle";
  return "other";
}

const el = {
  list:       document.getElementById("alertList"),
  empty:      document.getElementById("emptyState"),
  feedCount:  document.getElementById("feedCount"),
  heroTotal:  document.getElementById("heroTotal"),
  heroHigh:   document.getElementById("heroHigh"),
  heroMedium: document.getElementById("heroMedium"),
  heroLow:    document.getElementById("heroLow"),
  heroAck:    document.getElementById("heroAck"),
  modeText:   document.getElementById("modeText"),
  connText:   document.getElementById("connText"),
  connPill:   document.getElementById("connPill"),
  toast:      document.getElementById("toast"),
  toastMsg:   document.getElementById("toastMsg"),
  toastClose: document.getElementById("toastClose"),
  notifBtn:   document.getElementById("notifBtn"),
  soundToggle:document.getElementById("soundToggle"),
  donutLow:   document.getElementById("donutLow"),
  donutMed:   document.getElementById("donutMedium"),
  donutHigh:  document.getElementById("donutHigh"),
  donutPct:   document.getElementById("donutPct"),
};

let alerts = [];
let filter = "all";
let ws = null;

// ─────────────────────────────── WebSocket ───────────────────────────────

function connect() {
  const proto = location.protocol === "https:" ? "wss" : "ws";
  ws = new WebSocket(`${proto}://${location.host}/ws/alerts`);

  ws.onopen = () => {
    el.connText.textContent = "live";
    el.connPill.classList.remove("offline");
  };

  ws.onmessage = (ev) => {
    const msg = JSON.parse(ev.data);
    if (msg.type === "history") {
      alerts = msg.data;
      render(); updateStats(); updateSidebar();
    } else if (msg.type === "alert") {
      alerts.unshift(msg.data);
      if (alerts.length > 300) alerts.pop();
      render(); updateStats(); updateSidebar();
      onNewAlert(msg.data);
    } else if (msg.type === "ack") {
      const a = alerts.find(x => x.id === msg.data.id);
      if (a) { a.acknowledged = true; render(); updateStats(); }
    }
  };

  ws.onclose = () => {
    el.connText.textContent = "reconnecting…";
    el.connPill.classList.add("offline");
    setTimeout(connect, 2500);
  };
  ws.onerror = () => ws.close();
}

// ─────────────────────────────── Rendering ───────────────────────────────

function esc(s) {
  return String(s ?? "").replace(/[&<>"']/g, c =>
    ({ "&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;","'":"&#39;" }[c]));
}

function fmtTime(iso) {
  return new Date(iso).toLocaleString(undefined, {
    month:"short", day:"2-digit",
    hour:"2-digit", minute:"2-digit", second:"2-digit",
  });
}

function detTags(detections) {
  if (!detections?.length) return "";
  const counts = {};
  for (const d of detections) {
    const k = d.class_name.charAt(0).toUpperCase() + d.class_name.slice(1);
    const cat = detCategory(d.class_name);
    const key = k + "|" + cat;
    counts[key] = (counts[key] || 0) + 1;
  }
  return Object.entries(counts).map(([key, v]) => {
    const [name, cat] = key.split("|");
    const label = v > 1 ? `${name} ×${v}` : name;
    return `<span class="det-tag ${cat}">${esc(label)}</span>`;
  }).join("");
}

function alertCard(a) {
  const card = document.createElement("div");
  card.className = `alert-card ${a.risk}${a.acknowledged ? " acknowledged" : ""}`;
  card.dataset.id = a.id;

  const conf = Math.round((a.confidence || 0) * 100);
  const tags = detTags(a.detections);
  const isAck = a.acknowledged;

  card.innerHTML = `
    <div class="card-accent"></div>
    <div class="card-inner">
      <div class="card-body">
        <span class="risk-badge ${a.risk}">
          <span class="pip"></span>${RISK_LABEL[a.risk]}
        </span>
        <div class="alert-title">${esc(a.title)}</div>
        <div class="alert-msg">${esc(a.message)}</div>
        ${tags ? `<div class="det-row">${tags}</div>` : ""}
        <div class="alert-meta">
          <span class="chip">
            <svg width="11" height="11" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><circle cx="12" cy="12" r="10"/><polyline points="12 6 12 12 16 14"/></svg>
            ${fmtTime(a.timestamp)}
          </span>
          <span class="chip">
            <svg width="11" height="11" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><path d="M21 10c0 7-9 13-9 13s-9-6-9-13a9 9 0 0 1 18 0z"/><circle cx="12" cy="10" r="3"/></svg>
            ${esc(a.zone)}
          </span>
          <span class="chip">
            <svg width="11" height="11" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><path d="M23 19a2 2 0 0 1-2 2H3a2 2 0 0 1-2-2V8a2 2 0 0 1 2-2h4l2-3h6l2 3h4a2 2 0 0 1 2 2z"/><circle cx="12" cy="13" r="4"/></svg>
            ${esc(a.source)}
          </span>
          <span class="chip">#${esc(a.id)}</span>
        </div>
      </div>
      <div class="card-actions">
        <div class="conf-block">
          <span class="conf-label">Confidence</span>
          <span class="conf-num">${conf}%</span>
          <div class="conf-bar"><div class="conf-fill" style="width:${conf}%"></div></div>
        </div>
        <button class="ack-btn ${isAck ? "done" : ""}" data-id="${a.id}">
          ${isAck
            ? `<svg width="12" height="12" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.5"><polyline points="20 6 9 17 4 12"/></svg> Acknowledged`
            : `<svg width="12" height="12" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.5"><polyline points="20 6 9 17 4 12"/></svg> Acknowledge`
          }
        </button>
      </div>
    </div>`;

  if (!isAck) {
    card.querySelector(".ack-btn").addEventListener("click", () => acknowledge(a.id));
  }
  return card;
}

function render() {
  const filtered = filter === "all" ? alerts : alerts.filter(a => a.risk === filter);
  el.list.innerHTML = "";
  if (!filtered.length) {
    el.list.appendChild(el.empty);
    el.empty.style.display = "flex";
  } else {
    el.empty.style.display = "none";
    for (const a of filtered) el.list.appendChild(alertCard(a));
  }
  el.feedCount.textContent = filtered.length;
}

// ─────────────────────────────── Stats ───────────────────────────────

function updateStats() {
  const c = { high: 0, medium: 0, low: 0 };
  let ack = 0;
  for (const a of alerts) { c[a.risk]++; if (a.acknowledged) ack++; }
  el.heroTotal.textContent  = alerts.length;
  el.heroHigh.textContent   = c.high;
  el.heroMedium.textContent = c.medium;
  el.heroLow.textContent    = c.low;
  el.heroAck.textContent    = ack;
  updateDonut(c);
}

// ─────────────────────────────── Donut ───────────────────────────────

function updateDonut(c) {
  const total = c.high + c.medium + c.low;
  if (!total) return;

  const C = 2 * Math.PI * 30; // circumference for r=30
  const lowArc    = (c.low    / total) * C;
  const medArc    = (c.medium / total) * C;
  const highArc   = (c.high   / total) * C;

  // stack segments: low first (at offset 0), then medium, then high
  el.donutLow.style.strokeDasharray  = `${lowArc} ${C - lowArc}`;
  el.donutLow.style.strokeDashoffset = "0";

  el.donutMed.style.strokeDasharray  = `${medArc} ${C - medArc}`;
  el.donutMed.style.strokeDashoffset = `${-lowArc}`;

  el.donutHigh.style.strokeDasharray  = `${highArc} ${C - highArc}`;
  el.donutHigh.style.strokeDashoffset = `${-(lowArc + medArc)}`;

  const threatPct = Math.round(((c.high + c.medium) / total) * 100);
  el.donutPct.textContent = threatPct + "%";
  el.donutPct.style.color =
    c.high > 0 ? "var(--high)" :
    c.medium > 0 ? "var(--medium)" : "var(--low)";
}

// ─────────────────────────────── Sidebar ───────────────────────────────

function updateSidebar() {
  // Sector counts
  const sectorCounts = {};
  for (const a of alerts) {
    sectorCounts[a.zone] = (sectorCounts[a.zone] || 0) + 1;
  }
  const maxCount = Math.max(1, ...Object.values(sectorCounts));

  document.querySelectorAll(".sector-bar[data-sector]").forEach(bar => {
    const sector = bar.dataset.sector;
    const count  = sectorCounts[sector] || 0;
    bar.style.width = Math.round((count / maxCount) * 100) + "%";
  });
  document.querySelectorAll(".sector-count[data-sector]").forEach(span => {
    span.textContent = sectorCounts[span.dataset.sector] || 0;
  });
}

// ─────────────────────────────── Actions ───────────────────────────────

async function acknowledge(id) {
  try { await fetch(`/api/alerts/${id}/ack`, { method: "POST" }); }
  catch (_) {}
}

// ─────────────────────────────── Toast ───────────────────────────────

let toastTimer = null;
function showToast(a) {
  el.toastMsg.textContent = a.title;
  el.toast.classList.add("show");
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => el.toast.classList.remove("show"), 7000);
}
el.toastClose.addEventListener("click", () => el.toast.classList.remove("show"));

// ─────────────────────────────── Sound ───────────────────────────────

function beep(risk) {
  if (!el.soundToggle.checked) return;
  try {
    const ctx = new (window.AudioContext || window.webkitAudioContext)();
    const osc = ctx.createOscillator();
    const gain = ctx.createGain();
    osc.connect(gain); gain.connect(ctx.destination);

    if (risk === "high") {
      // Two-tone urgent beep
      osc.type = "square";
      osc.frequency.setValueAtTime(1200, ctx.currentTime);
      osc.frequency.setValueAtTime(800, ctx.currentTime + 0.12);
      gain.gain.setValueAtTime(0.12, ctx.currentTime);
      gain.gain.exponentialRampToValueAtTime(0.001, ctx.currentTime + 0.35);
      osc.start(); osc.stop(ctx.currentTime + 0.35);
    } else {
      // Soft single ping for medium
      osc.type = "sine";
      osc.frequency.setValueAtTime(660, ctx.currentTime);
      gain.gain.setValueAtTime(0.07, ctx.currentTime);
      gain.gain.exponentialRampToValueAtTime(0.001, ctx.currentTime + 0.3);
      osc.start(); osc.stop(ctx.currentTime + 0.3);
    }
  } catch (_) {}
}

function onNewAlert(a) {
  if (a.risk === "high") {
    beep("high");
    showToast(a);
    if (Notification.permission === "granted") {
      new Notification("WildGuard — High Risk Alert", {
        body: a.message,
        tag: a.id,
      });
    }
  } else if (a.risk === "medium") {
    beep("medium");
  }
}

// ─────────────────────────────── Filter buttons ───────────────────────────────

document.querySelectorAll(".filter-btn").forEach(btn => {
  btn.addEventListener("click", () => {
    document.querySelectorAll(".filter-btn").forEach(b => b.classList.remove("active"));
    btn.classList.add("active");
    filter = btn.dataset.filter;
    render();
  });
});

// Clear feed
document.getElementById("clearBtn").addEventListener("click", () => {
  alerts = [];
  render(); updateStats(); updateSidebar();
});

// Desktop notifications
el.notifBtn.addEventListener("click", async () => {
  if (!("Notification" in window)) return;
  const p = await Notification.requestPermission();
  el.notifBtn.textContent =
    p === "granted" ? "Alerts On" :
    p === "denied"  ? "Blocked" : "Enable Alerts";
});

// Status polling
async function refreshStatus() {
  try {
    const s = await fetch("/api/status").then(r => r.json());
    el.modeText.textContent = s.mode === "simulation" ? "Simulation Mode" : "Live Inference";
  } catch (_) {}
}

refreshStatus();
setInterval(refreshStatus, 20000);
connect();
