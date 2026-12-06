// WildGuard — Realtime alert dashboard client
// WebSocket feed · rendering · stats · sidebar · donut · sector bars · notifications
// Feature views: live alerts, wildlife detection upload, satellite corridors.

const RISK_LABEL = { high: "High Risk", medium: "Medium Risk", low: "Low Risk" };

const HUMAN_CLS   = new Set(["poacher","human","person","people","man","hunter"]);
const WEAPON_CLS  = new Set(["weapon","gun","rifle","knife","bow","gunshot"]);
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

function ingestAlert(a, announce) {
  if (alerts.some(x => x.id === a.id)) return;
  alerts.unshift(a);
  if (alerts.length > 300) alerts.pop();
  render(); updateStats(); updateSidebar();
  if (announce) onNewAlert(a);
}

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
      ingestAlert(msg.data, true);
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

// ─────────────────────────────── Feature tabs ───────────────────────────────

const VIEW_IDS = {
  feed:     "view-feed",
  detect:   "view-detect",
  corridor: "view-corridor",
};

let corridorLoaded = false;

document.querySelectorAll(".feature-btn").forEach(btn => {
  btn.addEventListener("click", () => {
    document.querySelectorAll(".feature-btn").forEach(b => b.classList.remove("active"));
    btn.classList.add("active");
    const view = btn.dataset.view;
    for (const [key, id] of Object.entries(VIEW_IDS)) {
      document.getElementById(id).hidden = view !== key;
    }
    if (view === "corridor") initCorridor();
  });
});

function showView(view) {
  document.querySelectorAll(".feature-btn").forEach(b => {
    b.classList.toggle("active", b.dataset.view === view);
  });
  for (const [key, id] of Object.entries(VIEW_IDS)) {
    document.getElementById(id).hidden = view !== key;
  }
  if (view === "corridor") initCorridor();
}

// ─────────────────────────────── Upload: detection ───────────────────────────────

const fileInput    = document.getElementById("fileInput");
const dropTitle    = document.getElementById("dropTitle");
const dropzone     = document.getElementById("dropzone");
const detectForm   = document.getElementById("detectForm");
const detectError  = document.getElementById("detectError");
const detectResult = document.getElementById("detectResult");
const analysisNote = document.getElementById("analysisNote");
const detectBtn    = document.getElementById("detectBtn");
const detectBtnText = document.getElementById("detectBtnText");
const detectProgress = document.getElementById("detectProgress");

function setFile(f) {
  if (!f) return;
  const dt = new DataTransfer();
  dt.items.add(f);
  fileInput.files = dt.files;
  dropTitle.textContent = f.name;
  dropzone.classList.add("has-file");
  detectError.hidden = true;
}

fileInput.addEventListener("change", () => {
  const f = fileInput.files[0];
  if (f) setFile(f);
  else { dropTitle.textContent = "Drop file here or click to browse"; dropzone.classList.remove("has-file"); }
});

["dragover", "dragenter"].forEach(ev => {
  dropzone.addEventListener(ev, e => { e.preventDefault(); dropzone.classList.add("drag"); });
});
["dragleave", "drop"].forEach(ev => {
  dropzone.addEventListener(ev, e => { e.preventDefault(); dropzone.classList.remove("drag"); });
});
dropzone.addEventListener("drop", e => {
  const f = e.dataTransfer.files[0];
  if (f) setFile(f);
});

detectForm.addEventListener("submit", async (e) => {
  e.preventDefault();
  detectError.hidden = true;
  const file = fileInput.files[0];
  if (!file) {
    detectError.textContent = "Choose a video, image, or audio file first.";
    detectError.hidden = false;
    return;
  }
  await runDetection(file, document.getElementById("zoneSelect").value);
});

async function runDetection(file, zone) {
  detectBtn.disabled = true;
  detectBtn.classList.add("loading");
  detectBtnText.textContent = "Running…";
  detectProgress.hidden = false;

  const body = new FormData();
  body.append("file", file);
  body.append("zone", zone);

  try {
    const res = await fetch("/api/detect", { method: "POST", body });
    const data = await res.json();
    if (!res.ok) throw new Error(data.detail || "Detection failed");
    const alert = data.alert;
    const analysis = data.analysis || {};
    analysisNote.textContent =
      `Detection finished · ${analysis.kind || "file"} · ${alert.id}`;
    renderDetectResult(alert, analysis);
    ingestAlert(alert, true);
  } catch (err) {
    detectError.textContent = err.message;
    detectError.hidden = false;
  } finally {
    detectProgress.hidden = true;
    detectBtn.disabled = false;
    detectBtn.classList.remove("loading");
    detectBtnText.textContent = "Run Detection";
  }
}

function renderDetectResult(alert, analysis) {
  const conf = Math.round((alert.confidence || 0) * 100);
  const modalities = (analysis.modalities || []).join(" + ") || "none";
  const frames = analysis.frames != null ? String(analysis.frames) : "—";
  const framesHit = analysis.frames_with_detections != null ? String(analysis.frames_with_detections) : "—";
  const tags = detTags(alert.detections);

  const card = document.createElement("div");
  card.className = "result-card";
  card.innerHTML = `
    <span class="risk-badge ${esc(alert.risk)}">
      <span class="pip"></span>${RISK_LABEL[alert.risk] || esc(alert.risk)}
    </span>
    <div class="risk-title">${esc(alert.title)}</div>
    <div class="risk-msg">${esc(alert.message)}</div>
    ${tags ? `<div class="det-row">${tags}</div>` : ""}
    <div class="analysis-grid">
      <div class="analysis-chip"><span class="ak">Media type</span><span class="av">${esc(analysis.kind || "—")}</span></div>
      <div class="analysis-chip"><span class="ak">Frames checked</span><span class="av">${frames}</span></div>
      <div class="analysis-chip"><span class="ak">Frames w/ detections</span><span class="av">${framesHit}</span></div>
      <div class="analysis-chip"><span class="ak">Modalities</span><span class="av">${esc(modalities)}</span></div>
      <div class="analysis-chip"><span class="ak">Vision method</span><span class="av">${esc(analysis.vision_method || "not used")}</span></div>
      <div class="analysis-chip"><span class="ak">Audio method</span><span class="av">${esc(analysis.audio_method || "not used")}</span></div>
    </div>
    <div class="conf-row ${esc(alert.risk)}">
      <span class="conf-row-label">Confidence</span>
      <div class="conf-row-bar"><div class="conf-row-fill" style="width:0%"></div></div>
      <span class="conf-row-num">${conf}%</span>
    </div>
    <div class="result-note">
      <span id="${esc(alert.id)}"></span>
      Also visible in the <a data-goto-feed>Live Alerts feed</a> · ${esc(alert.zone)}
    </div>`;

  detectResult.innerHTML = "";
  detectResult.appendChild(card);

  // Animate the confidence bar after paint.
  requestAnimationFrame(() => {
    const fill = card.querySelector(".conf-row-fill");
    if (fill) fill.style.width = `${conf}%`;
  });

  const gotoFeed = card.querySelector("[data-goto-feed]");
  if (gotoFeed) gotoFeed.addEventListener("click", () => showView("feed"));
}

// ─────────────────────────────── Satellite corridors ───────────────────────────────

let corridorMap = null;
let corridorData = null;
let locateMarker = null;

const LEVEL_COLORS = { HIGH: "#ff3b3b", MEDIUM: "#f59e0b", LOW: "#f1c40f" };
const TYPE_ICONS = { road: "🛣", railway: "🚂", rail: "🚂", water: "💧", village: "🏘" };
const TYPE_DEFAULT = "📍";

function hotspotIcon(type) {
  return TYPE_ICONS[String(type || "").toLowerCase()] || TYPE_DEFAULT;
}

async function initCorridor() {
  if (corridorLoaded) {
    if (corridorMap) setTimeout(() => corridorMap.invalidateSize(), 50);
    return;
  }
  if (typeof L === "undefined") {
    document.getElementById("corridorNote").textContent =
      "Map library failed to load. Check your connection and reload.";
    return;
  }
  corridorLoaded = true;
  try {
    const res = await fetch("/api/corridor");
    corridorData = await res.json();
  } catch (err) {
    corridorLoaded = false;
    document.getElementById("corridorNote").textContent =
      "Could not load corridor data. Try again in a moment.";
    return;
  }

  document.getElementById("corridorNote").innerHTML =
    `${esc(corridorData.note || "")} ` +
    `<span class="corridor-source">${esc(corridorData.source || "unknown")} layer</span>`;

  const center = corridorData.center || [29.65, 78.65];
  corridorMap = L.map("corridorMap").setView(center, 9);
  L.tileLayer("https://{s}.tile.openstreetmap.org/{z}/{x}/{y}.png", {
    attribution: "&copy; OpenStreetMap contributors",
    maxZoom: 19,
  }).addTo(corridorMap);

  // Corridors as green polylines.
  const corridorLayer = L.geoJSON(corridorData.corridors, {
    style: { color: "#22d35b", weight: 3, opacity: 0.7 },
    onEachFeature: (feat, lyr) => {
      const name = feat.properties && (feat.properties.name || feat.properties.usage);
      if (name) lyr.bindPopup(String(name));
    },
  }).addTo(corridorMap);

  // Hotspot circle markers.
  for (const h of corridorData.hotspots || []) {
    const color = LEVEL_COLORS[h.level] || LEVEL_COLORS.MEDIUM;
    const marker = L.circleMarker([h.lat, h.lon], {
      radius: 7,
      color: color,
      fillColor: color,
      fillOpacity: 0.85,
      weight: 1.5,
    }).addTo(corridorMap);
    marker.bindPopup(`<b>${esc(h.name)}</b><br>${esc(h.type)} · ${esc(h.level)}`);
    h._marker = marker;
  }

  renderHotspotList(corridorData.hotspots || []);

  // Clicking the map fills the locate inputs.
  corridorMap.on("click", (ev) => {
    document.getElementById("latInput").value = ev.latlng.lat.toFixed(5);
    document.getElementById("lonInput").value = ev.latlng.lng.toFixed(5);
  });

  // Zoom to fit corridors if there are any.
  try {
    if (corridorLayer.getLayers().length) {
      const bounds = corridorLayer.getBounds();
      if (bounds.isValid()) corridorMap.fitBounds(bounds.pad(0.2));
    }
  } catch (_) {}
  setTimeout(() => corridorMap.invalidateSize(), 80);
}

function renderHotspotList(hotspots) {
  const list = document.getElementById("hotspotList");
  list.innerHTML = "";
  const center = corridorData ? corridorData.center : null;
  for (const h of hotspots) {
    const li = document.createElement("li");
    li.className = "hotspot-item";
    let distTxt = "";
    if (center) {
      const d = haversineKm(center[0], center[1], h.lat, h.lon);
      distTxt = d < 1
        ? `${Math.round(d * 1000)} m from center`
        : `${d.toFixed(1)} km from center`;
    }
    li.innerHTML = `
      <span class="hotspot-type">${hotspotIcon(h.type)}</span>
      <span class="hotspot-name">${esc(h.name)}</span>
      <span class="hotspot-dist">${esc(distTxt)}</span>
      <span class="hotspot-level ${esc(h.level)}">${esc(h.level)}</span>`;
    li.addEventListener("click", () => {
      if (h._marker && corridorMap) {
        corridorMap.setView([h.lat, h.lon], 11);
        h._marker.openPopup();
      }
      document.getElementById("latInput").value = h.lat;
      document.getElementById("lonInput").value = h.lon;
    });
    list.appendChild(li);
  }
}

function haversineKm(lat1, lon1, lat2, lon2) {
  const R = 6371;
  const p1 = lat1 * Math.PI / 180, p2 = lat2 * Math.PI / 180;
  const dphi = (lat2 - lat1) * Math.PI / 180;
  const dl = (lon2 - lon1) * Math.PI / 180;
  const a = Math.sin(dphi / 2) ** 2 +
            Math.cos(p1) * Math.cos(p2) * Math.sin(dl / 2) ** 2;
  return 2 * R * Math.asin(Math.min(1, Math.sqrt(a)));
}

document.getElementById("locateForm").addEventListener("submit", async (e) => {
  e.preventDefault();
  const lat = Number(document.getElementById("latInput").value);
  const lon = Number(document.getElementById("lonInput").value);
  if (!Number.isFinite(lat) || !Number.isFinite(lon)) return;
  await checkLocation(lat, lon);
});

async function checkLocation(lat, lon) {
  const box = document.getElementById("locateResult");
  box.hidden = false;
  box.className = "locate-result outside";
  box.textContent = "Checking…";
  try {
    const res = await fetch("/api/corridor/locate", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ lat, lon }),
    });
    const data = await res.json();
    if (!res.ok) throw new Error(data.detail || "Lookup failed");

    const inside = data.inside_corridor;
    box.className = `locate-result ${inside ? "inside" : "outside"}`;
    const hot = data.nearest_hotspot;
    let inner = `
      <div class="locate-head">${inside ? "Inside corridor" : "Outside corridors"}</div>`;
    if (inside) {
      inner += `
        <div class="locate-line">Corridor: <strong>${esc(data.corridor_name || "unnamed corridor")}</strong></div>
        <div class="locate-line">Distance to corridor line: <strong>${data.distance_to_corridor_m} m</strong></div>`;
    } else {
      inner += `
        <div class="locate-line">Distance to nearest corridor: <strong>${data.distance_to_corridor_m} m</strong></div>`;
    }
    if (hot) {
      inner += `
        <div class="locate-line">Nearest hotspot: <strong>${esc(hot.name)}</strong>
          · <span class="hotspot-level ${esc(hot.level)}">${esc(hot.level)}</span>
          · ${esc(hot.type)}</div>
        <div class="locate-line">Hotspot distance: <strong>${data.nearest_hotspot_m} m</strong></div>`;
    }
    inner += `<div class="locate-summary">${esc(data.summary || "")}</div>`;
    box.innerHTML = inner;

    // Drop a marker on the map.
    if (corridorMap) {
      corridorMap.setView([lat, lon], 11);
      if (locateMarker) corridorMap.removeLayer(locateMarker);
      locateMarker = L.circleMarker([lat, lon], {
        radius: 7, color: "#60a5fa", fillColor: "#60a5fa",
        fillOpacity: 0.6, weight: 2,
      }).addTo(corridorMap);
      locateMarker.bindPopup(`Checked location<br>${lat.toFixed(5)}, ${lon.toFixed(5)}`).openPopup();
    }
  } catch (err) {
    box.className = "locate-result outside";
    box.innerHTML = `<div class="locate-head" style="color:var(--high2)">Lookup failed</div>
      <div class="locate-line">${esc(err.message)}</div>`;
  }
}

