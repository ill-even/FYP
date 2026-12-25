/* PAKGEO // GAP X3 desktop UI. Talks to desktop/main.py:Api through window.pywebview.api.
   Every number shown is pre-formatted by the Python side (desktop/engine.py, desktop/intel.py). */
"use strict";

const ICONS = {
  target: '<circle cx="12" cy="12" r="9"/><circle cx="12" cy="12" r="4"/><path d="M12 1v4M12 19v4M1 12h4M19 12h4"/>',
  crosshair: '<circle cx="12" cy="12" r="8"/><circle cx="12" cy="12" r="3.2"/><path d="M15.2 12a3.2 3.2 0 0 0 4.8 2.8"/>',
  archive: '<rect x="3" y="4" width="18" height="5" rx="1"/><path d="M5 9v10a1 1 0 0 0 1 1h12a1 1 0 0 0 1-1V9"/><path d="M12 12v5M9.5 14.5 12 17l2.5-2.5"/>',
  cpu: '<rect x="6" y="6" width="12" height="12" rx="2"/><rect x="9.5" y="9.5" width="5" height="5"/><path d="M9 2v3M15 2v3M9 19v3M15 19v3M2 9h3M2 15h3M19 9h3M19 15h3"/>',
  chev: '<path d="m9 6 6 6-6 6"/>',
  upload: '<path d="M7 18a4.5 4.5 0 0 1-.6-8.96A6 6 0 0 1 18 8.5a4 4 0 0 1 .5 7.97"/><path d="M12 12v8M8.5 15.5 12 12l3.5 3.5"/>',
  file: '<path d="M14 3H7a2 2 0 0 0-2 2v14a2 2 0 0 0 2 2h10a2 2 0 0 0 2-2V8z"/><path d="M14 3v5h5M12 18v-6M9.5 14.5 12 12l2.5 2.5"/>',
  bars: '<rect x="4" y="4" width="16" height="16" rx="2"/><path d="M8 16v-3M12 16V8M16 16v-5"/>',
  clock: '<circle cx="12" cy="12" r="9"/><path d="M12 7v5l3 2"/>',
  alert: '<path d="M12 3 2 20h20z"/><path d="M12 10v4M12 17.5v.01"/>',
  shield: '<path d="M12 3 4 6v6c0 5 3.5 8 8 9 4.5-1 8-4 8-9V6z"/><path d="m9 12 2 2 4-4"/>',
  pin: '<path d="M12 21s-7-6.2-7-11.5A7 7 0 0 1 19 9.5C19 14.8 12 21 12 21z"/><circle cx="12" cy="9.5" r="2.6"/>',
  layers: '<path d="m12 3 9 5-9 5-9-5z"/><path d="m3 13 9 5 9-5"/>',
  scan: '<path d="M4 8V5a1 1 0 0 1 1-1h3M16 4h3a1 1 0 0 1 1 1v3M20 16v3a1 1 0 0 1-1 1h-3M8 20H5a1 1 0 0 1-1-1v-3"/><path d="M7 12h10"/>',
  lock: '<rect x="5" y="11" width="14" height="9" rx="2"/><path d="M8 11V8a4 4 0 0 1 8 0v3"/>',
  sparkle: '<path d="M12 3v4M12 17v4M3 12h4M17 12h4M6 6l2.5 2.5M15.5 15.5 18 18M6 18l2.5-2.5M15.5 8.5 18 6"/>',
  finger: '<path d="M12 11v5M8.5 8.5A5 5 0 0 1 17 12v3M7 12v2a5 5 0 0 0 .7 2.6M12 4a8 8 0 0 1 8 8v1M4 13v-1a8 8 0 0 1 3-6.2"/>',
  stack: '<rect x="4" y="4" width="16" height="5" rx="1"/><rect x="4" y="10" width="16" height="5" rx="1"/><rect x="4" y="16" width="16" height="4" rx="1"/>',
  tag: '<path d="M3 12V4a1 1 0 0 1 1-1h8l9 9-9 9z"/><circle cx="7.5" cy="7.5" r="1.5"/>',
  image: '<rect x="3" y="4" width="18" height="16" rx="2"/><circle cx="9" cy="10" r="2"/><path d="m21 16-5-5-9 9"/>',
  save: '<path d="M5 3h11l3 3v13a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2V5a2 2 0 0 1 2-2z"/><path d="M8 3v5h7V3M8 21v-7h8v7"/>',
  trash: '<path d="M4 7h16M10 11v6M14 11v6M6 7l1 13h10l1-13M9 7V4h6v3"/>',
};
const MOD_ICON = { editloc: "scan", ela: "scan", compression: "stack", ccmad: "sparkle", prnu: "finger", castle: "lock", mexa: "tag" };

const $ = (s, el = document) => el.querySelector(s);
const $$ = (s, el = document) => [...el.querySelectorAll(s)];
const esc = (v) => String(v ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
const icon = (name, cls = "") => `<svg class="${cls}" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round">${ICONS[name] || ""}</svg>`;
const api = () => window.pywebview.api;

function paintIcons(root = document) {
  $$("[data-icon]", root).forEach((el) => { if (!el.dataset.painted) { el.insertAdjacentHTML("afterbegin", icon(el.dataset.icon)); el.dataset.painted = "1"; } });
}
function toast(msg, err = false) {
  const t = $("#toast"); t.textContent = msg; t.className = "show" + (err ? " err" : "");
  clearTimeout(toast._t); toast._t = setTimeout(() => (t.className = err ? "err" : ""), 3200);
}
function fmtTime(iso) {
  if (!iso) return "—";
  const d = new Date(iso);
  return d.toLocaleString("en-GB", { day: "2-digit", month: "short", year: "numeric", hour: "2-digit", minute: "2-digit" });
}

/* ------------------------------------------------------------------ state */
const S = { status: null, media: null, case: null, map: null, layers: {}, tiles: null, selected: 0, intel: {}, landmarkLayer: null, settings: {} };

/* ------------------------------------------------------------------ router */
function go(view) {
  if (view === "report" && !S.case) return;
  $$(".view").forEach((v) => v.classList.toggle("active", v.id === "view-" + view));
  $$(".nav button").forEach((b) => b.classList.toggle("active", b.dataset.go === view));
  if (view === "cases") loadCases();
  if (view === "system") loadSystem();
  if (view === "home") loadHome();
  if (view === "report" && $("#tab-geo").classList.contains("active")) setTimeout(() => S.map && S.map.invalidateSize(), 50);
}
document.addEventListener("click", (e) => {
  const el = e.target.closest("[data-go]");
  if (el) go(el.dataset.go);
});

/* ------------------------------------------------------------------ clock */
const PKT = new Intl.DateTimeFormat("en-GB", { timeZone: "Asia/Karachi", hour: "2-digit", minute: "2-digit", second: "2-digit", hour12: false });
setInterval(() => ($("#clock").textContent = PKT.format(new Date()) + " PKT"), 1000);

/* ------------------------------------------------------------------ home / system */
async function refreshStatus() {
  S.status = await api().get_system_status();
  S.settings = S.status.settings;
  const off = S.status.offline;
  const dot = $("#sys-dot");
  dot.className = "sys-dot" + (off.length ? " warn" : "");
  dot.querySelector("span").textContent = off.length ? `${off.length} MODULE${off.length > 1 ? "S" : ""} OFFLINE` : "ALL SYSTEMS ONLINE";
  return S.status;
}
async function loadHome() {
  const st = await refreshStatus();
  const b = $("#home-banner");
  const n = st.components.length - st.offline.length;
  if (!st.offline.length) { b.className = "banner ok"; b.innerHTML = `SYSTEM STATUS: READY <span class="sep">·</span> ${n}/${st.components.length} MODULES ONLINE`; }
  else { b.className = "banner warn"; b.innerHTML = `SYSTEM STATUS: DEGRADED <span class="sep">·</span> OFFLINE: ${esc(st.offline.join(", ").toUpperCase())}`; }
  $("#home-sys-sub").textContent = `${n} of ${st.components.length} modules online · intel ${st.settings.online_intel ? "online (OpenStreetMap)" : "offline gazetteer"}`;
  const cases = await api().list_cases();
  $("#home-cases-sub").textContent = cases.length ? `${cases.length} archived case${cases.length > 1 ? "s" : ""} · latest ${cases[0].case_id}` : "No archived cases yet";
}
async function loadSystem() {
  const st = await refreshStatus();
  const off = st.offline;
  const b = $("#sys-banner");
  b.className = "banner " + (off.length ? "warn" : "ok");
  b.innerHTML = off.length ? `DEGRADED <span class="sep">·</span> ${off.length} COMPONENT${off.length > 1 ? "S" : ""} OFFLINE — ANALYSIS STILL RUNS, AFFECTED VERDICTS ARE SKIPPED` : "ALL COMPONENTS ONLINE";
  $("#sys-comps").innerHTML = st.components.map((c) =>
    `<div class="comp ${c.ok ? "" : "off"}"><i></i><span class="g">${esc(c.group)}</span><span class="n">${esc(c.name)}</span><span class="d">${esc(c.detail)}</span></div>`).join("");
  const s = st.settings;
  $("#set-online").checked = !!s.online_intel; $("#set-map").value = s.map_style; $("#set-radius").value = s.landmark_radius_cap_km;
  $("#set-data").value = s.data_dir; $("#set-cases").value = s.cases_dir;
  $("#set-ai").checked = !!s.ai_vision; $("#set-ai-key").value = s.anthropic_api_key || "";
  $("#set-ai-backend").value = s.ai_vision_backend || "ollama";
}
$("#btn-save-settings").onclick = async () => {
  S.settings = await api().save_settings({ online_intel: $("#set-online").checked, map_style: $("#set-map").value,
    landmark_radius_cap_km: parseFloat($("#set-radius").value) || 5, data_dir: $("#set-data").value, cases_dir: $("#set-cases").value,
    ai_vision: $("#set-ai").checked, ai_vision_backend: $("#set-ai-backend").value,
    anthropic_api_key: $("#set-ai-key").value.trim() });
  toast("SETTINGS SAVED"); loadSystem();
};
$("#btn-open-data").onclick = () => api().open_folder("data");
$("#btn-open-cases").onclick = () => api().open_folder("cases");
$("#btn-open-source").onclick = () => api().open_folder("source");
$("#btn-open-notebooks").onclick = () => api().open_folder("notebooks");

/* ------------------------------------------------------------------ acquisition */
function showMedia(m) {
  if (!m) return;
  if (m.error) { toast(m.error, true); return; }
  S.media = m;
  $("#dropzone").classList.add("has-media");
  $("#acq-img").src = m.preview;
  $("#acq-kv").innerHTML = [["FILE", m.name], ["FORMAT", m.format], ["DIMENSIONS", `${m.width} × ${m.height} px`], ["SIZE", `${m.size_kb.toLocaleString()} KB`],
    ["SOURCE", m.path]].map(([k, v]) => `<span class="k">${k}</span><span class="v">${esc(v)}</span>`).join("");
  const b = $("#acq-banner"); b.className = "banner ok"; b.innerHTML = `MEDIA LOADED <span class="sep">·</span> ${esc(m.name.toUpperCase())} <span class="sep">·</span> READY FOR ANALYSIS`;
  const run = $("#btn-run"); run.disabled = false; run.classList.add("go");
}
$("#btn-select").onclick = async () => showMedia(await api().pick_media());
$("#dropzone").onclick = async () => showMedia(await api().pick_media());
["dragenter", "dragover"].forEach((ev) => $("#dropzone").addEventListener(ev, (e) => { e.preventDefault(); $("#dropzone").classList.add("drag"); }));
["dragleave", "drop"].forEach((ev) => $("#dropzone").addEventListener(ev, (e) => { e.preventDefault(); $("#dropzone").classList.remove("drag"); }));
$("#dropzone").addEventListener("drop", (e) => {
  const f = e.dataTransfer.files[0];
  if (!f) return;
  const r = new FileReader();
  r.onload = async () => showMedia(await api().load_dropped(f.name, r.result));
  r.readAsDataURL(f);
});
$("#btn-run").onclick = async () => {
  if (!S.media) return;
  startScan();
  const r = await api().start_analysis(S.media.path, currentArea());
  if (!r.started) { toast(r.error, true); go("acquire"); }
};

/* ------------------------------------------------------------------ scan */
const STAGES = [["ela", "AECH-ELA · tamper localisation"], ["mexa", "MEXA · metadata analysis"], ["prnu", "PRNU-PAD · sensor fingerprint"],
  ["ccmad", "CC-MAD · AI-generation detector"], ["castle", "CASTLE · steganalysis"], ["editloc", "EDIT-LOC · edit localisation"], ["gapx3", "GAP X3 · forensic fusion"],
  ["p1", "PIPELINE 1 · metadata geolocation"], ["p2", "PIPELINE 2 · OCR + gazetteer"], ["p3", "PIPELINE 3 · satellite + regional style"],
  ["fusion", "PAKGEO FUSION · ranking"]];
function startScan() {
  const d = new Date(); const tag = "PKG-" + d.toISOString().slice(0, 10).replace(/-/g, "");
  $("#scan-chip").innerHTML = `CASE ${tag} <span class="sep">·</span> DEEP FORENSIC SCAN`;
  $("#scan-stages").innerHTML = STAGES.map(([k, l]) => `<div class="stage" id="st-${k}"><i></i>${esc(l)}</div>`).join("");
  setProgress(0, "> loading media…");
  go("scan");
}
function setProgress(f, text) {
  const p = Math.round(f * 100);
  $("#scan-pct").textContent = p + "%";
  $("#scan-bar").style.width = p + "%";
  if (text) $("#scan-now").textContent = text;
}
window.PK = {
  onProgress(p) {
    const el = $("#st-" + p.stage);
    if (el) el.className = "stage " + p.state;
    const verb = { running: "running", done: "complete", failed: "unavailable — continuing" }[p.state] || p.state;
    setProgress(p.fraction, `> ${p.label} … ${verb}`);
  },
  async onComplete() {
    setProgress(1, "> analysis complete");
    const c = await api().get_case();
    openCase(c);
  },
  onFailed(p) { toast("ANALYSIS FAILED: " + p.error, true); go("acquire"); },
};

/* ------------------------------------------------------------------ report */
function openCase(c) {
  S.case = c; S.selected = { set: "red", i: 0 }; S.intel = c.intel || {};
  $("#nav-report").style.display = "";
  const ar = c.geolocation.area ? ` <span class="sep">·</span> AREA ${esc(c.geolocation.area_text.toUpperCase())}` : "";
  $("#rep-chip").innerHTML = `CASE ${esc(c.case_id)} <span class="sep">·</span> DEEP FORENSIC SCAN${ar}`;
  $("#rep-time").innerHTML = icon("clock") + `Processed ${esc(fmtTime(c.created))} · ${c.duration_s ?? "—"} s · ${esc(c.image.filename)}`;
  const t = $("#rep-threat");
  if (c.threat_count) { t.className = "threat bad"; t.innerHTML = icon("alert") + `${c.threat_count} THREAT${c.threat_count > 1 ? "S" : ""} FOUND`; }
  else { t.className = "threat ok"; t.innerHTML = icon("shield") + "NO THREATS FOUND"; }
  renderForensics(c); renderEvidence(c); renderMeta(c);
  setTab("forensics");
  go("report");
  renderMap(c);
}
$$("#rep-tabs button").forEach((b) => (b.onclick = () => setTab(b.dataset.tab)));
function setTab(name) {
  $$("#rep-tabs button").forEach((b) => b.classList.toggle("active", b.dataset.tab === name));
  $$(".tab").forEach((t) => t.classList.toggle("active", t.id === "tab-" + name));
  if (name === "geo" && S.map) setTimeout(() => { S.map.invalidateSize(); focusCandidate(S.selected, false); }, 60);
}

function renderForensics(c) {
  const f = c.forensics;
  const score = f.score ?? 0;
  // label from the reliable modules' verdicts (Gap X3 headline_verdict); cases saved before it existed use the old cut-offs
  const cls = f.headline ? f.headline.label : score >= 0.7 ? "ANOMALY" : score >= 0.4 ? "SUSPICIOUS" : "CLEAN";
  const col = { ANOMALY: "var(--red)", SUSPICIOUS: "var(--amber)", CLEAN: "var(--green)" }[cls];
  const why = f.headline ? (f.headline.reasons.length ? f.headline.reasons.join(" · ") : "No reliable module fired") : "";
  const flags = (f.flags || []).map((x) => `<div class="flag ${esc(x.priority)}"><b>[${esc(x.priority)}] ${esc(x.signal.replace(/_/g, " "))}</b>${esc(x.message)}</div>`).join("");
  $("#overall").innerHTML = `
    <div class="section-label" style="margin-top:0">OVERALL MANIPULATION SCORE</div>
    <div class="ring" style="--p:${Math.round(score * 100)};--c:${col}"><div><div><b class="${cls}">${esc(f.score_text)}</b><span>${f.available ? cls : "UNAVAILABLE"}</span></div></div></div>
    ${why ? `<div class="note" style="text-align:center">${esc(why)}</div>` : ""}
    <div class="details" style="display:grid;grid-template-columns:1fr 1fr;gap:8px;font-size:12px">
      <div><span class="lbl" style="color:var(--muted);font-size:9px;letter-spacing:.14em;font-weight:800">ANOMALIES</span><br><b class="big" style="font-family:var(--mono);font-size:18px">${f.anomaly_count}</b></div>
      <div><span class="lbl" style="color:var(--muted);font-size:9px;letter-spacing:.14em;font-weight:800">PRIORITY FLAGS</span><br><b style="font-family:var(--mono);font-size:18px">${(f.flags || []).length}</b></div>
    </div>
    ${f.error ? `<div class="flag HIGH"><b>FORENSICS ENGINE UNAVAILABLE</b>${esc(f.error)}</div>` : ""}
    ${flags ? `<div class="section-label">ANALYST PRIORITY FLAGS</div>${flags}` : ""}
    <img class="evidence-img" src="${c.image.outlined || c.image.preview}" alt="">
    ${(f.score_notes || []).map((n) => `<div class="note">${esc(n)}</div>`).join("")}`;
  $("#mods").innerHTML = `<div class="section-label" style="margin-top:0">TAMPER DETECTION RESULTS</div>` + f.cards.map(card).join("");
}
function card(m) {
  const bar = m.bar == null ? "" : `<div class="bar"><i class="fill-${m.status}" style="width:${Math.max(2, Math.round(m.bar * 100))}%"></i></div>`;
  const details = m.details.length ? `<div class="details">${m.details.map((d) => `<div><span>${esc(d.label)}</span><b>${esc(d.value)}</b></div>`).join("")}</div>` : "";
  const chart = m.chart ? renderChart(m.chart) : "";
  const visual = m.image ? `<img src="${m.image}" alt="">${chart}`
    : chart || `<div class="ph">${icon("image")}${esc(m.title.toUpperCase())} — NO VISUAL OUTPUT<br><span style="font-weight:400;letter-spacing:.02em">Nothing to localise for this result</span></div>`;
  const notes = m.notes.length ? `<details class="notes"><summary>${m.notes.length} analyst note${m.notes.length > 1 ? "s" : ""}</summary><ul>${m.notes.map((n) => `<li>${esc(n)}</li>`).join("")}</ul></details>` : "";
  const rel = m.reliability ? `<span class="rel ${m.reliability.level}" title="${esc(m.reliability.basis)}">${m.reliability.level} RELIABILITY</span>` : "";
  return `<div class="card mod">
    <div class="mod-head"><div class="ico">${icon(MOD_ICON[m.key] || "scan")}</div>
      <div><h4>${esc(m.title)}</h4><div class="st ${m.status}">${m.status}</div></div>
      <div class="metric"><b>${esc(m.metric)}</b><span>${esc(m.metric_label)}</span></div></div>
    ${bar}<p>${esc(m.summary)}</p>${details}
    <div class="visual">${visual}</div>
    <div class="foot"><span>${esc(m.module)}</span>${rel}${notes}</div></div>`;
}

/* ------------------------------------------------------------------ evidence charts (inline SVG) */
const CH = { w: 460, h: 170, l: 44, r: 12, t: 22, b: 30 };
function svgFrame(title, inner, w = CH.w, h = CH.h) {
  return `<svg class="chart" viewBox="0 0 ${w} ${h}" role="img" aria-label="${esc(title)}">
    <text x="${CH.l}" y="13" class="ct">${esc(title)}</text>${inner}</svg>`;
}
function axisLines(w, h) {
  return `<line x1="${CH.l}" y1="${h - CH.b}" x2="${w - CH.r}" y2="${h - CH.b}" class="ax"/>
          <line x1="${CH.l}" y1="${CH.t}" x2="${CH.l}" y2="${h - CH.b}" class="ax"/>`;
}
function ghostChart(ghost, valleys, own) {
  const { w, h, l, r, t, b } = CH, pw = w - l - r, ph = h - t - b;
  const qs = ghost.map((g) => g[0]), es = ghost.map((g) => g[1]);
  const q0 = Math.min(...qs), q1 = Math.max(...qs), e0 = Math.min(...es), e1 = Math.max(...es) || 1;
  const X = (q) => l + ((q - q0) / (q1 - q0 || 1)) * pw, Y = (e) => t + ph - ((e - e0) / (e1 - e0 || 1)) * ph;
  const path = ghost.map((g, i) => `${i ? "L" : "M"}${X(g[0]).toFixed(1)},${Y(g[1]).toFixed(1)}`).join("");
  const vmarks = valleys.filter((v) => v >= q0 && v <= q1).map((v) => {
    const g = ghost.reduce((a, c) => (Math.abs(c[0] - v) < Math.abs(a[0] - v) ? c : a));
    return `<circle cx="${X(g[0])}" cy="${Y(g[1])}" r="4.5" class="vm"/><text x="${X(g[0])}" y="${Y(g[1]) - 8}" class="vl">Q${v}</text>`;
  }).join("");
  const ticks = [q0, Math.round((q0 + q1) / 2), q1].map((q) => `<text x="${X(q)}" y="${h - b + 14}" class="tk" text-anchor="middle">Q${q}</text>`).join("");
  const ownMark = own != null && own >= q0 && own <= q1
    ? `<line x1="${X(own)}" y1="${t}" x2="${X(own)}" y2="${h - b}" class="th"/><text x="${X(own) - 4}" y="${t + 10}" class="tk" text-anchor="end">file Q${own}</text>` : "";
  return svgFrame("JPEG GHOST · error after re-saving at each quality", axisLines(w, h) + ticks + ownMark +
    `<text x="${l - 6}" y="${t + 8}" class="tk" text-anchor="end">high</text><text x="${l - 6}" y="${h - b}" class="tk" text-anchor="end">low</text>
     <path d="${path}" class="ln"/>${vmarks}`);
}
function histChart(hist) {
  const { w, h, l, r, t, b } = CH, pw = w - l - r, ph = h - t - b;
  // scale to the tallest bar outside zero: the zero bin is always far taller and would flatten the comb pattern
  const n = hist.counts.length, zi = -hist.x0, bw = pw / n;
  const mx = Math.max(1, ...hist.counts.filter((_, i) => i !== zi)) * 1.1;
  const bars = hist.counts.map((c, i) => {
    const bh = Math.min(1, c / mx) * ph;
    return `<rect x="${(l + i * bw + 0.5).toFixed(1)}" y="${(t + ph - bh).toFixed(1)}" width="${Math.max(0.8, bw - 1).toFixed(1)}" height="${bh.toFixed(1)}" class="hb"/>`;
  }).join("");
  const ticks = [hist.x0, 0, hist.x0 + n - 1].map((v) => `<text x="${l + (v - hist.x0 + 0.5) * bw}" y="${h - b + 14}" class="tk" text-anchor="middle">${v}</text>`).join("");
  return svgFrame(`DCT COEFFICIENT ${hist.coef} HISTOGRAM · 8×8 JPEG GRID`, axisLines(w, h) + ticks + bars);
}
function barsChart(bars) {
  const rowH = 30, w = CH.w, l = 150, r = 54, h = 26 + bars.length * rowH, pw = w - l - r;
  const rows = bars.map((bar, i) => {
    const y = 24 + i * rowH, v = Math.max(0, Math.min(1, bar.value)), fired = bar.value >= bar.threshold;
    return `<text x="${l - 8}" y="${y + 13}" class="bl" text-anchor="end">${esc(bar.label)}</text>
      <rect x="${l}" y="${y + 2}" width="${pw}" height="16" class="bt"/>
      <rect x="${l}" y="${y + 2}" width="${(v * pw).toFixed(1)}" height="16" class="${fired ? "bf" : "bc"}"/>
      <line x1="${l + bar.threshold * pw}" y1="${y - 1}" x2="${l + bar.threshold * pw}" y2="${y + 21}" class="th"/>
      <text x="${w - r + 6}" y="${y + 14}" class="bv">${Math.round(bar.value * 100)}%</text>`;
  }).join("");
  return svgFrame("AI-GENERATION SIGNALS · bar = probability, line = threshold", rows, w, h);
}
function renderChart(c) {
  if (c.kind === "jpeg") return `<div class="charts">${c.ghost && c.ghost.length ? ghostChart(c.ghost, c.valleys || [], c.own) : ""}${c.hist ? histChart(c.hist) : ""}</div>`;
  if (c.kind === "bars") return `<div class="charts">${barsChart(c.bars)}</div>`;
  return "";
}

function renderEvidence(c) {
  const g = c.geolocation;
  $("#ev-cands").innerHTML = `<h4>RANKED LOCATIONS · LOCATABILITY ${esc(g.locatability_text)}</h4>` + (g.candidates.length ? g.candidates.map((k) => `
    <div class="ev-cand"><h4><span class="chip">#${k.rank}</span>${esc(k.province || "Unknown province")} · ${esc(k.score_text)} · ±${esc(k.radius_text)}</h4>
      <ol>${k.evidence.map((e) => `<li>${esc(e)}</li>`).join("")}</ol>
      <div class="contrib">${k.contributions.map((x) => `<span>${esc(x.pipeline)} <b>${esc(x.value)}</b></span>`).join("")}</div></div>`).join("")
    : `<div class="empty-state">NO LOCATION CANDIDATES SURVIVED FUSION</div>`);
  if (g.candidates_no_ela && !g.no_ela_same) {
    $("#ev-cands").innerHTML += `<h4 style="margin-top:22px;color:var(--blue-2)">WITHOUT ELA GATING · ${g.ocr_text_regions_excluded} TEXT REGION(S) RESTORED</h4>` +
      g.candidates_no_ela.map((k) => `<div class="ev-cand"><h4><span class="chip">B${k.rank}</span>${esc(k.province || "Unknown province")} · ${esc(k.score_text)} · ±${esc(k.radius_text)}</h4>
      <ol>${k.evidence.map((e) => `<li>${esc(e)}</li>`).join("")}</ol></div>`).join("");
  }
  const names = { metadata: "PIPELINE 1 · METADATA", ocr: "PIPELINE 2 · OCR + GAZETTEER", visual: "PIPELINE 3 · SATELLITE + REGIONAL STYLE" };
  $("#ev-pipes").innerHTML = `<h4>PIPELINE STATUS</h4>` + Object.entries(g.pipelines).map(([k, p]) => `
    <div class="pipe"><span class="tag ${p.ran ? "on" : "off"}">${p.ran ? "RAN" : "SKIPPED"}</span>
      <div><div style="font-weight:700;font-size:11px;letter-spacing:.12em">${names[k] || k} · ${p.candidates} candidate${p.candidates === 1 ? "" : "s"}</div>
      <div class="txt">${esc(p.notes || "—")}</div></div></div>`).join("") +
    (g.ocr_regions_excluded ? `<div class="flag"><b>TAMPER-GATED OCR</b>Text inside suspected edited regions was excluded before OCR, so planted signage cannot mislead the location fix.</div>` : "");
}
function renderMeta(c) {
  const rows = c.forensics.metadata || [];
  $("#meta-table").innerHTML = rows.length ? rows.map((r) => `<tr><td>${esc(r.label)}</td><td>${esc(r.value)}</td></tr>`).join("") : `<tr><td>Metadata</td><td>none found</td></tr>`;
  $("#meta-img").src = c.image.preview;
  const im = c.image;
  $("#file-table").innerHTML = [["File", im.filename], ["Format", im.format], ["Dimensions", im.dimensions ? `${im.dimensions[0]} × ${im.dimensions[1]} px` : "—"],
    ["File size", im.filesize ? `${Math.round(im.filesize / 1024).toLocaleString()} KB` : "—"]].map(([k, v]) => `<tr><td>${k}</td><td>${esc(v)}</td></tr>`).join("");
}

/* ------------------------------------------------------------------ tactical map */
const TILES = {
  standard: ["https://tile.openstreetmap.org/{z}/{x}/{y}.png", '&copy; <a href="https://www.openstreetmap.org/copyright">OpenStreetMap</a> contributors', 19],
  // CARTO's dark basemap now needs an API key, so dark ops = the same OSM tiles darkened by a CSS filter
  dark: ["https://tile.openstreetmap.org/{z}/{x}/{y}.png", '&copy; <a href="https://www.openstreetmap.org/copyright">OpenStreetMap</a> contributors', 19, "dark-tiles"],
};
function setTiles(style) {
  if (!S.map) return;
  if (S.tiles) S.map.removeLayer(S.tiles);
  const [url, attr, maxZoom, className] = TILES[style] || TILES.standard;
  S.tiles = L.tileLayer(url, { attribution: attr, maxZoom, className: className || "" }).addTo(S.map);
  $("#map-style").value = style;
}
$("#map-style").onchange = (e) => { setTiles(e.target.value); api().save_settings({ map_style: e.target.value }); };
const PIN_COLOURS = { red: ["#f97316", "#64748b"], blue: ["#2563eb", "#1e3a8a"] };
const pinIcon = (label, sel, set = "red") => L.divIcon({ className: "", iconSize: [30, 40], iconAnchor: [15, 38],
  html: `<div class="pin"><svg viewBox="0 0 30 40"><path d="M15 39s13-12.5 13-23A13 13 0 0 0 2 16c0 10.5 13 23 13 23z" fill="${PIN_COLOURS[set][sel ? 0 : 1]}" stroke="#fff" stroke-width="2"/></svg><b>${label}</b></div>` });
const CIRCLE = {
  red: (sel) => ({ color: sel ? "#ef4444" : "#f59e0b", fillColor: sel ? "#ef4444" : "#f59e0b", fillOpacity: sel ? 0.22 : 0.08, weight: sel ? 2.5 : 1.5 }),
  blue: (sel) => ({ color: "#3b82f6", fillColor: "#3b82f6", fillOpacity: sel ? 0.2 : 0.06, weight: sel ? 2.5 : 1.5, dashArray: "6 5" }),
};

const kmBetween = (a, b) => {
  const r = Math.PI / 180, dl = (b.lat - a.lat) * r, dn = (b.lon - a.lon) * r;
  const h = Math.sin(dl / 2) ** 2 + Math.cos(a.lat * r) * Math.cos(b.lat * r) * Math.sin(dn / 2) ** 2;
  return 12742 * Math.asin(Math.sqrt(h));
};
// blue = predicted without ELA gating; only shown where it lands somewhere the red prediction doesn't
function blueOnly(g) {
  if (!g.candidates_no_ela || g.no_ela_same) return [];
  return g.candidates_no_ela.filter((b) => !g.candidates.some((r) => kmBetween(r, b) < 0.5));
}
function mapSets(c) {
  const g = c.geolocation;
  const sets = [{ set: "red", items: g.candidates }];
  const blue = blueOnly(g);
  if (blue.length) sets.push({ set: "blue", items: blue });
  return sets;
}
function candAt(sel) {
  const s = mapSets(S.case).find((x) => x.set === sel.set);
  return s && s.items[sel.i];
}
const pinLabel = (set, rank) => (set === "blue" ? "B" + rank : String(rank));

function renderMap(c) {
  if (!S.map) {
    S.map = L.map("map", { zoomControl: true, attributionControl: true, worldCopyJump: true }).setView([30.2, 69.3], 5);
    S.map.zoomControl.setPosition("bottomright");
  }
  setTiles(S.settings.map_style || "standard");
  Object.values(S.layers).forEach((l) => S.map.removeLayer(l));
  S.layers = {};
  if (S.landmarkLayer) { S.map.removeLayer(S.landmarkLayer); S.landmarkLayer = null; }
  S.areaBounds = null;
  const g = c.geolocation, sets = mapSets(c);
  S.areaBounds = g.area && g.area.lat != null ? L.latLng(g.area.lat, g.area.lon).toBounds(2000 * g.area.radius_km) : null;
  $(".no-lock")?.remove();
  renderLegend(c);
  if (!sets.some((s) => s.items.length)) {
    const where = g.area ? ` inside ${esc(g.area_text)}` : " inside Pakistan";
    $(".map-shell").insertAdjacentHTML("beforeend", `<div class="no-lock"><div>NO LOCATION LOCK<small>No pipeline produced a candidate${where}.</small></div></div>`);
    S.areaBounds ? S.map.fitBounds(S.areaBounds) : S.map.fitBounds([[23.5, 60.5], [37.0, 77.5]]);
    $("#cand-strip").innerHTML = ""; $("#loc-chip").innerHTML = "";
    $("#intel").innerHTML = `<h5>LOCATION INTEL<small>NO CANDIDATE SELECTED</small></h5><div class="body"><div class="empty-state">AWAITING LOCATION FIX</div></div>`;
    return;
  }
  sets.forEach(({ set, items }) => items.forEach((k, i) => {
    const sel = { set, i };
    const marker = L.marker([k.lat, k.lon], { icon: pinIcon(pinLabel(set, k.rank), false, set) }).on("click", () => focusCandidate(sel));
    S.layers[set[0] + "m" + i] = marker.addTo(S.map);
  }));
  $("#cand-strip").innerHTML = sets.map(({ set, items }) => items.map((k, i) => `<div class="cand ${set === "blue" ? "blue" : ""}" data-set="${set}" data-i="${i}">
    <div class="r">${set === "blue" ? "NO-ELA " : ""}#${k.rank} · ±${esc(k.radius_text)}</div>
    <div class="s">${esc(k.score_text)}</div><div class="p">${esc(k.province || "Unknown province")}</div></div>`).join("")).join("");
  $$("#cand-strip .cand").forEach((el) => (el.onclick = () => focusCandidate({ set: el.dataset.set, i: +el.dataset.i })));
  focusCandidate(g.candidates.length ? { set: "red", i: 0 } : { set: "blue", i: 0 }, false);
}
function zoomToExact() {
  const k = S.case && candAt(S.selected);
  if (k) S.map.flyTo([k.lat, k.lon], 18, { duration: 0.8 });
}
$("#btn-zoom-exact").onclick = zoomToExact;
function renderLegend(c) {
  const g = c.geolocation, el = $("#map-legend");
  const blue = blueOnly(g).length;
  const rows = [`<div class="row"><i class="red"></i>Predicted location (OCR gated by ELA tamper mask)</div>`];
  if (blue) rows.push(`<label class="row"><input type="checkbox" id="show-blue" ${S.showBlue === false ? "" : "checked"}><i class="blue"></i>Without ELA · ${g.ocr_text_regions_excluded} sign text region(s) restored · ${blue} different location(s)</label>`);
  else if (g.ocr_text_regions_excluded) rows.push(`<div class="row"><i class="blue"></i>Without ELA: same locations (the ${g.ocr_text_regions_excluded} masked text region(s) didn't change the fix)</div>`);
  if (g.area) rows.push(`<div class="row"><i class="purple"></i>Search area: ${esc(g.area_text)}${g.dropped_outside_area ? ` · ${g.dropped_outside_area} candidate(s) outside it dropped` : ""}</div>`);
  el.innerHTML = rows.join("");
  el.classList.toggle("show", rows.length > 1);
  const box = $("#show-blue");
  if (box) box.onchange = () => { S.showBlue = box.checked; toggleBlue(box.checked); };
  if (S.showBlue === false) setTimeout(() => toggleBlue(false), 0);
}
function toggleBlue(show) {
  Object.entries(S.layers).forEach(([k, l]) => { if (k[0] === "b") show ? l.addTo(S.map) : S.map.removeLayer(l); });
  $$("#cand-strip .cand.blue").forEach((el) => (el.style.display = show ? "" : "none"));
}
function focusCandidate(sel, animate = true) {
  const c = S.case; if (!c) return;
  const k = candAt(sel); if (!k) return;
  S.selected = sel;
  mapSets(c).forEach(({ set, items }) => items.forEach((it, j) => {
    const on = set === sel.set && j === sel.i;
    S.layers[set[0] + "m" + j].setIcon(pinIcon(pinLabel(set, it.rank), on, set));
    S.layers[set[0] + "m" + j].setZIndexOffset(on ? 1000 : 0);
  }));
  $$("#cand-strip .cand").forEach((el) => el.classList.toggle("sel", el.dataset.set === sel.set && +el.dataset.i === sel.i));
  $("#loc-chip").innerHTML = `<span>LAT <b>${k.lat.toFixed(6)}</b></span><span>LON <b>${k.lon.toFixed(6)}</b></span><span>CONFIDENCE <b>${esc(k.score_text)}</b></span><span>RADIUS <b>±${esc(k.radius_text)}</b></span>`;
  // zoom to the pin itself (at most ~1.5 km across); ZOOM TO EXACT LOCATION goes to street level
  const bounds = L.latLng(k.lat, k.lon).toBounds(2000 * Math.min(Math.max(k.radius_km, 0.12), 1.5)).pad(0.35);
  const opts = { paddingTopLeft: [20, 60], paddingBottomRight: [400, 90], maxZoom: 17 };
  animate ? S.map.flyToBounds(bounds, { ...opts, duration: 0.9 }) : S.map.fitBounds(bounds, opts);
  renderIntel(k, sel.set);
}
async function renderIntel(k, set = "red") {
  const key = `${k.lat.toFixed(5)},${k.lon.toFixed(5)}`;
  const tag = set === "blue" ? "NO-ELA CANDIDATE" : "CANDIDATE";
  const head = `<h5>LOCATION INTEL<small>${tag} #${k.rank} · ${esc(k.score_text)} CONFIDENCE · ±${esc(k.radius_text)}</small></h5>`;
  if (!S.intel[key]) {
    $("#intel").innerHTML = head + `<div class="body"><span class="spinner"></span><span style="color:var(--text-2);font-size:12px">Querying address and landmarks…</span></div>`;
    const res = await api().location_intel(k.lat, k.lon, k.radius_km);
    S.intel[key] = res;
    if (candAt(S.selected) !== k) return;
  }
  const it = S.intel[key];
  const f = (label, v) => `<div class="field"><span>${label}</span><b>${esc(v || "—")}</b></div>`;
  const major = it.landmarks.filter((x) => x.major).length;
  const lms = it.landmarks.map((x, j) => `<div class="lm ${x.major ? "major" : ""}" data-j="${j}"><span class="n">${esc(x.name)}</span>
    <span class="k">${esc(x.kind)}</span><span class="d">${esc(x.distance_text)}</span></div>`).join("") || `<div class="note">No named landmarks found in this area.</div>`;
  const roads = (it.roads || []).map((r) => `<div class="lm"><span class="n">${esc(r.name)}</span><span class="k">${esc(r.kind)}</span><span class="d">${esc(r.distance_text)}</span></div>`).join("");
  $("#intel").innerHTML = head + `<div class="body">
      <div class="field-grid">${f("Street", it.street)}${f("Area", it.area)}${f("City", it.city)}${f("District", it.district)}${f("Province", it.province || k.province)}${f("Zone", it.zone)}</div>
      ${f("Postcode", it.postcode)}
      <div class="section-label" style="margin-top:8px">NEARBY LANDMARKS · ${it.landmarks.length} (${major} MAJOR) WITHIN ${esc(it.search_radius_text)}</div>
      ${lms}
      ${roads ? `<div class="section-label">ROADS IN AREA</div>${roads}` : ""}
      <div class="note">Source: ${esc(it.source)}${it.clamped ? ` · search limited to ${esc(it.search_radius_text)} of the ±${esc(k.radius_text)} area` : ""}${(it.errors || []).length ? " · " + esc(it.errors.join("; ")) : ""}</div>
    </div>
    <div class="foot"><textarea id="analyst-notes" placeholder="Analyst notes (saved with the case file)">${esc(S.case.analyst_notes || "")}</textarea>
      <button class="btn go" id="btn-save-case">${icon("save")}SAVE CASE FILE</button></div>`;
  $$("#intel .lm[data-j]").forEach((el) => (el.onclick = () => {
    const x = it.landmarks[+el.dataset.j]; S.map.flyTo([x.lat, x.lon], Math.max(S.map.getZoom(), 17), { duration: 0.6 });
  }));
  $("#btn-save-case").onclick = saveCase;
  drawLandmarks(it);
}
function drawLandmarks(it) {
  if (S.landmarkLayer) S.map.removeLayer(S.landmarkLayer);
  S.landmarkLayer = L.layerGroup(it.landmarks.filter((x) => x.major).map((x) =>
    L.marker([x.lat, x.lon], { icon: L.divIcon({ className: "", html: '<div class="lm-dot"></div>', iconSize: [10, 10] }) })
      .bindTooltip(`${esc(x.name)} · ${esc(x.kind)}`, { className: "lm-tip", direction: "top" }))).addTo(S.map);
}
async function saveCase() {
  const r = await api().save_case(S.intel, $("#analyst-notes")?.value || "");
  if (r.error) toast(r.error, true); else { S.case.analyst_notes = $("#analyst-notes")?.value || ""; toast("CASE FILE SAVED · " + S.case.case_id); }
}

/* ------------------------------------------------------------------ case files */
async function loadCases() {
  const list = await api().list_cases();
  $("#cases-banner").innerHTML = `ARCHIVE ONLINE <span class="sep">·</span> ${list.length} CASE FILE${list.length === 1 ? "" : "S"}`;
  $("#cases-list").innerHTML = list.length ? list.map((c) => `<div class="card case-row">
      <div class="ico ${c.threat_count ? "red" : "teal"}" style="width:44px;height:44px;border-radius:9px;display:grid;place-items:center;border:1px solid">${icon(c.threat_count ? "alert" : "shield")}</div>
      <div><div class="id">${esc(c.case_id)}</div><div class="meta">${esc(c.filename)} · ${esc(fmtTime(c.created))}</div></div>
      <div><div class="lbl">TOP LOCATION</div><div>${c.top_location ? `${esc(c.top_location.province || "Unknown")} · ${c.top_location.lat.toFixed(4)}, ${c.top_location.lon.toFixed(4)}` : "no fix"}</div></div>
      <div><div class="lbl">MANIPULATION</div><div class="big">${esc(c.score_text || "—")}</div></div>
      <div><div class="lbl">THREATS</div><div class="big ${c.threat_count ? "ANOMALY" : "CLEAN"}">${c.threat_count}</div></div>
      <div class="btn-row"><button class="btn primary small" data-open="${esc(c.case_id)}">OPEN</button><button class="btn danger small" data-del="${esc(c.case_id)}">${icon("trash")}</button></div>
    </div>`).join("") : `<div class="empty-state">NO ARCHIVED CASES · RUN AN ANALYSIS AND SAVE IT FROM THE GEOLOCATION TAB</div>`;
  $$("[data-open]").forEach((b) => (b.onclick = async () => openCase(await api().open_case(b.dataset.open))));
  $$("[data-del]").forEach((b) => (b.onclick = async () => {
    if (!confirm(`Delete case ${b.dataset.del}? This cannot be undone.`)) return;
    await api().delete_case(b.dataset.del); toast("CASE DELETED"); loadCases();
  }));
}

/* ------------------------------------------------------------------ boot */
/* ------------------------------------------------------------------ search area */
async function loadAreas() {
  try { S.areas = await api().get_search_areas(); } catch (e) { S.areas = {}; }
  $("#area-province").innerHTML = `<option value="">ALL PAKISTAN</option>` +
    Object.keys(S.areas).map((p) => `<option value="${esc(p)}">${esc(p.toUpperCase())}</option>`).join("");
}
$("#area-province").onchange = () => {
  const cities = S.areas[$("#area-province").value] || [];
  $("#area-city").innerHTML = `<option value="">ANY CITY</option>` + cities.map((c) => `<option value="${esc(c)}">${esc(c)}</option>`).join("");
  $("#area-city").disabled = !cities.length;
  $("#area-radius").disabled = true;
};
$("#area-city").onchange = () => { $("#area-radius").disabled = !$("#area-city").value; };
function currentArea() {
  const province = $("#area-province").value, city = $("#area-city").value;
  if (!province && !city) return null;
  return { province: province || null, city: city || null, radius_km: parseFloat($("#area-radius").value) || 25 };
}

function boot() { paintIcons(); loadHome(); loadAreas(); }
if (window.pywebview && window.pywebview.api) boot();
else window.addEventListener("pywebviewready", boot);
