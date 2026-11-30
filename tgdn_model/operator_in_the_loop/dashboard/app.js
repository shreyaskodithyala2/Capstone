// Operator console: replays a recorded operator-in-the-loop deployment (export_dashboard.py).
"use strict";
const $ = (s) => document.querySelector(s);
const DAY = 86400;
const st = { meta: null, run: null, runs: {}, cmds: null, events: [], tele: {}, loading: {},
  t: 0, playing: false, speed: 86400, win: 172800, last: 0, shown: new Set(), lastPeriod: -1,
  manual: {} };
const VERD = {
  anomaly: ["●", "Confirmed anomaly"], rare_event: ["◆", "Confirmed rare event"],
  false_alarm: ["✕", "False alarm"], commanded: ["⚙", "Explained by telecommand"],
  comm_gap: ["⌁", "Telemetry gap"], pending: ["…", "Under review"] };
const DET = { A: "Telemanom", B: "Forecast z", C: "Silence", STD: "Range", drift: "Drift" };
const REVIEW_S = 1800;   // simulated time an operator takes to review an alarm

const css = (v) => getComputedStyle(document.documentElement).getPropertyValue(v).trim();
const fmtT = (t, sec = false) => new Date(t * 1000).toISOString().slice(0, sec ? 19 : 16).replace("T", " ");
const fmtD = (t) => new Date(t * 1000).toISOString().slice(0, 10);
const nv = (x) => (x === null || x === undefined || x === "" || x === "nan") ? NaN : +x;
const num = (x, d = 3) => (x === null || x === undefined || x === "" || isNaN(+x)) ? "–" : (+x).toFixed(d);
const esc = (s) => String(s).replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]));
async function J(p) { const r = await fetch(p); if (!r.ok) throw new Error(p + " " + r.status); return r.json(); }

// ------------------------------------------------------------------ loading
async function init() {
  st.meta = await J("data/meta.json");
  st.cmds = await J("data/commands.json");
  st.events = await J("data/events.json");
  const sel = $("#runSel");
  const order = st.meta.runs.slice().sort((a, b) => (a.name === "frozen") - (b.name === "frozen"));
  for (const r of order) {
    const o = document.createElement("option");
    o.value = r.name;
    o.textContent = (r.name === "frozen" ? "frozen model (no updates)" : r.name.replace(/__/g, " · ")) + (r.done ? "" : " (in progress)");
    sel.appendChild(o);
  }
  try { const v = localStorage.getItem("run"); if (v && order.some((r) => r.name === v)) sel.value = v; } catch (e) {}
  sel.onchange = () => { try { localStorage.setItem("run", sel.value); } catch (e) {} loadRun(sel.value); };
  st.runs.frozen = await J("data/runs/frozen.json");
  buildStrips();
  await loadRun(sel.value);
  st.t = st.meta.start + 2 * DAY;
  const h = location.hash.match(/t=(\d{4}-\d{2}-\d{2})/);        // e.g. #t=2010-06-01 opens at that date
  bind();
  if (h) seek(Date.parse(h[1] + "T00:00:00Z") / 1000);
  renderResults();
  requestAnimationFrame(loop);
}

async function loadRun(name) {
  if (!st.runs[name]) st.runs[name] = await J(`data/runs/${name}.json`);
  st.run = st.runs[name];
  // each labelled event: caught by this run? (any alarm overlapping it in time, as ESA's event-wise score)
  const al = st.run.alarms;
  for (const e of st.events) e.caught = al.some((a) => a.t <= e.te && a.te >= e.t);
  st.shown.clear();
  st.lastPeriod = -1;
  $("#lgOn").textContent = st.run.frozen ? "updated model (select a run)" : "updated model (" + st.run.name.replace(/__/g, " · ") + ")";
  drawTimeline();
  renderUpdates(true);
  drawF05();
}

function teleMonth(t) { return new Date(t * 1000).toISOString().slice(0, 7); }
function needTele(t0, t1) {
  const out = [];
  for (let t = t0; t <= t1 + 31 * DAY; t += 27 * DAY) {
    const m = teleMonth(Math.min(t, t1));
    if (!out.includes(m)) out.push(m);
    if (t > t1) break;
  }
  for (const m of out) {
    if (st.tele[m] || st.loading[m] || !st.meta.months.includes(m)) continue;
    st.loading[m] = true;
    J(`data/telemetry/${m}.json`).then((d) => { st.tele[m] = d; st.loading[m] = false; st.dirty = true; })
      .catch(() => { st.loading[m] = false; });
  }
  return out;
}

// ------------------------------------------------------------------ controls
function bind() {
  $("#playBtn").onclick = togglePlay;
  document.querySelectorAll(".speeds button").forEach((b) => b.onclick = () => {
    document.querySelectorAll(".speeds button").forEach((x) => x.classList.remove("on"));
    b.classList.add("on"); st.speed = +b.dataset.speed; });
  $("#winSel").onchange = (e) => { st.win = +e.target.value; st.dirty = true; };
  $("#gtChk").onchange = () => { st.dirty = true; };
  $("#nextAlarm").onclick = () => { const a = st.run.alarms.find((x) => x.t > st.t + 60); if (a) seek(a.t + Math.min(3600, (a.te - a.t) / 2 + 600)); };
  $("#nextUpd").onclick = () => { const p = st.meta.periods.find((x) => x > st.t + 60); if (p) seek(p + 1); };
  $("#themeBtn").onclick = () => {
    const r = document.documentElement;
    r.dataset.theme = r.dataset.theme === "dark" ? "light" : "dark";
    try { localStorage.setItem("theme", r.dataset.theme); } catch (e) {}
    st.dirty = true; drawTimeline(); drawF05(); renderResults();
  };
  try { const th = localStorage.getItem("theme"); if (th) document.documentElement.dataset.theme = th; } catch (e) {}
  document.querySelectorAll(".tab").forEach((b) => b.onclick = () => {
    document.querySelectorAll(".tab").forEach((x) => x.classList.toggle("on", x === b));
    $("#console").hidden = b.dataset.tab !== "console";
    $("#results").hidden = b.dataset.tab !== "results";
    if (b.dataset.tab === "results") renderResults(); else { st.dirty = true; drawTimeline(); drawF05(); }
  });
  const tl = $("#timeline");
  let drag = false;
  const at = (ev) => { const r = tl.getBoundingClientRect(); const f = (ev.clientX - r.left) / r.width;
    seek(st.meta.start + Math.max(0, Math.min(1, f)) * (st.meta.end - st.meta.start)); };
  tl.onmousedown = (ev) => { drag = true; at(ev); };
  window.addEventListener("mousemove", (ev) => { if (drag) at(ev); });
  window.addEventListener("mouseup", () => drag = false);
  window.addEventListener("keydown", (ev) => {
    if (ev.target.tagName === "SELECT") return;
    if (ev.code === "Space") { ev.preventDefault(); togglePlay(); }
    if (ev.key === "n") $("#nextAlarm").click();
    if (ev.key === "r") $("#nextUpd").click();
  });
  window.addEventListener("resize", () => { st.dirty = true; drawTimeline(); drawF05(); });
}
function togglePlay() { st.playing = !st.playing; $("#playBtn").textContent = st.playing ? "❚❚ Pause" : "▶ Play"; }
function seek(t) {
  const prev = st.t;
  st.t = Math.max(st.meta.start, Math.min(st.meta.end, t));
  if (Math.abs(st.t - prev) > 3 * DAY) { st.shown = new Set(st.run.alarms.filter((a) => a.t <= st.t).map((a) => a.t)); }
  st.lastPeriod = periodIdx(st.t);
  st.dirty = true; renderUpdates(true);
}
function periodIdx(t) { let k = -1; for (let i = 0; i < st.meta.periods.length; i++) if (st.meta.periods[i] <= t) k = i; return k; }

// ------------------------------------------------------------------ main loop
function loop(ts) {
  const dt = st.last ? Math.min(0.1, (ts - st.last) / 1000) : 0;
  st.last = ts;
  if (st.playing) {
    st.t += dt * st.speed;
    if (st.t >= st.meta.end) { st.t = st.meta.end; togglePlay(); }
    st.dirty = true;
    const k = periodIdx(st.t);
    if (k !== st.lastPeriod) { if (st.lastPeriod >= 0 && k > st.lastPeriod) retrainToast(k); st.lastPeriod = k; renderUpdates(); }
  }
  if (st.dirty) {
    st.dirty = false;
    $("#clock").textContent = fmtT(st.t, true);
    drawStrips(); renderQueue(); renderKPIs(); renderTCs(); drawTimelineCursor(); drawF05(true); modelChip();
  }
  requestAnimationFrame(loop);
}

// ------------------------------------------------------------------ telemetry strips
function buildStrips() {
  const box = $("#strips");
  box.innerHTML = "";
  st.meta.channels.forEach((c, i) => {
    const d = document.createElement("div");
    d.className = "strip";
    d.innerHTML = `<canvas></canvas><span class="chn">${esc(c)}</span>`;
    box.appendChild(d);
  });
  const ax = document.createElement("div");
  ax.className = "strip axis";
  ax.innerHTML = "<canvas></canvas>";
  box.appendChild(ax);
}
function sizeCanvas(cv) {
  const r = cv.getBoundingClientRect(), dpr = window.devicePixelRatio || 1;
  if (cv.width !== Math.round(r.width * dpr) || cv.height !== Math.round(r.height * dpr)) {
    cv.width = Math.round(r.width * dpr); cv.height = Math.round(r.height * dpr);
  }
  const g = cv.getContext("2d"); g.setTransform(dpr, 0, 0, dpr, 0, 0);
  return [g, r.width, r.height];
}
function verdictAt(a) {
  if (st.manual[a.t]) return st.manual[a.t];
  return st.t < a.te + REVIEW_S ? "pending" : a.v;
}
function drawStrips() {
  const t1 = st.t, t0 = t1 - st.win;
  const months = needTele(t0, t1);
  const cvs = document.querySelectorAll("#strips canvas");
  const cols = ["--s1", "--s2", "--s3", "--s4", "--s5", "--s6"].map(css);
  const crit = css("--critical"), warn = css("--warning"), mut = css("--muted"), gt = css("--gt"), grid = css("--grid");
  const al = st.run.alarms.filter((a) => a.te >= t0 && a.t <= t1);
  const fires = st.cmds.fires.filter((f) => f[0] >= t0 && f[0] <= t1);
  const evs = $("#gtChk").checked ? st.events.filter((e) => e.te >= t0 && e.t <= t1) : [];
  st.meta.channels.forEach((ch, i) => {
    const [g, W, H] = sizeCanvas(cvs[i]);
    g.clearRect(0, 0, W, H);
    const X = (t) => (t - t0) / (t1 - t0) * W;
    // gather buckets
    const pts = [];
    let lo = Infinity, hi = -Infinity;
    for (const m of months) {
      const d = st.tele[m]; if (!d) continue;
      const a = Math.max(0, Math.floor((t0 - d.t0) / d.step)), b = Math.min(d.n, Math.ceil((t1 - d.t0) / d.step) + 1);
      for (let k = a; k < b; k++) {
        const mn = d.min[i][k], mx = d.max[i][k], t = d.t0 + k * d.step;
        pts.push([t, mn, mx]);
        if (mn !== null) { lo = Math.min(lo, mn); hi = Math.max(hi, mx); }
      }
    }
    if (!isFinite(lo)) { lo = 0; hi = 1; }
    const pad = (hi - lo) * 0.12 || 0.01;
    const Y = (v) => H - 6 - (v - (lo - pad)) / ((hi + pad) - (lo - pad)) * (H - 12);
    // ESA labels (ground truth), bottom bar
    for (const e of evs) if (e.ch.includes(ch)) {
      g.fillStyle = gt; g.fillRect(X(e.t), H - 4, Math.max(2, X(e.te) - X(e.t)), 4);
    }
    // alarms on this channel
    for (const a of al) {
      const v = verdictAt(a);
      const c = v === "pending" ? warn : (v === "anomaly" || v === "rare_event") ? crit : mut;
      for (const s of a.spans) if (st.meta.channels[s[0]] === ch) {
        const x0 = X(s[1]), x1 = X(Math.min(s[2], t1));
        if (x1 < 0 || x0 > W) continue;
        g.globalAlpha = 0.22; g.fillStyle = c; g.fillRect(x0, 0, Math.max(2, x1 - x0), H);
        g.globalAlpha = 1; g.fillRect(x0, 0, Math.max(2, x1 - x0), 2);
      }
    }
    // telecommands
    g.strokeStyle = mut; g.lineWidth = 1;
    for (const f of fires) { g.setLineDash(f[2] >= 3 ? [] : [3, 3]); g.beginPath(); g.moveTo(X(f[0]) + .5, 0); g.lineTo(X(f[0]) + .5, H); g.stroke(); }
    g.setLineDash([]);
    // min-max band + mid line, broken at gaps
    g.fillStyle = cols[i]; g.strokeStyle = cols[i];
    g.globalAlpha = 0.25;
    let run = [];
    const flush = () => {
      if (run.length > 1) {
        g.beginPath();
        run.forEach((p, j) => j ? g.lineTo(X(p[0]), Y(p[2])) : g.moveTo(X(p[0]), Y(p[2])));
        for (let j = run.length - 1; j >= 0; j--) g.lineTo(X(run[j][0]), Y(run[j][1]));
        g.closePath(); g.fill();
      }
      run = [];
    };
    for (const p of pts) { if (p[1] === null) flush(); else run.push(p); }
    flush();
    g.globalAlpha = 1; g.lineWidth = 1.5; g.beginPath();
    let pen = false;
    for (const p of pts) {
      if (p[1] === null) { pen = false; continue; }
      const y = Y((p[1] + p[2]) / 2);
      if (pen) g.lineTo(X(p[0]), y); else { g.moveTo(X(p[0]), y); pen = true; }
    }
    g.stroke();
    // range labels
    g.fillStyle = mut; g.font = "10px system-ui"; g.textAlign = "right";
    g.fillText(num(hi, 3), W - 4, 11); g.fillText(num(lo, 3), W - 4, H - 7);
    // "now" edge
    g.fillStyle = grid; g.fillRect(W - 1, 0, 1, H);
  });
  // time axis
  const [g, W, H] = sizeCanvas(cvs[cvs.length - 1]);
  g.clearRect(0, 0, W, H); g.fillStyle = css("--muted"); g.font = "10px system-ui"; g.textAlign = "center";
  const span = st.win, step = span <= 6 * 3600 ? 3600 : span <= 2 * DAY ? 6 * 3600 : span <= 7 * DAY ? DAY : 5 * DAY;
  for (let t = Math.ceil(t0 / step) * step; t <= t1; t += step) {
    const x = (t - t0) / (t1 - t0) * W;
    g.fillText(step < DAY ? fmtT(t).slice(5) : fmtD(t).slice(5), x, 12);
  }
}

// ------------------------------------------------------------------ side panels
function renderQueue() {
  const al = st.run.alarms.filter((a) => a.t <= st.t);
  $("#queueCount").textContent = `${al.length} raised`;
  const show = al.slice(-40).reverse();
  const html = show.map((a) => {
    const v = verdictAt(a), [ic, lab] = VERD[v];
    const isNew = !st.shown.has(a.t);
    const evtxt = (v === "anomaly" || v === "rare_event") && a.ev.length ? ` · matches ${a.ev.map(esc).join(", ")}` : "";
    const cmd = a.cmd ? ` · ${Math.round(a.since_cmd / 60)} min after a telecommand` : "";
    const ops = v === "pending" ? `<div class="op"><button data-t="${a.t}" data-v="anomaly">Confirm</button><button data-t="${a.t}" data-v="false_alarm">False alarm</button></div>` : "";
    return `<div class="al v-${v}${isNew ? " new" : ""}"><div class="top"><span class="when tnum">${fmtT(a.t)}</span>
      <span class="badge">${ic} ${lab}</span></div>
      <div class="meta">${a.ch.map(esc).join(", ")} · ${a.min < 120 ? a.min.toFixed(0) + " min" : (a.min / 60).toFixed(1) + " h"} ·
      ${a.det.map((d) => DET[d] || d).join(" + ")}${cmd}${evtxt}</div>${ops}</div>`;
  }).join("");
  const q = $("#queue");
  if (q._html !== html) { q.innerHTML = html; q._html = html; }
  show.forEach((a) => st.shown.add(a.t));
  q.querySelectorAll(".op button").forEach((b) => b.onclick = () => { st.manual[+b.dataset.t] = b.dataset.v; st.dirty = true; });
}
function lastPeriodRow(t) {
  const rows = st.run.periods.length ? st.run.periods : [];
  let r = null;
  for (const p of rows) if (Date.parse(p.end + "T23:59:59Z") / 1000 <= t) r = p;
  return r;
}
function renderKPIs() {
  const done = st.run.alarms.filter((a) => a.te + REVIEW_S <= st.t);
  const conf = done.filter((a) => a.v === "anomaly" || a.v === "rare_event").length;
  const fa = done.filter((a) => a.v === "false_alarm").length;
  const cmd = done.filter((a) => a.v === "commanded").length;
  const evs = st.events.filter((e) => e.cat !== "Communication Gap" && e.te <= st.t);
  const caught = evs.filter((e) => e.caught).length;
  const pr = lastPeriodRow(st.t);
  const on = st.run.frozen ? "cum_F05_frozen" : "cum_F05";
  const k = (lab, v, d) => `<div class="kpi"><div class="k">${lab}</div><div class="v tnum">${v}</div><div class="d">${d}</div></div>`;
  const html = [
    k("Alarms reviewed", done.length, `${conf} confirmed · ${fa} false`),
    k("Explained by TC", cmd, "commanded changes"),
    k("Events caught", `${caught}/${evs.length}`, "anomalies + rare events so far"),
    k("F0.5 to date", pr ? num(pr[on]) : "–", pr ? `frozen ${num(pr.cum_F05_frozen)} · to ${pr.end}` : "after the first month"),
    k("Precision", pr ? num(pr[st.run.frozen ? "cum_precision_frozen" : "cum_precision"]) : "–", "event-wise, ESA"),
    k("Recall", pr ? num(pr[st.run.frozen ? "cum_recall_frozen" : "cum_recall"]) : "–", "event-wise, ESA"),
  ].join("");
  const box = $("#kpis");
  if (box._html !== html) { box.innerHTML = html; box._html = html; }
}
function modelChip() {
  let v = "v0";
  for (const u of st.run.updates) if (Date.parse(u.at + "Z") / 1000 <= st.t) v = u.version;
  const c = $("#modelChip");
  const txt = st.run.frozen ? "model v0 (frozen)" : `model ${v}`;
  if (c.textContent !== txt) { c.textContent = txt; c.classList.remove("flash"); void c.offsetWidth; c.classList.add("flash"); }
}
function renderUpdates(force) {
  const box = $("#updList");
  if (st.run.frozen) { box.innerHTML = `<div class="muted">The frozen model is never retrained.</div>`; return; }
  const html = st.run.updates.slice().reverse().map((u) => {
    const t = Date.parse(u.at + "Z") / 1000, fut = t > st.t, ok = u.accepted === "True";
    return `<div class="upd${fut ? " future" : ""}"><span class="tnum">${u.at.slice(0, 10)}</span>
      <span class="${ok ? "ok" : "no"}">${ok ? "✓ " + u.version : "kept " + u.version}</span>
      <span class="muted tnum">held-out loss ${num(u.val_recent_before, 5)} → ${num(u.val_recent_after, 5)}${ok ? "" : " (no gain: update rejected)"}</span></div>`;
  }).join("");
  if (force || box._html !== html) { box.innerHTML = html || `<div class="muted">No updates yet.</div>`; box._html = html; }
}
function renderTCs() {
  const f = st.cmds.fires.filter((x) => x[0] <= st.t).slice(-30).reverse();
  const html = f.map((x) => `<div class="tc"><span class="tnum">${fmtT(x[0])}</span><span class="${x[2] >= 3 ? "p3" : ""}">${esc(st.cmds.names[x[1]])}</span><span class="muted">P${x[2]}</span></div>`).join("");
  const box = $("#tcList");
  if (box._html !== html) { box.innerHTML = html || `<div class="muted">No commands yet.</div>`; box._html = html; }
}
function retrainToast(k) {
  if (st.run.frozen) return;
  const end = st.meta.periods[k];
  const u = st.run.updates.find((x) => Math.abs(Date.parse(x.at + "Z") / 1000 - end) < 2 * DAY);
  const p = st.run.periods.find((x) => Math.abs(Date.parse(x.end + "T23:59:59Z") / 1000 - end) < 2 * DAY);
  if (!u) return;
  const ok = u.accepted === "True";
  const fb = p ? `${+p.anomaly + +p.rare_event} confirmed, ${p.false_alarm} false alarm(s), ${p.commanded} explained by telecommand` : "";
  const el = $("#toast");
  el.innerHTML = `<b>End of period, ${u.at.slice(0, 10)}: retraining</b> on everything seen so far (operator feedback: ${fb}).<br>
    ${ok ? `Held-out loss ${num(u.val_recent_before, 5)} → ${num(u.val_recent_after, 5)}: <b>${u.version} deployed.</b>`
          : `No gain on held-out data: current model kept.`}`;
  el.hidden = false;
  clearTimeout(st.toastT);
  st.toastT = setTimeout(() => el.hidden = true, Math.max(2500, Math.min(6000, 4e8 / st.speed)));
}

// ------------------------------------------------------------------ timeline
function drawTimeline() {
  const cv = $("#timeline"); const [g, W, H] = sizeCanvas(cv);
  const a = st.meta.start, b = st.meta.end, X = (t) => (t - a) / (b - a) * W;
  g.clearRect(0, 0, W, H);
  g.fillStyle = css("--grid"); g.fillRect(0, 26, W, 1);
  g.fillStyle = css("--muted"); g.font = "10px system-ui"; g.textAlign = "left";
  for (let y = 2007; y <= 2014; y++) { const t = Date.UTC(y, 0, 1) / 1000; if (t < a || t > b) continue;
    g.fillRect(X(t), 18, 1, 16); g.fillText(String(y), X(t) + 3, 12); }
  const crit = css("--critical"), mut = css("--muted"), good = css("--good"), warn = css("--serious");
  for (const al of st.run.alarms) {
    g.fillStyle = al.v === "anomaly" ? crit : al.v === "rare_event" ? warn : mut;
    g.fillRect(X(al.t), al.v === "anomaly" || al.v === "rare_event" ? 28 : 36, 2, 8);
  }
  for (const u of st.run.updates) {
    const x = X(Date.parse(u.at + "Z") / 1000);
    g.fillStyle = u.accepted === "True" ? good : mut;
    g.beginPath(); g.moveTo(x, 46); g.lineTo(x - 3, 52); g.lineTo(x + 3, 52); g.closePath(); g.fill();
  }
  st.tlImg = g.getImageData(0, 0, cv.width, cv.height);
}
function drawTimelineCursor() {
  const cv = $("#timeline"); if (!st.tlImg) return;
  const g = cv.getContext("2d"); g.putImageData(st.tlImg, 0, 0);
  const dpr = window.devicePixelRatio || 1, W = cv.width / dpr;
  const x = (st.t - st.meta.start) / (st.meta.end - st.meta.start) * W;
  g.setTransform(dpr, 0, 0, dpr, 0, 0);
  g.fillStyle = css("--accent"); g.globalAlpha = .15; g.fillRect(0, 16, x, 38); g.globalAlpha = 1;
  g.fillRect(x - 1, 14, 2, 40);
}

// ------------------------------------------------------------------ F0.5 chart
function f05Rows() {
  // updated model: the selected run's monthly log; frozen model: its own curve (all months)
  const fr = (st.runs.frozen && st.runs.frozen.periods) || [];
  const frAt = {}; for (const p of fr) frAt[p.end] = nv(p.cum_F05_frozen);
  const src = !st.run.frozen && st.run.periods.length ? st.run.periods : fr;
  return src.map((p) => ({ t: Date.parse(p.end + "T23:59:59Z") / 1000, on: st.run.frozen ? NaN : nv(p.cum_F05),
    fr: p.end in frAt ? frAt[p.end] : nv(p.cum_F05_frozen), ev: nv(p.cum_events), p }));
}
function drawF05(cursorOnly) {
  const svg = $("#f05"); const W = svg.clientWidth || 600, H = 210, m = { l: 34, r: 12, t: 10, b: 22 };
  svg.setAttribute("viewBox", `0 0 ${W} ${H}`); svg.setAttribute("height", H);
  const rows = f05Rows().filter((r) => isFinite(r.on) || isFinite(r.fr));
  const a = st.meta.start, b = st.meta.end;
  const X = (t) => m.l + (t - a) / (b - a) * (W - m.l - m.r), Y = (v) => m.t + (1 - v) * (H - m.t - m.b);
  const vis = rows.filter((r) => r.t <= st.t);
  const path = (k) => vis.filter((r) => isFinite(r[k])).map((r, i) => `${i ? "L" : "M"}${X(r.t).toFixed(1)},${Y(r[k]).toFixed(1)}`).join("");
  let s = "";
  for (const v of [0, .25, .5, .75, 1]) s += `<line x1="${m.l}" x2="${W - m.r}" y1="${Y(v)}" y2="${Y(v)}" stroke="${css("--grid")}" />
    <text x="${m.l - 6}" y="${Y(v) + 4}" text-anchor="end">${v.toFixed(2)}</text>`;
  for (let y = 2007; y <= 2014; y++) { const t = Date.UTC(y, 0, 1) / 1000; s += `<text x="${X(t)}" y="${H - 6}" text-anchor="middle">${y}</text>`; }
  const ref = st.meta.reference.esa_best_published;
  s += `<line x1="${m.l}" x2="${W - m.r}" y1="${Y(ref)}" y2="${Y(ref)}" stroke="${css("--muted")}" stroke-dasharray="4 4" />`;
  s += `<path d="${path("fr")}" fill="none" stroke="${css("--s2")}" stroke-width="2" />`;
  if (!st.run.frozen) s += `<path d="${path("on")}" fill="none" stroke="${css("--s1")}" stroke-width="2" />`;
  s += `<line x1="${X(st.t)}" x2="${X(st.t)}" y1="${m.t}" y2="${H - m.b}" stroke="${css("--axis")}" />`;
  s += `<rect id="f05hit" x="${m.l}" y="${m.t}" width="${W - m.l - m.r}" height="${H - m.t - m.b}" fill="transparent" />`;
  svg.innerHTML = s;
  const tip = $("#f05tip");
  svg.querySelector("#f05hit").onmousemove = (ev) => {
    const r = svg.getBoundingClientRect(), t = a + (ev.clientX - r.left - m.l) / (W - m.l - m.r) * (b - a);
    let best = null; for (const q of vis) if (!best || Math.abs(q.t - t) < Math.abs(best.t - t)) best = q;
    if (!best) { tip.hidden = true; return; }
    tip.hidden = false; tip.style.left = Math.min(ev.clientX - r.left + 12, W - 190) + "px"; tip.style.top = "8px";
    tip.innerHTML = `<b>to ${best.p.end}</b> (${best.ev} events)<br>updated: ${num(best.on)}<br>frozen: ${num(best.fr)}`;
  };
  svg.querySelector("#f05hit").onmouseleave = () => tip.hidden = true;
}

// ------------------------------------------------------------------ results tab
function renderResults() {
  const runs = Object.values(st.runs);
  const rows = [];
  const fr = st.runs.frozen && st.runs.frozen.result;
  if (fr) rows.push(["Frozen model (deployed once, never updated)", fr.headline, fr.anom, fr.alarm_time]);
  for (const r of st.meta.runs) if (r.name !== "frozen" && st.runs[r.name] && st.runs[r.name].result)
    rows.push([r.name.replace(/__/g, " · "), st.runs[r.name].result.online.headline, st.runs[r.name].result.online.anom, st.runs[r.name].result.online.alarm_time]);
  const ks = [["global_EW_F_0.50", "EW F0.5"], ["global_EW_precision", "P"], ["global_EW_recall", "R"], ["chan_channel_F0.50", "chan F0.5"],
    ["chan_subsystem_F0.50", "subsys F0.5"], ["global_alarming_precision", "alarm P"], ["adtqc_Total", "ADTQC"], ["global_AFF_F_0.50", "aff F0.5"]];
  let h = `<table><tr><th>run</th>${ks.map((k) => `<th>${k[1]}</th>`).join("")}<th>anomaly-only F0.5</th><th>alarm time</th></tr>`;
  h += `<tr><td>ESA best published (Telemanom-ESA, pruned)</td><td>0.786</td>${"<td>–</td>".repeat(ks.length + 1)}<td>–</td></tr>`;
  for (const [n, hd, an, at] of rows) h += `<tr><td>${esc(n)}</td>${ks.map((k) => `<td>${num(hd[k[0]])}</td>`).join("")}<td>${num(an["global_EW_F_0.50"])}</td><td>${(100 * at).toFixed(2)}%</td></tr>`;
  h += "</table>";
  if (!rows.length) h = `<p class="muted">Final scores appear when a run finishes. Load a run in the console to see its progress.</p>`;
  $("#resTable").innerHTML = h;
  // per year: first finished online run vs frozen
  const done = st.meta.runs.filter((r) => r.name !== "frozen" && st.runs[r.name] && st.runs[r.name].result);
  const svg = $("#years");
  if (!done.length) { svg.innerHTML = ""; $("#yearTable").innerHTML = ""; return; }
  const R = st.runs[($("#runSel").value !== "frozen" && st.runs[$("#runSel").value] && st.runs[$("#runSel").value].result) ? $("#runSel").value : done[0].name];
  const years = Object.keys(R.result.years);
  const W = svg.clientWidth || 700, H = 200, m = { l: 34, r: 10, t: 10, b: 22 };
  svg.setAttribute("viewBox", `0 0 ${W} ${H}`); svg.setAttribute("height", H);
  const bw = (W - m.l - m.r) / years.length, Y = (v) => m.t + (1 - v) * (H - m.t - m.b);
  let s = "";
  for (const v of [0, .5, 1]) s += `<line x1="${m.l}" x2="${W - m.r}" y1="${Y(v)}" y2="${Y(v)}" stroke="${css("--grid")}" /><text x="${m.l - 6}" y="${Y(v) + 4}" text-anchor="end">${v}</text>`;
  years.forEach((y, i) => {
    const d = R.result.years[y];
    [["frozen", "--s2", 0], ["online", "--s1", 1]].forEach(([k, c, j]) => {
      const v = d[k] ? +d[k]["global_EW_F_0.50"] : NaN; if (!isFinite(v)) return;
      const x = m.l + i * bw + bw * 0.18 + j * (bw * 0.32 + 2), w = bw * 0.32;
      s += `<rect class="yb" data-i="${i}" x="${x}" y="${Y(v)}" width="${w}" height="${Math.max(0, Y(0) - Y(v))}" rx="3" fill="${css(c)}" />`;
    });
    s += `<text x="${m.l + i * bw + bw / 2}" y="${H - 6}" text-anchor="middle">${y}</text>`;
  });
  svg.innerHTML = s;
  $("#yearLegend").innerHTML = `<span class="ln ln-on"></span>${esc(R.name.replace(/__/g, " · "))}<span class="ln ln-fr"></span>frozen`;
  const tip = $("#yeartip");
  svg.querySelectorAll(".yb").forEach((el) => {
    el.onmousemove = (ev) => { const y = years[+el.dataset.i], d = R.result.years[y], r = svg.getBoundingClientRect();
      tip.hidden = false; tip.style.left = Math.min(ev.clientX - r.left + 10, W - 200) + "px"; tip.style.top = "6px";
      tip.innerHTML = `<b>${y}</b> (${d.online.n_events} events)<br>updated: F0.5 ${num(d.online["global_EW_F_0.50"])}, P ${num(d.online.global_EW_precision)}, R ${num(d.online.global_EW_recall)}<br>frozen: F0.5 ${num(d.frozen["global_EW_F_0.50"])}, P ${num(d.frozen.global_EW_precision)}, R ${num(d.frozen.global_EW_recall)}`; };
    el.onmouseleave = () => tip.hidden = true;
  });
  $("#yearTable").innerHTML = `<table><tr><th>year</th><th>events</th><th>updated F0.5</th><th>frozen F0.5</th><th>updated P / R</th><th>frozen P / R</th></tr>` +
    years.map((y) => { const d = R.result.years[y]; return `<tr><td>${y}</td><td>${d.online.n_events}</td><td>${num(d.online["global_EW_F_0.50"])}</td><td>${num(d.frozen["global_EW_F_0.50"])}</td>
      <td>${num(d.online.global_EW_precision)} / ${num(d.online.global_EW_recall)}</td><td>${num(d.frozen.global_EW_precision)} / ${num(d.frozen.global_EW_recall)}</td></tr>`; }).join("") + "</table>";
}

init().catch((e) => { document.body.insertAdjacentHTML("afterbegin", `<pre style="padding:16px;color:#d03b3b">Could not load data: ${esc(e.message)}\nRun: python export_dashboard.py</pre>`); });
