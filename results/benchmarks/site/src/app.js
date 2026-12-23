"use strict";
const COLS = [
  { k: "rank", t: "#", f: (v) => v, cls: "rank" },
  { k: "experiment", t: "Experiment", l: 1, cls: "exp" },
  { k: "run_id", t: "Run", l: 1, cls: "run hide-sm" },
  { k: "gate", t: "Gate", l: 1, f: (v) => `<span class="badge ${v === true ? "pass" : v === false ? "fail" : "na"}">${v === true ? "PASS" : v === false ? "FAIL" : "–"}</span>` },
  { k: "robust_speed", t: "Robust m/s", d: 3, best: "max" },
  { k: "mrs", t: "MRS m/s", d: 2, best: "max" },
  { k: "degradation", t: "Degr.", d: 3, best: "min" },
  { k: "dash", t: "Dash 100 m s", d: 2, best: "min" },
  { k: "hw_load", t: "HW load", d: 3, best: "min" },
  { k: "top_speed", t: "Top m/s", d: 2, best: "max" },
  { k: "cot", t: "CoT", d: 3, best: "min" },
  { k: "lateral_error", t: "Lateral err m/s", d: 3, best: "min", cls: "hide-sm" },
  { k: "simple_sum", t: "Sum /7", d: 2 },
  { k: "score", t: "Score", d: 1, cls: "score" },
  { k: "date", t: "Date", cls: "hide-sm" },
  { k: "videos", t: "Videos", nosort: 1, f: (v) => (v ? `<a href="${esc(v)}" target="_blank" rel="noopener noreferrer" onclick="event.stopPropagation()">open ↗</a>` : "–") },
];
const DOMAINS = ["speed", "tracking", "controllability", "stability", "efficiency", "self_collision", "robustness"];
const $ = (id) => document.getElementById(id);
const esc = (s) => String(s).replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" })[c]);
const fmt = (v, d) => (v == null || v === "" ? "–" : typeof v === "number" && d != null ? v.toFixed(d) : esc(v));
let DATA, sortKey = "rank", sortDir = 1, open = new Set();

async function load() {
  const r = await fetch("/data.json", { credentials: "same-origin", cache: "no-store" });
  if (r.status === 401) return (location.href = "/login");
  DATA = await r.json();
  const sel = $("suite");
  sel.innerHTML = DATA.suites.map((s) => `<option>${esc(s)}</option>`).join("");
  const want = new URLSearchParams(location.search).get("suite");
  if (want && DATA.suites.includes(want)) sel.value = want;
  sel.onchange = () => { open.clear(); render(); };
  $("q").oninput = render;
  $("body").addEventListener("click", copyCmd);
  $("gateOnly").onchange = render;
  $("foot").textContent = `Data built ${new Date(DATA.generated).toLocaleString()} from LEADERBOARD.csv and runs/*/*/results.json.`;
  showVersion();
  render();
}

function rows() {
  const q = $("q").value.trim().toLowerCase();
  let rs = (DATA.runs[$("suite").value] || []).filter((r) =>
    (!q || r.experiment.toLowerCase().includes(q) || r.run_id.toLowerCase().includes(q)) && (!$("gateOnly").checked || r.gate === true));
  const c = COLS.find((x) => x.k === sortKey);
  return rs.slice().sort((a, b) => {
    let x = a[sortKey], y = b[sortKey];
    if (x == null && y == null) return a.rank - b.rank;
    if (x == null) return 1;
    if (y == null) return -1;
    if (c && c.k === "gate") { x = +x; y = +y; }
    return (x < y ? -1 : x > y ? 1 : a.rank - b.rank) * sortDir;
  });
}

function render() {
  const suite = $("suite").value, all = DATA.runs[suite] || [], rs = rows();
  const scoring = all[0] && all[0].scoring;
  $("suiteLabel").textContent = `· ${suite}${scoring ? ` · ${scoring}` : ""}`;
  const best = (k, how) => { const v = all.map((r) => r[k]).filter((x) => x != null); return v.length ? (how === "max" ? Math.max(...v) : Math.min(...v)) : null; };
  const top = all[0];
  $("stats").innerHTML = [
    ["Runs", all.length],
    ["Passing the gate", `${all.filter((r) => r.gate).length} / ${all.length}`],
    ["Leader", top ? `${esc(top.experiment)}` : "–"],
    ["Best robust speed", fmt(best("robust_speed", "max"), 3) + " m/s"],
    ["Best MRS", fmt(best("mrs", "max"), 2) + " m/s"],
  ].map(([a, b]) => `<div class="card stat"><span class="muted small">${a}</span><b>${b}</b></div>`).join("");
  $("head").innerHTML = COLS.map((c) => `<th class="${c.l ? "l" : ""} ${(c.cls || "").includes("hide-sm") ? "hide-sm" : ""}" data-k="${c.k}" ${c.best ? `title="${c.best === "max" ? "higher" : "lower"} is better"` : ""}>${c.t}${sortKey === c.k ? `<span class="arrow">${sortDir > 0 ? "▲" : "▼"}</span>` : ""}</th>`).join("");
  document.querySelectorAll("#head th").forEach((th) => (th.onclick = () => {
    const c = COLS.find((x) => x.k === th.dataset.k);
    if (c.nosort) return;
    if (sortKey === c.k) sortDir = -sortDir; else { sortKey = c.k; sortDir = c.best === "max" || c.k === "score" || c.k === "simple_sum" || c.k === "gate" ? -1 : 1; }
    render();
  }));
  if (!rs.length) { $("body").innerHTML = `<tr><td class="empty" colspan="${COLS.length}">No runs${all.length ? " match the filter" : " for this suite yet"}.</td></tr>`; return; }
  $("body").innerHTML = rs.map((r) => {
    const id = r.run_id, isOpen = open.has(id);
    const tds = COLS.map((c) => `<td class="${c.l ? "l" : ""} ${c.cls || ""}">${c.f ? c.f(r[c.k]) : fmt(r[c.k], c.d)}</td>`).join("");
    return `<tr class="row ${isOpen ? "open" : ""}" data-id="${esc(id)}">${tds}</tr>` + (isOpen ? `<tr class="detail"><td colspan="${COLS.length}">${detail(r)}</td></tr>` : "");
  }).join("");
  document.querySelectorAll("tr.row").forEach((tr) => (tr.onclick = () => { const id = tr.dataset.id; open.has(id) ? open.delete(id) : open.add(id); render(); }));
}

const bar = (name, v, max = 1) => `<div class="bar"><span>${esc(name.replace(/_/g, " "))}</span><div class="track"><div class="fill" style="width:${v == null ? 0 : Math.max(0, Math.min(100, (100 * v) / max))}%"></div></div><span class="v">${fmt(v, max === 1 ? 3 : 1)}</span></div>`;
const kv = (o) => `<div class="kv">${Object.entries(o).map(([k, v]) => `<span>${esc(k.replace(/_/g, " "))}</span><span>${typeof v === "boolean" ? (v ? "yes" : "no") : typeof v === "number" ? +v.toFixed(4) : fmt(v)}</span>`).join("")}</div>`;

function detail(r) {
  const parts = [];
  parts.push(`<div><h3>Domain subscores (0–1)</h3>${DOMAINS.map((d) => bar(d, r.domains[d])).join("")}
    <h3 style="margin-top:14px">Run</h3>${kv({ run: r.run_id, farm: r.suite, scoring: r.scoring, envsuite: r.envsuite, compute: r.compute, "dash w/ payload s": r.dash_payload, "decided by (vs above)": r.decided_by })}
    ${r.gate === false && r.gate_reasons.length ? `<h3 style="margin-top:14px">Gate failed because</h3><ul class="reasons">${r.gate_reasons.slice(0, 8).map((x) => `<li>${esc(x)}</li>`).join("")}</ul>` : ""}</div>`);
  const sc = Object.entries(r.scenarios || {});
  if (sc.length) parts.push(`<div><h3>Per-scenario scores (0–100)</h3>${sc.map(([k, v]) => bar(k, v, 100)).join("")}</div>`);
  const extra = [];
  if (r.unscored_stress && Object.keys(r.unscored_stress).length)
    extra.push(`<h3>Unscored stress (reported only)</h3>${Object.entries(r.unscored_stress).map(([k, v]) => `<div class="muted small" style="margin:8px 0 2px">${esc(k)}</div>${kv(v || {})}`).join("")}`);
  if (r.orgcheck && Object.keys(r.orgcheck).length)
    extra.push(`<h3 style="margin-top:14px">Starter-kit sweep (unscored)</h3>${kv(r.orgcheck)}`);
  if (extra.length) parts.push(`<div>${extra.join("")}</div>`);
  return `<div class="grid">${parts.join("")}</div>${logsPanel(r, esc)}`;
}

async function copyCmd(e) {
  const b = e.target.closest("button.copy");
  if (!b) return;
  e.stopPropagation();
  const text = b.dataset.copy;
  let ok = false;
  try { await navigator.clipboard.writeText(text); ok = true; } catch {
    const code = b.previousElementSibling, sel = getSelection(), rg = document.createRange();
    rg.selectNodeContents(code); sel.removeAllRanges(); sel.addRange(rg);
    try { ok = document.execCommand("copy"); } catch { ok = false; }
  }
  b.textContent = ok ? "Copied" : "Selected";
  setTimeout(() => (b.textContent = "Copy"), 1200);
}

load().catch((e) => { $("body").innerHTML = `<tr><td class="empty" colspan="${COLS.length}">Could not load data: ${esc(e.message)}</td></tr>`; });

// Footer: "commit abc1234 · restarted 5 min ago". Only the self-hosted server has /api/version; elsewhere it 404s and we skip it.
function ago(iso) {
  const s = Math.max(0, Math.floor((Date.now() - new Date(iso)) / 1000));
  if (s < 60) return "just now";
  const u = [[86400, "d"], [3600, "h"], [60, "min"]].find(([n]) => s >= n);
  return `${Math.floor(s / u[0])} ${u[1]} ago`;
}
async function showVersion() {
  try {
    const r = await fetch("/api/version", { credentials: "same-origin", cache: "no-store" });
    if (!r.ok) return;
    const v = await r.json();
    $("foot").textContent += ` · ${v.commit ? `commit ${v.commit} · ` : ""}restarted ${ago(v.started)}`;
    const d = v.deploy;
    if (d && d.ok === false) {
      const box = document.createElement("details");
      box.className = "deployfail";
      box.open = true;
      const sum = document.createElement("summary");
      sum.textContent = `Deploy of ${d.commit} failed ${ago(d.at)}: this page is still showing commit ${v.commit || "?"}`;
      const pre = document.createElement("pre");
      pre.textContent = d.error || "(no output)";
      box.append(sum, pre);
      $("foot").before(box);
    }
  } catch {}
}

// Sync / submit controls. Only the self-hosted server has /api/sync-status; elsewhere it 404s and the controls stay hidden.
let pollT = null;
function renderSync(st) {
  const sy = st.sync, su = st.submit;
  const busy = (sy && sy.state === "running") || (su && su.state === "running");
  let t = sy && sy.syncedAt ? `Upstream synced ${ago(sy.syncedAt)}` : "Upstream not synced yet";
  if (sy && sy.state === "fail") t += ` · last sync failed: ${sy.message}`;
  if (su && su.state) t += ` · submission ${su.state === "running" ? "running…" : su.state === "ok" ? `ok ${ago(su.at)} (${su.message})` : `failed: ${su.message}`}`;
  $("syncInfo").textContent = t;
  $("syncBtn").disabled = $("subBtn").disabled = !!busy;
  if (busy && !pollT) pollT = setInterval(refreshSync, 3000);
  if (!busy && pollT) { clearInterval(pollT); pollT = null; }
}
async function refreshSync() {
  try {
    const r = await fetch("/api/sync-status", { credentials: "same-origin", cache: "no-store" });
    if (!r.ok) return;
    const st = await r.json();
    for (const id of ["syncInfo", "syncBtn", "subBtn"]) $(id).hidden = false;
    renderSync(st);
  } catch {}
}
$("syncBtn").addEventListener("click", async () => {
  $("syncBtn").disabled = true;
  await fetch("/api/sync", { method: "POST", credentials: "same-origin" }).catch(() => {});
  setTimeout(refreshSync, 600);
});
$("subBtn").addEventListener("click", () => { $("subErr").textContent = ""; $("subPw").value = ""; $("subDlg").showModal(); $("subPw").focus(); });
$("subCancel").addEventListener("click", () => $("subDlg").close());
$("subForm").addEventListener("submit", async (e) => {
  e.preventDefault();
  $("subGo").disabled = true;
  try {
    const r = await fetch("/api/submit", { method: "POST", credentials: "same-origin", headers: { "content-type": "application/json" },
      body: JSON.stringify({ password: $("subPw").value, message: $("subMsg").value }) });
    if (r.status === 403) { $("subErr").textContent = "Wrong password"; return; }
    if (!r.ok) { $("subErr").textContent = `Error ${r.status}`; return; }
    $("subPw").value = "";
    $("subDlg").close();
    setTimeout(refreshSync, 600);
  } catch { $("subErr").textContent = "Request failed"; }
  finally { $("subGo").disabled = false; }
});
refreshSync();
setInterval(() => { if (!pollT) refreshSync(); }, 60000);
