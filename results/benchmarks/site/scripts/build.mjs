// Build: copy src/ to dist/ and write dist/data.json from the benchmarks repo
// (LEADERBOARD.csv for the rank order, runs/*/*/{results,meta}.json for the details).
// No dependencies. BENCH_DIR overrides the repo location (default: the parent of site/).
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath, pathToFileURL } from "node:url";

const SITE = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "..");
const BENCH = path.resolve(process.env.BENCH_DIR || path.join(SITE, ".."));
const OUT = path.join(SITE, "dist");

export function parseCsv(text) {
  const rows = [];
  let row = [], cell = "", q = false;
  for (let i = 0; i < text.length; i++) {
    const c = text[i];
    if (q) {
      if (c === '"' && text[i + 1] === '"') { cell += '"'; i++; }
      else if (c === '"') q = false;
      else cell += c;
    } else if (c === '"') q = true;
    else if (c === ",") { row.push(cell); cell = ""; }
    else if (c === "\n" || c === "\r") {
      if (c === "\r" && text[i + 1] === "\n") i++;
      row.push(cell); cell = "";
      if (row.length > 1 || row[0] !== "") rows.push(row);
      row = [];
    } else cell += c;
  }
  if (cell !== "" || row.length) { row.push(cell); rows.push(row); }
  const [head, ...body] = rows;
  return body.map((r) => Object.fromEntries(head.map((h, i) => [h, r[i] ?? ""])));
}

const num = (v) => (v === "" || v == null || Number.isNaN(Number(v)) ? null : Number(v));
const bool = (v) => (v === "True" || v === "true" ? true : v === "False" || v === "false" ? false : null);
const readJson = (p) => (fs.existsSync(p) ? JSON.parse(fs.readFileSync(p, "utf8")) : null);
const vkey = (s) => String(s).replace(/^v/, "").split(".").map((x) => Number(x) || 0);
const vcmp = (a, b) => { const x = vkey(a), y = vkey(b); for (let i = 0; i < Math.max(x.length, y.length); i++) { const d = (x[i] || 0) - (y[i] || 0); if (d) return d; } return 0; };

export function buildData(bench) {
  const csvPath = path.join(bench, "LEADERBOARD.csv");
  if (!fs.existsSync(csvPath)) throw new Error(`${csvPath} not found (set BENCH_DIR)`);
  const rows = parseCsv(fs.readFileSync(csvPath, "utf8"));
  const suites = {};
  rows.forEach((r, i) => {
    const runDir = path.join(bench, "runs", r.experiment, r.run_id);
    const res = readJson(path.join(runDir, "results.json")) || {};
    const meta = readJson(path.join(runDir, "meta.json")) || {};
    const sel = res.selection || {};
    const pick = (prefix) => Object.fromEntries(Object.entries(r).filter(([k]) => k.startsWith(prefix)).map(([k, v]) => [k.slice(prefix.length), num(v)]));
    // The CSV has one column per scenario across all farms, so leave out the ones this run didn't have.
    const scen = Object.fromEntries(Object.entries(pick("s_")).filter(([, v]) => v !== null && v !== ""));
    const unscored = sel.unscored_stress || null;
    const org = res.orgcheck && typeof res.orgcheck === "object" ? res.orgcheck : null;
    const suite = r.farm || r.suite || res.suite_version || "?";
    (suites[suite] ||= []).push({
      order: i,
      rank: num(r.rank) ?? (suites[suite]?.length || 0) + 1,
      experiment: r.experiment,
      run_id: r.run_id,
      suite,
      scoring: r.scoring || null,
      lateral_error: num(r.cmd_rmse_vy),
      gate: bool(r.gate),
      gate_reasons: (sel.gate || {}).reasons || [],
      robust_speed: num(r.robust_speed_mps),
      mrs: num(r.mrs_mps),
      degradation: num(r.degradation),
      dash: num(r.dash_100m_s),
      dash_payload: num(r.dash_payload_100m_s),
      hw_load: num(r.hardware_load),
      top_speed: num(r.nominal_top_speed_mps),
      cot: num(r.cot),
      simple_sum: num(r.simple_sum),
      score: num(r.score),
      decided_by: r.decided_by_vs_above || null,
      envsuite: r.envsuite || res.envsuite_version || null,
      date: r.published || String(meta.published || "").slice(0, 10) || null,
      videos: (meta.artifacts || {}).folder || null,
      compute: meta.compute || null,
      domains: pick("d_"),
      scenarios: scen,
      unscored_stress: unscored,
      orgcheck: org,
    });
  });
  for (const list of Object.values(suites)) list.sort((a, b) => a.order - b.order);
  const isFarm = (s) => s.startsWith("farm_");    // farms first, then older suites, newest first
  const order = [...Object.keys(suites).filter(isFarm).sort(), ...Object.keys(suites).filter((s) => !isFarm(s)).sort(vcmp).reverse()];
  return { generated: new Date().toISOString(), suites: order, runs: suites };
}

function copyDir(src, dst) {
  fs.mkdirSync(dst, { recursive: true });
  for (const e of fs.readdirSync(src, { withFileTypes: true })) {
    const s = path.join(src, e.name), d = path.join(dst, e.name);
    e.isDirectory() ? copyDir(s, d) : fs.copyFileSync(s, d);
  }
}

if (process.argv[1] && import.meta.url === pathToFileURL(path.resolve(process.argv[1])).href) {
  const data = buildData(BENCH);
  fs.rmSync(OUT, { recursive: true, force: true });
  copyDir(path.join(SITE, "src"), OUT);
  fs.writeFileSync(path.join(OUT, "data.json"), JSON.stringify(data));
  const n = Object.values(data.runs).reduce((a, l) => a + l.length, 0);
  console.log(`built ${OUT}: ${n} run(s), suites ${data.suites.join(", ") || "-"}`);
}
