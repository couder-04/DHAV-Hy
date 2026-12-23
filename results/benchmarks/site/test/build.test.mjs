import test from "node:test";
import assert from "node:assert/strict";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { buildData, parseCsv } from "../scripts/build.mjs";

const BENCH = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "../..");

test("csv parser handles quotes", () => {
  assert.deepEqual(parseCsv('a,b\n1,"x, ""y"""\n'), [{ a: "1", b: 'x, "y"' }]);
});

test("data follows LEADERBOARD.csv order and carries details", () => {
  const d = buildData(BENCH);
  const suite = d.suites[0];
  assert.ok(suite && d.runs[suite].length);
  const rows = d.runs[suite];
  const csvOrder = parseCsv(require_("LEADERBOARD.csv")).filter((r) => (r.farm || r.suite) === suite).map((r) => r.run_id);
  assert.deepEqual(rows.map((r) => r.run_id), csvOrder);
  const r = rows.find((x) => x.experiment === "him-ppo");
  assert.ok(r && r.gate === false && Object.keys(r.domains).length === 7 && Object.keys(r.scenarios).length === 21);
  assert.equal(typeof r.score, "number");
  assert.ok(!("submitted_by" in r));
});

import fs from "node:fs";
function require_(f) { return fs.readFileSync(path.join(BENCH, f), "utf8"); }

import vm from "node:vm";
test("rows carry experiment, run and suite for the logs panel", () => {
  const d = buildData(BENCH);
  for (const [suite, rows] of Object.entries(d.runs))
    for (const r of rows) assert.ok(r.experiment && r.run_id && r.suite === suite);
});

test("logs panel fills in the run and escapes values", () => {
  const ctx = {};
  vm.runInNewContext(fs.readFileSync(new URL("../src/logs.js", import.meta.url), "utf8"), ctx);
  const html = ctx.logsPanel({ experiment: "him-ppo", run_id: "20261103-182909-him-ppo-a3ba", suite: "v1.2.1" });
  for (const s of ["cd xfarm &amp;&amp; R=runs/him-ppo/20261103-182909-him-ppo-a3ba", "less $R/xfarm-*.log", "tail $R/train/metrics.jsonl",
    "cat $R/train/health.json", "uvx tensorboard --logdir $R/train", "uvx tensorboard --logdir runs/", "http://localhost:6006",
    "$R/eval/results.csv", "$R/eval/scenarios.csv", "uv run xfarm results him-ppo --suite v1.2.1", "uv run xfarm status him-ppo", "train/model_*.pt"])
    assert.ok(html.includes(s), s);
  const bad = ctx.logsPanel({ experiment: '<img src=x onerror="a">', run_id: "r'1", suite: "v1", videos: 'javascript:"x"' });
  assert.ok(!bad.includes("<img") && !bad.includes('"a"') && !bad.includes("r'1"));
});

test("a farm_base run doesn't show farm_speed's courses, and a farm_speed run does", () => {
  const d = buildData(BENCH);
  const base = d.runs[d.suites[0]].find((x) => x.experiment === "him-ppo");
  assert.ok(!Object.keys(base.scenarios).some((k) => k.startsWith("course_")));
  const speed = d.runs["farm_speed@1"]?.[0];
  if (speed) assert.ok(Object.keys(speed.scenarios).includes("course_bumps_10cm"));
});
