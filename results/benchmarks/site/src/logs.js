"use strict";
// "Logs & files" panel for one leaderboard row: how to inspect that run in an xfarm clone.
// Pure (no DOM access) so it can be unit-tested; app.js renders it and wires the Copy buttons.
(function (root) {
  const escHtml = (s) => String(s).replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" })[c]);

  function logSteps(r) {
    const exp = r.experiment, run = r.run_id, suite = r.suite || "v1.2.1";
    return [
      { title: "Set the run folder", cmds: [`cd xfarm && R=runs/${exp}/${run}`] },
      { title: "Full job log (setup, training output, eval, errors)", cmds: ["less $R/xfarm-*.log"] },
      { title: "Training metrics, one line per iteration; health checks", cmds: ["tail $R/train/metrics.jsonl", "cat $R/train/health.json"] },
      { title: "Training curves (reward, losses, episode length)", note: "then open http://localhost:6006; the second command compares runs side by side",
        cmds: ["uvx tensorboard --logdir $R/train", "uvx tensorboard --logdir runs/"] },
      { title: "Eval results: summary, per scenario, and a table vs the leaderboard",
        cmds: ["$R/eval/results.csv", "$R/eval/scenarios.csv", `uv run xfarm results ${exp} --suite ${suite}`] },
      { title: "While the job is running", note: "the live console is the job's Kaggle notebook under the pool account that claimed it",
        cmds: [`uv run xfarm status ${exp}`] },
    ];
  }

  function logsPanel(r, esc = escHtml) {
    const steps = logSteps(r).map((s) => `<div class="step"><div class="small">${esc(s.title)}</div>${s.cmds
      .map((c) => `<div class="cmd"><code>${esc(c)}</code><button type="button" class="copy" data-copy="${esc(c)}">Copy</button></div>`).join("")}${
      s.note ? `<div class="muted small">${esc(s.note)}</div>` : ""}</div>`).join("");
    const vid = r.videos && /^https?:\/\//i.test(r.videos) ? ` Videos: <a href="${esc(r.videos)}" target="_blank" rel="noopener noreferrer">open ↗</a>` : "";
    return `<div class="logs"><h3>Logs &amp; files</h3>${steps}
      <div class="muted small" style="margin-top:8px">Files live in the run folder of whoever ran the job (this site only has the published scores).
      Checkpoints are in <code>train/model_*.pt</code>, the exported policy in <code>policy/</code>, and a <code>DONE</code> file marks a finished run.${vid}</div></div>`;
  }

  root.logSteps = logSteps;
  root.logsPanel = logsPanel;
})(typeof window !== "undefined" ? window : globalThis);
