"""End-to-end check on tiny synthetic data (CPU, about a minute): on-disk collect format -> split -> pack ->
trainer.train_run for two different arms -> val_score predictions -> experiments.compare.
usage: python -m tests.e2e_dry <scratch dir>"""
import json
import sys
import tempfile
from pathlib import Path

from deep.training import trainer as TRN          # noqa: E402
from deep.training import sources
from deep.training import experiments as XP       # noqa: E402
from tests.data import test_s2data as TS       # noqa: E402
from tests.training import test_trainer as TT      # noqa: E402

out = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(tempfile.mkdtemp())
f = TS.build(out / "s2")
src = sources.PackedSource(f["pack"], f["split"])
runs = {}
for arch in ("mlp5", "tcn"):
    cfg = TT.cfg_of(arch, seed=0, updates=6)
    runs[arch] = TRN.train_run(cfg, src, TT.fresh(out / f"run_{arch}"), "cpu")
    done = json.load(open(runs[arch] / "DONE.json"))
    assert done["status"] == "done" and (runs[arch] / "val_score_pred.npz").exists(), arch
    print(arch, "updates", done["updates"], "ticks", done["ticks"], "params", done["n_params"])
d0, d1 = (json.load(open(runs[a] / "DONE.json")) for a in ("mlp5", "tcn"))
assert d0["updates"] == d1["updates"] and d0["ticks"] == d1["ticks"], "arms trained on different budgets"
res = XP.compare(str(runs["mlp5"]), str(runs["tcn"]), split="val_score")
print("compare tallies:", json.dumps(res.get("tallies", res.get("tally"))))
print("E2E OK")
# the job's own loader path (deep.jobs.gpu_worker.default_loader -> trainer.train_run), reviewed blocker F1
from deep.jobs import gpu_worker  # noqa: E402
r = gpu_worker.default_loader(str(f["pack"]), "cpu"); view = r[0] if isinstance(r, tuple) else r
d = TRN.train_run(TT.cfg_of("mlp5", seed=1, updates=4), view, TT.fresh(out / "run_loader"), "cpu")
assert json.load(open(d / "DONE.json"))["status"] == "done"
print("LOADER PATH OK")
