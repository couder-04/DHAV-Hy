"""S2 job 1 entry point (contract E): python -m s2job.run --rules rules.json --data <pack or raw dirs> --out <job dir>

--data   a pack folder (holds manifest.json) or a comma list of raw collect folders (DP packs them into <out>/packed)
--split  split.json (SP, made before submission)
--dry    graph v2 with fake leaves on CPU (s2job/dry.py): the B0 dry run; --plant KEY=mode[,KEY=mode]
Resume: run again with the same --out; tasks whose DONE.json passed with the same fingerprint are skipped.
SIGTERM / SIGUSR1 (slurm --signal=B:TERM@600, forwarded by s2_node.sbatch): no new task starts, running ones get the
stop flag and stop_grace_s to end, then R writes the (partial) report. Exit 0 = finished with no ALL stop,
1 = finished with an ALL stop or a failed R, 2 = stopped by the signal.
"""
import argparse
import json
import signal
import sys
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from s2job import tasks as TK            # noqa: E402
from s2job import scheduler as SC        # noqa: E402
from s2job import telemetry as TL        # noqa: E402
from s2job import gpu_worker as GW       # noqa: E402


def parse(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--rules", default=str(TK.RULES_PATH))
    ap.add_argument("--data", default="")
    ap.add_argument("--split", default=None)
    ap.add_argument("--out", required=True)
    ap.add_argument("--gpus", default=None, help="comma list of card indices (default: 0..expect_gpus-1)")
    ap.add_argument("--cpus", type=int, default=None, help="CPU pool size (default: affinity minus reserve)")
    ap.add_argument("--procs-per-gpu", type=int, default=1, help=">1: MPS clients per card")
    ap.add_argument("--trainer", default=GW.TRAINER, help="module:function with the contract C signature")
    ap.add_argument("--dry", action="store_true")
    ap.add_argument("--plant", default="", help="dry run: KEY=fail|raise|transient|hang, comma separated")
    ap.add_argument("--no-resume", action="store_true")
    ap.add_argument("--rules-override", default=None, help="JSON merged on top of rules.json")
    return ap.parse_args(argv)


def setup(a):
    """(scheduler, telemetry, pool) for the parsed arguments."""
    from s2job import dry as DR
    over = json.loads(a.rules_override) if a.rules_override else {}
    if a.dry:
        over = {**DR.DRY_RULES, **over}
    rules = TK.load_rules(a.rules, over)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    gpus = [int(g) for g in a.gpus.split(",")] if a.gpus else list(range(int(rules.get("expect_gpus", 2))))
    data = [d for d in a.data.split(",") if d]
    packed = data[0] if len(data) == 1 and (Path(data[0]) / "manifest.json").exists() else None
    if a.dry:
        plant = dict(kv.split("=", 1) for kv in a.plant.split(",") if kv)
        impl = DR.impl(plant)
        pool = GW.LocalPool(gpus, None, trainer=DR.make_trainer(rules), loader=DR.loader)
    else:
        impl = {}
        pool = GW.Pool(gpus, packed or str(out / "packed"), procs_per_gpu=a.procs_per_gpu, trainer=a.trainer)
    ctx = TK.Ctx(rules, out, data=[] if packed else data, packed=packed, split=a.split, gpus=gpus, pool=pool)
    ctx.impl = impl
    sched = SC.Scheduler(TK.build(rules, gpus, impl), ctx, cpus=a.cpus, resume=not a.no_resume)
    tel = TL.Telemetry(out, gpus, every=rules["telemetry_s"], progress=sched.progress, t0=ctx.t0)
    ctx.telemetry = tel
    return sched, tel, pool


def main(argv=None):
    a = parse(argv)
    sched, tel, pool = setup(a)

    def on_signal(signum, frame):
        sched.stop(signal.Signals(signum).name)
    for s in (signal.SIGTERM, signal.SIGUSR1):
        signal.signal(s, on_signal)
    sched.ctx.trap = True
    try:
        state = sched.run()
    finally:
        tel.stop()
        pool.close()
    ctx = sched.ctx
    r_ok = state.get("R") == "PASS"
    print(json.dumps({"counts": {s: list(state.values()).count(s) for s in SC.TERMINAL}, "stop": sched.stop_reason,
                      "all_stop": sorted(ctx.masks["all"]), "report": ctx.result("R").get("report"),
                      "resumed": len(sched.resumed)}, indent=1))
    if sched.stop_reason:
        return 2
    return 0 if r_ok and not ctx.masks["all"] else 1


if __name__ == "__main__":
    sys.exit(main())
