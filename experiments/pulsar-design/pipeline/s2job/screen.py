"""S2 screen job (the simple path that passed end to end): pre-flight -> arms x seeds over the GPUs -> compare.
usage: python -m s2job.screen --pack DIR --split split.json --out DIR [--arms a,b] [--seeds 3] [--updates N]
       [--devices cuda:0,cuda:1] [--per-device 1]
Every run uses trainer.train_run with the same budget; a run already DONE is skipped (resume = submit again)."""
import argparse
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from itertools import cycle
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import trainer as TRN          # noqa: E402
import experiments as XP       # noqa: E402

ARMS = "h1,tcn,mtgru,lru,tok,tcn_store,lru_wide,mtgru_spread,mlp5,attn_full"


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--pack", required=True)
    ap.add_argument("--split", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--config", help="base run config json (guesses, features, net, train); arch and seed are set here")
    ap.add_argument("--arms", default=ARMS)
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--updates", type=int, default=None)
    ap.add_argument("--devices", default="cuda:0,cuda:1")
    ap.add_argument("--per-device", type=int, default=1)
    a = ap.parse_args(argv)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    src = TRN.PackedSource(a.pack, a.split)                      # pre-flight: hashes, split match; test never opened
    base = json.load(open(a.config)) if a.config else {}
    jobs = []
    for seed in range(a.seeds):                                  # complete seed rounds, every arm in each
        for arch in a.arms.split(","):
            cfg = json.loads(json.dumps(base))
            cfg.update(name=f"{arch}_s{seed}", arch=arch)
            cfg.setdefault("train", {})["seed"] = seed
            if a.updates:
                cfg["train"]["updates"] = a.updates
            jobs.append(cfg)
    devs = a.devices.split(",")
    slots = [d for d in devs for _ in range(a.per_device)]

    def one(job_dev):
        cfg, dev = job_dev
        try:
            return cfg["name"], str(TRN.train_run(cfg, src, out / "runs" / cfg["name"], dev)), None
        except Exception as e:                                    # one failed run is masked; the others go on
            return cfg["name"], None, f"{type(e).__name__}: {e}"
    with ThreadPoolExecutor(len(slots)) as pool:
        results = list(pool.map(one, zip(jobs, cycle(slots))))
    status = {n: ("done" if d else err) for n, d, err in results}
    done = {n: d for n, d, _ in results if d}
    cmp = {}
    for seed in range(a.seeds):                                  # every arm against the reference arm, same seed
        ref = done.get(f"h1_s{seed}") or done.get(f"mlp5_s{seed}")
        for n, d in done.items():
            if n.endswith(f"_s{seed}") and d != ref and ref:
                try:
                    cmp[n] = XP.compare(d, ref, split="val_score").get("tallies")
                except Exception as e:
                    cmp[n] = f"{type(e).__name__}: {e}"
    json.dump({"status": status, "compare_vs_ref": cmp}, open(out / "screen_summary.json", "w"), indent=1, default=str)
    print(json.dumps({"runs": len(jobs), "done": len(done), "failed": len(jobs) - len(done)}))
    return 0 if done else 1


if __name__ == "__main__":
    sys.exit(main())
