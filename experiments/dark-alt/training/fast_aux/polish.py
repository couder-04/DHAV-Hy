"""Polish a DAgger checkpoint on cached rounds (no new collection), e.g. with a stronger torque barrier.

    python -m fast_aux.polish --init work/model_r5.pt --data work/trajs_r3.pt work/trajs_r4.pt work/trajs_r5.pt \
        --minutes 20 --torque-w 2.0 --torque-cap 0.65 --out runs/polish
"""
import argparse
import time
from pathlib import Path

import numpy as np
import torch

from fast_aux.export_student import export_student
from fast_aux.model import StudentPolicy, load_expanding
from fast_aux.stateful_tbptt import GpuStreamBank, train_epoch_stateful_tbptt
from fast_aux.train_dagger import prepare_trajectories


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--init", required=True)
    ap.add_argument("--data", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--minutes", type=float, default=20.0)
    ap.add_argument("--batch-size", type=int, default=280)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--torque-w", type=float, default=2.0)
    ap.add_argument("--torque-cap", type=float, default=0.65)
    ap.add_argument("--farm-weight", type=float, default=3.0)
    ap.add_argument("--evalbox-weight", type=float, default=2.0)
    ap.add_argument("--dash-weight", type=float, default=1.5)
    a = ap.parse_args()
    dev = torch.device("cuda")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    model = StudentPolicy(hidden_dim=256, feat_dim=256, latent_dim=24, integ_dim=0).to(dev)
    ck = torch.load(a.init, map_location=dev, weights_only=False)
    load_expanding(model, ck["model"] if "model" in ck else ck)
    trajs = []
    for f in a.data:
        trajs += torch.load(f, map_location="cpu", weights_only=False)
    print(f"[polish] {len(trajs)} trajectories, {sum(len(t['obs']) for t in trajs):,} steps", flush=True)
    prep, probs = prepare_trajectories(trajs, dash_w=a.dash_weight, evalbox_w=a.evalbox_weight, farm_w=a.farm_weight)
    del trajs
    bank = GpuStreamBank(prep, dev)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=1e-4)
    rng = np.random.default_rng(7)
    t0 = time.time(); ep = 0; last = 0.0
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    while time.time() - t0 < a.minutes * 60:
        frac = (time.time() - t0) / (a.minutes * 60)
        for g in opt.param_groups:
            g["lr"] = a.lr * (0.05 + 0.95 * 0.5 * (1 + np.cos(np.pi * frac)))
        st = train_epoch_stateful_tbptt(model, opt, prep, probs, device=dev, streams_per_epoch=4, batch_size=a.batch_size,
                                        stream_len=1200, chunk_len=300, last_act_noise=0.02, rng=rng, bank=bank,
                                        torque_w=a.torque_w, torque_cap=a.torque_cap)
        ep += 1
        if time.time() - last > 60:
            last = time.time()
            print(f"  [polish {ep:04d}] act {st['act_loss']:.5f} lat {st['lat_loss']:.5f} ({(time.time() - t0) / 60:.1f} min)", flush=True)
    torch.save({"model": model.state_dict(), "polish": vars(a)}, out / "model.pt")
    export_student(str(out / "model.pt"), str(out))
    print(f"[polish] exported {out / 'final.pt'}", flush=True)


if __name__ == "__main__":
    main()
