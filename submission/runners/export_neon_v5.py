"""Export TorchScript Neon V5 Supervisor from V4_B1_FIX_EXACT_FAST (+ optional mid/high/vest ckpts)."""

import argparse
import hashlib
import shutil
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))

import build_neon_v5_sup as N5
from strip_debug_info import strip_debug_info  # noqa: E402  (needs the sys.path entry above)
from sync_deploy_state import sync_deploy_state  # noqa: E402  (needs the sys.path entry above)


def swap_high(high_net, ckpt_path: Path):
    ck = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)
    asd = ck["actor_state_dict"]
    sd = high_net.state_dict()
    o3, n3 = 32, 3
    perm = torch.empty(o3 * n3, dtype=torch.long)
    for l in range(n3):
        for c in range(o3):
            perm[l * o3 + c] = c * n3 + l
    sd["cw1"].copy_(asd["enc.c1.weight"].reshape(64, 300).float())
    sd["cb1"].copy_(asd["enc.c1.bias"].float())
    sd["cw2"].copy_(asd["enc.c2.weight"].reshape(64, 192).float())
    sd["cb2"].copy_(asd["enc.c2.bias"].float())
    sd["cw3"].copy_(asd["enc.c3.weight"].reshape(32, 192).float())
    sd["cb3"].copy_(asd["enc.c3.bias"].float())
    sd["fw"].copy_(asd["enc.fc.weight"][:, perm].float())
    sd["fb"].copy_(asd["enc.fc.bias"].float())
    sd["w0"].copy_(asd["mlp.0.weight"].float())
    sd["b0"].copy_(asd["mlp.0.bias"].float())
    sd["wz"].copy_(asd["wz.weight"].float())
    sd["w1"].copy_(asd["mlp.2.weight"].float())
    sd["b1"].copy_(asd["mlp.2.bias"].float())
    sd["w2"].copy_(asd["mlp.4.weight"].float())
    sd["b2"].copy_(asd["mlp.4.bias"].float())
    sd["w3"].copy_(asd["mlp.6.weight"].float())
    sd["b3"].copy_(asd["mlp.6.bias"].float())
    high_net.load_state_dict(sd)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", type=Path, required=True)
    ap.add_argument("--deploy", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--mid_ckpt", type=Path, default=None)
    ap.add_argument("--high_ckpt", type=Path, default=None)
    ap.add_argument(
        "--high2_ckpt",
        type=Path,
        default=None,
        help="payload sprint expert (needs --set use_high2=1)",
    )
    ap.add_argument("--vest_ckpt", type=Path, default=None)
    ap.add_argument(
        "--wtx",
        action="store_true",
        help="Store batch-1 FC weights column-major for 2.5x Pi 4B speedup",
    )
    ap.add_argument("--set", nargs="*", default=[])
    args = ap.parse_args()

    ts = torch.jit.load(str(args.src), map_location="cpu").eval()
    ts2 = torch.jit.load(
        str(args.src), map_location="cpu"
    ).eval()  # distinct copy of the nets for high_net2
    ov = {
        "xf_mid_high": 40.0,
        "hold_ticks": 10.0,
        "slope_gallop_dn": 0.10,
    }
    for k in N5.DEFAULTS:
        if hasattr(ts, k):
            v = getattr(ts, k)
            if isinstance(v, (int, float, bool)):
                ov[k] = float(v)
    for kv in args.set:
        k, v = kv.split("=")
        ov[k] = float(v)
    pol = N5.from_composite(ts, ov, src2=ts2).eval()
    if args.mid_ckpt is not None:
        ck = torch.load(str(args.mid_ckpt), map_location="cpu", weights_only=False)
        asd = ck["actor_state_dict"]
        sd = pol.mid_net.state_dict()
        for idx in (0, 2, 4, 6):
            for p in ("weight", "bias"):
                sd[f"{idx}.{p}"].copy_(asd[f"mlp.{idx}.{p}"].float())
        pol.mid_net.load_state_dict(sd)
        print(f"[export] swapped mid_net from {args.mid_ckpt}", flush=True)
    if args.high_ckpt is not None:
        swap_high(pol.high_net, args.high_ckpt)
        print(f"[export] swapped high_net from {args.high_ckpt}", flush=True)
        swap_high(
            pol.high_net2, args.high_ckpt
        )  # default: high_net2 == high_net weights (inert)
    if args.high2_ckpt is not None:
        swap_high(pol.high_net2, args.high2_ckpt)
        print(f"[export] swapped high_net2 from {args.high2_ckpt}", flush=True)
    if args.vest_ckpt is not None:
        vck = torch.load(str(args.vest_ckpt), map_location="cpu", weights_only=False)
        vsd = pol.vest_net.state_dict()
        for k, v in vck["state_dict"].items():
            if k in vsd:
                vsd[k].copy_(v.float())
        pol.vest_net.load_state_dict(vsd)
        print(f"[export] swapped vest_net from {args.vest_ckpt}", flush=True)

    if args.wtx:
        high_b1 = ("fw", "w0", "wz", "w1", "w2", "w3")
        wtx_n = 0
        for name, t in list(pol.named_parameters()) + list(pol.named_buffers()):
            leaf = name.split(".")[-1]
            is_lin = t.dim() == 2 and (
                (leaf == "weight" and not name.startswith(("high_net.", "high_net2.")))
                or (name.startswith(("high_net.", "high_net2.")) and leaf in high_b1)
            )
            if is_lin:
                w = t.detach().clone()
                t.data = w.t().contiguous().t()
                assert (
                    t.shape == w.shape
                    and bool((t == w).all())
                    and t.t().is_contiguous()
                ), name
                wtx_n += 1
        print(
            f"[export] WTX column-major layout applied to {wtx_n} batch-1 FC matrices",
            flush=True,
        )

    scripted = torch.jit.script(pol)
    args.out.mkdir(parents=True, exist_ok=True)
    out_pt = args.out / "final.pt"
    scripted.save(str(out_pt))
    # Debug records hold the exporting machine's source paths; the submitted file must not carry them.
    removed_count = strip_debug_info(out_pt)
    print(f"[export] removed {removed_count} TorchScript debug records", flush=True)
    shutil.copy2(args.deploy, args.out / "deploy.yaml")
    # The copied policy_state block describes the source composite; rewrite it from final.pt.
    sync_deploy_state(out_pt, args.out / "deploy.yaml")

    torch.set_num_threads(1)
    m = torch.jit.load(str(out_pt), map_location="cpu").eval()
    if args.wtx:
        high_b1 = ("fw", "w0", "wz", "w1", "w2", "w3")
        kept = sum(
            1
            for name, t in list(m.named_parameters()) + list(m.named_buffers())
            if t.dim() == 2
            and (
                (name.split(".")[-1] == "weight" and not name.startswith(("high_net.", "high_net2.")))
                or (name.startswith(("high_net.", "high_net2.")) and name.split(".")[-1] in high_b1)
            )
            and t.t().is_contiguous()
        )
        print(
            f"[export] WTX reload verified: {kept} matrices have contiguous transpose",
            flush=True,
        )
    x = torch.zeros(1, 360)
    with torch.no_grad():
        y = m(x)
        assert y.shape == (1, 16) and torch.isfinite(y).all()
        for _ in range(10):
            m(x)
        t0 = time.perf_counter()
        for _ in range(100):
            m(x)
        ms = (time.perf_counter() - t0) * 10.0
    sha = hashlib.sha256(out_pt.read_bytes()).hexdigest()
    print(
        f"[export] {out_pt} sha256={sha[:16]} 1thr_mean={ms:.3f}ms ov={ov}", flush=True
    )


if __name__ == "__main__":
    main()
