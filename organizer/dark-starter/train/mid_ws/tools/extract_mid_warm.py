"""Extract the MID actor (mid_net) from the deployed composite policy/final.pt
into a checkpoint that train_sf.py --warm_start accepts.

Checkpoint format (matches rsl_rl 5.4.0 PPO.save / rlpkg runner.warm_start):
  actor_state_dict : MLPModel keys  mlp.{0,2,4,6}.{weight,bias} + distribution.std_param
  infos            : None  (rsl_rl OnPolicyRunner.load reads loaded_dict["infos"])
  iter             : 0
The critic is omitted: --fresh_critic makes the trainer load actor-only
(RLX_WARM_ACTOR_ONLY=1 -> load_cfg["critic"]=False), and the non-fresh path
already tolerates a missing critic_state_dict.

GaussianDistribution(std_type="scalar") stores the LINEAR std in std_param
(rsl_rl distribution.py: std = std_param.clamp(...)), so std_param = 0.22
directly; no log transform.
"""

import argparse
import hashlib
import os
from pathlib import Path

import torch

WS = Path(__file__).resolve().parents[2]
DEFAULT_SRC = WS / "policy" / "final.pt"
DEFAULT_DST = WS / "warm" / "mid_v3_from_final.pt"
STD_INIT = 0.22
N_ACT = 16
OBS_DIM = 360


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", type=Path, default=DEFAULT_SRC)
    ap.add_argument("--dst", type=Path, default=DEFAULT_DST)
    ap.add_argument("--std", type=float, default=STD_INIT)
    args = ap.parse_args()

    src_sha = sha256(args.src)
    print(f"[extract] src {args.src} sha256={src_sha}", flush=True)
    m = torch.jit.load(str(args.src), map_location="cpu").eval()
    sd = m.state_dict()
    mid = {
        k[len("mid_net.") :]: v.detach().clone().float().contiguous() for k, v in sd.items() if k.startswith("mid_net.")
    }
    expected = {f"{i}.{p}" for i in (0, 2, 4, 6) for p in ("weight", "bias")}
    if set(mid) != expected:
        raise SystemExit(f"[extract] ERROR: mid_net keys {sorted(mid)} != {sorted(expected)}")
    if mid["0.weight"].shape != (512, OBS_DIM) or mid["6.weight"].shape != (N_ACT, 128):
        raise SystemExit(f"[extract] ERROR: unexpected shapes {mid['0.weight'].shape} {mid['6.weight'].shape}")
    for k, v in mid.items():
        if not torch.isfinite(v).all():
            raise SystemExit(f"[extract] ERROR: non-finite {k}")

    actor = {f"mlp.{k}": v for k, v in mid.items()}
    actor["distribution.std_param"] = torch.full((N_ACT,), float(args.std), dtype=torch.float32)

    ck = {
        "actor_state_dict": actor,
        "infos": None,
        "iter": 0,
        "meta": {
            "source": str(args.src),
            "source_sha256": src_sha,
            "net": "mid_net",
            "std_init": float(args.std),
            "std_is_linear": True,
        },
    }
    args.dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = args.dst.with_name(args.dst.name + ".tmp")
    torch.save(ck, str(tmp))
    os.replace(tmp, args.dst)
    print(f"[extract] wrote {args.dst} ({args.dst.stat().st_size} B)", flush=True)
    print(f"[extract] actor keys: {sorted(actor)}", flush=True)
    print(
        f"[extract] std_param: shape={tuple(actor['distribution.std_param'].shape)} "
        f"min={float(actor['distribution.std_param'].min()):.4f} "
        f"max={float(actor['distribution.std_param'].max()):.4f}",
        flush=True,
    )
    print(f"[extract] sha256 {args.dst} = {sha256(args.dst)}", flush=True)


if __name__ == "__main__":
    main()
