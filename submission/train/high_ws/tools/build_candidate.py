#!/usr/bin/env python3
"""Build a candidate TorchScript composite by swapping in a MID actor checkpoint.

The base composite (V3 policy/final.pt or the V4 supervisor composite) is loaded with
torch.jit, the rsl_rl actor weights mlp.{0,2,4,6}.{weight,bias} from the checkpoint are
copied in place into the composite's mid_net.{0,2,4,6} parameters, and the result is
saved next to a copy of deploy.yaml and a manifest.json.

Verification (all asserted):
  (a) composite mid_net(x) == plain nn.Sequential(Linear, ELU, ...) built from the
      checkpoint on 1000 random rows, max abs diff < 1e-5;
  (b) every state_dict entry outside mid_net is byte-identical to the base;
  (c) a clean subprocess torch.jit.load()s the output and runs one forward on a zero
      (1, 360) obs, returning a finite (1, 16).
If the checkpoint is the warm start (warm/mid_v3_from_final.pt), every entry of the output
must also be byte-identical to the base ("identity build OK").
"""

import argparse
import datetime as dt
import hashlib
import json
import shutil
import subprocess
import sys
import time
from pathlib import Path

import torch

WS = Path(__file__).resolve().parents[2]
WARM_PATH = WS / "warm" / "mid_v3_from_final.pt"
DEFAULT_V3 = WS / "policy" / "final.pt"
DEFAULT_V4 = Path("./work/bundle/diag/v4_candidate/final.pt")
DEFAULT_DEPLOY = WS / "policy" / "deploy.yaml"
MLP_IDX = (0, 2, 4, 6)
OBS_DIM = 360
N_ACT = 16
ELU_HIDDEN = (512, 256, 128)  # from the MLP layout: 360 -> 512 -> 256 -> 128 -> 16


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def same_bytes(a: torch.Tensor, b: torch.Tensor) -> bool:
    if a.dtype != b.dtype or a.shape != b.shape:
        return False
    return torch.equal(a.reshape(-1).view(torch.uint8), b.reshape(-1).view(torch.uint8))


def mid_expected_shapes() -> dict:
    dims = (OBS_DIM,) + ELU_HIDDEN + (N_ACT,)
    shapes = {}
    for j, i in enumerate(MLP_IDX):
        shapes[f"{i}.weight"] = (dims[j + 1], dims[j])
        shapes[f"{i}.bias"] = (dims[j + 1],)
    return shapes


def load_checkpoint_mid(ckpt_path: Path) -> tuple[dict, dict]:
    ck = torch.load(str(ckpt_path), map_location="cpu", weights_only=True)
    if not isinstance(ck, dict) or "actor_state_dict" not in ck:
        raise SystemExit(f"[build] ERROR: {ckpt_path} has no actor_state_dict")
    actor = ck["actor_state_dict"]
    expected = {f"mlp.{k}" for k in mid_expected_shapes()}
    got = {k for k in actor if k.startswith("mlp.")}
    if got != expected:
        raise SystemExit(f"[build] ERROR: checkpoint mlp keys {sorted(got)} != {sorted(expected)}")
    mid = {}
    for k, shape in mid_expected_shapes().items():
        t = actor[f"mlp.{k}"].detach().clone().float().contiguous()
        if tuple(t.shape) != shape:
            raise SystemExit(f"[build] ERROR: mlp.{k} shape {tuple(t.shape)} != {shape}")
        if not torch.isfinite(t).all():
            raise SystemExit(f"[build] ERROR: non-finite mlp.{k}")
        mid[k] = t
    return mid, ck


def composite_mid_tensors(m: torch.jit.ScriptModule) -> dict:
    """Return {name: tensor} for every mid_net tensor (params and buffers) in a composite."""
    out = {}
    for name, t in list(m.named_parameters()) + list(m.named_buffers()):
        if name.startswith("mid_net."):
            out[name[len("mid_net.") :]] = t
    return out


def build(args) -> dict:
    t0 = time.time()
    base_path = Path(args.v4_path if args.base == "v4" else args.v3_path).resolve()
    ckpt_path = Path(args.mid_ckpt).resolve()
    out_dir = Path(args.out).resolve()
    if out_dir == (WS / "policy").resolve() or base_path == out_dir / "final.pt":
        raise SystemExit("[build] ERROR: refusing to write into policy/ or over the base")
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "final.pt"

    print(f"[build] base={args.base} {base_path} sha256={sha256(base_path)}", flush=True)
    print(f"[build] ckpt={ckpt_path} sha256={sha256(ckpt_path)}", flush=True)
    is_warm = ckpt_path == WARM_PATH.resolve() or (WARM_PATH.exists() and sha256(ckpt_path) == sha256(WARM_PATH))
    print(f"[build] warm start checkpoint: {is_warm}", flush=True)

    mid, ck = load_checkpoint_mid(ckpt_path)
    iteration = ck.get("iter") if isinstance(ck, dict) else None

    base = torch.jit.load(str(base_path), map_location="cpu").eval()
    base_mid = composite_mid_tensors(base)
    if set(base_mid) != {f"{k}" for k in mid_expected_shapes()}:
        raise SystemExit(f"[build] ERROR: base mid_net tensors {sorted(base_mid)} unexpected")
    for k, shape in mid_expected_shapes().items():
        if tuple(base_mid[k].shape) != shape:
            raise SystemExit(f"[build] ERROR: base mid_net.{k} shape {tuple(base_mid[k].shape)} != {shape}")

    # Swap weights in place. Keep a reference copy of the base state for verification.
    base_ref = torch.jit.load(str(base_path), map_location="cpu").eval().state_dict()
    with torch.no_grad():
        for k, t in mid.items():
            base_mid[k].copy_(t)
    print(f"[build] copied {len(mid)} mid_net tensors into base composite", flush=True)
    torch.jit.save(base, str(out_path))
    print(f"[build] wrote {out_path} sha256={sha256(out_path)}", flush=True)

    # Verification uses the saved file, not the in-memory object.
    out = torch.jit.load(str(out_path), map_location="cpu").eval()
    out_sd = out.state_dict()

    # (a) mid_net vs reference nn.Sequential built from the checkpoint.
    ref = torch.nn.Sequential(
        torch.nn.Linear(OBS_DIM, ELU_HIDDEN[0]),
        torch.nn.ELU(),
        torch.nn.Linear(ELU_HIDDEN[0], ELU_HIDDEN[1]),
        torch.nn.ELU(),
        torch.nn.Linear(ELU_HIDDEN[1], ELU_HIDDEN[2]),
        torch.nn.ELU(),
        torch.nn.Linear(ELU_HIDDEN[2], N_ACT),
    ).eval()
    with torch.no_grad():
        for j, i in enumerate(MLP_IDX):
            ref[2 * j].weight.copy_(mid[f"{i}.weight"])
            ref[2 * j].bias.copy_(mid[f"{i}.bias"])
        g = torch.Generator().manual_seed(0)
        x = torch.randn(1000, OBS_DIM, generator=g)
        diff_a = float((out.mid_net(x) - ref(x)).abs().max())
    print(f"[build] (a) mid_net vs checkpoint MLP max|diff| over 1000 rows = {diff_a:.3e}", flush=True)
    assert diff_a < 1e-5, f"(a) failed: {diff_a}"

    # (b) everything outside mid_net is byte-identical to the base.
    non_mid = [k for k in base_ref if not k.startswith("mid_net.")]
    assert set(out_sd) == set(base_ref), "(b) state_dict key sets differ"
    bad = [k for k in non_mid if not same_bytes(base_ref[k], out_sd[k])]
    assert not bad, f"(b) non-mid tensors changed: {bad[:5]}"
    print(f"[build] (b) {len(non_mid)} non-mid_net state entries bitwise identical to base", flush=True)

    # Identity check for warm start: everything (including mid_net) equal to base.
    identity_ok = None
    if is_warm:
        all_same = all(same_bytes(base_ref[k], out_sd[k]) for k in base_ref)
        identity_ok = all_same
        assert all_same, "warm-start build is not bitwise identical to base"
        print("[build] identity build OK", flush=True)

    # (c) clean-process reload and one forward on zeros.
    code = (
        "import torch,sys\n"
        f"m=torch.jit.load({str(out_path)!r},map_location='cpu').eval()\n"
        f"y=m(torch.zeros(1,{OBS_DIM}))\n"
        f"assert tuple(y.shape)==(1,{N_ACT}), y.shape\n"
        "assert torch.isfinite(y).all(), 'non-finite output'\n"
        "print('shape', tuple(y.shape), 'finite', True)\n"
    )
    r = subprocess.run([sys.executable, "-W", "ignore", "-c", code], capture_output=True, text=True)
    if r.returncode != 0:
        raise SystemExit(f"(c) clean reload failed:\n{r.stdout}\n{r.stderr}")
    print(f"[build] (c) clean-process reload OK: {r.stdout.strip()}", flush=True)

    deploy_src = Path(args.deploy).resolve()
    shutil.copyfile(deploy_src, out_dir / "deploy.yaml")
    manifest = {
        "base": args.base,
        "base_path": str(base_path),
        "base_sha256": sha256(base_path),
        "mid_ckpt": str(ckpt_path),
        "mid_ckpt_sha256": sha256(ckpt_path),
        "warm_start": is_warm,
        "iteration": int(iteration) if isinstance(iteration, (int, float)) else iteration,
        "output": str(out_path),
        "output_sha256": sha256(out_path),
        "deploy_src": str(deploy_src),
        "deploy_sha256": sha256(out_dir / "deploy.yaml"),
        "verification": {
            "a_max_abs_diff": diff_a,
            "b_non_mid_entries_identical": len(non_mid),
            "identity_build_ok": identity_ok,
            "c_clean_reload": r.stdout.strip(),
        },
        "built_at": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
        "build_seconds": round(time.time() - t0, 1),
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"[build] wrote {out_dir / 'manifest.json'} ({manifest['build_seconds']} s)", flush=True)
    return manifest


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mid_ckpt", required=True, type=Path, help="rsl_rl checkpoint (.pt)")
    ap.add_argument("--base", required=True, choices=["v3", "v4"])
    ap.add_argument("--out", required=True, type=Path, help="output directory")
    ap.add_argument("--v4_path", default=str(DEFAULT_V4))
    ap.add_argument("--v3_path", default=str(DEFAULT_V3))
    ap.add_argument("--deploy", default=str(DEFAULT_DEPLOY))
    args = ap.parse_args()
    build(args)


if __name__ == "__main__":
    main()
