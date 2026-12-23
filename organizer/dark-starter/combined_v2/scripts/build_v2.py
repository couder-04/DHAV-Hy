"""Reproduce the combined_v2 submission policy from trained checkpoints or component policies.

Full training lineage (run inside scripts/mk9 with ROBOT_ROOT set to the robot assets root):
  1. Base policy (cand_a8_100):
       MK9_CFG=../cfg/stage1.json python train.py --run_name stage1 ...
       MK9_CFG=../cfg/stage2.json python train.py --run_name stage2 --warm_start ../logs/stage1/model_last.pt ...
       MK9_CFG=../cfg/adapt.json  python train.py --run_name adapt  --warm_start ../logs/stage2/model_last.pt ...
       ... through cfg/adapt3.json .. cfg/adapt8.json -> base model_100.pt
       MK9_CFG=../cfg/adapt8.json python export_release.py <base_ckpt> <base_out> --slew 2 3 --vx_cap 3.0
  2. Sprint branch (sprint_h2_300):
       MK9_CFG=../cfg/distill.json python distill.py --warm_start <base_ckpt> --teacher <teacher.pt> --out ../logs/distill ...
       MK9_CFG=../cfg/sprint_s2a.json -> sprint_s2b.json -> sprint_s2c.json -> sprint_h1.json -> sprint_h2.json -> sprint model_300.pt
       MK9_CFG=../cfg/sprint_h2.json python export_release.py <sprint_ckpt> <sprint_out> --vx_cap 6.0
  3. Assemble merged_v3 router + combined_v2 wrapper (this script automates step 3):
       python build_v2.py --base-policy <base/policy.pt> --base-ckpt <base/model_100.pt> --base-cfg cfg/adapt8.json \
                          --sprint-policy <sprint/policy.pt> --hg-policy <hg_final.pt> --out ../submission/policy.pt
"""

from __future__ import annotations

import argparse
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent


def run(cmd: list[str]) -> None:
    print("+", " ".join(cmd), flush=True)
    subprocess.run(cmd, check=True, cwd=str(HERE))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--base-policy", required=True, help="Exported base policy.pt (cand_a8_100)")
    ap.add_argument("--base-ckpt", required=True, help="Base training checkpoint model_100.pt (for PayloadHead)")
    ap.add_argument("--base-cfg", default=str(HERE / "cfg" / "adapt8.json"), help="Base MK9_CFG JSON")
    ap.add_argument("--sprint-policy", required=True, help="Exported sprint policy.pt (sprint_h2_300)")
    ap.add_argument("--hg-policy", required=True, help="Fast hybrid-gait TorchScript policy.pt")
    ap.add_argument("--out", required=True, help="Output identity-stripped combined_v2 policy.pt")
    ap.add_argument("--pl-max", type=float, default=3.0, help="Payload gate threshold (v2 uses 3.0)")
    args = ap.parse_args()

    base_policy = str(Path(args.base_policy).resolve())
    base_ckpt = str(Path(args.base_ckpt).resolve())
    base_cfg = str(Path(args.base_cfg).resolve())
    sprint_policy = str(Path(args.sprint_policy).resolve())
    hg_policy = str(Path(args.hg_policy).resolve())
    out_path = str(Path(args.out).resolve())

    py = sys.executable
    with tempfile.TemporaryDirectory() as td:
        td_p = Path(td)
        shimmed = td_p / "sprint_shimmed.pt"
        mirrored = td_p / "sprint_mirror.pt"
        merged_raw = td_p / "merged_raw.pt"
        merged_v3 = td_p / "merged_v3.pt"
        combo_raw = td_p / "combo_raw.pt"
        combo_cfg = td_p / "combo_cfg.pt"

        run([py, "merged/kd_shim.py", sprint_policy, str(shimmed),
             "--kd_trained", "1.0", "0.5", "0.3", "--kd_file", "1.0", "1.0", "1.0"])
        run([py, "merged/mirror_alt.py", str(shimmed), str(mirrored), "--period", "-1.0"])
        run([py, "merged/router.py", base_policy, str(mirrored), str(merged_raw),
             "--base_ckpt", base_ckpt, "--base_cfg", base_cfg, "--track"])
        run([py, "merged/configure.py", str(merged_raw), str(merged_v3),
             "--set", "HEAD_K=2.0", "HEAD_MAX=0.3", "TRACK=1.0", "TRACK_MIN=3.5",
             "PL_MAX=6.3", "HEAD_KI=0.3", "LINE_L=6.0", "WHEEL_STEER=1.5",
             "LEAD_CTRL=1.0", "LEAD_Y=0.5", "LEAD_DWELL=150", "LEAD_TILT=10.0", "BETA_W=0.0"])
        run([py, "merged/combo.py", str(merged_v3), hg_policy, str(combo_raw)])
        run([py, "merged/combo_configure.py", str(combo_raw), str(combo_cfg), "--set", f"PL_MAX={args.pl_max}"])
        run([py, "strip_policy.py", str(combo_cfg), out_path])


if __name__ == "__main__":
    main()
