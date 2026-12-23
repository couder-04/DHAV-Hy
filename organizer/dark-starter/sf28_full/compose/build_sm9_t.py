#!/usr/bin/env python3
"""Build the deployable smooth-9 file: sprint net (+ no-op reset) -> lateral/yaw switch -> slew + standstill hold.
usage: build_sm9.py NET_DIR OUT_DIR [--acc_up 6 --acc_dn 25] [--no_lat]
"""
import argparse, os, shutil, subprocess, sys, tempfile
import torch
from torch import nn

TD = os.path.dirname(os.path.abspath(__file__))   # lat_sw.py and smooth_deploy.py live next to this file
SD = TD
COMP = os.path.join(TD, "..", "components")


class WithReset(nn.Module):
    def __init__(self, inner):
        super().__init__()
        self.inner = inner

    @torch.jit.export
    def reset(self):
        pass

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        return self.inner(obs)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("net"); ap.add_argument("out")
    ap.add_argument("--acc_up", type=float, default=6.0); ap.add_argument("--acc_dn", type=float, default=25.0)
    ap.add_argument("--no_lat", action="store_true"); ap.add_argument("--lat", default=""); ap.add_argument("--latargs", default="")
    ap.add_argument("--slew_max", type=float, default=1e9)
    a = ap.parse_args()
    tmp = tempfile.mkdtemp(prefix="sm9b_")
    inner = torch.jit.load(os.path.join(a.net, "final.pt"))
    sub = inner if hasattr(inner, "reset") else torch.jit.script(WithReset(inner))
    os.makedirs(f"{tmp}/sub"); sub.save(f"{tmp}/sub/final.pt")
    import yaml
    txt = open(os.path.join(a.net, "deploy.yaml")).read()
    dy = yaml.safe_load(txt)
    old = "  lin_vel_y:\n  - -0.2\n  - 0.2\n  ang_vel_z:\n  - -0.2\n  - 0.2\n"
    new = "  lin_vel_y:\n  - -0.5\n  - 0.5\n  ang_vel_z:\n  - -0.5\n  - 0.5\n"
    assert old in txt, "deploy.yaml twist_command layout changed"
    txt = txt.replace(old, new)
    assert yaml.safe_load(txt)["twist_command"]["ang_vel_z"] == [-0.5, 0.5]
    open(f"{tmp}/sub/deploy.yaml", "w").write(txt)
    shutil.copy(os.path.join(COMP, "sprint_agent.yaml"), f"{tmp}/sub/agent.yaml")
    stage = f"{tmp}/sub"
    if not a.no_lat:
        r = subprocess.run([sys.executable, os.path.join(TD, "lat_sw.py"), "--sub", stage,
                            "--lat", a.lat, "--out", f"{tmp}/lat"] + a.latargs.split(),
                           capture_output=True, text=True)
        print(r.stdout[-300:], r.stderr[-600:] if r.returncode else "")
        assert r.returncode == 0
        stage = f"{tmp}/lat"
    r = subprocess.run([sys.executable, os.path.join(SD, "smooth_deploy.py"), stage, a.out,
                        "--acc_up", str(a.acc_up), "--acc_dn", str(a.acc_dn), "--slew_max", str(a.slew_max)], capture_output=True, text=True)
    print("\n".join(l for l in r.stdout.splitlines() if "diff" in l or "fed" in l), r.stderr[-600:] if r.returncode else "")
    assert r.returncode == 0
    shutil.rmtree(tmp)
    print("built", a.out)


if __name__ == "__main__":
    main()
