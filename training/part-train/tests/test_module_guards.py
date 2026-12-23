"""Checks the claims of tactics/handwritten_layer.py against the real exported file.
usage: python tests/test_module_guards.py submission/final.pt [cap]      (cap = forward command saturation to test, default 8.0)

Two fresh copies of the module see the same random observation history except for the command channel. If the guard/remap
works, outputs must be identical when the two commands differ only above a saturation or outside a guarded range."""
from pathlib import Path
import sys
import torch

OBS = 360
H = OBS // 60


def check_module_guards(path: str, cap: float = 8.0) -> bool:
    def run(cmd, steps=60, seed=0):
        torch.manual_seed(seed)
        m = torch.jit.load(path, map_location="cpu").eval()
        outs = []
        for _ in range(steps):
            o = torch.randn(1, OBS) * 0.2
            o[:, 0 : 3 * H : 3] = cmd[0]
            o[:, 1 : 3 * H : 3] = cmd[1]
            o[:, 2 : 3 * H : 3] = cmd[2]
            outs.append(m(o))
        return torch.cat(outs)

    def same(a, b, tag):
        d = (run(a) - run(b)).abs().max().item()
        print(f"{tag:<44s} max |diff| {d:.2e}", "OK" if d < 1e-6 else "DIFFERENT")
        return d < 1e-6

    ok = True
    ok &= same((cap + 0.5, 0, 0.0), (cap, 0, 0.0), f"forward command {cap + 0.5} == {cap} (saturation)")
    ok &= same((9.0, 0, 0.0), (cap, 0, 0.0), f"forward command 9.0 == {cap}")
    ok &= same((1.0, 1.0, 0.0), (1.0, 0.5, 0.0), "lateral 1.0 == 0.5 (guard)")
    ok &= same((1.0, 0, 2.0), (1.0, 0, 0.5), "yaw 2.0 == 0.5 (guard)")
    ok &= same((-2.0, 0, 0.0), (-0.5, 0, 0.0), "reverse -2.0 == -0.5 (guard)")
    d = (run((3.0, 0, 0.0)) - run((4.0, 0, 0.0))).abs().max().item()
    print(f"{'control: forward 3.0 vs 4.0 differ':<44s} max |diff| {d:.2e}", "OK" if d > 1e-3 else "NO EFFECT?")
    ok &= d > 1e-3
    print("ALL OK" if ok else "FAILED")
    return ok


def test_submission_module_guards():
    pt = Path(__file__).resolve().parents[1] / "submission" / "final.pt"
    assert check_module_guards(str(pt), cap=8.0)


if __name__ == "__main__":
    p = sys.argv[1]
    c = float(sys.argv[2]) if len(sys.argv) > 2 else 8.0
    sys.exit(0 if check_module_guards(p, c) else 1)
