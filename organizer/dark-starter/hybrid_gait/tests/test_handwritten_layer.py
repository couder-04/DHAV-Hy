"""Unit tests of tactics/handwritten_layer.py (no simulator, no weights). Run: python -m pytest tests -q  (or python this file)"""
import os, sys
import torch
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "tactics"))
import handwritten_layer as L


def test_remap_values():
    v = torch.tensor([-1.0, 0.0, 4.0, 5.0, 5.5, 6.0, 7.0, 9.0])
    out = L.remap_forward(v, 5.0, 1.5, 6.5)
    assert torch.allclose(out, torch.tensor([-1.0, 0.0, 4.0, 5.0, 5.75, 6.5, 6.5, 6.5]))


def test_cap5_saturates_at_five():
    v = torch.tensor([4.9, 5.0, 6.0, 9.0])
    out = L.remap_forward(v, 5.0, 0.0, 99.0)
    assert torch.allclose(out, torch.tensor([4.9, 5.0, 5.0, 5.0]))


def test_guards():
    cmd = torch.tensor([[-3.0, 1.0, 2.0], [2.0, -1.0, -2.0], [1.0, 0.2, 0.1]])
    out = L.guard_commands(cmd, -0.5, 0.5, 0.5)
    assert torch.allclose(out, torch.tensor([[-0.5, 0.5, 0.5], [2.0, -0.5, -0.5], [1.0, 0.2, 0.1]]))


def test_hold_gives_way_to_driver():
    psi = torch.zeros(2); psi_i = torch.zeros(2)
    wz_cmd = torch.tensor([0.0, 0.3]); v_ref = torch.tensor([3.0, 3.0])
    psi, psi_i, out = L.yaw_hold(psi, psi_i, torch.tensor([0.1, 0.1]), wz_cmd, v_ref, 0.02, 1.0, 0.25)
    assert abs(out[1].item() - 0.3) < 1e-6          # steering driver: command passes through
    assert out[0].item() < 0.0                      # hold pushes against the positive heading rate
    assert psi[1].item() == 0.0 and psi_i[1].item() == 0.0


def test_hold_off_below_speed():
    out = L.yaw_hold(torch.zeros(1), torch.zeros(1), torch.tensor([0.5]), torch.zeros(1), torch.tensor([0.2]), 0.02, 1.0, 0.25)[2]
    assert out.item() == 0.0


def test_heading_rate_flat_body():
    # level body: gravity (0, 0, -1) in the body frame -> heading rate = body z rate
    r = L.heading_rate(torch.tensor(0.3), torch.tensor(0.7), torch.tensor(0.0), torch.tensor(-1.0))
    assert abs(r.item() - 0.7) < 1e-6


if __name__ == "__main__":
    for n, f in list(globals().items()):
        if n.startswith("test_"):
            f(); print("ok", n)
