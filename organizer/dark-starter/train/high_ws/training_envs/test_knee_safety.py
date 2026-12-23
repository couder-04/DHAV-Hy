#!/usr/bin/env python3
"""Unit tests for sf28/train/knee_safety.py."""

from __future__ import annotations

import io
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from knee_safety import DEFAULT_CALF_Q, KneeSafety, clamp_calf_actions


def test_training_torchscript_parity() -> None:
    torch.manual_seed(42)
    n = 10_000
    a_calf = torch.randn(n, 4) * 3.0
    q_calf = torch.empty(n, 4).uniform_(-2.8, -0.3)
    dq_calf = torch.empty(n, 4).uniform_(-18.0, 18.0)
    q_def = torch.tensor(DEFAULT_CALF_Q, dtype=torch.float32).view(1, 4)

    ref = clamp_calf_actions(a_calf, q_calf, dq_calf, q_def)

    mod = KneeSafety()
    scripted = torch.jit.script(mod)
    buf = io.BytesIO()
    torch.jit.save(scripted, buf)
    buf.seek(0)
    loaded = torch.jit.load(buf)

    out_script = scripted(a_calf, q_calf, dq_calf)
    out_loaded = loaded(a_calf, q_calf, dq_calf)

    diff_script = float((ref - out_script).abs().max())
    diff_loaded = float((ref - out_loaded).abs().max())
    assert diff_script < 1e-6, f"scripted diff {diff_script} >= 1e-6"
    assert diff_loaded < 1e-6, f"loaded diff {diff_loaded} >= 1e-6"
    print(f"[PASS] parity on {n} states: script diff={diff_script:.2e}, loaded diff={diff_loaded:.2e}")


def test_extension_untouched() -> None:
    torch.manual_seed(7)
    n = 2_000
    a_calf = torch.empty(n, 4).uniform_(-20.0, 20.0)
    q_calf = torch.empty(n, 4).uniform_(-2.8, -0.3)
    dq_calf = torch.empty(n, 4).uniform_(0.0, 20.0)
    dq_calf[:100] = 0.0  # include exact zero velocity

    mod = torch.jit.script(KneeSafety())
    out = mod(a_calf, q_calf, dq_calf)
    diff = float((out - a_calf).abs().max())
    assert diff == 0.0, f"extension altered: max diff {diff}"
    print(f"[PASS] extension (dq >= 0) untouched: max diff={diff:.2e}")


def test_folding_protection() -> None:
    q_def = torch.tensor(DEFAULT_CALF_Q, dtype=torch.float32).view(1, 4)
    a_calf = torch.full((1, 4), -6.0)  # requests -1.44 - 1.5 = -2.94 rad
    q_calf = torch.full((1, 4), -2.0)
    dq_calf = torch.full((1, 4), -12.0)  # folding at 12 rad/s > 7.5 rad/s

    out = clamp_calf_actions(a_calf, q_calf, dq_calf, q_def)
    q_safe = q_def + 0.25 * out
    assert torch.all(q_safe >= -2.42 - 1e-6), f"violated floor: {q_safe}"
    assert torch.all(q_safe > q_calf), f"expected active braking above q_calf, got {q_safe}"
    print(f"[PASS] active braking at dq=-12 rad/s: q_safe={q_safe[0].tolist()}")


if __name__ == "__main__":
    test_training_torchscript_parity()
    test_extension_untouched()
    test_folding_protection()
