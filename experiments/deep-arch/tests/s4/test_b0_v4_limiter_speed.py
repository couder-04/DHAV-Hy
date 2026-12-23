"""Temporary baseline latency check — will be expanded to the full B0 v4 test suite."""

import statistics
import sys
import time
from dataclasses import replace
from pathlib import Path

import torch

from deep.s2.streaming_export import export_streaming
from deep.s3.limiter.config import B0Formulas
from deep.s3.limiter.export import script_limiter
from deep.s3.limiter.limiter import S3Limiter
from tests.s3.limiter_fixtures import level_frame, make_config, nominal_belief


def _bench_ms(fn, *, warmup: int = 100, iters: int = 1000) -> tuple[float, float]:
    with torch.inference_mode():
        for _ in range(warmup):
            fn()
        times_ms = []
        for _ in range(iters):
            start = time.perf_counter()
            fn()
            times_ms.append((time.perf_counter() - start) * 1000.0)
    times_ms.sort()
    return statistics.median(times_ms), times_ms[int(0.99 * len(times_ms))]


def run(out: Path) -> list[tuple[str, str, str]]:
    torch.set_num_threads(1)
    out.mkdir(parents=True, exist_ok=True)
    config = replace(make_config(), b0=B0Formulas(torque_headroom_margin=0.0))
    limiter = script_limiter(S3Limiter(config, 1).eval())
    mean, sigma, prob = nominal_belief(1)
    spread = torch.zeros_like(mean)
    frame = level_frame(1)
    cmd = torch.tensor([[5.0, 0.0, 0.0]])

    med, p99 = _bench_ms(lambda: limiter(cmd, (mean, sigma, prob), spread, frame))
    print(f"BEFORE S3Limiter scripted (B0, b=1): med={med:.4f} ms, p99={p99:.4f} ms")

    eager = S3Limiter(config, 1).eval()
    holds = (torch.zeros(1, dtype=torch.bool), torch.zeros(1, dtype=torch.bool))
    caps_now = eager.envelope((mean, sigma), frame, eager.governor.command, holds)
    for label, fn in (
        ("envelope", lambda: eager.envelope((mean, sigma), frame, eager.governor.command, holds)),
        ("torque_available", lambda: eager.torque_available(mean, sigma, frame)),
        ("torque_margin_speed", lambda: eager.torque_margin_speed(caps_now[:, 0], mean, sigma, frame)),
        ("govern", lambda: eager._govern(cmd, caps_now)),
        ("safe_mode", lambda: eager.safe_mode(spread, eager.last_risk_upper)),
        ("push_hold", lambda: eager.push_hold(prob[:, eager.push_column])),
        ("target", lambda: eager._target(cmd, caps_now)),
    ):
        m, p = _bench_ms(fn, warmup=50, iters=500)
        print(f"  eager {label}: med={m:.4f} ms, p99={p:.4f} ms")

    final_pt = Path("../deep_work/vast_s4/b0v3_backup/checkpoint_tests_b0v3/update-000040/policy/final.pt")
    if final_pt.exists():
        policy = torch.jit.load(str(final_pt), map_location="cpu").eval()
        obs_dim = 60 * int(policy.history_ticks)
        obs = torch.zeros(1, obs_dim)
        m_full, p_full = _bench_ms(lambda: policy(obs), warmup=50, iters=500)
        print(f"BEFORE b0v3 final.pt (obs={obs_dim}, b=1): med={m_full:.4f} ms, p99={p_full:.4f} ms")
        frames = torch.zeros(1, int(policy.history_ticks), 60)
        m_s2, p_s2 = _bench_ms(lambda: policy.s2_network(frames), warmup=50, iters=500)
        print(f"  b0v3 policy.s2_network: med={m_s2:.4f} ms, p99={p_s2:.4f} ms")
        belief, sp = policy.s2_network(frames)
        m_bv, p_bv = _bench_ms(lambda: policy.belief_view(belief), warmup=50, iters=500)
        print(f"  b0v3 policy.belief_view: med={m_bv:.4f} ms, p99={p_bv:.4f} ms")
        bv = policy.belief_view(belief)
        m_s3, p_s3 = _bench_ms(lambda: policy.limiter(cmd, bv, sp, frame), warmup=50, iters=500)
        print(f"  b0v3 policy.limiter: med={m_s3:.4f} ms, p99={p_s3:.4f} ms")
        obs210 = torch.zeros(1, 210)
        m_act, p_act = _bench_ms(lambda: policy.actor(obs210), warmup=50, iters=500)
        print(f"  b0v3 policy.actor: med={m_act:.4f} ms, p99={p_act:.4f} ms")

    s2_run = Path("../deep_work/s2_N1_s0_run")
    if (s2_run / "checkpoint/best.pt").exists():
        s2_pt = out / "s2_before.pt"
        export_streaming(s2_run, s2_pt, device="cpu")
        s2_mod = torch.jit.load(str(s2_pt), map_location="cpu").eval()
        ch = torch.zeros(1, int(s2_mod.n_channels))
        m_s2e, p_s2e = _bench_ms(lambda: s2_mod(ch), warmup=50, iters=500)
        print(f"BEFORE S2 streaming export (s2_N1_s0_run, b=1): med={m_s2e:.4f} ms, p99={p_s2e:.4f} ms")

    return [("baseline_profile", "pass", "")]


if __name__ == "__main__":
    out_dir = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("/tmp/deep-swarm-b0opt")
    for name, status, note in run(out_dir):
        print(f"[{status}] {name}" + (f"\n{note}" if note else ""))
