#!/usr/bin/env python3
"""Observation / action / actuator parity test. Runs on the laptop: numpy + MuJoCo + torch, no Isaac Sim.

Compares, to 1e-5:
  A. my pure observation builder (core/obs.py), fed the numbers an Isaac Sim script would see (world-frame angular
     velocity, wxyz quaternion), against the reference deploy-side builder `envsuite.contract.ObsBuilder` of
     sim2real-bench (the one the policy is evaluated with) over a 40-step random trajectory, 6-frame history included;
  B. the same quantities computed independently from MuJoCo itself (gyro sensor `imu_ang_vel`, rotation matrix,
     joint arrays) for random robot states;
  C. final.pt (stateful TorchScript) output for identical 360-vectors from both builders (deterministic after reset);
  D. action -> target mapping and the wheel torque limit against sim2real-bench's DCMotor, plus the P50 leg curve
     against the numbers read off the owner's plot.
The original mjlab observation manager is not importable here (mjlab is not installed), so the reference is the
sim2real-bench contract that was written against it; see README "What was verified".

    python scripts/obs_parity_test.py [--bench-path ../sim2real-bench] [--no-bench] [--no-policy]
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from core import actuator, obs  # noqa: E402

TOL = 1e-5
results: list[tuple[str, bool, str]] = []


def rec(name, ok, detail=""):
    results.append((name, bool(ok), detail))
    print(f"[{'PASS' if ok else 'FAIL'}] {name} {detail}")


def rand_quat(rng):
    q = rng.standard_normal(4)
    return q / np.linalg.norm(q)


def load_contract():
    robot = yaml.safe_load((ROOT / "configs/robot.yaml").read_text())
    return robot, obs.Contract(robot)


def test_against_bench(bench_path: Path, c: obs.Contract):
    sys.path.insert(0, str(bench_path))
    from envsuite.contract import Contract as BContract, ObsBuilder as BBuilder
    bc = BContract.from_deploy_yaml(ROOT / "assets/deploy.yaml")
    rec("bench contract: num_obs == 360", bc.num_obs == 360 == c.num_obs, f"({bc.num_obs})")
    rng = np.random.default_rng(0)
    ref, mine = BBuilder(bc), obs.History(c)
    worst = 0.0
    last = np.zeros(16)
    for step in range(40):
        quat = rand_quat(rng)
        w_world = rng.normal(0, 1.5, 3)
        w_body = obs.world_to_body(quat, w_world)
        g = obs.projected_gravity(quat)
        q = c.default + rng.normal(0, 0.3, 16)
        dq = rng.normal(0, 3.0, 16)
        cmd = rng.uniform([-1.5, -0.5, -0.5], [11, 0.5, 0.5])
        a_raw = rng.normal(0, 1.0, 16)
        # reference builder gets body-frame values directly (what the evaluator computes from MuJoCo)
        ref_obs = ref.push(cmd, w_body, g, np.where(c.is_wheel, 0.0, q - c.default), dq, last, np.zeros(3))
        frame = obs.build_frame(c, cmd, obs.world_to_body(quat, w_world), g, q, dq, last)
        my_obs = mine.push(frame)
        worst = max(worst, float(np.abs(ref_obs - my_obs).max()))
        last = a_raw
    rec("A. 360-vector vs sim2real-bench ObsBuilder (40 steps, history)", worst < TOL, f"max abs diff {worst:.2e}")
    # history semantics: first frame copied into all 6 slots
    h = obs.History(c)
    f0 = obs.build_frame(c, [1, 0, 0], [0, 0, 0], [0, 0, -1], c.default, np.zeros(16), np.zeros(16))
    v = h.push(f0)
    blocks = v.reshape(len(c.obs_order), 6, -1) if len({c.dims[n] for n in c.obs_order}) == 1 else None
    ok = True
    off = 0
    for n in c.obs_order:
        d = c.dims[n]
        seg = v[off:off + d * 6].reshape(6, d)
        ok &= bool(np.all(seg == seg[0]))
        off += d * 6
    rec("A2. first frame fills all 6 history slots, term-major", ok and off == 360)
    return BBuilder, bc


def test_against_mujoco(c: obs.Contract):
    import mujoco
    m = mujoco.MjModel.from_xml_path(str(ROOT / "assets/xmls/dhav1w.xml"))
    d = mujoco.MjData(m)
    rng = np.random.default_rng(1)
    jn = c.names
    qadr = [m.joint(n).qposadr[0] for n in jn]
    vadr = [m.joint(n).dofadr[0] for n in jn]
    sid = m.sensor("imu_ang_vel").id
    worst_w = worst_g = 0.0
    for _ in range(25):
        d.qpos[:] = m.qpos0
        d.qpos[3:7] = rand_quat(rng)                       # free joint quaternion (w, x, y, z)
        for a in qadr:
            d.qpos[a] = rng.uniform(-0.5, 0.5)
        d.qvel[:] = 0.0
        d.qvel[3:6] = rng.normal(0, 2.0, 3)                # MuJoCo free-joint angular velocity is in the BODY frame
        mujoco.mj_forward(m, d)
        gyro = d.sensordata[m.sensor_adr[sid]:m.sensor_adr[sid] + 3].copy()
        R = d.xmat[m.body("base").id].reshape(3, 3)       # body -> world
        w_world = R @ d.qvel[3:6]                          # what Isaac Sim reports (world frame)
        quat = d.qpos[3:7].copy()
        worst_w = max(worst_w, float(np.abs(obs.world_to_body(quat, w_world) - gyro).max()))
        worst_g = max(worst_g, float(np.abs(obs.projected_gravity(quat) - R.T @ np.array([0, 0, -1.0])).max()))
    rec("B1. body-frame angular velocity from world frame == MuJoCo gyro", worst_w < TOL, f"max abs diff {worst_w:.2e}")
    rec("B2. projected gravity == R^T (0,0,-1) from MuJoCo", worst_g < TOL, f"max abs diff {worst_g:.2e}")
    # known tilt: pitch 30 deg about +y tips +x down -> projected gravity (sin30, 0, -cos30)
    a = np.deg2rad(30.0)
    qp = [np.cos(a / 2), 0.0, np.sin(a / 2), 0.0]
    g = obs.projected_gravity(qp)
    rec("B3. +30 deg pitch gives (sin30, 0, -cos30)", np.allclose(g, [np.sin(a), 0, -np.cos(a)], atol=TOL), f"{np.round(g, 4)}")
    rec("B4. level robot gives (0, 0, -1)", np.allclose(obs.projected_gravity([1, 0, 0, 0]), [0, 0, -1], atol=TOL))
    # joint order: policy order must be resolvable by name in the MJCF
    rec("B5. all 16 policy joint names exist in the MJCF", all(n in [m.joint(i).name for i in range(m.njnt)] for n in jn))


def test_actions_and_actuators(c: obs.Contract, bench_path):
    raw = np.zeros(16)
    raw[:] = 1.0
    t = obs.action_to_targets(c, raw)
    exp = np.where(c.is_wheel, 5.0, c.default + np.tile([0.125, 0.25, 0.25, 0.0], 4))
    rec("D1. action -> targets (legs default+scale*a, wheels 5*a)", np.allclose(t, exp, atol=TOL))
    t2 = obs.action_to_targets(c, np.full(16, 50.0))
    rec("D2. wheel target clipped to +-45", np.allclose(t2[c.is_wheel], 45.0))
    t3 = obs.action_to_targets(c, np.full(16, -500.0))
    rec("D3. raw action clipped to +-100 before scaling", np.allclose(t3[~c.is_wheel], (c.default - 100 * c.action_scale)[~c.is_wheel]))
    # P50 curve against the plot: plateau 38.7 N.m, corner 9.9 rad/s, zero torque 24.3 rad/s
    rec("D4. P50 plateau", abs(float(actuator.p50_motoring(0.0)) - 38.71) < 1e-9)
    corner = float(np.max(np.arange(0, 24.3, 0.001)[actuator.p50_motoring(np.arange(0, 24.3, 0.001)) >= 38.71 - 1e-9]))
    rec("D5. P50 corner near 9.9 rad/s (plot title)", abs(corner - 9.9) < 0.1, f"corner {corner:.3f}")
    rec("D6. P50 torque ~0 at 24.3 rad/s and 0 above", float(actuator.p50_motoring(24.3)) < 0.2 and float(actuator.p50_motoring(30.0)) == 0.0,
        f"T(24.3)={float(actuator.p50_motoring(24.3)):.3f}")
    rec("D7. knee = 2 T(2w): plateau 77.42 and zero speed 12.15", abs(float(actuator.p50_knee(0.0)) - 77.42) < 1e-9 and float(actuator.p50_knee(12.2)) == 0.0)
    rec("D8. braking side mirrors motoring", np.allclose(actuator.p50_motoring(-15.0), actuator.p50_motoring(15.0)))
    lim = actuator.ActuatorLimits(c.kind, c.effort, yaml.safe_load((ROOT / "configs/robot.yaml").read_text())["joints"]["saturation"],
                                  yaml.safe_load((ROOT / "configs/robot.yaml").read_text())["joints"]["velocity_limit"])
    at0 = lim.limit(np.zeros(16))
    rec("D9. torque limit at 0 speed: hip/thigh 38.71, calf 77.42, wheel 14", np.allclose(at0, np.tile([38.71, 38.71, 77.42, 14.0], 4)))
    if bench_path:
        sys.path.insert(0, str(bench_path))
        from envsuite.contract import DCMotor
        dm = DCMotor(c.effort, np.asarray(yaml.safe_load((ROOT / "configs/robot.yaml").read_text())["joints"]["saturation"]),
                     np.asarray(yaml.safe_load((ROOT / "configs/robot.yaml").read_text())["joints"]["velocity_limit"]))
        rng = np.random.default_rng(3)
        worst = 0.0
        for _ in range(200):
            dq = rng.uniform(-50, 50, 16)
            tau = rng.uniform(-100, 100, 16)
            a = lim.clip(tau, dq)[c.is_wheel]
            b = dm.clip(tau, dq)[c.is_wheel]
            worst = max(worst, float(np.abs(a - b).max()))
        rec("D10. wheel torque limit == sim2real-bench DCMotor", worst < TOL, f"max abs diff {worst:.2e}")


def test_policy(c: obs.Contract, BBuilder, bc):
    import torch
    m = torch.jit.load(str(ROOT / "assets/final.pt"), map_location="cpu").eval()
    rng = np.random.default_rng(5)
    ref, mine = BBuilder(bc), obs.History(c)
    outs_a, outs_b = [], []
    seq = []
    last = np.zeros(16)
    for _ in range(30):
        quat = np.array([1.0, 0, 0, 0])                                   # level: keep the policy in a sane regime
        q = c.default + rng.normal(0, 0.05, 16)
        seq.append((rng.uniform([0, -0.2, -0.2], [2, 0.2, 0.2]), rng.normal(0, 0.05, 3), obs.projected_gravity(quat), q,
                    rng.normal(0, 0.5, 16)))
    def run(builder_push):
        ref.reset()
        mine.reset()
        if hasattr(m, "reset"):
            try:
                m.reset()
            except Exception:  # noqa: BLE001
                pass
        out, last = [], np.zeros(16)
        for cmd, w, g, q, dq in seq:
            x = builder_push(cmd, w, g, q, dq, last)
            with torch.no_grad():
                a = m(torch.from_numpy(x).float().unsqueeze(0))[0].numpy()
            out.append(a)
            last = a.astype(np.float64)
        return np.array(out)
    a1 = run(lambda cmd, w, g, q, dq, last: ref.push(cmd, w, g, np.where(c.is_wheel, 0.0, q - c.default), dq, last, np.zeros(3)))
    a2 = run(lambda cmd, w, g, q, dq, last: mine.push(obs.build_frame(c, cmd, w, g, q, dq, last)))
    rec("C1. final.pt output identical for the same 360-vectors (30-step closed loop)", float(np.abs(a1 - a2).max()) < TOL,
        f"max abs diff {float(np.abs(a1 - a2).max()):.2e}")
    # determinism after reset
    a3 = run(lambda cmd, w, g, q, dq, last: ref.push(cmd, w, g, np.where(c.is_wheel, 0.0, q - c.default), dq, last, np.zeros(3)))
    rec("C2. final.pt is deterministic after reset", float(np.abs(a1 - a3).max()) < TOL)
    rec("C3. output shape (16,)", a1.shape[1] == 16)


def test_policy_only(c: obs.Contract):
    """Without sim2real-bench (e.g. on the instance): final.pt shape and determinism through my builder alone."""
    import torch
    m = torch.jit.load(str(ROOT / "assets/final.pt"), map_location="cpu").eval()
    rng = np.random.default_rng(5)
    seq = [(rng.uniform([0, -0.2, -0.2], [2, 0.2, 0.2]), rng.normal(0, 0.05, 3), np.array([0.0, 0.0, -1.0]),
            c.default + rng.normal(0, 0.05, 16), rng.normal(0, 0.5, 16)) for _ in range(30)]
    def run():
        h = obs.History(c)
        m.reset()
        out, last = [], np.zeros(16)
        for cmd, w, g, q, dq in seq:
            x = h.push(obs.build_frame(c, cmd, w, g, q, dq, last))
            with torch.no_grad():
                a = m(torch.from_numpy(x).float().unsqueeze(0))[0].numpy()
            out.append(a)
            last = a.astype(np.float64)
        return np.array(out)
    a1, a2 = run(), run()
    rec("C4. final.pt output shape (16,) and deterministic after reset (no bench)", a1.shape[1] == 16 and float(np.abs(a1 - a2).max()) < TOL)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bench-path", default=str(ROOT.parent / "sim2real-bench"))
    ap.add_argument("--no-bench", action="store_true")
    ap.add_argument("--no-policy", action="store_true")
    a = ap.parse_args()
    robot, c = load_contract()
    rec("contract: 60-dim frame, 360-dim vector", c.one_step == 60 and c.num_obs == 360)
    BBuilder = bc = None
    bench = None if a.no_bench else Path(a.bench_path)
    if bench and not bench.exists():
        print(f"bench path {bench} not found; use --bench-path or --no-bench"); return 2
    if bench:
        BBuilder, bc = test_against_bench(bench, c)
    test_against_mujoco(c)
    test_actions_and_actuators(c, bench)
    if not a.no_policy:
        if BBuilder is not None:
            test_policy(c, BBuilder, bc)
        else:
            test_policy_only(c)
    bad = [r for r in results if not r[1]]
    print(f"\n{len(results) - len(bad)}/{len(results)} checks passed")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
