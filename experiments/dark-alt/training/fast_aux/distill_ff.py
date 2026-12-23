"""DAgger distillation of a TorchScript teacher (training only) into one plain feed-forward network (FFPolicy).

The student starts from the teacher's own inner network weights; it learns whatever the teacher adds on top
(for example averaging or output limits), so the deployed file is one network with no wrapper. The student has
no state, so training is plain supervised regression on (observation, teacher action) pairs.

    python -m fast_aux.distill_ff --teacher T/final.pt --deploy T/deploy.yaml --out runs/ff --rounds 4
"""
import argparse
import dataclasses
import os
import shutil
import sys
import time
import zlib
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_k, "1")

import numpy as np
import torch

from fast_aux.ff_policy import FFPolicy, export, from_scripted
from fast_aux.paths import SUITE_REPO, assets_dir

WHEELS = [3, 7, 11, 15]
# Joint models of the suite's actuators (checked against its logged torque ratios: median 1.00 legs, 1.00 wheels).
_SCALE = torch.tensor([0.125, 0.25, 0.25, 5.0] * 4)
_SAT = torch.tensor([40.0, 40.0, 80.0, 14.0] * 4)
_VNL = torch.tensor([19.03, 19.03, 9.52, 45.0] * 4)
_WHEEL = torch.tensor([0.0, 0.0, 0.0, 1.0] * 4)


def torque_ratio(a: torch.Tensor, obs: torch.Tensor) -> torch.Tensor:
    """|torque| / available torque for each joint, from the action and the current frame (differentiable).

    Legs: 40 * (scale * a - q_rel) - 1.0 * dq. Wheels: 0.5 * (clip(5 a, +-40) - dq). Available torque falls
    linearly with speed in the torque's direction (DC motor curve)."""
    # term-major layout: take the newest frame of each term
    q_rel = obs[:, 90:250].reshape(-1, 10, 16)[:, -1]
    dq = obs[:, 250:410].reshape(-1, 10, 16)[:, -1] / 0.05
    sc, sat, vnl, wh = (t.to(a.device) for t in (_SCALE, _SAT, _VNL, _WHEEL))
    leg = 40.0 * (sc * a - q_rel) - dq
    wheel = 0.5 * (torch.clamp(sc * a, -40.0, 40.0) - dq)
    tau = wh * wheel + (1 - wh) * leg
    vc = 2.0 * vnl
    avail = torch.clamp(sat * (1 - torch.sign(tau) * torch.clamp(dq, -vc, vc) / vnl), min=0.0)
    avail = torch.minimum(avail, sat)
    return tau.abs() / (avail + 0.05)
COURSES = ("course_flat", "course_grass", "course_marble", "course_bumps_5cm", "course_bumps_10cm")


def build_jobs(round_idx: int, beta: float) -> list[dict]:
    if str(SUITE_REPO) not in sys.path:
        sys.path.insert(0, str(SUITE_REPO))
    from envsuite.scenarios import get_env
    from envsuite.suites import get_profile
    jobs = []
    for env_id in get_profile(None).env_ids:
        for t in get_env(env_id).trials:
            jobs.append(dict(env_id=env_id, trial=t.name, seed=round_idx, beta=beta))
    for env_id in COURSES:
        for s in range(4):
            jobs.append(dict(env_id=env_id, trial="dash", seed=100 * round_idx + s, beta=beta))
        for s in range(2):
            jobs.append(dict(env_id=env_id, trial="dash", seed=100 * round_idx + 50 + s, beta=beta,
                             payload_like="dash_standing_payload"))
    return jobs


def rollout(job: dict) -> dict:
    torch.set_num_threads(1)
    if str(SUITE_REPO) not in sys.path:
        sys.path.insert(0, str(SUITE_REPO))
    from envsuite.config import load_config
    from envsuite.policy import load_policy
    from envsuite.run import effective_contract
    from envsuite.scenarios import get_env, resolve_trial, trial_terrain
    from envsuite.sim import build_model, run_trial
    from envsuite.suites import get_profile

    prof = get_profile(None)
    p = load_policy(job["teacher"], deploy=job["deploy"], seed=job["seed"])
    teacher = torch.jit.load(job["teacher"], map_location="cpu").eval()
    # optional second teacher for the bump courses; it sees the command clipped to its own range
    bump = (torch.jit.load(job["bump_teacher"], map_location="cpu").eval()
            if job.get("bump_teacher") and job["env_id"].startswith("course_bumps") else None)
    student = torch.jit.load(job["student"], map_location="cpu").eval() if job.get("student") else None
    contract, _ = effective_contract(p.contract, prof, None)
    env = get_env(job["env_id"])
    t0 = next(t for t in env.trials if t.name == job["trial"])
    if job.get("payload_like"):
        t0 = dataclasses.replace(t0, payload=get_env(job["payload_like"]).trials[0].payload)
    from envsuite.suites import resolve_command_limits
    lim = resolve_command_limits(getattr(p.contract, "deploy_raw", None), None, {}, profile=prof)
    trial = resolve_trial(env, t0, lim.scale(), mrs=job.get("mrs", lim.vx_max))
    model = build_model(load_config(assets_dir()), env, trial.payload, profile=prof,
                        joint_names=contract.joint_names, terrain=trial_terrain(env, trial))
    rng = np.random.default_rng((job["seed"] * 7919 + zlib.crc32(f"{job['env_id']}/{job['trial']}".encode())) & 0x7FFFFFFF)
    beta = float(job["beta"])
    st = {"teacher": True, "rem": int(rng.integers(8, 24))}
    O, Y = [], []

    def act(obs):
        x = torch.as_tensor(np.asarray(obs, np.float32)).reshape(1, 600)
        with torch.no_grad():
            y = teacher(x)
            if bump is not None:
                xb = x.clone()
                xb[:, 0:30:3] = xb[:, 0:30:3].clamp(-0.5, 3.5)
                xb[:, 1:30:3] = xb[:, 1:30:3].clamp(-0.5, 0.5)
                xb[:, 2:30:3] = xb[:, 2:30:3].clamp(-0.5, 0.5)
                y = bump(xb)
            a = y
            if student is not None and beta < 1.0:
                st["rem"] -= 1
                if st["rem"] <= 0:
                    st["teacher"] = rng.random() < beta
                    st["rem"] = int(rng.integers(8, 40))
                if not st["teacher"]:
                    a = student(x)
        O.append(x[0].numpy().astype(np.float16)); Y.append(y[0].numpy().astype(np.float32))
        return a[0].numpy().astype(np.float64)

    p.act = act
    ts = (job["seed"] * 7919 + zlib.crc32(f"{job['env_id']}/{trial.name}".encode())) & 0x7FFFFFFF
    log = run_trial(model, env, trial, p, contract, rng_seed=ts, profile=prof)
    return dict(obs=np.stack(O) if O else np.zeros((0, 600), np.float16), y=np.stack(Y) if Y else np.zeros((0, 16), np.float32),
                tag=f"{job['env_id']}:{job['trial']}", term=str(log.termination))


def train(model: FFPolicy, data: list[dict], epochs: int, lr: float, wheel_w: float, device,
          torque_w: float = 0.0, torque_cap: float = 0.72) -> float:
    obs = torch.from_numpy(np.concatenate([d["obs"] for d in data])).float()
    y = torch.from_numpy(np.concatenate([d["y"] for d in data]))
    w = torch.ones(16); w[WHEELS] = wheel_w
    model.to(device).train(); w = w.to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-5)
    n, bs = len(obs), 4096
    steps = epochs * (n // bs + 1); k = 0; last = 0.0
    for ep in range(epochs):
        perm = torch.randperm(n)
        tot = 0.0
        for i in range(0, n, bs):
            idx = perm[i:i + bs]
            xb, yb = obs[idx].to(device), y[idx].to(device)
            for g in opt.param_groups:
                g["lr"] = lr * 0.5 * (1 + np.cos(np.pi * k / steps)); k += 1
            out = model(xb)
            loss = (((out - yb) ** 2) * w).mean()
            if torque_w > 0:
                loss = loss + torque_w * torch.relu(torque_ratio(out, xb) - torque_cap).pow(2).sum(-1).mean()
            opt.zero_grad(set_to_none=True); loss.backward(); opt.step()
            tot += float(loss) * len(idx)
        last = tot / n
        with torch.no_grad():
            xs = obs[:20000].to(device)
            rs = torque_ratio(model(xs), xs); rt = torque_ratio(y[:20000].to(device), xs)
        print(f"  epoch {ep + 1}/{epochs} loss {last:.6f} ({n:,} samples) share of joint-steps over 0.8: "
              f"student {float((rs > 0.8).float().mean()):.4f} teacher {float((rt > 0.8).float().mean()):.4f}", flush=True)
    return last


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--teacher", required=True)
    ap.add_argument("--deploy", required=True)
    ap.add_argument("--bump-teacher", default="", help="second teacher that labels the bump courses")
    ap.add_argument("--student0", default="", help="TorchScript student that drives in round 0 (default: teacher)")
    ap.add_argument("--beta0", type=float, default=1.0, help="teacher share of driving in round 0")
    ap.add_argument("--init", default="", help="TorchScript to take the starting weights from (default: teacher)")
    ap.add_argument("--out", default="runs/ff")
    ap.add_argument("--rounds", type=int, default=4)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--epochs", type=int, default=6)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--wheel-w", type=float, default=3.0)
    ap.add_argument("--keep", type=int, default=3, help="rounds of data kept")
    ap.add_argument("--torque-w", type=float, default=0.0, help="weight of the torque barrier (ratio above --torque-cap)")
    ap.add_argument("--torque-cap", type=float, default=0.72)
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = from_scripted(a.init or a.teacher)
    hist: list[list[dict]] = []
    student_pt = str(Path(a.student0).resolve()) if a.student0 else ""
    for r in range(a.rounds):
        t0 = time.time()
        beta = a.beta0 if r == 0 else max(0.2, 0.6 - 0.15 * r)
        jobs = [dict(j, teacher=str(Path(a.teacher).resolve()), deploy=str(Path(a.deploy).resolve()),
                     student=student_pt, bump_teacher=str(Path(a.bump_teacher).resolve()) if a.bump_teacher else "")
                for j in build_jobs(r, beta)]
        print(f"[round {r}] {len(jobs)} rollouts, beta {beta:.2f}", flush=True)
        with ProcessPoolExecutor(max_workers=a.workers) as ex:
            data = [d for d in ex.map(rollout, jobs, chunksize=1) if len(d["obs"]) > 8]
        bad = sum(d["term"] not in ("completed", "timeout", "course_end") for d in data)
        print(f"[round {r}] {sum(len(d['obs']) for d in data):,} steps, {bad} runs ended early, "
              f"{time.time() - t0:.0f} s", flush=True)
        hist = (hist + [data])[-a.keep:]
        train(model, [d for h in hist for d in h], a.epochs, a.lr, a.wheel_w, dev, a.torque_w, a.torque_cap)
        rd = out / f"r{r}"; rd.mkdir(exist_ok=True)
        export(model, str(rd / "final.pt"))
        shutil.copy(a.deploy, rd / "deploy.yaml")
        torch.save({"model": model.state_dict(), "round": r}, rd / "model.pt")
        student_pt = str((rd / "final.pt").resolve())
        print(f"[round {r}] exported {rd / 'final.pt'} ({(time.time() - t0) / 60:.1f} min)", flush=True)


if __name__ == "__main__":
    main()
