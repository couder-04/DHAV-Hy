import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from fast_aux.model import StudentPolicy, load_expanding
from fast_aux.export_student import export_student
from fast_aux.collector import collect_round
from fast_aux.stateful_tbptt import train_epoch_stateful_tbptt, GpuStreamBank


def prepare_trajectories(trajectories: list[dict], psi_scale: float = 1.0, yh_scale: float = 1.0, dash_w: float = 1.5, evalbox_w: float = 1.0, farm_w: float = 1.0) -> tuple[list[dict], np.ndarray]:
    """Precompute per-step importance weights and trajectory sampling probabilities.

    psi_scale multiplies the heading target lat[:, 4] (raw values are about 0.01 rad, far smaller than the
    phase targets), so the auxiliary loss actually sees heading errors. Training-only: the head is not exported.
    """
    valid = []
    traj_weights = []
    for tr in trajectories:
        obs = tr["obs"]
        lat = tr["lat"]
        tag = tr.get("tag", "")
        T = len(obs)
        if T < 24:
            continue

        step_w = np.ones(T, dtype=np.float32)
        step_w[:12] = 3.0  # Strong supervision on episode start / reset frames
        # Climb mode active (cm > 0.1) or stall counter active (stall > 0.05)
        climb_mask = (lat[:, 9] > 0.1) | (lat[:, 13] > 0.05)
        step_w[climb_mask] *= 2.2
        # High-speed braking active (hbt > 0 or sdn > 0)
        brake_mask = (lat[:, 20] > 0.01) | (lat[:, 21] > 0.01)
        step_w[brake_mask] *= 2.5 * float(os.environ.get("BRAKE_W", "1"))
        # Reverse tilt lock active (rlk > 0)
        rev_mask = lat[:, 22] > 0.01
        step_w[rev_mask] *= 2.5
        if "evalbox" in tag:
            step_w *= evalbox_w
        elif "envsuite:course_" in tag:
            # bump courses vs smooth courses can be weighted apart (env BUMP_W, SMOOTH_W)
            step_w *= farm_w * (float(os.environ.get("BUMP_W", "1")) if "course_bumps" in tag
                                else float(os.environ.get("SMOOTH_W", "1")))
        elif "dash_standing" in tag:
            step_w *= dash_w
        elif "stoptest" in tag:
            step_w *= 1.5
        elif "envsuite:cmd_sweep_flat" in tag or "envsuite:top_speed_fine" in tag:
            step_w *= float(os.environ.get("SWEEP_W", "1"))  # the suite's speed-tracking chain
        elif "speedturn" in tag or "brake_steer" in tag:
            step_w *= farm_w
        elif "stairs" in tag or "sidestep" in tag or "turn" in tag:
            step_w *= 1.3

        if psi_scale != 1.0 or yh_scale != 1.0:
            lat = lat.copy()
            lat[:, 4] *= psi_scale
            lat[:, 5] *= yh_scale
        tr_copy = dict(obs=obs, act=tr["act"], lat=lat, step_w=step_w, tag=tag, T=T)
        valid.append(tr_copy)
        traj_weights.append(float(step_w.sum()))

    probs = np.array(traj_weights, dtype=np.float64)
    probs /= probs.sum()
    return valid, probs


def sample_bptt_batch(
    trajs: list[dict],
    probs: np.ndarray,
    batch_size: int,
    seq_len: int,
    burn_in: int,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Sample a batch of (B, total_len, ...) on the fly with zero large-array overhead.

    total_len = burn_in + seq_len.
    Three sequence modes per batch:
      1. Episode-start sequences (25%): start at t=0 (no burn-in needed; padded at end if T < total_len).
      2. Cross-episode boundary sequences (25%): tail of traj A concatenated with head of traj B (tests auto-reset).
      3. Mid-episode sequences (50%): start at t=s with `burn_in` preceding steps (w=0 on burn-in) so GRU warms up.
    """
    total_len = burn_in + seq_len
    obs_b = np.zeros((batch_size, total_len, 600), dtype=np.float32)
    act_b = np.zeros((batch_size, total_len, 16), dtype=np.float32)
    lat_b = np.zeros((batch_size, total_len, 24), dtype=np.float32)
    w_b = np.zeros((batch_size, total_len), dtype=np.float32)
    is_start_b = np.zeros(batch_size, dtype=bool)

    chosen = rng.choice(len(trajs), size=batch_size, replace=True, p=probs)
    chosen_b = rng.choice(len(trajs), size=batch_size, replace=True, p=probs)

    for i in range(batch_size):
        tr = trajs[chosen[i]]
        T = tr["T"]
        u = rng.random()

        if u < 0.25 or T <= seq_len:
            # Mode 1: Episode-start sequence (t = 0 .. total_len)
            is_start_b[i] = True
            take = min(T, total_len)
            obs_b[i, :take] = tr["obs"][:take]
            act_b[i, :take] = tr["act"][:take]
            lat_b[i, :take] = tr["lat"][:take]
            w_b[i, :take] = tr["step_w"][:take]
            if take < total_len:
                obs_b[i, take:] = tr["obs"][take - 1]
                act_b[i, take:] = tr["act"][take - 1]
                lat_b[i, take:] = tr["lat"][take - 1]
                w_b[i, take:] = 0.0

        elif u < 0.50:
            # Mode 2: Cross-episode concatenation (tail of tr + head of tr2)
            tr2 = trajs[chosen_b[i]]
            T2 = tr2["T"]
            len_a = int(rng.integers(burn_in + 20, total_len - 30))
            len_a = min(len_a, T)
            len_b = min(total_len - len_a, T2)

            obs_b[i, :len_a] = tr["obs"][T - len_a : T]
            act_b[i, :len_a] = tr["act"][T - len_a : T]
            lat_b[i, :len_a] = tr["lat"][T - len_a : T]
            w_b[i, :len_a] = tr["step_w"][T - len_a : T]
            w_b[i, :burn_in] = 0.0  # Burn-in on traj A so hx is realistic before episode boundary

            obs_b[i, len_a : len_a + len_b] = tr2["obs"][:len_b]
            act_b[i, len_a : len_a + len_b] = tr2["act"][:len_b]
            lat_b[i, len_a : len_a + len_b] = tr2["lat"][:len_b]
            w_b[i, len_a : len_a + len_b] = tr2["step_w"][:len_b]
            # Extra supervision right after episode boundary so GRU flushes old hx immediately
            boundary_end = min(len_a + len_b, len_a + 16)
            w_b[i, len_a:boundary_end] *= 2.5

            used = len_a + len_b
            if used < total_len:
                obs_b[i, used:] = obs_b[i, used - 1]
                act_b[i, used:] = act_b[i, used - 1]
                lat_b[i, used:] = lat_b[i, used - 1]
                w_b[i, used:] = 0.0

        else:
            # Mode 3: Mid-episode window with exact burn-in warm-up
            if T >= total_len:
                s = int(rng.integers(0, T - total_len + 1))
                obs_b[i] = tr["obs"][s : s + total_len]
                act_b[i] = tr["act"][s : s + total_len]
                lat_b[i] = tr["lat"][s : s + total_len]
                w_b[i] = tr["step_w"][s : s + total_len]
                if s == 0:
                    is_start_b[i] = True
                else:
                    w_b[i, :burn_in] = 0.0
            else:
                s = int(rng.integers(0, max(1, T - seq_len)))
                take = T - s
                obs_b[i, :take] = tr["obs"][s : s + take]
                act_b[i, :take] = tr["act"][s : s + take]
                lat_b[i, :take] = tr["lat"][s : s + take]
                w_b[i, :take] = tr["step_w"][s : s + take]
                if s == 0:
                    is_start_b[i] = True
                else:
                    w_b[i, : min(burn_in, take // 3)] = 0.0
                obs_b[i, take:] = tr["obs"][-1]
                act_b[i, take:] = tr["act"][-1]
                lat_b[i, take:] = tr["lat"][-1]
                w_b[i, take:] = 0.0

    return obs_b, act_b, lat_b, w_b, is_start_b


def train_epoch_bptt(
    model: StudentPolicy,
    optimizer: torch.optim.Optimizer,
    trajs: list[dict],
    probs: np.ndarray,
    device: torch.device,
    batches_per_epoch: int = 80,
    batch_size: int = 64,
    seq_len: int = 140,
    burn_in: int = 28,
    last_act_noise: float = 0.03,
    rng: np.random.Generator | None = None,
) -> dict[str, float]:
    if rng is None:
        rng = np.random.default_rng()

    total_act_loss = 0.0
    total_lat_loss = 0.0
    joint_w = torch.tensor([1.0, 1.2, 1.2, 0.85] * 4, device=device, dtype=torch.float32).view(1, 1, 16)

    model.train()
    prev_final_hx = None

    for _ in range(batches_per_epoch):
        obs_np, act_np, lat_np, w_np, starts_np = sample_bptt_batch(
            trajs, probs, batch_size, seq_len, burn_in, rng
        )
        obs_b = torch.from_numpy(obs_np).to(device, non_blocking=True)
        act_b = torch.from_numpy(act_np).to(device, non_blocking=True)
        lat_b = torch.from_numpy(lat_np).to(device, non_blocking=True)
        w_b = torch.from_numpy(w_np).to(device, non_blocking=True).unsqueeze(-1)
        starts_b = torch.from_numpy(starts_np).to(device, non_blocking=True)

        if last_act_noise > 0.0:
            la = obs_b[:, :, 410:570]
            non_zero_mask = (la.abs().sum(dim=-1, keepdim=True) > 1e-6).float()
            obs_b = obs_b.clone()
            obs_b[:, :, 410:570] = la + torch.randn_like(la) * last_act_noise * non_zero_mask

        hx_init = torch.zeros(batch_size, model.hidden_dim, device=device)
        if prev_final_hx is not None:
            rand_mask = (torch.rand(batch_size, 1, device=device) < 0.65) & starts_b.unsqueeze(-1)
            hx_init = torch.where(rand_mask, prev_final_hx.detach(), hx_init)
        else:
            rand_mask = (torch.rand(batch_size, 1, device=device) < 0.5) & starts_b.unsqueeze(-1)
            hx_init = torch.where(rand_mask, torch.randn_like(hx_init) * 0.4, hx_init)

        act_pred, lat_pred, _, final_hx = model.forward_sequence(obs_b, hx_init=hx_init)
        prev_final_hx = final_hx.detach()

        w_sum = w_b.sum().clamp(min=1.0)
        diff_act = (act_pred - act_b) * joint_w
        loss_huber = F.smooth_l1_loss(diff_act, torch.zeros_like(diff_act), beta=0.2, reduction="none")
        loss_mse = diff_act.pow(2)
        act_loss = ((0.7 * loss_huber + 0.3 * loss_mse) * w_b).sum() / (w_sum * 16.0)

        lat_loss = (F.smooth_l1_loss(lat_pred, lat_b, beta=0.1, reduction="none") * w_b).sum() / (w_sum * 24.0)

        loss = act_loss + 0.45 * lat_loss
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()

        total_act_loss += float(act_loss.item())
        total_lat_loss += float(lat_loss.item())

    return {
        "act_loss": total_act_loss / max(1, batches_per_epoch),
        "lat_loss": total_lat_loss / max(1, batches_per_epoch),
    }


def quick_eval(policy_dir: str, workers: int = 8, light: bool = False) -> dict:
    """Fast multi-gate evaluation of exported student policy."""
    py = sys.executable
    pol_pt = str(Path(policy_dir) / "final.pt")
    results = {}

    def run(cmd):
        try:
            return subprocess.check_output(cmd, text=True, stderr=subprocess.STDOUT)
        except subprocess.CalledProcessError as e:
            return (e.output or "") + f"\nERROR exit {e.returncode}"

    stops_ok = 0
    for dx in (("0.07",) if light else ("0.07", "0.0", "-0.07")):
        out = run([py, "tools/stoptest.py", pol_pt, "10", dx])
        lines = [l for l in out.splitlines() if "fell" in l]
        line = lines[-1] if lines else out[-400:]
        results[f"stop_{dx}"] = line
        if "stopped after" in line and "fell False" in line:
            stops_ok += 1
    results["stops_ok"] = stops_ok

    dashes = ((("dash_unloaded", "dash_standing", "0"),) if light else
              (("dash_unloaded", "dash_standing", "0,1,2,3,4,5,6,7"),
               ("dash_loaded", "dash_standing_payload", "0,1,2,3,4,5,6,7,8,9,10,11")))
    for key, env_id, seeds in dashes:
        out = run([py, "tools/probe.py", policy_dir, env_id, "--mrs", "8.0", "--seeds", seeds, "--workers", str(workers)])
        lines = [l for l in out.splitlines() if "failing runs:" in l]
        results[key] = lines[-1] if lines else out[-400:]
    return results


def auto_batch_size(model, device, chunk_len: int, target_gb: float, probe_b: int = 32, cap: int = 4096, stream_len: int = 1200, amp: bool = False) -> int:
    """Pick the stream batch size that fills about target_gb of GPU memory, measured on one chunk."""
    if device.type != "cuda":
        return 48
    torch.cuda.empty_cache()
    free_gb = torch.cuda.mem_get_info(device)[0] / 1024 ** 3
    if target_gb <= 0:
        target_gb = free_gb - 2.0
    elif target_gb > free_gb - 1.5:
        print(f"[auto-batch] only {free_gb:.1f} GB free; target lowered from {target_gb:.1f} GB", flush=True)
        target_gb = max(1.0, free_gb - 1.5)
    torch.cuda.reset_peak_memory_stats(device)
    base = torch.cuda.memory_allocated(device)
    obs = torch.randn(probe_b, chunk_len, 600, device=device) * 0.1
    hx = torch.zeros(probe_b, model.hidden_dim, device=device)
    with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=amp):
        act, lat, _, _ = model.forward_sequence(obs, hx_init=hx)
    act, lat = act.float(), lat.float()
    (act.pow(2).mean() + lat.pow(2).mean()).backward()
    model.zero_grad(set_to_none=True)
    peak = torch.cuda.max_memory_allocated(device) - base
    del obs, hx, act, lat
    torch.cuda.empty_cache()
    # plus the full fp32 stream tensors and gather temporaries, and keep ~1.5 GB for the GPU data bank
    per = peak / probe_b + stream_len * 600 * 4 * 1.5
    target_gb = max(1.0, target_gb - 1.5)
    b = int(target_gb * (1024 ** 3) / max(per, 1.0))
    b = max(48, min(cap, b))
    print(f"[auto-batch] {per / 1024**2:.1f} MiB per stream at chunk {chunk_len}; batch {b} for {target_gb:.1f} GB", flush=True)
    return b


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--teacher", type=str, default="teacher/final.pt")
    parser.add_argument("--out-dir", type=str, default="runs/best")
    parser.add_argument("--work-dir", type=str, default="runs/dagger")
    parser.add_argument("--rounds", type=int, default=4, help="last round index + 1")
    parser.add_argument("--start-round", type=int, default=0, help="first round to run; earlier rounds come from caches")
    parser.add_argument("--epochs-r0", type=int, default=60)
    parser.add_argument("--epochs-dagger", type=int, default=40)
    parser.add_argument("--streams-per-epoch", type=int, default=25)
    parser.add_argument("--batch-size", type=int, default=48, help="streams per batch; 0 = fill --gpu-gb")
    parser.add_argument("--gpu-gb", type=float, default=0.0, help="GPU memory to fill; 0 = all free memory minus 2 GB")
    parser.add_argument("--stream-len", type=int, default=1200)
    parser.add_argument("--chunk-len", type=int, default=300)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--workers", type=int, default=10)
    parser.add_argument("--eval-workers", type=int, default=8)
    parser.add_argument("--resume", type=str, default="")
    parser.add_argument("--yaw-perturb", action="store_true", help="add yaw-perturbed dash rollouts to DAgger rounds")
    parser.add_argument("--psi-scale", type=float, default=1.0, help="scale on the heading auxiliary target")
    parser.add_argument("--yh-scale", type=float, default=1.0, help="scale on the lateral drift auxiliary target")
    parser.add_argument("--dash-weight", type=float, default=1.5, help="sampling weight on 100 m dash rollouts")
    parser.add_argument("--mirror", action="store_true", help="train through, and export with, left-right mirror averaging")
    parser.add_argument("--integ-dim", type=int, default=32, help="linear integrator width; 0 = plain GRU network")
    parser.add_argument("--student", default="", help="student policy for the first collected round (default: previous round)")
    parser.add_argument("--evalbox", action="store_true", help="add the organisers' eval battery to each DAgger round")
    parser.add_argument("--evalbox-weight", type=float, default=2.0)
    parser.add_argument("--student-dash", action="store_true", help="add dashes driven only by the student (teacher labels)")
    parser.add_argument("--farm-data", action="store_true",
                        help="add driver-steered courses, the full command sweep and the fine speed sweep")
    parser.add_argument("--torque-w", type=float, default=0.0, help="torque barrier weight (0 = off)")
    parser.add_argument("--torque-cap", type=float, default=0.7)
    parser.add_argument("--bump-teacher", default="", help="TorchScript teacher that labels the bump courses")
    parser.add_argument("--buffer-cap", type=int, default=1200, help="max trajectories kept (first 450 + newest)")
    parser.add_argument("--farm-weight", type=float, default=2.0, help="sampling weight on driver-steered courses")
    parser.add_argument("--budget-min", type=float, default=0.0,
                        help="whole-run wall clock budget; >0 sizes each round's training to fit (epoch counts ignored)")
    parser.add_argument("--eval-reserve-min", type=float, default=6.0, help="minutes kept per round for export + eval")
    parser.add_argument("--amp", action="store_true", help="bf16 mixed precision: about half the activation memory")
    parser.add_argument("--cpu-streams", action="store_true", help="build training streams on the CPU (old, slow path)")
    parser.add_argument("--smoke", action="store_true", help="tiny run that only proves the setup works")
    args = parser.parse_args()

    if args.smoke:
        args.rounds = args.start_round + 1
        args.budget_min = args.budget_min if args.budget_min > 0 else 4.0
        args.eval_reserve_min = 1.0
    t_start = time.time()
    work_p = Path(args.work_dir)
    work_p.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[DAgger] device {device}" + (f" ({torch.cuda.get_device_name(0)})" if device.type == "cuda" else ""), flush=True)

    model = StudentPolicy(hidden_dim=256, feat_dim=256, latent_dim=24, integ_dim=args.integ_dim).to(device)
    if args.resume:
        if not Path(args.resume).exists():
            raise SystemExit(f"resume checkpoint not found: {args.resume}")
        ckpt = torch.load(args.resume, map_location=device, weights_only=False)
        fresh = load_expanding(model, ckpt["model"] if "model" in ckpt else ckpt)
        print(f"[DAgger] resumed {args.resume} (left at init: {len(fresh)} tensors {fresh[:6]})", flush=True)

    mirror = None
    if args.mirror:
        from fast_aux.mirror_wrap import MirrorAveraged
        mirror = MirrorAveraged(nn.Identity()).to(device)
        print("[DAgger] training THROUGH the mirror average (deployed file is mirror-averaged)", flush=True)
    batch_size = args.batch_size if args.batch_size > 0 else auto_batch_size(model, device, args.chunk_len, args.gpu_gb, stream_len=args.stream_len, amp=args.amp)

    # Rebuild the buffer from cached earlier rounds
    all_trajs: list[dict] = []
    for r in range(args.start_round):
        c = work_p / f"trajs_r{r}.pt"
        if c.exists():
            tr = torch.load(c, map_location="cpu", weights_only=False)
            all_trajs = tr if r == 0 else all_trajs + tr
            print(f"[DAgger] loaded cache {c.name}: {len(tr)} trajectories", flush=True)
        else:
            print(f"[DAgger] no cache for round {r} (skipped)", flush=True)

    for r in range(args.start_round, args.rounds):
        t0 = time.time()
        r_cache = work_p / f"trajs_r{r}.pt"
        if r == 0 and r_cache.exists():
            print(f"[Round {r}] Loading cached teacher trajectories from {r_cache} ...", flush=True)
            all_trajs = torch.load(r_cache, map_location="cpu", weights_only=False)
        elif r == 0:
            print(f"[Round {r}] Collecting clean + perturbed teacher trajectories ...", flush=True)
            tr_clean = collect_round(args.teacher, student_pt=None, beta=1.0, noise_std=0.0, round_idx=0, workers=args.workers)
            tr_pert = collect_round(args.teacher, student_pt=None, beta=1.0, noise_std=0.05, round_idx=1, workers=args.workers)
            all_trajs = tr_clean + tr_pert
            torch.save(all_trajs, r_cache)
        elif r_cache.exists():
            print(f"[Round {r}] Loading cached DAgger trajectories from {r_cache} ...", flush=True)
            all_trajs.extend(torch.load(r_cache, map_location="cpu", weights_only=False))
        else:
            student_pt = str(Path(f"runs/candidates/r{r - 1}") / "final.pt")
            if r == args.start_round and args.student:
                student_pt = args.student
            if not Path(student_pt).exists():
                raise SystemExit(f"student for round {r} not found: {student_pt}")
            beta = max(0.15, 0.50 - 0.12 * r)
            print(f"[Round {r}] Collecting Online DAgger trajectories with student={student_pt}, beta={beta:.2f}, yaw_perturb={args.yaw_perturb} ...", flush=True)
            tr_dag = collect_round(args.teacher, student_pt=student_pt, beta=beta, noise_std=0.02, round_idx=r + 1,
                                   workers=args.workers, yaw_perturb=args.yaw_perturb, job_limit=12 if args.smoke else 0,
                                   student_dash=args.student_dash, evalbox=args.evalbox, farm_data=args.farm_data,
                                   bump_teacher=args.bump_teacher)
            torch.save(tr_dag, r_cache)
            all_trajs.extend(tr_dag)
        if r > 0 and len(all_trajs) > args.buffer_cap:  # cached rounds too
            all_trajs = all_trajs[:450] + all_trajs[-(args.buffer_cap - 450):]

        total_steps = sum(len(x["obs"]) for x in all_trajs)
        falls = sum(1 for x in all_trajs if x.get("fell", False))
        print(f"[Round {r}] Buffer has {len(all_trajs)} trajectories ({total_steps:,} steps, falls={falls}), collected in {time.time() - t0:.1f}s", flush=True)

        trajs_prep, probs = prepare_trajectories(all_trajs, psi_scale=args.psi_scale, yh_scale=args.yh_scale, dash_w=args.dash_weight, evalbox_w=args.evalbox_weight, farm_w=args.farm_weight)
        bank = None
        if device.type == "cuda" and not args.cpu_streams:
            bank = None
            torch.cuda.empty_cache()
            bank = GpuStreamBank(trajs_prep, device)
            print(f"[Round {r}] data on GPU: {torch.cuda.memory_allocated() / 1024**3:.2f} GB", flush=True)
        lr_round = args.lr if r == 0 else args.lr * 0.6
        optimizer = torch.optim.AdamW(model.parameters(), lr=lr_round, weight_decay=1e-4)
        rng = np.random.default_rng(1000 + r)

        if args.smoke:
            train_s, n_epochs = 45.0, 10 ** 9
            print(f"[Round {r}] Smoke training for 45 s (batch {batch_size}) ...", flush=True)
        elif args.budget_min > 0:
            rounds_left = args.rounds - r
            remaining = args.budget_min * 60 - (time.time() - t_start)
            # Later rounds still have to collect (estimate: this round's collection time) and evaluate
            collect_est = time.time() - t0  # this round's collection time, used as the estimate for later rounds
            train_total = remaining - rounds_left * args.eval_reserve_min * 60 - (rounds_left - 1) * collect_est
            train_s = max(120.0, train_total / rounds_left)
            n_epochs = 10 ** 9
            print(f"[Round {r}] Training for {train_s / 60:.1f} min (batch {batch_size}, stream {args.stream_len}, chunk {args.chunk_len}) ...", flush=True)
        else:
            train_s = float("inf")
            n_epochs = args.epochs_r0 if r == 0 else args.epochs_dagger
            print(f"[Round {r}] Training {n_epochs} epochs (batch {batch_size}) ...", flush=True)

        t_train = time.time()
        ep = 0
        last_print = 0.0
        while ep < n_epochs:
            el = time.time() - t_train
            if el >= train_s:
                break
            frac = min(1.0, el / train_s) if train_s != float("inf") else ep / max(1, n_epochs)
            lr_now = lr_round * (0.05 + 0.95 * 0.5 * (1.0 + np.cos(np.pi * frac)))
            for g in optimizer.param_groups:
                g["lr"] = lr_now
            ep += 1
            stats = train_epoch_stateful_tbptt(
                model, optimizer, trajs_prep, probs, device=device,
                streams_per_epoch=args.streams_per_epoch if train_s == float("inf") else 4, batch_size=batch_size,
                stream_len=args.stream_len, chunk_len=args.chunk_len,
                last_act_noise=0.025 * (1.0 - 0.5 * frac), rng=rng, bank=bank, amp=args.amp, mirror=mirror,
                torque_w=args.torque_w, torque_cap=args.torque_cap,
            )
            el = time.time() - t_train
            if ep == 1 or el - last_print >= 60 or ep == n_epochs:
                last_print = el
                mem = f" gpu_peak={torch.cuda.max_memory_allocated() / 1024**3:.1f}GB" if device.type == "cuda" else ""
                print(f"  [R{r} it {ep:05d}] act_loss={stats['act_loss']:.5f} lat_loss={stats['lat_loss']:.5f} "
                      f"lr={lr_now:.2e}{mem} ({el / 60:.1f} min)", flush=True)

        ckpt_file = work_p / f"model_r{r}.pt"
        torch.save({"model": model.state_dict(), "round": r}, ckpt_file)
        cand_dir = f"runs/candidates/r{r}"
        export_student(str(ckpt_file), cand_dir)
        export_student(str(ckpt_file), args.out_dir)
        if args.mirror:
            from fast_aux.mirror_wrap import wrap
            for d_ in (cand_dir, args.out_dir):
                wrap(d_, d_)

        print(f"[Round {r}] Evaluating exported single-network policy {cand_dir}/final.pt ...", flush=True)
        ev = quick_eval(cand_dir, workers=args.eval_workers, light=args.smoke)
        print(f"[Round {r} Eval] {json.dumps(ev, indent=2)}", flush=True)
        print(f"[Round {r}] done at {(time.time() - t_start) / 60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
