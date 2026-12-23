import os
import sys
import zlib
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
import torch

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_k, "1")

ROOT = Path(__file__).resolve().parents[1]
from fast_aux.paths import SIM_REPO as DARK_DIR, SUITE_REPO as ENVS_DIR, assets_dir, eval_module_name
ASSETS_DIR = assets_dir()


def _prebuild_dark_scenes() -> dict[str, str]:
    """Pre-generate parameterized XML scenes in main process to avoid worker file races."""
    if str(DARK_DIR / "scripts") not in sys.path:
        sys.path.insert(0, str(DARK_DIR / "scripts"))
    cwd = os.getcwd()
    scene_map = {}
    try:
        os.chdir(DARK_DIR)
        import _scene_builder as scenebuild
        for tok in ("flat", "uneven", "stairs", "stairs:0.05", "stairs:0.08", "stairs:0.10", "drop:0.10"):
            scene_map[tok] = str(scenebuild.resolve_scene(tok))
    finally:
        os.chdir(cwd)
    return scene_map


def _run_envsuite_job(job: dict) -> dict:
    """Worker function for one envsuite rollout with teacher (+ optional student for Online DAgger)."""
    torch.set_num_threads(1)
    if str(ENVS_DIR) not in sys.path:
        sys.path.insert(0, str(ENVS_DIR))

    from envsuite.config import load_config
    from envsuite.policy import load_policy
    from envsuite.run import effective_contract
    from envsuite.scenarios import get_env, resolve_trial, trial_terrain
    from envsuite.sim import build_model, run_trial
    from envsuite.suites import get_profile, CommandLimits

    teacher_pt = job["teacher_pt"]
    student_pt = job.get("student_pt")
    beta = float(job.get("beta", 1.0))
    noise_std = float(job.get("noise_std", 0.0))
    env_id = job["env_id"]
    trial_name = job["trial_name"]
    seed = int(job["seed"])
    mrs = float(os.environ.get("SUITE_MRS", job.get("mrs", 8.0)))
    assets = job.get("assets", ASSETS_DIR)

    cfg = load_config(assets)
    prof = get_profile(None)
    p = load_policy(teacher_pt, seed=seed)
    teacher_mod = p.net
    student_mod = torch.jit.load(student_pt, map_location="cpu").eval() if student_pt else None
    # A second teacher labels the bump courses (it sees the command clipped to its own range)
    bump_mod = (torch.jit.load(job["bump_teacher"], map_location="cpu").eval()
                if job.get("bump_teacher") and env_id.startswith("course_bumps") else None)

    contract, _ = effective_contract(p.contract, prof, None)
    env = get_env(env_id)
    if job.get("friction") is not None:  # same course on other ground, so friction says nothing about bumps
        import dataclasses as _dc
        f = job["friction"] if isinstance(job["friction"], (tuple, list)) else float(job["friction"])
        f = tuple(f) if isinstance(f, list) else f
        ter = env.terrain
        env = _dc.replace(env, terrain=_dc.replace(ter, plane_friction=f,
                                                   hfields=[_dc.replace(h, friction=f) for h in ter.hfields]))
    if job.get("stepup"):  # a smooth raised platform from x0 on: a step up says nothing about bumps
        import dataclasses as _dc
        from envsuite.terrain import Box
        x0, h = job["stepup"]
        env = _dc.replace(env, terrain=_dc.replace(env.terrain, boxes=list(env.terrain.boxes) + [
            Box(x0=float(x0), x1=170.0, y0=-8.0, y1=8.0, top=float(h), bottom=-0.5)]))
    t0 = next(t for t in env.trials if t.name == trial_name)
    if job.get("payload_like"):  # same course, carrying the payload of another env (e.g. a driven 10 kg dash)
        import dataclasses
        t0 = dataclasses.replace(t0, payload=get_env(job["payload_like"]).trials[0].payload)
    lim = CommandLimits(vx_max=float(os.environ.get("SUITE_VX_MAX", 8.0)), vy_max=float(os.environ.get("SUITE_VY_MAX", 0.5)),
                        wz_max=float(os.environ.get("SUITE_WZ_MAX", 1.0)))
    trial = resolve_trial(env, t0, lim.scale(), mrs=mrs)
    drv = job.get("driver")
    if drv:  # a human-like lane driver: own gains, reaction delay and stick noise (training data only)
        import envsuite.sim as S
        from collections import deque
        d_rng = np.random.default_rng(seed + 4242)
        lag = deque([0.0] * max(1, int(round(drv.get("delay_s", 0.0) / 0.02))))
        ou = [0.0]

        def human_driver(y, yaw, wz_max, kp_lateral=0.3, kp_heading=1.5, max_correction=0.35):
            want = S.driver_yaw_rate.__wrapped__(y, yaw, wz_max, drv.get("kp_lateral", kp_lateral),
                                                 drv.get("kp_heading", kp_heading), max_correction)
            ou[0] += -ou[0] * 0.02 / 0.5 + drv.get("noise", 0.0) * np.sqrt(0.04) * d_rng.standard_normal()
            lag.append(want + ou[0])
            return float(np.clip(lag.popleft(), -wz_max, wz_max))

        human_driver.__wrapped__ = getattr(S.driver_yaw_rate, "__wrapped__", S.driver_yaw_rate)
        S.driver_yaw_rate = human_driver
    model = build_model(
        cfg, env, trial.payload, profile=prof,
        joint_names=contract.joint_names, terrain=trial_terrain(env, trial)
    )

    obs_list = []
    act_list = []
    lat_list = []
    rng = np.random.default_rng((seed * 131071 + zlib.crc32(f"{env_id}/{trial_name}".encode())) & 0x7FFFFFFF)
    burst = {"teacher_mode": (beta >= 1.0), "rem": int(rng.integers(8, 18))}
    yaw_pert = bool(job.get("yaw_perturb", False))
    step_num = [0]
    pert_state = {"rem": 0, "sign": 1.0}

    def dagger_act(obs_np: np.ndarray) -> np.ndarray:
        x = np.asarray(obs_np, dtype=np.float32).reshape(600)
        st_i = step_num[0]
        step_num[0] += 1
        with torch.no_grad():
            t_in = torch.from_numpy(x).unsqueeze(0)
            a_t = teacher_mod(t_in)
            s_t = teacher_mod.get_latent_state()
            if bump_mod is not None:
                b_in = t_in.clone()
                b_in[:, 0:30:3] = b_in[:, 0:30:3].clamp(-0.5, 3.5)
                b_in[:, 1:30:3] = b_in[:, 1:30:3].clamp(-0.5, 0.5)
                b_in[:, 2:30:3] = b_in[:, 2:30:3].clamp(-0.5, 0.5)
                a_t = bump_mod(b_in)
            if student_mod is not None:
                a_s = student_mod(t_in)
                if beta >= 1.0:
                    use_teacher = True
                elif beta <= 0.0:
                    use_teacher = False
                else:
                    burst["rem"] -= 1
                    if burst["rem"] <= 0:
                        burst["teacher_mode"] = not burst["teacher_mode"]
                        if burst["teacher_mode"]:
                            burst["rem"] = max(4, int(round(16 * beta)))
                        else:
                            burst["rem"] = max(8, int(round(24 * (1.0 - beta))))
                    use_teacher = burst["teacher_mode"]
                a_exec = a_t if use_teacher else a_s
            else:
                a_exec = a_t.clone()

            if yaw_pert and st_i > 40:
                if pert_state["rem"] > 0:
                    pert_state["rem"] -= 1
                    sgn = pert_state["sign"]
                    # Coherent yaw perturbation on wheels and hips so teacher demonstrates active lane recovery
                    a_exec = a_exec.clone()
                    a_exec[:, [3, 11]] += 0.35 * sgn
                    a_exec[:, [7, 15]] -= 0.35 * sgn
                    a_exec[:, [0, 4]] += 0.18 * sgn
                elif rng.random() < 0.015:
                    pert_state["rem"] = int(rng.integers(10, 18))
                    pert_state["sign"] = 1.0 if rng.random() < 0.5 else -1.0
            elif noise_std > 0.0 and rng.random() < 0.35:
                noise = torch.from_numpy(rng.normal(0.0, noise_std, size=(1, 16)).astype(np.float32))
                noise[:, [3, 7, 11, 15]] *= 0.3
                a_exec = a_exec + noise

        obs_list.append(x.copy())
        act_list.append(a_t.squeeze(0).cpu().numpy().astype(np.float32))
        lat_list.append(s_t.cpu().numpy().astype(np.float32))
        return a_exec.squeeze(0).cpu().numpy().astype(np.float64)

    p.act = dagger_act
    ts = (seed * 7919 + zlib.crc32(f"{env_id}/{trial.name}".encode())) & 0x7FFFFFFF
    try:
        log = run_trial(model, env, trial, p, contract, rng_seed=ts, profile=prof)
    finally:
        if drv:  # pool workers are reused: put the suite's own driver back
            S.driver_yaw_rate = human_driver.__wrapped__

    return {
        "obs": np.stack(obs_list, axis=0) if obs_list else np.zeros((0, 600), dtype=np.float32),
        "act": np.stack(act_list, axis=0) if act_list else np.zeros((0, 16), dtype=np.float32),
        "lat": np.stack(lat_list, axis=0) if lat_list else np.zeros((0, 24), dtype=np.float32),
        "tag": f"envsuite:{env_id}:{trial_name}:s{seed}" + (":payload" if job.get("payload_like") else "")
               + (f":mu{job['friction']}" if job.get("friction") is not None else "")
               + (f":step{job['stepup'][1]}@{job['stepup'][0]}" if job.get("stepup") else "")
               + (":human" if job.get("driver") else ""),
        "fell": log.termination not in ("completed", "timeout", "course_end"),
        "term": str(log.termination),
    }


def _run_dark_job(job: dict) -> dict:
    """Worker function for one dark/eval_policy rollout (stairs, stoptest, bars, agile, reverse)."""
    torch.set_num_threads(1)
    if str(DARK_DIR / "scripts") not in sys.path:
        sys.path.insert(0, str(DARK_DIR / "scripts"))

    cwd = os.getcwd()
    try:
        os.chdir(DARK_DIR)
        import argparse
        import mujoco
        import importlib
        E = importlib.import_module(eval_module_name())
        from _actuator import add_actuator_args

        teacher_pt = str(Path(cwd) / job["teacher_pt"])
        student_pt = str(Path(cwd) / job["student_pt"]) if job.get("student_pt") else None
        beta = float(job.get("beta", 1.0))
        noise_std = float(job.get("noise_std", 0.0))
        seed = int(job.get("seed", 0))
        terrain = job["terrain"]
        payload = float(job.get("payload", 0.0))
        dx = float(job.get("dx", 0.0))
        dy = float(job.get("dy", 0.10 if payload == 0.0 else 0.0))
        schedule = job["schedule"]  # list of (dur_s, vx, vy, wz)
        bars = job.get("bars", "")
        spawn_x = float(job.get("spawn_x", 0.0))
        spawn_yaw = job.get("spawn_yaw", None)

        import io
        from contextlib import redirect_stdout
        ap = argparse.ArgumentParser()
        add_actuator_args(ap)
        aa = ap.parse_args([])
        with redirect_stdout(io.StringIO()):
            rt = E.build_runtime("p", teacher_pt, None, False, None, height_min=E.HEIGHT_MIN, actuator_args=aa)
        teacher_mod = rt.policy
        student_mod = torch.jit.load(student_pt, map_location="cpu").eval() if student_pt else None

        vx0, vy0, _ = schedule[0][1], schedule[0][2], schedule[0][3]
        if spawn_yaw is not None:
            rt.spawn_yaw = float(spawn_yaw)
        else:
            rt.spawn_yaw = float(-np.arctan2(vy0, vx0)) if (abs(vx0) > 1e-9 or abs(vy0) > 1e-9) else 0.0

        path = job.get("scene_xml") or str(E.scenebuild.resolve_scene(terrain))
        if payload > 0.0 and ("dx" in job or "dy" in job):
            sp = mujoco.MjSpec.from_file(str(path))
            b_load = sp.body("base").add_body(name="load", pos=[dx, dy, 0.10])
            g_load = b_load.add_geom(type=mujoco.mjtGeom.mjGEOM_BOX, size=[0.1, 0.08, 0.05], contype=0, conaffinity=0)
            g_load.mass = payload
            m = sp.compile()
        else:
            m = E.load_model(str(path), payload, 0.10)

        if bars:
            sp = mujoco.MjSpec.from_file(str(path))
            for i, b in enumerate(bars.split(";")):
                bx, dp, bh = (float(v) for v in b.split(","))
                g = sp.worldbody.add_geom()
                g.name = f"bar{i}"
                g.type = mujoco.mjtGeom.mjGEOM_BOX
                g.size = [dp / 2, 3.0, bh / 2]
                g.pos = [bx + dp / 2, 0, bh / 2]
            m = sp.compile()

        d = mujoco.MjData(m)
        idx = E.index_model(m)

        obs_list = []
        act_list = []
        lat_list = []
        rng = np.random.default_rng((seed * 65537 + zlib.crc32(str(job).encode())) & 0x7FFFFFFF)
        burst = {"teacher_mode": (beta >= 1.0), "rem": int(rng.integers(8, 18))}

        seg_ends = np.cumsum([int(round(dur_s / rt.policy_dt)) for dur_s, _, _, _ in schedule])
        total_dur = sum(dur_s for dur_s, _, _, _ in schedule)
        cmd = np.array([schedule[0][1], schedule[0][2], schedule[0][3]], dtype=np.float32)
        step_counter = [0]

        class DAggerPolicyWrapper:
            def __call__(self, t_in: torch.Tensor) -> torch.Tensor:
                st_idx = step_counter[0]
                step_counter[0] += 1
                seg_i = min(int(np.searchsorted(seg_ends, st_idx, side="right")), len(schedule) - 1)
                cmd[0], cmd[1], cmd[2] = schedule[seg_i][1], schedule[seg_i][2], schedule[seg_i][3]

                with torch.no_grad():
                    a_t = teacher_mod(t_in)
                    s_t = teacher_mod.get_latent_state()
                    if student_mod is not None:
                        a_s = student_mod(t_in)
                        if beta >= 1.0:
                            use_teacher = True
                        elif beta <= 0.0:
                            use_teacher = False
                        else:
                            burst["rem"] -= 1
                            if burst["rem"] <= 0:
                                burst["teacher_mode"] = not burst["teacher_mode"]
                                if burst["teacher_mode"]:
                                    burst["rem"] = max(4, int(round(16 * beta)))
                                else:
                                    burst["rem"] = max(6, int(round(20 * (1.0 - beta))))
                            use_teacher = burst["teacher_mode"]
                        a_exec = a_t if use_teacher else a_s
                    else:
                        a_exec = a_t
                    if noise_std > 0.0 and rng.random() < 0.35:
                        noise = torch.from_numpy(rng.normal(0.0, noise_std, size=(1, 16)).astype(np.float32))
                        noise[:, [3, 7, 11, 15]] *= 0.3
                        a_exec = a_exec + noise

                obs_list.append(t_in.squeeze(0).cpu().numpy().astype(np.float32).copy())
                act_list.append(a_t.squeeze(0).cpu().numpy().astype(np.float32))
                lat_list.append(s_t.cpu().numpy().astype(np.float32))
                return a_exec

        rt.policy = DAggerPolicyWrapper()
        log = E.rollout(m, d, rt, idx, cmd, total_dur)
        fell = bool((log["gz"] > -0.5).any()) if len(log.get("gz", [])) > 0 else False

        return {
            "obs": np.stack(obs_list, axis=0) if obs_list else np.zeros((0, 600), dtype=np.float32),
            "act": np.stack(act_list, axis=0) if act_list else np.zeros((0, 16), dtype=np.float32),
            "lat": np.stack(lat_list, axis=0) if lat_list else np.zeros((0, 24), dtype=np.float32),
            "tag": job.get("tag", f"dark:{terrain}"),
            "fell": fell,
            "term": "fell" if fell else "completed",
        }
    finally:
        os.chdir(cwd)


FARM_COURSES = ("course_flat", "course_grass", "course_marble", "course_bumps_5cm", "course_bumps_10cm")


def farm_jobs(teacher_pt: str, student_pt: str | None, beta: float, noise_std: float, round_idx: int,
              reps: int = 1) -> list[dict]:
    """Driver-steered courses (the closest proxy of a driven 100 m dash) and the suite's full command sweeps.

    The courses run the suite's lane-keeping driver, so the yaw command reacts to the robot's own drift."""
    jobs = []
    base = dict(teacher_pt=teacher_pt, student_pt=student_pt, noise_std=noise_std, mrs=8.0)
    for env_id in FARM_COURSES:
      for rep in range(reps):
        round_idx = round_idx + 1000 * rep  # distinct seeds per repetition
        for s in range(3):  # mixed driving
            jobs.append(dict(base, beta=beta, env_id=env_id, trial_name="dash", seed=500 + s + 10 * round_idx))
        if student_pt:
            for s in range(3):  # the student drives the whole course, the teacher only labels
                jobs.append(dict(base, beta=0.0, noise_std=0.0, env_id=env_id, trial_name="dash",
                                 seed=600 + s + 10 * round_idx))
        for s in range(2):  # the same course carrying 10 kg
            jobs.append(dict(base, beta=beta, env_id=env_id, trial_name="dash", seed=700 + s + 10 * round_idx,
                             payload_like="dash_standing_payload"))
        round_idx = round_idx - 1000 * rep
    if os.environ.get("RAND_FRICTION"):
        # scalar values and full (sliding, torsional, rolling) triples, so no friction detail marks bumps or flat
        mus = (0.4, 0.6, 0.8, 1.0, (1.0, 0.02, 0.0), (0.7, 0.02, 0.0), (0.5, 0.02, 0.0), (1.0, 0.005, 0.0001))
        for env_id in ("course_flat", "course_bumps_5cm", "course_bumps_10cm"):
            for k, mu in enumerate(mus):
                for s in range(2):
                    jobs.append(dict(base, beta=beta if s == 0 else 0.0, env_id=env_id, trial_name="dash",
                                     seed=1200 + 10 * k + s + 100 * round_idx, friction=mu))
    if os.environ.get("STEPUP"):
        for env_id in ("course_flat", "course_grass", "course_marble"):
            for k, (x0, h) in enumerate(((2.0, 0.02), (4.0, 0.03), (8.0, 0.05), (1.0, 0.025), (6.0, 0.03), (12.0, 0.04))):
                for s in range(2):
                    jobs.append(dict(base, beta=beta if s == 0 else 0.0, env_id=env_id, trial_name="dash",
                                     seed=1500 + 10 * k + s + 100 * round_idx, stepup=(x0, h),
                                     friction=(0.4, 0.6, 0.8, 1.0, (1.0, 0.02, 0.0), (0.7, 0.02, 0.0))[(k + s) % 6]))
    sweep = ["vxp0_25_vyp0_00_wzp0_00", "vxp0_50_vyp0_00_wzp0_00", "vxp0_75_vyp0_00_wzp0_00",
             "vxp1_00_vyp0_00_wzp0_00", "vxp1_25_vyp0_00_wzp0_00", "vxp1_50_vyp0_00_wzp0_00",
             "vxp1_75_vyp0_00_wzp0_00", "vxp2_00_vyp0_00_wzp0_00", "vxp2_25_vyp0_00_wzp0_00",
             "vxp2_50_vyp0_00_wzp0_00", "vxp2_75_vyp0_00_wzp0_00", "vxp3_00_vyp0_00_wzp0_00",
             "vxm0_25_vyp0_00_wzp0_00", "vxm0_50_vyp0_00_wzp0_00", "vxm0_75_vyp0_00_wzp0_00",
             "vxm1_00_vyp0_00_wzp0_00", "vxm1_25_vyp0_00_wzp0_00", "vxm1_50_vyp0_00_wzp0_00",
             "vxp0_00_vyp0_25_wzp0_00", "vxp0_00_vym0_25_wzp0_00", "vxp0_00_vyp0_50_wzp0_00",
             "vxp0_00_vym0_50_wzp0_00", "vxp0_00_vyp0_75_wzp0_00", "vxp0_00_vym0_75_wzp0_00",
             "vxp0_00_vyp1_00_wzp0_00", "vxp0_00_vym1_00_wzp0_00", "vxp1_00_vyp0_50_wzp0_00",
             "vxp1_00_vym0_50_wzp0_00", "vxp0_00_vyp0_00_wzp0_00"]
    turns = ["vxp0_00_vyp0_00_wzp0_50", "vxp0_00_vyp0_00_wzm0_50", "vxp0_00_vyp0_00_wzp1_00",
             "vxp0_00_vyp0_00_wzm1_00", "vxp0_00_vyp0_00_wzp1_50", "vxp0_00_vyp0_00_wzm1_50",
             "vxp1_00_vyp0_00_wzp0_50", "vxp1_00_vyp0_00_wzm0_50", "vxp1_00_vyp0_00_wzp1_00",
             "vxp1_00_vyp0_00_wzm1_00", "vxp2_00_vyp0_00_wzp0_50", "vxp2_00_vyp0_00_wzm0_50"]
    for tn in sweep:
        jobs.append(dict(base, beta=beta, env_id="cmd_sweep_flat", trial_name=tn, seed=800 + round_idx))
    for tn in turns:
        for s in range(3):
            jobs.append(dict(base, beta=beta, env_id="cmd_sweep_flat", trial_name=tn, seed=810 + s + 10 * round_idx))
    for k in range(21):
        jobs.append(dict(base, beta=beta, env_id="top_speed_fine", trial_name=f"vxp{2 + k // 10}_{k % 10}0",
                         seed=900 + round_idx))
    drivers = [dict(kp_heading=0.8, delay_s=0.3, noise=0.10), dict(kp_heading=2.5, delay_s=0.2, noise=0.15),
               dict(kp_heading=1.5, kp_lateral=0.6, delay_s=0.4, noise=0.20)]
    for env_id in ("course_flat", "course_grass", "course_marble"):
        for k, dv in enumerate(drivers):
            jobs.append(dict(base, beta=beta, env_id=env_id, trial_name="dash", seed=1000 + k + 10 * round_idx, driver=dv))
        jobs.append(dict(base, beta=beta, env_id=env_id, trial_name="dash", seed=1100 + 10 * round_idx,
                         driver=drivers[2], payload_like="dash_standing_payload"))
    for tn in ("ampp0_50", "ampp1_00", "ampp1_50"):
        for s in range(2):
            jobs.append(dict(base, beta=beta, env_id="turn_at_speed", trial_name=tn, seed=950 + s + 10 * round_idx))
    return jobs


def build_collection_jobs(teacher_pt: str, student_pt: str | None = None, beta: float = 1.0, noise_std: float = 0.0, round_idx: int = 0, yaw_perturb: bool = False, student_dash: bool = False, evalbox: bool = False, farm_data: bool = False) -> tuple[list[dict], list[dict]]:
    """Build balanced multi-regime job lists for envsuite and dark simulators."""
    env_jobs = []
    dark_jobs = []

    # 1. Unloaded and loaded 100m dash (highest priority for sprint + high-speed braking)
    for s in range(8):
        env_jobs.append(dict(teacher_pt=teacher_pt, student_pt=student_pt, beta=beta, noise_std=noise_std, env_id="dash_standing", trial_name="dash", seed=s + round_idx * 8, mrs=8.0))
    for s in range(12):
        env_jobs.append(dict(teacher_pt=teacher_pt, student_pt=student_pt, beta=beta, noise_std=noise_std, env_id="dash_standing_payload", trial_name="dash", seed=s + round_idx * 12, mrs=8.0))
    if yaw_perturb:
        # Extra dashes with brief yaw pushes so the teacher shows lane recovery (clean dashes above are kept)
        for s in range(8):
            env_jobs.append(dict(teacher_pt=teacher_pt, student_pt=student_pt, beta=beta, noise_std=0.0, env_id="dash_standing", trial_name="dash", seed=100 + s + round_idx * 8, mrs=8.0, yaw_perturb=True))
        for s in range(12):
            env_jobs.append(dict(teacher_pt=teacher_pt, student_pt=student_pt, beta=beta, noise_std=0.0, env_id="dash_standing_payload", trial_name="dash", seed=200 + s + round_idx * 12, mrs=8.0, yaw_perturb=True))
    if student_pt and student_dash:
        # The student drives the whole dash; the teacher only labels. These are the drift states it actually reaches.
        for s in range(8):
            env_jobs.append(dict(teacher_pt=teacher_pt, student_pt=student_pt, beta=0.0, noise_std=0.0, env_id="dash_standing", trial_name="dash", seed=300 + s + round_idx * 8, mrs=8.0))
        for s in range(12):
            env_jobs.append(dict(teacher_pt=teacher_pt, student_pt=student_pt, beta=0.0, noise_std=0.0, env_id="dash_standing_payload", trial_name="dash", seed=400 + s + round_idx * 12, mrs=8.0))

    # 2. Composite 60s, turn_at_speed, payload_com, stress_stairs, stress_slope, stress_obstacle, stress_push
    core_env_trials = [
        ("composite_60s", ["composite"]),
        ("turn_at_speed", ["ampp0_50", "ampp1_00", "ampp1_50"]),
        ("stress_payload_com", [
            "payload_com_p0_00_p0_00_p0_00", "payload_com_p0_00_p0_00_p0_14",
            "payload_com_p0_07_p0_00_p0_14", "payload_com_m0_07_p0_00_p0_14",
            "payload_com_p0_00_p0_07_p0_14", "payload_com_p0_00_m0_07_p0_14",
        ]),
        ("stress_payload_mass", ["payload_mass_p0_00", "payload_mass_p5_00", "payload_mass_p10_00", "payload_mass_p15_00"]),
        ("stress_stairs", ["stairs_p0_05", "stairs_p0_08", "stairs_p0_10"]),
        ("stress_slope", ["slope_p10_00", "slope_p20_00"]),
        ("stress_obstacle", ["obstacle_p0_05", "obstacle_p0_10"]),
        ("stress_push", ["push_p0_75", "push_p1_10", "push_p1_50"]),
        ("stress_friction", ["friction_p0_60", "friction_p0_30"]),
        ("terrain_sweep_flat", ["vxp0_50", "vxp1_00", "vxp1_75", "vxp2_25", "vxp3_00", "vxp3_75", "vxp4_25"]),
        ("terrain_sweep_uneven", ["vxp0_50", "vxp1_00", "vxp1_75", "vxp2_25", "vxp3_00", "vxp3_75", "vxp4_25"]),
        ("terrain_sweep_stairs", ["vxp0_25", "vxp0_50", "vxp0_75", "vxp1_00", "vxp1_50", "vxp2_00", "vxp3_00", "vxp4_25"]),
        ("cmd_sweep_flat", [
            "vxp0_50_vyp0_00_wzp0_00", "vxp1_50_vyp0_00_wzp0_00", "vxp3_00_vyp0_00_wzp0_00",
            "vxm0_50_vyp0_00_wzp0_00", "vxm1_00_vyp0_00_wzp0_00", "vxm1_50_vyp0_00_wzp0_00",
            "vxp0_00_vyp0_25_wzp0_00", "vxp0_00_vym0_25_wzp0_00",
            "vxp0_00_vyp0_50_wzp0_00", "vxp0_00_vym0_50_wzp0_00",
            "vxp0_00_vyp0_75_wzp0_00", "vxp0_00_vym0_75_wzp0_00",
            "vxp0_00_vyp0_00_wzp0_50", "vxp0_00_vyp0_00_wzm0_50",
            "vxp0_00_vyp0_00_wzp1_00", "vxp0_00_vyp0_00_wzm1_00",
            "vxp0_00_vyp0_00_wzp1_50", "vxp0_00_vyp0_00_wzm1_50",
            "vxp1_00_vyp0_00_wzp0_50", "vxp1_00_vyp0_00_wzm0_50",
            "vxp2_00_vyp0_00_wzp0_50", "vxp2_00_vyp0_00_wzm0_50",
            "vxp1_00_vyp0_50_wzp0_00", "vxp1_00_vym0_50_wzp0_00",
            "vxp0_00_vyp0_00_wzp0_00",
        ]),
    ]
    core_reps = int(os.environ.get("CORE_REPS", "1"))  # seeds per core suite trial
    for env_id, tnames in core_env_trials:
        for tn in tnames:
            for k in range(core_reps):
                env_jobs.append(dict(teacher_pt=teacher_pt, student_pt=student_pt, beta=beta, noise_std=noise_std, env_id=env_id, trial_name=tn, seed=round_idx + 7919 * k, mrs=8.0))

    # 3. Dark simulator jobs:
    # 3a. Offset-payload stoptests (exact stoptest.py protocol + variations)
    for kg in (0.0, 5.0, 10.0, 11.0):
        for dx in (-0.08, -0.07, -0.04, 0.0, 0.04, 0.07, 0.08):
            for run_t in (3.5, 6.0, 9.0):
                if kg == 5.0 and abs(dx) not in (0.0, 0.07):
                    continue
                if kg == 11.0 and abs(dx) != 0.07:
                    continue
                dark_jobs.append(dict(
                    teacher_pt=teacher_pt, student_pt=student_pt, beta=beta, noise_std=noise_std,
                    terrain="flat", payload=kg, dx=dx, dy=0.0,
                    schedule=[(run_t, 8.0, 0.0, 0.0), (6.0, 0.0, 0.0, 0.0)],
                    seed=round_idx, tag=f"dark:stoptest:kg{kg}:dx{dx}:t{run_t}",
                ))

    # 3b. Stair sweeps across all speeds and riser heights (stairs, stairs:0.05, stairs:0.08, stairs:0.10)
    for st_tok in ("stairs", "stairs:0.05", "stairs:0.08", "stairs:0.10"):
        speeds = (0.5, 0.8, 1.0, 1.2, 1.5, 2.0, 2.5, 3.0, 4.0, 6.0, 8.0) if st_tok == "stairs" else (0.8, 1.0, 1.5, 2.0, 4.0, 8.0)
        for vx in speeds:
            dark_jobs.append(dict(
                teacher_pt=teacher_pt, student_pt=student_pt, beta=beta, noise_std=noise_std,
                terrain=st_tok, payload=0.0,
                schedule=[(8.0, vx, 0.0, 0.0)],
                seed=round_idx, tag=f"dark:{st_tok}:vx{vx}",
            ))
        # Multi-segment stair climb + top stop / re-accelerate
        for vx in (1.0, 1.5, 2.5, 6.0):
            dark_jobs.append(dict(
                teacher_pt=teacher_pt, student_pt=student_pt, beta=beta, noise_std=noise_std,
                terrain=st_tok, payload=0.0,
                schedule=[(6.0, vx, 0.0, 0.0), (2.5, 0.0, 0.0, 0.0), (2.5, 3.0, 0.0, 0.0)],
                seed=round_idx, tag=f"dark:{st_tok}:multiseg:{vx}",
            ))

    # 3c. Flat, uneven, drop speed sweeps + step changes
    for terr in ("flat", "uneven", "drop:0.10"):
        for vx in (0.5, 1.5, 3.0, 3.8, 4.8, 6.0, 7.0, 8.0):
            dark_jobs.append(dict(
                teacher_pt=teacher_pt, student_pt=student_pt, beta=beta, noise_std=noise_std,
                terrain=terr, payload=0.0,
                schedule=[(7.0, vx, 0.0, 0.0)],
                seed=round_idx, tag=f"dark:{terr}:vx{vx}",
            ))

    # 3d. Agile sidestep & turn-in-place (exact battery.sh protocol + transitions)
    for vy in (-0.55, -0.5, -0.35, 0.35, 0.5, 0.55):
        dark_jobs.append(dict(
            teacher_pt=teacher_pt, student_pt=student_pt, beta=beta, noise_std=noise_std,
            terrain="flat", payload=0.0,
            schedule=[(6.0, 0.0, vy, 0.0)],
            seed=round_idx, tag=f"dark:sidestep:vy{vy}",
        ))
        # Sidestep then forward sprint transition
        dark_jobs.append(dict(
            teacher_pt=teacher_pt, student_pt=student_pt, beta=beta, noise_std=noise_std,
            terrain="flat", payload=0.0, spawn_yaw=0.0,
            schedule=[(3.5, 0.0, vy, 0.0), (4.5, 6.0, 0.0, 0.0)],
            seed=round_idx, tag=f"dark:sidestep_to_sprint:vy{vy}",
        ))

    for wz in (-1.0, -0.6, 0.6, 1.0):
        dark_jobs.append(dict(
            teacher_pt=teacher_pt, student_pt=student_pt, beta=beta, noise_std=noise_std,
            terrain="flat", payload=0.0,
            schedule=[(6.0, 0.0, 0.0, wz)],
            seed=round_idx, tag=f"dark:turn:wz{wz}",
        ))
        dark_jobs.append(dict(
            teacher_pt=teacher_pt, student_pt=student_pt, beta=beta, noise_std=noise_std,
            terrain="flat", payload=0.0,
            schedule=[(3.5, 0.0, 0.0, wz), (4.5, 6.0, 0.0, 0.0)],
            seed=round_idx, tag=f"dark:turn_to_sprint:wz{wz}",
        ))

    # 3e. Reverse on flat and reverse into stairs (teaching safe tilt-lock stopping rlk)
    for vx in (-1.0, -0.6, -0.3):
        dark_jobs.append(dict(
            teacher_pt=teacher_pt, student_pt=student_pt, beta=beta, noise_std=noise_std,
            terrain="flat", payload=0.0,
            schedule=[(5.0, vx, 0.0, 0.0)],
            seed=round_idx, tag=f"dark:rev_flat:vx{vx}",
        ))
        dark_jobs.append(dict(
            teacher_pt=teacher_pt, student_pt=student_pt, beta=beta, noise_std=noise_std,
            terrain="stairs", payload=0.0,
            schedule=[(5.0, vx, 0.0, 0.0)],
            seed=round_idx, tag=f"dark:rev_stairs:vx{vx}",
        ))

    # 3f. Bars obstacles (5cm, 8cm, 10cm)
    for bh in (0.05, 0.08, 0.10):
        bars_spec = ";".join(f"{1.5 + 1.2 * k:.2f},0.20,{bh:.2f}" for k in range(5))
        for vx in (1.0, 2.0, 4.0, 6.0):
            dark_jobs.append(dict(
                teacher_pt=teacher_pt, student_pt=student_pt, beta=beta, noise_std=noise_std,
                terrain="flat", payload=0.0, bars=bars_spec,
                schedule=[(7.0, vx, 0.0, 0.0)],
                seed=round_idx, tag=f"dark:bars:{bh}:vx{vx}",
            ))

    if evalbox:
        # The organisers' eval battery (same harness and physics): flat 8 s, flat/uneven/stairs 6 s, every
        # forward, sideways and yaw command it sweeps, aimed into the terrain. Two seeds each.
        box = [(vx, 0.0, 0.0) for vx in (-2.0, -1.0, -0.5, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0)]
        box += [(0.0, vy, 0.0) for vy in (-1.5, -1.0, -0.5, 0.5, 1.0, 1.5)]
        box += [(0.0, 0.0, wz) for wz in (-2.0, -1.5, -1.0, -0.5, 0.5, 1.0, 1.5, 2.0)]
        for terr, dur in (("flat", 8.0), ("uneven", 6.0), ("stairs", 6.0)):
            for vx, vy, wz in box:
                for k in range(2):
                    dark_jobs.append(dict(
                        teacher_pt=teacher_pt, student_pt=student_pt, beta=(1.0 if k == 0 else beta), noise_std=noise_std,
                        terrain=terr, payload=0.0, schedule=[(dur, vx, vy, wz)],
                        seed=round_idx * 10 + k, tag=f"dark:evalbox:{terr}:{vx}:{vy}:{wz}",
                    ))

    if farm_data:
        env_jobs += farm_jobs(teacher_pt, student_pt, beta, noise_std, round_idx, int(os.environ.get("FARM_REPS", "1")))
        # Turning at speed (accelerate straight, then hold a turn) and steering while braking, on flat
        for vx in (2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0):
            for wz in (-0.6, -0.3, 0.3, 0.6):
                dark_jobs.append(dict(teacher_pt=teacher_pt, student_pt=student_pt, beta=beta, noise_std=noise_std,
                                      terrain="flat", payload=0.0, spawn_yaw=0.0,
                                      schedule=[(2.5, vx, 0.0, 0.0), (5.0, vx, 0.0, wz)],
                                      seed=round_idx, tag=f"dark:speedturn:vx{vx}:wz{wz}"))
        for wz in (-0.5, 0.5):
            for kg in (0.0, 10.0):
                dark_jobs.append(dict(teacher_pt=teacher_pt, student_pt=student_pt, beta=beta, noise_std=noise_std,
                                      terrain="flat", payload=kg, dx=0.0, dy=0.0, spawn_yaw=0.0,
                                      schedule=[(5.0, 8.0, 0.0, 0.0), (5.0, 0.0, 0.0, wz)],
                                      seed=round_idx, tag=f"dark:brake_steer:kg{kg}:wz{wz}"))

    if os.environ.get("SWITCH_DATA"):
        # Command changes while moving: the evaluator starts every command from standstill, but a driver does not.
        # Sprint then stop / slow / reverse / turn / sideways, slow then sprint, stop-go-stop, sprint while turning.
        switches = [[(6, 7.0, 0, 0), (4, 0.0, 0, 0)], [(6, 7.0, 0, 0), (4, 3.0, 0, 0)], [(6, 7.0, 0, 0), (4, -0.5, 0, 0)],
                    [(6, 7.0, 0, 0), (4, 0.0, 0, 0.5)], [(6, 7.0, 0, 0), (4, 7.0, 0, 0.5)], [(6, 7.0, 0, 0), (4, 0.0, 0.5, 0)],
                    [(5, 3.0, 0, 0), (5, 7.0, 0, 0)], [(3, 0.0, 0, 0), (5, 7.0, 0, 0), (4, 0.0, 0, 0)],
                    [(6, 6.5, 0, 0), (4, 0.0, 0, 0)], [(5, 0.0, 0.5, 0), (5, 7.0, 0, 0)], [(5, 0.0, 0, 0.5), (5, 6.0, 0, 0)],
                    [(6, 5.0, 0, 0), (4, 2.0, 0, -0.5)]]
        for k, sch in enumerate(switches):
            for rep in range(int(os.environ.get("SWITCH_REPS", "3"))):
                dark_jobs.append(dict(
                    teacher_pt=teacher_pt, student_pt=student_pt, beta=(1.0 if rep == 0 else beta), noise_std=noise_std,
                    terrain="flat", payload=0.0, schedule=sch,
                    seed=round_idx * 100 + k * 10 + rep, tag=f"dark:evalbox:switch:{k}:{rep}",
                ))

    return env_jobs, dark_jobs


def collect_round(
    teacher_pt: str,
    student_pt: str | None = None,
    beta: float = 1.0,
    noise_std: float = 0.0,
    round_idx: int = 0,
    workers: int = 10,
    yaw_perturb: bool = False,
    job_limit: int = 0,
    student_dash: bool = False,
    evalbox: bool = False,
    farm_data: bool = False,
    bump_teacher: str = "",
) -> list[dict]:
    scene_map = _prebuild_dark_scenes()
    env_jobs, dark_jobs = build_collection_jobs(teacher_pt, student_pt, beta, noise_std, round_idx, yaw_perturb, student_dash, evalbox, farm_data)
    print(f"[collect] {len(env_jobs)} envsuite + {len(dark_jobs)} scene jobs on {workers} workers", flush=True)
    if job_limit > 0:  # smoke runs: an even spread of a few jobs
        env_jobs = env_jobs[:: max(1, len(env_jobs) // max(1, job_limit // 2))][: max(1, job_limit // 2)]
        dark_jobs = dark_jobs[:: max(1, len(dark_jobs) // max(1, job_limit // 2))][: max(1, job_limit // 2)]
    if bump_teacher:
        bt = str(Path(bump_teacher).resolve())
        for j in env_jobs:
            j["bump_teacher"] = bt
    for j in dark_jobs:
        if j["terrain"] in scene_map:
            j["scene_xml"] = scene_map[j["terrain"]]
    trajectories = []
    with ProcessPoolExecutor(max_workers=workers) as ex:
        futs_env = [ex.submit(_run_envsuite_job, j) for j in env_jobs]
        futs_dark = [ex.submit(_run_dark_job, j) for j in dark_jobs]
        for f in futs_env + futs_dark:
            res = f.result()
            if len(res["obs"]) >= 16:
                trajectories.append(res)
    return trajectories
