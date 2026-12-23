#!/usr/bin/env python3
"""Headless 50 Hz policy loop: evaluates final.pt on the football field and writes metrics, step logs and videos.

    # on the instance (Isaac Sim, headless):
    /isaac-sim/python.sh scripts/run_policy.py --backend isaac --smoke                    # 10 s flat-ground smoke test
    /isaac-sim/python.sh scripts/run_policy.py --backend isaac --scenarios flat_speed_sweep,dash_100m --out results/run1
    /isaac-sim/python.sh scripts/run_policy.py --backend isaac                             # every scenario in run.yaml
    # on the laptop, same code path with MuJoCo instead of Isaac Sim (verifies everything except the simulator):
    python scripts/run_policy.py --backend mujoco --smoke

Outputs in --out (default results/<timestamp>): metrics.jsonl (one line per episode), steplogs/*.npz (+ .csv),
summary.md and summary.json (scripts/summarize.py), videos/*.mp4 when a recording was triggered, run_info.json.

On-demand recording (Isaac backend only): create the flag file (default /workspace/record.flag, content "10 chase")
or call the localhost HTTP trigger; the next policy step starts a recording of N seconds, encoded to
results/<run>/videos. Rendering is off otherwise.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from core import actuator, environment, episode, obs, recorder, scenarios  # noqa: E402
from core.policy import TorchPolicy  # noqa: E402


def smoke_episode(run_cfg) -> dict:
    tl = scenarios.compile_schedule([{"stand": run_cfg["standstill_s"]}, {"cmd": [1.0, 0, 0], "dur": 7.0}])
    return {"scenario": "smoke_flat_10s", "label": "vx=1", "vars": {}, "material": "baseline", "overrides": {},
            "slope_deg": 0.0, "ground_models": {k: False for k in scenarios.GROUND_MODEL_KEYS}, "dash": False,
            "timeline": tl}


def write_steplog(path: Path, log: dict, c):
    np.savez_compressed(path.with_suffix(".npz"), **{k: np.asarray(v) for k, v in log.items() if k != "fell"}, fell=bool(log["fell"]))
    with open(path.with_suffix(".csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["t", "cmd_vx", "cmd_vy", "cmd_wz", "vx", "vy", "wz", "tilt_deg", "height", "power_w", "x", "y",
                    "mean_abs_action", "torque_sat_frac", "wheel_slip", "fell"])
        for i in range(len(log["t"])):
            cmd, v = log["cmd"][i], log["v_body"][i]
            w.writerow([f"{log['t'][i]:.3f}", *map(lambda x: f"{x:.4f}", cmd), *map(lambda x: f"{x:.4f}", v),
                        f"{log['tilt'][i]:.3f}", f"{log['height'][i]:.4f}", f"{log['power'][i]:.2f}", f"{log['x'][i]:.3f}",
                        f"{log['y'][i]:.3f}", f"{log['action_abs'][i]:.4f}", f"{log['sat'][i]:.3f}", f"{log['slip'][i]:.4f}",
                        int(log["fell_flag"][i])])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--backend", choices=("isaac", "mujoco"), default="isaac")
    ap.add_argument("--run", default=str(ROOT / "configs/run.yaml"))
    ap.add_argument("--field", default=str(ROOT / "configs/field.yaml"))
    ap.add_argument("--robot", default=str(ROOT / "configs/robot.yaml"))
    ap.add_argument("--scenarios", default=None, help="comma-separated scenario names (default: all)")
    ap.add_argument("--dash-vx", type=float, default=None, help="override forward command speed (m/s) for dash_100m (e.g. --dash-vx 7)")
    ap.add_argument("--profiles", default=None, help="comma-separated: ideal,rpi4,nominal (default: run.yaml); also one:key=value;... "
                    "(one factor, exact value; separate several profiles with | instead of commas)")
    ap.add_argument("--policy-dir", default=None, help="folder made by scripts/policy_add.py: final.pt + robot.yaml (that policy's own obs history, "
                    "gains, wheel limit, command range, 1 ms physics). Takes precedence over --policy / --robot.")
    ap.add_argument("--policy", default=None, help="TorchScript policy file (default: run.yaml policy.path). The policy name is written to run_info.json.")
    ap.add_argument("--seeds", type=int, default=None, help="seeds per episode (default: run.yaml seeds_per_scenario)")
    ap.add_argument("--limit", type=int, default=None, help="only the first N episodes (debug)")
    ap.add_argument("--smoke", action="store_true", help="one 10 s flat-ground episode (3 s stand + 7 s at 1 m/s), ideal physics")
    ap.add_argument("--list", action="store_true", help="print the expanded episodes and exit")
    ap.add_argument("--out", default=None)
    ap.add_argument("--no-steplogs", action="store_true")
    ap.add_argument("--env", default=None, help="real-life environment preset from configs/environment.yaml "
                                                "(lab_flat | amateur_pitch_dry | amateur_pitch_wet | indoor_marble); default: none = the flat ideal field")
    ap.add_argument("--env-set", action="append", default=[], metavar="KEY=VALUE",
                    help="dotted override of one environment value, repeatable, e.g. --env-set air.enabled=true --env-set surface.weather_moisture=0.7")
    ap.add_argument("--first-seed", type=int, default=0, help="offset added to the seed index (e.g. --first-seed 2 --seeds 1 runs only seed 2)")
    ap.add_argument("--material", default=None, help="override the surface material of every episode (a name in field.yaml materials, e.g. grass_dry)")
    ap.add_argument("--labels", default=None, help="comma-separated episode labels to keep, e.g. vx=2,vx=5 (default: all)")
    ap.add_argument("--mj-contact", default="xml", choices=("xml", "training"),
                    help="mujoco backend only: xml = MJCF wheel (condim 6, rolling 0.01 m) | training = condim 3, no rolling friction")
    ap.add_argument("--probe-q", action="store_true", help="isaac only: log joint angles, base pose and wheel positions at EVERY physics step "
                    "(1 kHz) to steplogs/*__probe.npz, for scripts/self_contact_offline.py. Does not change the physics.")
    ap.add_argument("--flag-file", default=None, help="recording trigger file (default run.yaml record.flag_file); one per run when several run in parallel")
    ap.add_argument("--debug-policy-state", action="store_true", help="log every small internal buffer of the policy each step (pol_buf_* in the step log); a diagnostic")
    ap.add_argument("--actuator-law", choices=("p50", "deploy"), default="p50",
                    help="leg torque-speed law: p50 = measured P50 line, mirrored for braking (robot owner's note); deploy = the DC-motor law of the policy's deploy.yaml for all joints (what the policy authors' benchmark uses)")
    ap.add_argument("--quality", default=None, help="fast | preview | high (overrides run.yaml record.quality)")
    ap.add_argument("--robot-usd", default=str(ROOT / "assets/usd/dhav1w.usd"))
    ap.add_argument("--field-usd", default=str(ROOT / "assets/usd/field.usd"))
    a = ap.parse_args()

    if a.policy_dir:
        pdir = Path(a.policy_dir).resolve()
        a.robot = str(pdir / "robot.yaml")
        a.policy = str(pdir / "final.pt")
    if not Path(a.robot).exists():
        raise SystemExit(f"{a.robot} not found. Register the policy first (it generates its robot config from its own deploy.yaml):\n"
                         "  python scripts/policy_add.py --src <folder with final.pt + deploy.yaml> --name <name>\n"
                         "then run with --policy-dir assets/policies/<name>  (needs the robot description: docs/ROBOT_ASSETS.md)")
    robot = yaml.safe_load(Path(a.robot).read_text())
    run = yaml.safe_load(Path(a.run).read_text())
    field = yaml.safe_load(Path(a.field).read_text())
    # the physics step and the control decimation come from the policy's robot.yaml (1 ms physics, policy rate kept)
    run["physics"] = {"dt": float(robot["timing"]["sim_dt"]), "decimation": int(robot["timing"]["decimation"])}
    vmax = float(robot["commands"]["twist_range"]["lin_vel_x"][1])           # the policy's own forward-command limit
    for sc in run["scenarios"]:
        sc_str = json.dumps(sc)
        if "vx" in sc.get("sweep", {}):
            sc["sweep"]["vx"] = sorted({min(float(v), vmax) for v in sc["sweep"]["vx"]})
        for seg in sc.get("schedule", []):
            if "cmd" in seg and isinstance(seg["cmd"], list) and isinstance(seg["cmd"][0], (int, float)) and seg["cmd"][0] > vmax:
                seg["cmd"][0] = vmax
    sets = {}
    for kv in a.env_set:
        k, _, v = kv.partition("=")
        sets[k.strip()] = yaml.safe_load(v)
    envir = None
    if a.env or sets:
        env_cfg = environment.load_config(ROOT / "configs/environment.yaml", a.env, sets)
        envir = environment.Environment(env_cfg, field, robot["body"]["total_mass_kg_mjcf"])
        print("environment:", json.dumps(envir.describe()), flush=True)
        cand_usd = ROOT / f"assets/usd/field_{a.env or 'custom'}.usd"
        if a.backend == "isaac" and a.field_usd == str(ROOT / "assets/usd/field.usd") and (envir.terrain is not None or cand_usd.exists()):
            a.field_usd = str(cand_usd)        # built by scripts/build_field.py --env <preset>
    c = obs.Contract(robot)
    j = robot["joints"]
    limits = actuator.ActuatorLimits(c.kind, c.effort, j["saturation"], j["velocity_limit"], law=a.actuator_law)

    if a.dash_vx is not None:
        dur = max(30.0, 140.0 / max(abs(a.dash_vx), 0.5) + 10.0)
        for sc in run["scenarios"]:
            if sc.get("dash"):
                for step in sc["schedule"]:
                    if "cmd" in step:
                        step["cmd"] = [float(a.dash_vx), 0.0, 0.0]
                        step["dur"] = float(dur)

    only = set(a.scenarios.split(",")) if a.scenarios else None
    eps = [smoke_episode(run)] if a.smoke else scenarios.expand(run, field, only)
    if a.labels:
        keep = set(a.labels.split(","))
        eps = [e for e in eps if e["label"] in keep]
    if a.material:
        if a.material not in field["materials"]:
            raise SystemExit(f"unknown material {a.material!r}; known: {sorted(field['materials'])}")
        for e in eps:
            e["material"] = a.material
    if a.limit:
        eps = eps[: a.limit]
    profiles = ["ideal"] if a.smoke else ((a.profiles.split("|") if "|" in a.profiles else a.profiles.split(",")) if a.profiles else list(run["profiles"]))
    seeds = 1 if a.smoke else (a.seeds or int(run["seeds_per_scenario"]))
    if a.list:
        for e in eps:
            print(f"{e['scenario']:26s} {e['label']:44s} material={e['material']} slope={e['slope_deg']} T={e['timeline']['total_s']:.0f}s")
        sim_s = sum(e["timeline"]["total_s"] for e in eps) * len(profiles) * seeds
        print(f"{len(eps)} episodes x {len(profiles)} profiles x {seeds} seeds = {len(eps) * len(profiles) * seeds} runs, "
              f"up to {sim_s:.0f} simulated seconds ({sim_s / 3600:.1f} h of simulated time). Wall time = that x the slowdown you "
              f"measure with --smoke (10 simulated seconds).")
        return 0

    out = Path(a.out) if a.out else ROOT / "results" / time.strftime("run_%Y%m%d_%H%M%S")
    (out / "steplogs").mkdir(parents=True, exist_ok=True)
    rec_cfg = run["record"]
    if a.flag_file:
        rec_cfg["flag_file"] = a.flag_file
    app = None
    recorder_state = None
    if a.backend == "isaac":
        from isaacsim import SimulationApp  # VERIFY ON INSTANCE
        q = field["visual"]["quality_presets"][a.quality or rec_cfg["quality"]]
        app = SimulationApp({"headless": True, "width": q["resolution"][0], "height": q["resolution"][1],
                             "renderer": q["renderer"]})                               # VERIFY ON INSTANCE: option names
        from isaac_backend import IsaacBackend
        be = IsaacBackend(a.robot_usd, a.field_usd, c, robot, run, robot["body"]["init_pos_z"])
        be.configure_environment(envir)
        recorder_state = IsaacRecorder(be, rec_cfg, field, out / "videos", a.quality or rec_cfg["quality"])
    else:
        from core.mujoco_backend import MujocoBackend
        be = MujocoBackend(str(ROOT / "assets/xmls/scene_flat.xml"), c.names, dt=run["physics"]["dt"],
                           default_pos=c.default, init_z=robot["body"]["init_pos_z"], contact=a.mj_contact,
                           terrain=None if envir is None else envir.terrain)
    probe = None
    if a.probe_q and a.backend == "isaac":
        probe = {"q": [], "pos": [], "quat": [], "wheel": [], "t": []}
        _orig_step = be.step
        def _probed_step(render: bool = False, _o=_orig_step):
            _o(render)
            st = be.state()                      # reads only; same calls the episode loop already makes
            probe["q"].append(st["q"]); probe["pos"].append(st["pos"]); probe["quat"].append(st["quat_wxyz"])
            probe["wheel"].append(st["wheel_pos"]); probe["t"].append(be.time)
        be.step = _probed_step
    pol_path = Path(a.policy).resolve() if a.policy else ROOT / run["policy"]["path"]
    pol = TorchPolicy(str(pol_path), run["policy"]["device"])
    pol.debug_all = bool(a.debug_policy_state)
    import hashlib
    pol_sha = hashlib.sha256(pol_path.read_bytes()).hexdigest()
    if rec_cfg["http"]["enabled"]:
        recorder.start_http_trigger(rec_cfg["flag_file"], int(rec_cfg["http"]["port"]))

    (out / "run_info.json").write_text(json.dumps({
        "policy_file": str(pol_path), "policy_sha256": pol_sha, "backend": a.backend, "episodes": len(eps), "profiles": profiles, "seeds": seeds, "gains_source": robot["gains_source"], "kd_used": robot["joints"]["kd"][:4], "obs_history": robot["observation"]["history_size"],
        "forward_command_max": vmax, "actuator_law": a.actuator_law, "policy_dir": a.policy_dir,
        "dt": run["physics"]["dt"], "decimation": run["physics"]["decimation"], "started": time.ctime(),
        "ground_models": run["ground_models"], "environment": None if envir is None else envir.describe(),
        "environment_config": None if envir is None else envir.cfg}, indent=2, default=str))
    n_total = len(eps) * len(profiles) * seeds
    k = 0
    t0 = time.time()
    with open(out / "metrics.jsonl", "a") as mf:
        for ep in eps:
            for prof in profiles:
                for sd in range(seeds):
                    k += 1
                    seed = int(run["seed"]) + a.first_seed + sd
                    hook = recorder_state.hook if recorder_state else None
                    if probe is not None:
                        for v in probe.values(): v.clear()
                    r = episode.run_episode(be, pol, c, limits, ep, prof, seed, run, field, record_hook=hook, env=envir,
                                           post_roll=(lambda: recorder_state is not None and recorder_state.active is not None))
                    if recorder_state:
                        recorder_state.finish()
                    m = r["metrics"]
                    mf.write(json.dumps(m, default=float) + "\n")
                    mf.flush()
                    if probe is not None:
                        np.savez_compressed(out / "steplogs" / f"{ep['scenario']}__{ep['label']}__{prof}__s{seed}__probe.npz".replace("/", "_"),
                                            **{k_: np.asarray(v) for k_, v in probe.items()}, joint_names=np.array(c.names))
                    if not a.no_steplogs:
                        write_steplog(out / "steplogs" / f"{ep['scenario']}__{ep['label']}__{prof}__s{seed}".replace("/", "_"), r["log"], c)
                    print(f"[{k}/{n_total}] {ep['scenario']}/{ep['label']} {prof} s{seed}: fell={m['fell']} peak_vx={m['peak_vx']:.2f} "
                          f"rmse_vx={m['rmse_vx']:.2f} ({time.time() - t0:.0f}s elapsed)", flush=True)
    import summarize
    rows = summarize.load(out / "metrics.jsonl")
    s = summarize.summarize(rows)
    (out / "summary.json").write_text(json.dumps(s, indent=2, default=float))
    (out / "summary.md").write_text(summarize.markdown(s))
    print(f"done: {out}/summary.md")
    if app:
        app.close()
    return 0


class IsaacRecorder:
    """ISAAC SIM ONLY. Polls the flag file once per policy step; while recording, renders and encodes frames.
    Everything here is VERIFY ON INSTANCE: render products, annotators and camera prims have not been run."""

    def __init__(self, backend, rec_cfg, field_cfg, out_dir, quality):
        self.be, self.cfg, self.out_dir = backend, rec_cfg, Path(out_dir)
        self.q = field_cfg["visual"]["quality_presets"][quality]
        self.active = None
        self.writer = None
        self.every = 1                                                  # a frame per policy step (50 Hz), resampled to rec_cfg fps by ffmpeg
        self.t_rec0 = None
        self.step = 0
        self.annot = None

    def _setup_camera(self):
        import omni.replicator.core as rep                                                   # VERIFY ON INSTANCE
        from pxr import UsdGeom
        stage = self.be.stage
        cam = UsdGeom.Camera.Define(stage, "/World/RecordCam")
        cam.CreateFocalLengthAttr(24.0)
        self.cam_xf = UsdGeom.Xformable(cam.GetPrim())
        self.rp = rep.create.render_product("/World/RecordCam", tuple(self.q["resolution"]))  # VERIFY ON INSTANCE
        self.annot = rep.AnnotatorRegistry.get_annotator("rgb")                              # VERIFY ON INSTANCE
        self.annot.attach([self.rp])

    def hook(self, backend, t):
        req = recorder.poll_flag(self.cfg["flag_file"], self.cfg["seconds"], self.cfg["camera"])
        if req and self.active is None:
            sec, cam = req
            if self.annot is None:
                self._setup_camera()
            name = time.strftime("rec_%Y%m%d_%H%M%S") + f"_{cam}.mp4"
            self.writer = recorder.VideoWriter(self.out_dir / name, tuple(self.q["resolution"]), int(self.cfg["fps"]), in_fps=50)
            self.active = {"until": t + sec, "cam": cam, "warm": True}
            print(f"recording {sec:.1f} s from the {cam} camera -> {self.out_dir / name}", flush=True)
        if self.active is None:
            return
        self.step += 1
        s = backend.state()
        eye, tgt = recorder.camera_pose(self.cfg, self.active["cam"], s["pos"], recorder.yaw_from_quat_wxyz(s["quat_wxyz"]))
        from pxr import Gf
        m = recorder.look_at_matrix(eye, tgt)
        self.cam_xf.ClearXformOpOrder()
        self.cam_xf.AddTransformOp().Set(Gf.Matrix4d(m.T.tolist()))                           # USD matrices are row-major
        if self.active.get("warm"):
            # auto-exposure / first-frame warm-up: render frames WITHOUT stepping physics and discard them (found on the instance:
            # the first ~1 s of video was dark)
            for _ in range(int(self.cfg.get("warmup_frames", 40))):
                backend.world.render()
            self.active["warm"] = False
        if self.step % self.every == 0:
            t0 = backend.time
            backend.world.render()                                                           # draws a frame WITHOUT stepping physics; VERIFY ON INSTANCE
            if abs(backend.time - t0) > 1e-9:
                raise RuntimeError(f"render advanced the simulation clock ({t0} -> {backend.time})")
            data = self.annot.get_data()                                                     # VERIFY ON INSTANCE: RGBA uint8 array
            if data is not None and getattr(data, "size", 0):
                if self.step <= 3 or self.step % 25 == 0:
                    d = np.asarray(data)
                    print(f"frame stats step {self.step}: shape {d.shape} dtype {d.dtype} min {d.min()} max {d.max()} mean {d.mean():.2f}", flush=True)
                self.writer.write(data)
        if t >= self.active["until"]:
            self.finish()

    def finish(self):
        """Close an open recording (also called when the episode ends before the requested seconds, e.g. after a fall)."""
        if self.active is not None and self.writer is not None:
            print(f"recording saved: {self.writer.close()} ({self.writer.n} frames at 50 Hz capture)", flush=True)
        self.active = self.writer = None


if __name__ == "__main__":
    sys.exit(main())
