"""The robot's onboard step: raw sensors + command -> observation -> policy -> 16 motor targets.

This is everything the onboard computer does per 20 ms tick and nothing else. The logic is the organisers'
sim2sim (`dark/scripts/sim2sim_mujoco_dhav1w.py`, the "step % decimation == 0" block of `_rollout`) with the
MuJoCo reads replaced by the sensor arrays that arrive over the wire. Config resolution reuses sim2sim's own
helpers so the observation contract cannot drift. (Importing that module loads `mujoco`; nothing here uses it.)
"""
from __future__ import annotations

import os
import platform
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np


def check_torch_threads(threads: int, torch_version: str | None = None, machine: str | None = None) -> None:
    """Guard against PyTorch's aarch64 +cu* wheels hitting SIGILL on Cortex-A72 when threads > 1."""
    if threads < 1:
        raise ValueError(f"threads must be >= 1, got {threads}")
    if threads > 1:
        import torch
        ver = torch_version if torch_version is not None else torch.__version__
        arch = machine if machine is not None else platform.machine()
        if arch == "aarch64" and "+cu" in ver:
            raise ValueError(f"torch {ver} on aarch64 crashes with SIGILL at threads={threads}; "
                             "use threads=1 (faster on Pi 4 anyway) or install the +cpu wheel")


def _import_sim2sim():
    # sim2sim forces MUJOCO_GL=egl when there is no DISPLAY, which mujoco rejects on macOS at import time.
    # The onboard step never renders, so switch rendering off unless the caller chose a backend.
    os.environ.setdefault("MUJOCO_GL", "disable")
    here = Path(__file__).resolve()
    for root in (here.parents[2], Path.home() / "xterra"):          # Mac: xTerra/ ; Pi: ~/xterra/
        scripts = root / "dark" / "scripts"
        if scripts.is_dir():
            if str(scripts) not in sys.path:
                sys.path.insert(0, str(scripts))
            break
    import sim2sim_mujoco_dhav1w as S
    return S


S = _import_sim2sim()


@dataclass
class StepOut:
    obs: np.ndarray          # this tick's one-step observation
    history: np.ndarray      # stacked history, step-major newest first (sim2sim's internal layout)
    actions: np.ndarray      # policy output after the raw clip
    targets: np.ndarray      # per-joint targets: position (legs) / velocity (wheels)


class OnboardController:
    def __init__(self, policy_path: str, deploy_path: str | None = None, threads: int = 1,
                 reset_policy_state: bool = False, history_init: str = "auto"):
        import torch
        check_torch_threads(threads)
        if history_init not in ("auto", "zeros", "current"):
            raise ValueError(f"history_init must be auto, zeros or current; got {history_init!r}")
        self.reset_policy_state = bool(reset_policy_state)
        self.history_init = history_init
        os.environ["OMP_NUM_THREADS"] = str(threads)
        torch.set_num_threads(threads)
        try:
            torch.set_num_interop_threads(1)
        except RuntimeError:
            pass
        cfg = S._resolve_deploy_cfg(policy_path, deploy_path)
        self.cfg = cfg
        self._legacy_perm = S._detect_legacy_jvel_split(policy_path, cfg)
        self.default_joint_pos = (np.asarray(cfg.get("default_joint_pos", S.DEFAULT_JOINT_POS), np.float32)
                                  if cfg else S.DEFAULT_JOINT_POS.copy())
        lay = S._resolve_action_layout(cfg)
        self.scale = lay["per_joint_scale"]
        self.kind = lay["per_joint_kind"]
        self.lo, self.hi = lay["per_joint_target_lo"], lay["per_joint_target_hi"]
        self.action_to_joint = lay["action_to_joint"]
        obs_scales, obs_order, self.term_clips = S._parse_obs_terms(cfg)
        self.ang_vel_scale = float(obs_scales.get("base_ang_vel", S.ANG_VEL_SCALE)) if obs_scales else S.ANG_VEL_SCALE
        self.joint_vel_scale = (float(obs_scales.get("joint_vel_rel", S.JOINT_VEL_SCALE)) if obs_scales
                                else S.JOINT_VEL_SCALE)
        self.is_v2 = bool(cfg) and cfg.get("schema_version") == 2
        rac = cfg.get("raw_action_clip") if cfg else None
        self.raw_action_clip = float(rac) if rac is not None else None
        self.backfill = bool(cfg.get("history_backfill_first_frame", False)) if cfg else False
        self.history_layout = S.resolve_history_layout(cfg)
        self.policy_dt = float(cfg.get("policy_dt", S.POLICY_DT)) if cfg else S.POLICY_DT

        kind, policy, self.num_one_step_obs, hist_len = S._build_torch_policy(policy_path, legacy=False,
                                                                               deploy_cfg=cfg)
        self.num_obs_history = hist_len * self.num_one_step_obs
        self.has_pose_cmd = self.num_one_step_obs == S.NUM_ONE_STEP_OBS_POSE
        self._policy = policy

        def run(x: np.ndarray) -> np.ndarray:
            # no_grad, not inference_mode: streaming policies (S2 belief / ticks buffers) mutate
            # module state in forward, then reset() does inplace masked_fill_. Under inference_mode
            # those buffers become inference tensors and Torch 2.15 refuses the inplace reset
            # ("Inplace update to inference tensor outside InferenceMode is not allowed").
            with torch.no_grad():
                t = torch.from_numpy(x).unsqueeze(0)
                a = policy.act_inference(t) if kind == "mlp" else policy(t)
                return a.squeeze(0).cpu().numpy().astype(np.float32)
        self._policy_fn = run

        pose_meta = cfg.get("pose_command") if cfg else None
        if pose_meta:
            nom = pose_meta.get("nominal")
            self.nominal_pose = np.asarray(nom if nom else [0.0, 0.0, 0.0], np.float32)
        else:
            self.nominal_pose = np.asarray([0.38, 0.0, 0.0], np.float32)
        self.warmup()

    def backfill_history(self) -> bool:
        """How the observation history starts on the robot's very first tick (imp.txt lines 6-7: still an open
        question with the organisers, whose suggestion was to fill it with the current observation). `auto` follows
        the policy's own deploy.yaml; `current`/`zeros` force either answer so both can be flown here."""
        if self.history_init == "current":
            return True
        if self.history_init == "zeros":
            return False
        return self.backfill

    def _reset_module_state(self) -> None:
        if hasattr(self._policy, "reset"):
            self._policy.reset()
        est = getattr(self._policy, "estimator", None)
        if hasattr(est, "reset"):
            est.reset()

    def warmup(self, calls: int = 3) -> None:
        """TorchScript optimises the graph on its first calls (about 1 s each); do that before the loop starts,
        like a robot that loads its policy before it is allowed to move. State is reset afterwards."""
        z = dict(q=self.default_joint_pos, dq=np.zeros(S.NUM_JOINTS, np.float32),
                 quat_wxyz=np.array([1.0, 0.0, 0.0, 0.0]), gyro=np.zeros(3, np.float32),
                 cmd_vel=np.zeros(3, np.float32), cmd_pose=self.nominal_pose)
        self.reset()
        for _ in range(calls):
            self.step(**z)
        self._reset_module_state()
        self.reset()

    def default_targets(self) -> np.ndarray:
        t = self.default_joint_pos.copy()
        for j in range(S.NUM_JOINTS):
            if self.kind[j] == "velocity":
                t[j] = 0.0
        return t

    def reset(self) -> None:
        """Fresh start: empty history, zero last action, standing targets, recurrent policy state cleared."""
        self.history = np.zeros(self.num_obs_history, np.float32)
        self.primed = False
        self.last_action = np.zeros(S.NUM_JOINTS, np.float32)
        self.targets = self.default_targets()

    def _term(self, name, raw, scale=1.0):
        clip = self.term_clips.get(name)
        if clip is not None:
            raw = np.clip(raw, clip[0], clip[1])
        return raw * scale

    def step(self, q, dq, quat_wxyz, gyro, cmd_vel, cmd_pose) -> StepOut:
        jpos = np.asarray(q, np.float32)
        jvel = np.asarray(dq, np.float32)
        rot = S._rot_from_quat(np.asarray(quat_wxyz, np.float64))
        proj_grav = (rot.T @ np.array([0.0, 0.0, -1.0])).astype(np.float32)
        ang_vel = np.asarray(gyro, np.float32)

        joint_pos_rel = jpos - self.default_joint_pos
        for j in S.WHEEL_COLUMN_IDX:
            joint_pos_rel[j] = 0.0
        jvel_obs = jvel[self._legacy_perm] if self._legacy_perm is not None else jvel

        parts = [
            self._term("velocity_commands", np.asarray(cmd_vel, np.float32)),
            self._term("base_ang_vel", ang_vel, self.ang_vel_scale),
            self._term("projected_gravity", proj_grav),
            self._term("joint_pos_rel", joint_pos_rel),
            self._term("joint_vel_rel", jvel_obs, self.joint_vel_scale),
            self._term("last_action", self.last_action),
        ]
        if self.has_pose_cmd:
            parts.append(self._term("pose_commands", np.asarray(cmd_pose, np.float32)))
        obs = np.concatenate(parts).astype(np.float32)

        n, o = self.num_obs_history, self.num_one_step_obs
        if not self.primed:
            if self.reset_policy_state:
                self._reset_module_state()
            if self.backfill_history():
                self.history = np.tile(obs, n // o)
            else:
                self.history = np.concatenate([obs, self.history[: n - o]]).astype(np.float32)
            self.primed = True
        else:
            self.history = np.concatenate([obs, self.history[: n - o]]).astype(np.float32)
        if not self.is_v2:
            self.history = np.clip(self.history, -100.0, 100.0)
        self.history = self.history.astype(np.float32)

        actions = self._policy_fn(S._policy_input(self.history, self.history_layout, o, self.has_pose_cmd))
        if not np.all(np.isfinite(actions)):
            actions = np.zeros(S.NUM_JOINTS, np.float32)
        if self.raw_action_clip is not None:
            actions = np.clip(actions, -self.raw_action_clip, self.raw_action_clip)
        self.last_action = actions.copy()

        for a in range(S.NUM_JOINTS):
            j = int(self.action_to_joint[a])
            if self.kind[j] == "position":
                raw = float(self.default_joint_pos[j]) + float(actions[a]) * float(self.scale[j])
            else:
                raw = float(actions[a]) * float(self.scale[j])
            self.targets[j] = float(np.clip(raw, self.lo[j], self.hi[j]))
        return StepOut(obs, self.history.copy(), actions, self.targets.copy())
