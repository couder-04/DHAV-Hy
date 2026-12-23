"""DRACO v2: recoverability-gated multi-axis curriculum (training-only).

Why
---
The v1 pilots switched every disturbance on at full strength from iteration 0
(150-350 N shoves, +12 kg payload, 40 ms latency, mu down to 0.3). Measured on
the setters' own final.pt in that env: every robot tipped past 65 deg within
12 s, so the single speed gate never saw < 3 % falls and sat at its 0.8 m/s
floor for the whole run.

v2 grows difficulty the way recent work does it:

* HORIZON (arXiv 2606.05143): expand ONE physical axis at a time, commit a
  harder range only while rollouts stay recoverable AND the already-mastered
  conditions do not regress; otherwise roll the candidate back toward the
  last committed range. Its compact "core" axes are actuation, mass,
  disturbance and COM, which are exactly ours (act / mass / push).
* TransCurriculum (arXiv 2603.14156): curriculum over commands AND domain
  randomization together, not speed alone; start from a narrow command range.
* Extending the Speed Limit, BP2 (arXiv 2609.13289): sample the next command
  near the robot's CURRENT speed (adaptive command scheduling; our DV lane);
  a fixed-acceleration schedule collapsed in their ablation.

Axes
----
  speed   forward command cap in m/s (start RACE_V2_SPEED0, max RACE_CAP_MAX)
  push    lateral impulse force + velocity kicks          level 0..1
  mass    payload mass + COM shift                        level 0..1
  act     actuator latency (1..8 physics steps) + wear     level 0..1
  ground  wheel friction low end + rolling drag            level 0..1

Each reset, every env draws its levels uniformly in [0, mastered]; for the
ACTIVE axis a fraction ``p_front`` of envs draws in [mastered, candidate]
instead ("frontier" envs). Speed frontier episodes are those whose driver
intent exceeded the mastered cap.

Every ``window`` finished episodes the active axis is judged:
  pass  frontier falls <= 5 %, frontier episodes >= 80 % long, non-frontier
        falls <= 4 % (no regression), and (speed only) high-band tracking
        error <= 15 %  -> candidate becomes mastered; next axis.
  fail  frontier falls > 20 % or non-frontier falls > 10 %
        -> candidate pulled halfway back to mastered (HORIZON rollback);
           after 3 fails the axis yields its turn.
  else  keep collecting; 8 undecided windows count as a fail.

State lives in ``env._xt_speed_v2`` (a plain dict), so the repo runner saves it
in every checkpoint and restores it on --resume (and on a warm start when
RACE_KEEP_CURRICULUM=1, see race_runner.py).
"""

from __future__ import annotations

import os

import torch

AXES = ("speed", "push", "mass", "act", "ground")
LVL_AXES = AXES[1:]
LVL = {name: i for i, name in enumerate(LVL_AXES)}  # column in env._race_lvl
# Speed gets every other turn: it is the objective; the rest is robustness.
ORDER = (0, 1, 0, 2, 0, 3, 0, 4)


def _f(name: str, default: float) -> float:
    return float(os.environ.get(name, default))


def lvl(env) -> torch.Tensor:
    """Per-env difficulty levels (num_envs, 4) in [0, 1]. Zeros until drawn."""
    t = getattr(env, "_race_lvl", None)
    if t is None:
        t = torch.zeros(env.num_envs, len(LVL_AXES), device=env.device)
        env._race_lvl = t
    return t


def _front(env) -> torch.Tensor:
    t = getattr(env, "_race_front", None)
    if t is None:
        t = torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)
        env._race_front = t
    return t


def _speed_step(m: float) -> float:
    return 0.2 if m < 2.6 - 1e-6 else 0.1


def _axis_max(i: int) -> float:
    return _f("RACE_CAP_MAX", 3.4) if i == 0 else 1.0


def _axis_step(i: int, m: float) -> float:
    return _speed_step(m) if i == 0 else _f("RACE_V2_LVL_STEP", 0.2)


N_ACC = 10  # 0-4 episodes/falls/length, 5-6 speed error, 7 all episodes, 8-9 yaw error at speed


def _new_state() -> dict:
    s0 = _f("RACE_V2_SPEED0", 0.6)
    l0 = _f("RACE_V2_LVL0", 0.2)
    m = [s0] + [l0] * len(LVL_AXES)
    st = {"m": m, "c": list(m), "order_i": 0, "active": 0, "fails": [0] * len(AXES),
          "acc": [0.0] * N_ACC, "undecided": 0, "decisions": 0, "last_commit": -1,
          "last": {"front_fall": float("nan"), "base_fall": float("nan"), "rel_err": float("nan"),
                   "yaw_err": float("nan"), "front_len": float("nan"), "fall": float("nan")}}
    _refresh_candidates(st)
    return st


def _refresh_candidates(st: dict) -> None:
    """Candidate = mastered + step wherever it is not already above mastered
    (also re-opens an axis when RACE_CAP_MAX is raised between stages)."""
    for i in range(len(AXES)):
        mx = _axis_max(i)
        st["m"][i] = min(st["m"][i], mx)
        if st["c"][i] <= st["m"][i] + 1e-6 or st["c"][i] > mx + 1e-6:
            st["c"][i] = min(st["m"][i] + _axis_step(i, st["m"][i]), mx)


def _open(st: dict, i: int) -> bool:
    return st["c"][i] > st["m"][i] + 1e-6


def _next_axis(st: dict) -> None:
    for _ in range(len(ORDER)):
        st["order_i"] = (st["order_i"] + 1) % len(ORDER)
        i = ORDER[st["order_i"]]
        if _open(st, i):
            st["active"] = i
            return
    st["active"] = -1  # everything mastered: keep training at full difficulty


def race_v2_curriculum(
    env,
    env_ids: torch.Tensor,
    command_name: str = "twist",
    ref_name: str = "race_ref",
    p_front: float = 0.35,
    window: int = 1500,
    min_front: int = 80,
    pass_front_fall: float = 0.05,
    pass_front_len: float = 0.80,
    pass_base_fall: float = 0.04,
    pass_err: float = 0.15,
    pass_yaw_err: float = 0.5,
    min_yaw_mag: float = 100.0,
    fail_front_fall: float = 0.20,
    fail_base_fall: float = 0.10,
    max_undecided: int = 8,
) -> dict[str, torch.Tensor]:
    """mjlab curriculum term. Called at reset with the ids about to reset
    (pre-reset state: termination flags and episode lengths still valid)."""
    window = int(_f("RACE_V2_WINDOW", window))
    min_front = max(10, min(min_front, int(0.06 * window)))
    frozen = os.environ.get("RACE_V2_FREEZE") == "1"
    st = getattr(env, "_xt_speed_v2", None)
    if not isinstance(st, dict) or "m" not in st:
        st = _new_state()
        env._xt_speed_v2 = st
    if len(st["acc"]) < N_ACC:  # state saved by an older version
        st["acc"] = list(st["acc"]) + [0.0] * (N_ACC - len(st["acc"]))
    _refresh_candidates(st)
    if st["active"] >= 0 and not _open(st, st["active"]):
        _next_axis(st)
    elif st["active"] < 0 and any(_open(st, i) for i in range(len(AXES))):
        _next_axis(st)
    cmd = env.command_manager.get_term(command_name)
    ref = env.command_manager.get_term(ref_name)
    L = lvl(env)
    F = _front(env)
    a = st["active"]

    # ---------------------------------------------------- account the episodes
    if env_ids is not None and len(env_ids) > 0:
        ids = env_ids.to(env.device, dtype=torch.long)
        ep_len = env.episode_length_buf[ids].float()
        real = ep_len > 0  # the very first reset is not an episode
        if bool(real.any()):
            ids_r = ids[real]
            fell = env.reset_terminated[ids_r].float()
            frac = (ep_len[real] / max(float(env.max_episode_length), 1.0)).clamp(max=1.0)
            if a == 0:
                vmax = getattr(cmd, "vmax", None)
                # Check robots above the halfway point between mastered and candidate speed
                mid = 0.5 * (st["m"][0] + st["c"][0])
                front = (vmax[ids_r] >= mid) if vmax is not None else torch.zeros_like(fell, dtype=torch.bool)
            elif a > 0:
                front = F[ids_r]
            else:
                front = torch.zeros_like(fell, dtype=torch.bool)
            ff = front.float()
            acc = st["acc"]
            acc[0] += float(ff.sum())                    # frontier episodes
            acc[1] += float((fell * ff).sum())           # frontier falls
            acc[2] += float((frac * ff).sum())           # frontier length
            acc[3] += float((1.0 - ff).sum())            # base episodes
            acc[4] += float((fell * (1.0 - ff)).sum())   # base falls
            if ref is not None:
                acc[5] += float(ref.metrics["hs_err"][ids_r].sum())
                acc[6] += float(ref.metrics["hs_mag"][ids_r].sum())
                if "hs_wz_err" in ref.metrics:
                    acc[8] += float(ref.metrics["hs_wz_err"][ids_r].sum())
                    acc[9] += float(ref.metrics["hs_wz_mag"][ids_r].sum())
            acc[7] += float(real.sum())                  # all episodes

    # --------------------------------------------------------------- decide
    acc = st["acc"]
    if acc[7] >= window:
        fn, bn = acc[0], acc[3]
        front_fall = acc[1] / fn if fn > 0 else float("nan")
        front_len = acc[2] / fn if fn > 0 else float("nan")
        base_fall = acc[4] / bn if bn > 0 else 0.0
        rel_err = acc[5] / acc[6] if acc[6] > 0 else float("nan")
        yaw_err = acc[8] / acc[9] if acc[9] > 0 else float("nan")
        st["last"] = {"front_fall": front_fall, "base_fall": base_fall, "rel_err": rel_err,
                      "yaw_err": yaw_err, "front_len": front_len,
                      "fall": (acc[1] + acc[4]) / max(acc[7], 1.0)}
        if not frozen and a >= 0:
            enough = fn >= min_front
            # speed only advances if the robot also STEERS at that speed.
            # Steer ramp: starts lenient (~0.95 error, allowing donor's 3-11% turn) and ramps
            # to 0.75 error (25% turn followed) as speed climbs to 3.4 m/s.
            m_spd = st["m"][0]
            cur_pass_yaw = max(0.75, 0.95 - 0.20 * max(0.0, m_spd - 0.6) / 2.8) if pass_yaw_err >= 0.5 else pass_yaw_err
            yaw_ok = (acc[9] >= min_yaw_mag and yaw_err <= cur_pass_yaw)
            err_ok = a != 0 or (rel_err == rel_err and rel_err <= pass_err and yaw_ok)
            passed = (enough and front_fall <= pass_front_fall and front_len >= pass_front_len
                      and base_fall <= pass_base_fall and err_ok)
            hard = (enough and front_fall > fail_front_fall) or base_fall > fail_base_fall
            if passed:
                st["m"][a] = st["c"][a]
                st["c"][a] = min(st["m"][a] + _axis_step(a, st["m"][a]), _axis_max(a))
                st["fails"][a] = 0
                st["undecided"] = 0
                st["last_commit"] = a
                st["decisions"] += 1
                _next_axis(st)
            elif hard or st["undecided"] + 1 >= max_undecided:
                # HORIZON rollback: pull the candidate halfway back to mastered.
                gap = st["c"][a] - st["m"][a]
                min_gap = 0.10 if a == 0 else 0.05
                st["c"][a] = st["m"][a] + max(0.5 * gap, min_gap)
                st["fails"][a] += 1
                st["undecided"] = 0
                # Non-frontier envs falling = the policy regressed on what it had
                # mastered: give back one step of the axis committed last.
                if base_fall > fail_base_fall and st["last_commit"] >= 0:
                    j = st["last_commit"]
                    floor = _f("RACE_V2_SPEED0", 0.6) if j == 0 else 0.0
                    st["m"][j] = max(floor, st["m"][j] - _axis_step(j, st["m"][j]))
                    st["c"][j] = min(st["m"][j] + _axis_step(j, st["m"][j]), _axis_max(j))
                    st["last_commit"] = -1
                if st["fails"][a] >= 3:
                    st["fails"][a] = 0
                    _next_axis(st)
            else:
                st["undecided"] += 1
        st["acc"] = [0.0] * N_ACC
        a = st["active"]

    # --------------------------------------------- command cap for the fleet
    cap = st["c"][0] if a == 0 else st["m"][0]
    cmd.cfg.ranges.lin_vel_x = (-min(1.0, cap), cap)
    env._xt_speed_race_cap = float(cap)  # read by export/bench like v1

    # ------------------------------------------- draw levels for these envs
    if env_ids is not None and len(env_ids) > 0:
        ids = env_ids.to(env.device, dtype=torch.long)
        k = ids.numel()
        m = torch.tensor(st["m"][1:], device=env.device)
        draw = torch.rand(k, len(LVL_AXES), device=env.device) * m
        F[ids] = False
        if a > 0:
            j = a - 1
            fr = torch.rand(k, device=env.device) < p_front
            lo, hi = st["m"][a], st["c"][a]
            draw[fr, j] = lo + (hi - lo) * torch.rand(int(fr.sum()), device=env.device)
            F[ids] = fr
        L[ids] = draw

    last = st["last"]
    out = {
        "race_cap_x": cap,
        "race_fall_rate": last["fall"],
        "race_rel_err": last["rel_err"],
        "v2_yaw_err": last.get("yaw_err", float("nan")),
        "v2_axis": float(a),
        "v2_front_fall": last["front_fall"],
        "v2_base_fall": last["base_fall"],
        "v2_speed": st["m"][0],
        "v2_speed_try": st["c"][0],
    }
    for i, name in enumerate(LVL_AXES, start=1):
        out[f"v2_{name}"] = st["m"][i]
    return {k: torch.tensor(float(v)) for k, v in out.items()}


# ---------------------------------------------------------------------------
# Level-scaled disturbances
# ---------------------------------------------------------------------------
def _lerp_param(easy, full, s: float):
    """easy=None (or a missing key) means the nominal end is (0, 0)."""
    if isinstance(full, dict):
        return {k: _lerp_param(easy.get(k) if isinstance(easy, dict) else None, v, s)
                for k, v in full.items()}
    if isinstance(full, (tuple, list)) and len(full) == 2 and all(isinstance(x, (int, float)) for x in full):
        e = easy if isinstance(easy, (tuple, list)) else (0.0, 0.0)
        return (e[0] + (full[0] - e[0]) * s, e[1] + (full[1] - e[1]) * s)
    return full


def leveled(inner, axis: str, easy: dict, buckets: int = 4):
    """Wrap a setters'/mjlab event function so each env gets the range for its
    own level on ``axis``: params = lerp(easy, full, level). Envs are grouped
    into ``buckets`` quantized levels (one call per group). ``easy`` gives the
    near-nominal end of every scaled param; unlisted params pass through."""
    col = LVL[axis]

    def _fn(env, env_ids, **params):
        if env_ids is None:
            env_ids = torch.arange(env.num_envs, device=env.device)
        env_ids = env_ids.to(env.device, dtype=torch.long)
        if env_ids.numel() == 0:
            return
        q = torch.round(lvl(env)[env_ids, col] * buckets) / buckets
        for b in torch.unique(q).tolist():
            sel = env_ids[q == b]
            scaled = {k: (_lerp_param(easy[k], v, float(b)) if k in easy else v)
                      for k, v in params.items()}
            inner(env, sel, **scaled)

    _fn.__name__ = f"leveled_{axis}_{getattr(inner, '__name__', 'event')}"
    return _fn


class LevelLatency:
    """Per-env actuator latency from the ``act`` level, held for the episode
    plus 0..``jitter`` steps of per-step jitter. The articulation's delay buffer
    must be built with hold_prob=1.0 so it never re-samples on its own."""

    def __init__(self, cfg, env):
        self.asset = env.scene["robot"]

    def reset(self, env_ids=None):
        pass

    def __call__(self, env, env_ids, min_lag: int = 1, max_lag: int = 8, jitter: int = 1):
        del env_ids
        lv = lvl(env)[:, LVL["act"]]
        base = min_lag + torch.round(lv * (max_lag - 1 - min_lag)).long()
        j = torch.randint(0, jitter + 1, base.shape, device=base.device)
        lags = (base + j).clamp(min_lag, max_lag)
        for act in self.asset.actuators:
            if hasattr(act, "set_lags"):
                act.set_lags(lags)
