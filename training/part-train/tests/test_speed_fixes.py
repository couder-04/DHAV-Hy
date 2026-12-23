"""Stage 2 unit & regression tests for DHAV-Hy speed/drift fixes.

Covers:
  1. Item 7  (t18): launch_speed v_norm=5.5 (DARK_L_VNORM) vs default 3.0.
  2. Item 8  (t18): directional_progress cap_margin=0.15 + max_progress_rate=8.15,
                    track_lin_vel_x_tight (k=0.08, w=1.0), track_lin_vel_x_lin (scale=8.0, w=0.5),
                    overspeed (w=-1.0, margin=0.25), CPG B_MAX=5.0 vs 3.5 above 6.5 m/s,
                    at-cap command band [6.4, 8.0] m/s (DARK_ATCAP_BAND=0.2 at cap=8.0).
  3. Item 9  (t18): speed-scaled smoothness for legs (v0=2.5, s_min=0.2, p=1 & p=2) and wheels
                    (v0=3.5, p=1.0, s_min=0.5), proving exact identity below 2.5 m/s and braking-aware v_ref.
  4. Item 10 (t18): MergedDrift formula, caps (4, 4, 9), weight -0.40, straight-only & 0.5 s settle gates,
                    turn-to-straight vs rest-to-straight anchors, removal of x_lane / launch_heading /
                    straight_yaw and lateral-only off_direction while keeping backward off_direction and track_lin_vel_y.
  5. Item 11 (S6):  xfarm S6 speed fixes (default off; when enabled: x_max=8.0 + deploy vx_max=8.0,
                    directional_progress max_progress_rate=8.5 + cap_to_command=True on read-only dark,
                    tracking k=0.15 & std_max=2.24, torque_headroom on LEG_JOINTS only,
                    mech_power divided by max(v_ref, 1)).
  6. Item 12 (B3):  Bit-identical trajectory test on a real ManagerBasedRlEnv comparing untouched
                    GPU_Runner/.../t18-bt against xfarm/experiments/t18-speed-fixes under B3.json
                    (all new flags off) across 40 steps (standing, launch, >6.5 m/s gallop, drift, turn, brake, reset).
"""
from __future__ import annotations

import contextlib
import json
import math
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")

PART_ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = PART_ROOT.parent
EXP_DIR = PART_ROOT / "training"
NEW_CODE = EXP_DIR / "code"
ARMS_S3 = EXP_DIR / "arms_stage3"
REF_EXP_DIR = Path(os.environ.get("REF_EXP_DIR", str(REPO_ROOT / "ref_t18_bt")))
REF_CODE = REF_EXP_DIR / "code"
ASSETS_DIR = Path(os.environ.get("DHAV_ASSETS_DIR", str(REPO_ROOT / "dark" / "xterra_loco" / "mjlab" / "assets" / "dhav1w")))


@pytest.fixture(scope="module", autouse=True)
def _tpkg_on_path(tmp_path_factory):
    """Put a linked temp copy of experiments/t18-speed-fixes/code on sys.path (under tpkg.* namespace)."""
    tmp_code = tmp_path_factory.mktemp("tpkg_mod") / "code"
    shutil.copytree(NEW_CODE, tmp_code)
    _link_rbw1_assets(tmp_code)
    code_str = str(tmp_code)
    sys.path.insert(0, code_str)
    try:
        yield
    finally:
        if code_str in sys.path:
            sys.path.remove(code_str)
        for k in [m for m in list(sys.modules) if m == "tpkg" or m.startswith("tpkg.")]:
            sys.modules.pop(k, None)


@contextlib.contextmanager
def _env_vars(overrides: dict[str, str | None], clear_dark: bool = True):
    snap = dict(os.environ)
    try:
        if clear_dark:
            for k in list(os.environ):
                if k.startswith("DARK_") or k == "XFARM_S6_SPEED_FIXES":
                    os.environ.pop(k, None)
        for k, v in overrides.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = str(v)
        yield
    finally:
        os.environ.clear()
        os.environ.update(snap)


def _link_rbw1_assets(code_dir: Path) -> None:
    """Link DHAV assets into a temporary copy of code_dir/tpkg/mjlab/assets/rbw1 when available."""
    if not ASSETS_DIR.is_dir():
        return
    dst = code_dir / "tpkg" / "mjlab" / "assets" / "rbw1"
    for name in ("meshes", "urdf", "LICENSE"):
        if (ASSETS_DIR / name).exists() and not (dst / name).exists():
            os.symlink(ASSETS_DIR / name, dst / name)
    xml_dir = dst / "xmls"
    xml_dir.mkdir(exist_ok=True)
    robots = [f for f in (ASSETS_DIR / "xmls").iterdir() if f.suffix == ".xml" and not f.name.startswith("scene_")]
    assert len(robots) == 1
    const_txt = (dst / "rbw1_constants.py").read_text(encoding="utf-8")
    m = re.search(r'Path\(__file__\)\.parent / "xmls" / "([^"]+)"', const_txt)
    assert m is not None
    target = xml_dir / m.group(1)
    if not target.exists():
        os.symlink(robots[0], target)


def _fake_env(
    num_envs: int,
    cmd_xyz: torch.Tensor,
    vel_b_xyz: torch.Tensor | None = None,
    pos_w_xyz: torch.Tensor | None = None,
    heading_w: torch.Tensor | None = None,
    step_dt: float = 0.02,
    ep_len: int = 10,
    step_counter: int = 1,
):
    if vel_b_xyz is None:
        vel_b_xyz = torch.zeros(num_envs, 3)
    if pos_w_xyz is None:
        pos_w_xyz = torch.zeros(num_envs, 3)
    if heading_w is None:
        heading_w = torch.zeros(num_envs)
    quat = torch.zeros(num_envs, 4)
    quat[:, 0] = torch.cos(0.5 * heading_w)
    quat[:, 3] = torch.sin(0.5 * heading_w)
    robot_data = SimpleNamespace(
        root_link_lin_vel_b=vel_b_xyz,
        root_link_ang_vel_b=torch.zeros(num_envs, 3),
        root_link_pos_w=pos_w_xyz,
        root_link_quat_w=quat,
        heading_w=heading_w,
        projected_gravity_b=torch.tensor([[0.0, 0.0, -1.0]]).expand(num_envs, 3).clone(),
    )
    launch_term = SimpleNamespace(
        refresh=lambda: None,
        vel=vel_b_xyz,
        v_go=cmd_xyz[:, 0].clamp(min=0.0),
        window=(cmd_xyz[:, 0] >= 0.3).float(),
    )
    cmd_mgr = SimpleNamespace(
        get_command=lambda _name="twist": cmd_xyz,
        get_term=lambda name="twist": launch_term if name == "launch" else None,
    )
    return SimpleNamespace(
        num_envs=num_envs,
        device=cmd_xyz.device,
        step_dt=step_dt,
        episode_length_buf=torch.full((num_envs,), ep_len, dtype=torch.long),
        common_step_counter=step_counter,
        scene={"robot": SimpleNamespace(data=robot_data)},
        command_manager=cmd_mgr,
    )


# ----------------------------------------------------------------------------- Item 7: launch_speed v_norm
def test_item7_launch_speed_vnorm_formula():
    from tpkg.mjlab.tasks.velocity.mdp import launch as L

    vx = torch.tensor([0.0, 2.25, 4.5, 6.6, 8.25, 9.0])
    n = vx.numel()
    cmd = torch.stack([torch.full_like(vx, 8.5), torch.zeros_like(vx), torch.zeros_like(vx)], dim=1)
    vel_b = torch.stack([vx, torch.zeros_like(vx), torch.zeros_like(vx)], dim=1)

    # Default (DARK_L_VNORM unset -> v_norm = 3.0): saturates at 1.5 * 3.0 = 4.5 m/s
    with _env_vars({"DARK_DECEL": "0"}):
        env0 = _fake_env(n, cmd, vel_b_xyz=vel_b)
        out_default = L.launch_speed(env0, cap_to_go=True)
    expected_default = torch.clamp(vx / 3.0, 0.0, 1.5)
    assert torch.allclose(out_default, expected_default, atol=1e-6)
    assert out_default[2].item() == pytest.approx(1.5)
    assert out_default[4].item() == pytest.approx(1.5)  # already flat above 4.5 m/s

    # Fixed (DARK_L_VNORM = 5.5): saturates at 1.5 * 5.5 = 8.25 m/s
    with _env_vars({"DARK_DECEL": "0", "DARK_L_VNORM": "5.5"}):
        env1 = _fake_env(n, cmd, vel_b_xyz=vel_b)
        out_55 = L.launch_speed(env1, cap_to_go=True)
    expected_55 = torch.clamp(vx / 5.5, 0.0, 1.5)
    assert torch.allclose(out_55, expected_55, atol=1e-6)
    assert out_55[2].item() == pytest.approx(4.5 / 5.5, rel=1e-6)
    assert out_55[3].item() == pytest.approx(1.2, rel=1e-6)
    assert out_55[4].item() == pytest.approx(1.5, rel=1e-6)
    assert out_55[5].item() == pytest.approx(1.5, rel=1e-6)

    # cap_to_go=True at cmd=6.6 caps payout at min(1.5, 6.6 / 5.5) = 1.2
    cmd_66 = torch.stack([torch.full_like(vx, 6.6), torch.zeros_like(vx), torch.zeros_like(vx)], dim=1)
    with _env_vars({"DARK_DECEL": "0", "DARK_L_VNORM": "5.5"}):
        env2 = _fake_env(n, cmd_66, vel_b_xyz=vel_b)
        out_cap66 = L.launch_speed(env2, cap_to_go=True)
    assert torch.allclose(out_cap66, torch.minimum(vx / 5.5, torch.full_like(vx, 1.2)), atol=1e-6)

    # Standing / reverse commands (< 0.3 m/s) pay zero
    cmd_stand = torch.tensor([[0.0, 0.0, 0.0], [-0.5, 0.0, 0.0]])
    vel_stand = torch.tensor([[3.0, 0.0, 0.0], [3.0, 0.0, 0.0]])
    with _env_vars({"DARK_DECEL": "0", "DARK_L_VNORM": "5.5"}):
        out_stand = L.launch_speed(_fake_env(2, cmd_stand, vel_b_xyz=vel_stand), cap_to_go=True)
    assert torch.equal(out_stand, torch.zeros(2))


# ----------------------------------------------------------------------------- Item 8: speed rewards + CPG B_MAX + at-cap band
def test_item8_directional_progress_margin_and_overspeed_and_tracking():
    from tpkg.mjlab.tasks.velocity.mdp import go2_parity_rewards as gpr
    from tpkg.mjlab.tasks.velocity.mdp import launch as L
    from tpkg.mjlab.tasks.velocity.mdp import rewards as xr

    # 1. directional_progress with cap_to_command=True, cap_margin=0.15, max_progress_rate=8.15
    cmd = torch.tensor([[8.0, 0.0, 0.0], [6.0, 0.0, 0.0]])
    env = _fake_env(2, cmd, pos_w_xyz=torch.zeros(2, 3), step_dt=0.02, ep_len=5)
    # Step 0 initializes ledger and returns 0
    r0 = gpr.directional_progress(env, "twist", max_progress_rate=8.15, cap_to_command=True, cap_margin=0.15)
    assert torch.equal(r0, torch.zeros(2))
    # Step 1 advances +0.17 m in 0.02 s -> raw rate = 8.5 m/s
    env.scene["robot"].data.root_link_pos_w = torch.tensor([[0.17, 0.0, 0.0], [0.17, 0.0, 0.0]])
    r1 = gpr.directional_progress(env, "twist", max_progress_rate=8.15, cap_to_command=True, cap_margin=0.15)
    assert torch.allclose(r1, torch.tensor([8.15, 6.15]), atol=1e-5)

    # Without cap_margin (default 0.0, max_progress_rate=8.0), caps at [8.0, 6.0]
    env_b = _fake_env(2, cmd, pos_w_xyz=torch.zeros(2, 3), step_dt=0.02, ep_len=5)
    gpr.directional_progress(env_b, "twist", max_progress_rate=8.0, cap_to_command=True)
    env_b.scene["robot"].data.root_link_pos_w = torch.tensor([[0.17, 0.0, 0.0], [0.17, 0.0, 0.0]])
    rb = gpr.directional_progress(env_b, "twist", max_progress_rate=8.0, cap_to_command=True)
    assert torch.allclose(rb, torch.tensor([8.0, 6.0]), atol=1e-5)

    # 2. overspeed with margin=0.25 (weight -1.0 in config)
    with _env_vars({"DARK_DECEL": "0"}):
        cmd_ov = torch.tensor([[7.0, 0.0, 0.0], [7.0, 0.0, 0.0], [7.0, 0.0, 0.0]])
        vel_ov = torch.tensor([[7.20, 0.0, 0.0], [7.25, 0.0, 0.0], [7.75, 0.0, 0.0]])
        ov = L.overspeed(_fake_env(3, cmd_ov, vel_b_xyz=vel_ov), margin=0.25)
    assert torch.allclose(ov, torch.tensor([0.0, 0.0, 0.25]), atol=1e-6)

    # 3. track_lin_vel_x_tight (k=0.08, std_min=0.15, std_max=2.5) & track_lin_vel_x_lin (scale=8.0)
    with _env_vars({"DARK_DECEL": "0"}):
        cmd_tr = torch.tensor([[8.0, 0.0, 0.0], [8.0, 0.0, 0.0], [1.0, 0.0, 0.0]])
        vel_tr = torch.tensor([[8.0, 0.0, 0.0], [7.36, 0.0, 0.0], [0.85, 0.0, 0.0]])
        env_tr = _fake_env(3, cmd_tr, vel_b_xyz=vel_tr)
        tight = xr.track_lin_vel_x_percmd_exp(env_tr, "twist", k=0.08, std_min=0.15, std_max=2.5)
        lin8 = xr.track_lin_vel_x_lin(env_tr, scale=8.0, command_name="twist")
    # At cmd=8.0, std = clip(0.08*8.0, 0.15, 2.5) = 0.64 -> err=0.64 gives exp(-1)
    # At cmd=1.0, 0.08*1.0=0.08 < std_min=0.15 -> std=0.15 -> err=0.15 gives exp(-1)
    assert torch.allclose(tight, torch.tensor([1.0, math.exp(-1.0), math.exp(-1.0)]), atol=1e-6)
    assert torch.allclose(lin8, torch.tensor([1.0, 1.0 - 0.64 / 8.0, 1.0 - 0.15 / 8.0]), atol=1e-6)


def test_item8_cpg_bmax_and_atcap_band():
    from tpkg.mjlab.gait import cpg

    v_cmd = torch.tensor([5.0, 6.5, 7.5, 8.0, 8.5])
    # Default b_max = 3.5 freezes schedule above 6.5 m/s (b = clamp(v - 3.0, 0, 3.5))
    f35, beta35, _g35, _d35, _on35 = cpg.schedule(v_cmd, freq_scale=1.25, b_max=3.5)
    b35 = torch.tensor([2.0, 3.5, 3.5, 3.5, 3.5])
    assert torch.allclose(f35, (2.6 + 0.167 * b35) * 1.25, atol=1e-6)
    assert torch.allclose(beta35, 0.40 - 0.04 * b35, atol=1e-6)
    assert f35[2].item() == pytest.approx(f35[1].item())
    assert f35[3].item() == pytest.approx(f35[1].item())

    # Lifted b_max = 5.0 keeps scaling smoothly up to 8.0 m/s (b = [2.0, 3.5, 4.5, 5.0, 5.0])
    f50, beta50, _g50, d50, on50 = cpg.schedule(v_cmd, freq_scale=1.25, b_max=5.0)
    b50 = torch.tensor([2.0, 3.5, 4.5, 5.0, 5.0])
    assert torch.allclose(f50, (2.6 + 0.167 * b50) * 1.25, atol=1e-6)
    assert torch.allclose(beta50, 0.40 - 0.04 * b50, atol=1e-6)
    assert torch.allclose(on50, torch.ones_like(v_cmd), atol=1e-6)
    assert f50[3].item() > f50[2].item() > f50[1].item()

    # advance() & leg_offsets() reflect lifted b_max above 6.5 m/s while staying identical at <= 6.5 m/s
    th = torch.full((5, 4), 0.7)
    r = torch.ones(5)
    dr = torch.zeros(5)
    latch = torch.zeros(5)
    th35, *_ = cpg.advance(th.clone(), r.clone(), dr.clone(), v_cmd.clone(), v_cmd, 0.02, 0.14, 6.0, 2.5, 1.25, latch.clone(), 0.0, 2.5, b_max=3.5)
    th50, *_ = cpg.advance(th.clone(), r.clone(), dr.clone(), v_cmd.clone(), v_cmd, 0.02, 0.14, 6.0, 2.5, 1.25, latch.clone(), 0.0, 2.5, b_max=5.0)
    assert torch.allclose(th35[:2], th50[:2], atol=1e-6)  # identical at <= 6.5 m/s
    assert not torch.allclose(th35[3], th50[3])           # distinct phase step at 8.0 m/s
    lo35 = cpg.leg_offsets(th, r, v_cmd, clearance=0.07, press=0.015, freq_scale=1.25, b_max=3.5)
    lo50 = cpg.leg_offsets(th, r, v_cmd, clearance=0.07, press=0.015, freq_scale=1.25, b_max=5.0)
    assert torch.allclose(lo35[:2], lo50[:2], atol=1e-6)
    assert not torch.allclose(lo35[3], lo50[3])

    # Verify A1.json config wiring: b_max=5.0, at_cap_band=0.2 -> [6.4, 8.0] at cap=8.0, and all Item 7 & 8 params
    from tpkg.mjlab.tasks.velocity.config.rbw1.launch_env_cfg import rbw1_launch_env_cfg

    a1_env = json.loads((ARMS_S3 / "A1.json").read_text(encoding="utf-8"))
    with _env_vars(a1_env):
        cfg = rbw1_launch_env_cfg(play=False)
    assert cfg.commands["gait"].b_max == pytest.approx(5.0)
    assert cfg.commands["twist"].rel_atcap_envs == pytest.approx(0.2)
    assert cfg.commands["twist"].atcap_band_frac == pytest.approx(0.2)
    # With cap = 8.0 and atcap_band_frac = 0.2, [cap*(1 - band), cap] == [6.4, 8.0] m/s
    cap = cfg.curriculum["speed_levels"].params["x_max"]
    band_lo = cap * (1.0 - cfg.commands["twist"].atcap_band_frac)
    assert (band_lo, cap) == pytest.approx((6.4, 8.0))
    assert cfg.rewards["launch_speed"].params["v_norm"] == pytest.approx(5.5)
    assert cfg.rewards["directional_progress"].params["cap_margin"] == pytest.approx(0.15)
    assert cfg.rewards["directional_progress"].params["max_progress_rate"] == pytest.approx(8.15)
    assert cfg.rewards["track_lin_vel_x_tight"].weight == pytest.approx(1.0)
    assert cfg.rewards["track_lin_vel_x_tight"].params["k"] == pytest.approx(0.08)
    assert cfg.rewards["track_lin_vel_x_lin"].weight == pytest.approx(0.5)
    assert cfg.rewards["track_lin_vel_x_lin"].params["scale"] == pytest.approx(8.0)
    assert cfg.rewards["overspeed"].weight == pytest.approx(-1.0)
    assert cfg.rewards["overspeed"].params["margin"] == pytest.approx(0.25)


# ----------------------------------------------------------------------------- Item 9: speed-scaled action smoothness
def test_item9_smoothness_speed_scaling_formula_and_braking():
    from tpkg.mjlab.tasks.velocity.mdp import rewards as xr

    v_ref = torch.tensor([-0.5, 0.0, 1.0, 2.5, 3.5, 5.0, 7.5, 8.0, 15.0])
    # Legs p=1 (A2a): v0=2.5, s_min=0.2 -> identically 1.0 at <= 2.5 m/s
    s_leg_p1 = xr.smoothness_speed_scale(v_ref, v0=2.5, p=1.0, s_min=0.2)
    exp_leg_p1 = torch.tensor([1.0, 1.0, 1.0, 1.0, 2.5 / 3.5, 0.5, 1.0 / 3.0, 0.3125, 0.2])
    assert torch.equal(s_leg_p1[:4], torch.ones(4))  # bit-identical 1.0 below/at 2.5 m/s
    assert torch.allclose(s_leg_p1, exp_leg_p1, atol=1e-6)

    # Legs p=2 (A2b): v0=2.5, s_min=0.2
    s_leg_p2 = xr.smoothness_speed_scale(v_ref, v0=2.5, p=2.0, s_min=0.2)
    exp_leg_p2 = torch.tensor([1.0, 1.0, 1.0, 1.0, (2.5 / 3.5) ** 2, 0.25, 0.2, 0.2, 0.2])
    assert torch.equal(s_leg_p2[:4], torch.ones(4))
    assert torch.allclose(s_leg_p2, exp_leg_p2, atol=1e-6)

    # Wheels: v0=3.5, p=1.0, s_min=0.5 -> identically 1.0 at <= 3.5 m/s
    s_whl = xr.smoothness_speed_scale(v_ref, v0=3.5, p=1.0, s_min=0.5)
    exp_whl = torch.tensor([1.0, 1.0, 1.0, 1.0, 1.0, 0.7, 0.5, 0.5, 0.5])
    assert torch.equal(s_whl[:5], torch.ones(5))
    assert torch.allclose(s_whl, exp_whl, atol=1e-6)

    # End-to-end check on action_rate_l2_term & smoothness_term, including braking-aware forward_ref
    n = 4
    act_t = torch.tensor([[0.4, -0.2, 0.1]] * n)
    prev_t = torch.tensor([[0.1, 0.1, -0.2]] * n)
    prev2_t = torch.tensor([[0.0, 0.2, -0.1]] * n)
    raw_rate_sq = torch.sum((act_t - prev_t) ** 2, dim=1)
    raw_acc_sq = torch.sum((act_t - 2.0 * prev_t + prev2_t) ** 2, dim=1)

    def _make_act_env(cmd_x_vals: list[float], step_c: int = 1):
        cmd_t = torch.tensor([[x, 0.0, 0.0] for x in cmd_x_vals], dtype=torch.float32)
        e = _fake_env(len(cmd_x_vals), cmd_t, step_counter=step_c)
        n_rows = len(cmd_x_vals)
        term = SimpleNamespace(
            _raw_actions=act_t[:n_rows],
            _prev_raw_actions=prev_t[:n_rows],
            _prev_prev_raw_actions=prev2_t[:n_rows],
        )
        e.action_manager = SimpleNamespace(
            active_terms=("joint_pos",),
            action_term_dim=(3,),
            action=act_t[:n_rows],
            prev_action=prev_t[:n_rows],
            prev_prev_action=prev2_t[:n_rows],
            get_term=lambda _n: term,
        )
        return e

    with _env_vars({"DARK_DECEL": "4.0"}):
        e_check = _make_act_env([0.0, 2.5, 5.0, 8.0], step_c=1)
        unscaled_r = xr.action_rate_l2_term(e_check, ("joint_pos",))
        scaled_r = xr.action_rate_l2_term(
            e_check, ("joint_pos",), speed_scale_v0=2.5, speed_scale_p=1.0, speed_scale_min=0.2
        )
        scaled_s = xr.smoothness_term(
            e_check, ("joint_pos",), speed_scale_v0=2.5, speed_scale_p=2.0, speed_scale_min=0.2
        )
        assert torch.equal(scaled_r[:2], unscaled_r[:2])  # bit-identical at <= 2.5 m/s
        assert torch.allclose(scaled_r, raw_rate_sq * torch.tensor([1.0, 1.0, 0.5, 0.3125]), atol=1e-6)
        assert torch.allclose(scaled_s, raw_acc_sq * torch.tensor([1.0, 1.0, 0.25, 0.2]), atol=1e-6)

        # Braking test: robot running at v_x=6.0, step 1 cmd=6.0 -> v_ref=6.0; step 2 cmd->0.0, DECEL=4.0, dt=0.02 -> v_ref=5.92 m/s
        e_brake = _make_act_env([6.0], step_c=1)
        e_brake.scene["robot"].data.root_link_lin_vel_b = torch.tensor([[6.0, 0.0, 0.0]])
        xr.action_rate_l2_term(e_brake, ("joint_pos",), speed_scale_v0=2.5, speed_scale_p=1.0, speed_scale_min=0.2)
        e_brake.common_step_counter = 2
        e_brake.command_manager = SimpleNamespace(get_command=lambda _n="twist": torch.tensor([[0.0, 0.0, 0.0]]))
        r_braking = xr.action_rate_l2_term(
            e_brake, ("joint_pos",), speed_scale_v0=2.5, speed_scale_p=1.0, speed_scale_min=0.2
        )
        assert r_braking[0].item() == pytest.approx(raw_rate_sq[0].item() * (2.5 / 5.92), rel=1e-5)


# ----------------------------------------------------------------------------- Item 10: MergedDrift reward & term removal
def test_item10_merged_drift_formula_and_state_machine():
    from tpkg.mjlab.tasks.velocity.mdp import drift as DR
    from tpkg.mjlab.tasks.velocity.mdp import go2_parity_rewards as gpr
    from tpkg.mjlab.tasks.velocity.config.rbw1.launch_env_cfg import rbw1_launch_env_cfg

    # 1. Pure formula test on hand-made inputs (including D_t < D0, D_t > D0, and individual caps 4, 4, 9)
    e = torch.tensor([0.0, 0.05, 0.50, 0.50, 5.0])
    d_along = torch.tensor([0.0, 0.5, 40.0, 2.0, 2.0])
    dpsi = torch.tensor([0.0, 0.025, 0.05, 0.50, 0.50])
    cost = DR.merged_drift_cost(e, d_along, dpsi, theta_e=0.025, d0=2.0, h0=0.05, e_max=1.0)
    # idx 0: 0 + 0 + 0 = 0
    # idx 1: denom=0.025*2.0=0.05 -> (0.05/0.05)^2=1.0; (0.025/0.05)^2=0.25; (0.05/1)^2=0.0025 -> 1.2525
    # idx 2: denom=0.025*40=1.0 -> (0.5/1.0)^2=0.25; (0.05/0.05)^2=1.0; (0.5/1)^2=0.25 -> 1.50
    # idx 3: denom=0.05 -> min(100,4)=4; min(100,4)=4; (0.5)^2=0.25 -> 8.25
    # idx 4: all three saturate -> 4 + 4 + 9 = 17.0
    expected = torch.tensor([0.0, 1.2525, 1.50, 8.25, 17.0])
    assert torch.allclose(cost, expected, atol=1e-6)

    # 2. Rest-to-straight state machine: 0 during 0.5 s settle (24 steps of 0.02 s), active at step 25 (t = 0.50 s)
    cmd_straight = torch.tensor([[6.0, 0.0, 0.0]])
    env = _fake_env(1, cmd_straight, pos_w_xyz=torch.zeros(1, 3), heading_w=torch.zeros(1), step_dt=0.02, ep_len=1, step_counter=1)
    term = DR.MergedDrift(SimpleNamespace(), env)
    for step in range(1, 25):  # steps 1..24 -> t_straight = 0.02 .. 0.48 s (< 0.50 s)
        env.common_step_counter = step
        env.episode_length_buf[:] = step
        env.scene["robot"].data.root_link_pos_w = torch.tensor([[0.12 * step, 0.10, 0.0]])
        val = term(env, settle_s=0.5)
        assert val.item() == 0.0
    # Step 25 -> t_straight = 0.50 s (settled!): anchor was locked at step 1 (x0 = 0.12, y0 = 0.10, psi0 = 0.0)
    # Move to x = 20.12 (D_t = 20.0 -> denom = 0.5), y = 0.35 (e = 0.25), psi = 0.025 rad
    env.common_step_counter = 25
    env.episode_length_buf[:] = 25
    env.scene["robot"].data.root_link_pos_w = torch.tensor([[20.12, 0.35, 0.0]])
    env.scene["robot"].data.heading_w = torch.tensor([0.025])
    v25 = term(env, settle_s=0.5)
    # (0.25 / 0.5)^2 + (0.025 / 0.05)^2 + (0.25 / 1.0)^2 = 0.25 + 0.25 + 0.0625 = 0.5625
    assert v25.item() == pytest.approx(0.5625, rel=1e-5)
    # Step-idempotency: calling again on the same common_step_counter returns exact same value
    assert torch.equal(term(env, settle_s=0.5), v25)

    # 3. Turn-to-straight state machine: yaw settles during 0.5 s window, locks anchor at t = 0.50 s
    env_t = _fake_env(1, torch.tensor([[5.0, 0.0, 0.4]]), pos_w_xyz=torch.zeros(1, 3), step_dt=0.02, ep_len=1, step_counter=1)
    term_t = DR.MergedDrift(SimpleNamespace(), env_t)
    assert term_t(env_t, settle_s=0.5).item() == 0.0  # turning -> 0
    # Command goes straight at step 2 while yaw/pos drift during settling steps 2..26 (25 straight steps = 0.50 s)
    env_t.command_manager = SimpleNamespace(get_command=lambda _n="twist": torch.tensor([[5.0, 0.0, 0.0]]))
    for s in range(2, 27):
        env_t.common_step_counter = s
        env_t.episode_length_buf[:] = s
        psi_s = 0.20 + 0.005 * (s - 2)
        env_t.scene["robot"].data.root_link_pos_w = torch.tensor([[0.1 * s, 0.40, 0.0]])
        env_t.scene["robot"].data.heading_w = torch.tensor([psi_s])
        out_s = term_t(env_t, settle_s=0.5)
        assert out_s.item() == pytest.approx(0.0, abs=1e-7)  # 0 during settle AND 0 at exact lock step (s=26)
    # Step 27: pure post-turn drift relative to step-26 anchor (pos=(2.6, 0.40), psi=0.32)
    env_t.common_step_counter = 27
    env_t.episode_length_buf[:] = 27
    psi_lock = 0.32
    # Move 4.0 m along locked heading + 0.10 m perpendicular left, and +0.05 rad yaw
    c_l, s_l = math.cos(psi_lock), math.sin(psi_lock)
    dx = 4.0 * c_l - 0.10 * s_l
    dy = 4.0 * s_l + 0.10 * c_l
    psi_27 = psi_lock + 0.05
    env_t.scene["robot"].data.root_link_pos_w = torch.tensor([[2.6 + dx, 0.40 + dy, 0.0]])
    env_t.scene["robot"].data.heading_w = torch.tensor([psi_27])
    v27 = term_t(env_t, settle_s=0.5)
    # D_t = 4.0 -> denom = 0.025 * 4.0 = 0.10 -> (0.10/0.10)^2 = 1.0; (0.05/0.05)^2 = 1.0; (0.10/1)^2 = 0.01 -> 2.01
    assert v27.item() == pytest.approx(2.01, rel=1e-4)

    # 4. Config check for A3 (DARK_MERGED_DRIFT=1): drops x_lane, launch_heading, straight_yaw;
    #    zeros ONLY lateral part of off_direction; keeps track_lin_vel_y untouched!
    a3_env = json.loads((ARMS_S3 / "A3.json").read_text(encoding="utf-8"))
    with _env_vars({**a3_env, "DARK_STRAIGHT_YAW": "0.5"}):
        cfg_a3 = rbw1_launch_env_cfg(play=False)
    for dropped in ("x_lane", "launch_heading", "straight_yaw"):
        assert dropped not in cfg_a3.rewards
    assert "merged_drift" in cfg_a3.rewards
    assert cfg_a3.rewards["merged_drift"].weight == pytest.approx(-0.40)
    assert "track_lin_vel_y" in cfg_a3.rewards and cfg_a3.rewards["track_lin_vel_y"].weight == pytest.approx(1.0)
    assert cfg_a3.rewards["off_direction"].params["lateral_scale"] == 0.0

    # Verify off_direction with lateral_scale=0.0 charges 0 for pure lateral drift, >0 for backward retreat
    cmd_od = torch.tensor([[5.0, 0.0, 0.0], [5.0, 0.0, 0.0]])
    env_od = _fake_env(2, cmd_od, step_dt=0.02, ep_len=5)
    env_od._xt_dirprog_dirw = torch.tensor([[1.0, 0.0], [1.0, 0.0]])
    # Env 0: pure lateral drift (vy = 0.8 m/s); Env 1: backward retreat (vx = -1.5 m/s, dead_zone = 0.1 -> 1.4)
    env_od.scene["robot"].data.root_link_lin_vel_w = torch.tensor([[5.0, 0.8, 0.0], [-1.5, 0.0, 0.0]])
    od_val = gpr.off_direction_penalty(env_od, "twist", lateral_scale=0.0, dead_zone=0.1)
    assert od_val[0].item() == 0.0
    assert od_val[1].item() == pytest.approx(1.4, rel=1e-6)
    # Whereas with default lateral_scale=0.5, Env 0 would have paid 0.5 * (0.8 - 0.1) = 0.35
    od_default = gpr.off_direction_penalty(env_od, "twist", lateral_scale=0.5, dead_zone=0.1)
    assert od_default[0].item() == pytest.approx(0.35, rel=1e-6)


# ----------------------------------------------------------------------------- Item 11: S6 (xfarm) speed fixes
def test_item11_s6_speed_fixes_default_off_and_enabled():
    pytest.importorskip("xfarm")
    if not (REPO_ROOT / "dark" / "xterra_loco").is_dir():
        pytest.skip("Requires sibling dark/xterra_loco checkout")
    from mjlab.managers.curriculum_manager import CurriculumTermCfg
    from mjlab.managers.reward_manager import RewardTermCfg
    from mjlab.managers.scene_entity_config import SceneEntityCfg
    from xfarm.export import finalize_deploy
    from xfarm.gate_terms import LEG_JOINTS, apply_gate_terms, mech_power
    from xfarm.rewards_map import apply_rewards, capped_directional_progress, s6_speed_fixes
    from xfarm.train import apply_experiment

    # Load real dark starter directional_progress & torque_reserve (read-only dark!)
    dark_pkg = str(REPO_ROOT / "dark" / "xterra_loco")
    added = False
    if dark_pkg not in sys.path:
        sys.path.insert(0, dark_pkg)
        added = True
    try:
        import importlib.util

        gpr_spec = importlib.util.spec_from_file_location(
            "_dark_gpr_test",
            REPO_ROOT / "dark" / "xterra_loco" / "mjlab" / "tasks" / "velocity" / "mdp" / "go2_parity_rewards.py",
        )
        dark_gpr = importlib.util.module_from_spec(gpr_spec)
        sys.modules["_dark_gpr_test"] = dark_gpr
        gpr_spec.loader.exec_module(dark_gpr)

        rew_spec = importlib.util.spec_from_file_location(
            "_dark_rew_test",
            REPO_ROOT / "dark" / "xterra_loco" / "mjlab" / "tasks" / "velocity" / "mdp" / "rewards.py",
        )
        dark_rew = importlib.util.module_from_spec(rew_spec)
        sys.modules["_dark_rew_test"] = dark_rew
        rew_spec.loader.exec_module(dark_rew)
    finally:
        if added and dark_pkg in sys.path:
            sys.path.remove(dark_pkg)

    try:
        def _mock_s6_cfgs():
            import dataclasses

            @dataclasses.dataclass
            class _DummyRobotCfg:
                spec_fn: object

            def _speed_fn(env, env_ids, command_name="twist", x_min=0.5, x_max=1.0):
                return {}

            env_cfg = SimpleNamespace(
                scene=SimpleNamespace(
                    num_envs=16,
                    terrain=SimpleNamespace(terrain_generator=None),
                    entities={"robot": _DummyRobotCfg(spec_fn=lambda: SimpleNamespace(add_pair=lambda **k: None))},
                    sensors=(),
                ),
                observations={"actor": SimpleNamespace(), "critic": SimpleNamespace()},
                curriculum={"speed_levels": CurriculumTermCfg(func=_speed_fn, params={"command_name": "twist", "x_min": 0.5, "x_max": 1.0})},
                events={},
                terminations={},
                rewards={
                    "directional_progress": RewardTermCfg(
                        func=dark_gpr.directional_progress,
                        weight=0.8,
                        params={"command_name": "twist", "command_threshold": 0.1, "max_progress_rate": 3.0},
                    ),
                    "track_lin_vel_x": RewardTermCfg(
                        func=dark_rew.track_lin_vel_x_percmd_exp,
                        weight=1.0,
                        params={"command_name": "twist", "k": 0.4, "std_min": 0.1, "std_max": 0.4},
                    ),
                    "track_avg_lin_vel_xy": RewardTermCfg(
                        func=dark_rew.track_avg_lin_vel_xy_percmd_exp,
                        weight=0.5,
                        params={"command_name": "twist", "k": 0.4, "std_min": 0.1, "std_max": 0.27, "window_s": 1.0},
                    ),
                    "track_lin_vel_x_lin": RewardTermCfg(
                        func=dark_rew.track_lin_vel_x_lin,
                        weight=0.3,
                        params={"command_name": "twist", "scale": 5.0},
                    ),
                },
            )
            agent_cfg = SimpleNamespace(
                algorithm=SimpleNamespace(),
                actor=SimpleNamespace(distribution_cfg={"init_std": 1.0}),
                critic=SimpleNamespace(),
                obs_groups={"actor": ("actor",), "critic": ("critic",)},
                max_iterations=100,
                num_steps_per_env=24,
                seed=0,
            )
            exp = {
                "task": {"num_envs": 16},
                "algo": {"max_iterations": 100, "num_steps_per_env": 24},
                "curriculum": {"speed": {"x_min": 0.5, "x_max": 5.0}},
                "domain_rand": {"section7": False},
                "reward_preset": "task",
            }
            return env_cfg, agent_cfg, exp

        # A. Default OFF: S6 baseline stays untouched (x_max=5.0, max_progress_rate=3.0, k=0.4, ("*",), unnormalized mech_power)
        with _env_vars({}):
            assert s6_speed_fixes({}) is None
            env_cfg0, agent_cfg0, exp0 = _mock_s6_cfgs()
            apply_experiment(env_cfg0, agent_cfg0, exp0)
            assert env_cfg0.curriculum["speed_levels"].params["x_max"] == 5.0
            assert env_cfg0.rewards["directional_progress"].params["max_progress_rate"] == 3.0
            assert env_cfg0.rewards["directional_progress"].func is dark_gpr.directional_progress
            assert env_cfg0.rewards["track_lin_vel_x"].params["k"] == 0.4
            assert env_cfg0.rewards["track_lin_vel_x"].params["std_max"] == 0.4
            assert env_cfg0.rewards["torque_headroom"].params["asset_cfg"].joint_names == (".*",)
            assert env_cfg0.rewards["mech_power"].params == {}

        # B. Flag ON (XFARM_S6_SPEED_FIXES=1): applies all 5 S6 fixes cleanly
        with _env_vars({"XFARM_S6_SPEED_FIXES": "1"}):
            env_cfg1, agent_cfg1, exp1 = _mock_s6_cfgs()
            apply_experiment(env_cfg1, agent_cfg1, exp1)
            # 1. Command x_max = 8.0 & deploy.yaml vx_max = 8.0
            assert env_cfg1.curriculum["speed_levels"].params["x_max"] == pytest.approx(8.0)
            dep, _ = finalize_deploy({}, None, exp1)
            assert dep["commands"]["vx_max"] == pytest.approx(8.0)
            # 2. Progress max_progress_rate = 8.5 with cap_to_command = True
            prog_cfg = env_cfg1.rewards["directional_progress"]
            assert prog_cfg.func is capped_directional_progress
            assert prog_cfg.params["max_progress_rate"] == pytest.approx(8.5)
            assert prog_cfg.params["cap_to_command"] is True
            # 3. Tracking k = 0.15 and sigma_max = 2.24 (plus x_lin scale = 8.0)
            assert env_cfg1.rewards["track_lin_vel_x"].params["k"] == pytest.approx(0.15)
            assert env_cfg1.rewards["track_lin_vel_x"].params["std_max"] == pytest.approx(2.24)
            assert env_cfg1.rewards["track_avg_lin_vel_xy"].params["k"] == pytest.approx(0.15)
            assert env_cfg1.rewards["track_avg_lin_vel_xy"].params["std_max"] == pytest.approx(2.24)
            assert env_cfg1.rewards["track_lin_vel_x_lin"].params["scale"] == pytest.approx(8.0)
            # 4. torque_headroom on legs only (LEG_JOINTS, excluding wheels)
            assert env_cfg1.rewards["torque_headroom"].params["asset_cfg"].joint_names == LEG_JOINTS
            # 5. mech_power divided by max(v_ref, 1)
            assert env_cfg1.rewards["mech_power"].params == {"normalize_by_speed": True, "command_name": "twist"}

        # C. Hand-made formula checks for (2) capped_directional_progress on dark's directional_progress & (5) mech_power
        cmd_p = torch.tensor([[4.0, 0.0, 0.0], [8.0, 0.0, 0.0], [9.0, 0.0, 0.0]])
        env_p = _fake_env(3, cmd_p, pos_w_xyz=torch.zeros(3, 3), step_dt=0.02, ep_len=5)
        capped_directional_progress(env_p, inner=dark_gpr.directional_progress, max_progress_rate=8.5, cap_to_command=True)
        # Move +0.18 m in 0.02 s -> raw rate = 9.0 m/s -> dark clamps to 8.5, wrapper caps to min(8.5, cmd_norm) = [4.0, 8.0, 8.5]
        env_p.scene["robot"].data.root_link_pos_w = torch.tensor([[0.18, 0.0, 0.0]] * 3)
        out_p = capped_directional_progress(env_p, inner=dark_gpr.directional_progress, max_progress_rate=8.5, cap_to_command=True)
        assert torch.allclose(out_p, torch.tensor([4.0, 8.0, 8.5]), atol=1e-5)

        # mech_power formula check: sum(|tau * qdot|) / max(v_ref, 1.0)
        tau = torch.full((5, 16), 10.0)
        qdot = torch.full((5, 16), 2.0)  # raw power = 16 * 20 = 320 W
        cmd_mp = torch.tensor([[-1.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.5, 0.0, 0.0], [4.0, 0.0, 0.0], [8.0, 0.0, 0.0]])
        env_mp = SimpleNamespace(
            scene={"robot": SimpleNamespace(data=SimpleNamespace(qfrc_actuator=tau, joint_vel=qdot))},
            command_manager=SimpleNamespace(get_command=lambda _n="twist": cmd_mp),
        )
        assert torch.allclose(mech_power(env_mp, normalize_by_speed=False), torch.full((5,), 320.0))
        assert torch.allclose(
            mech_power(env_mp, normalize_by_speed=True),
            torch.tensor([320.0, 320.0, 320.0, 80.0, 40.0]),
            atol=1e-6,
        )
    finally:
        sys.modules.pop("_dark_gpr_test", None)
        sys.modules.pop("_dark_rew_test", None)


# ----------------------------------------------------------------------------- Item 12: Bit-identical B3 regression test
_TRACE_DRIVER = r"""
import json, os, re, sys
from pathlib import Path
import torch

code_dir = Path(sys.argv[1])
out_pt = Path(sys.argv[2])
sys.path.insert(0, str(code_dir))

import mjlab.tasks  # noqa: F401
import tpkg.mjlab.tasks  # noqa: F401
from mjlab.envs import ManagerBasedRlEnv
from tpkg.mjlab.tasks.velocity.config.rbw1.launch_env_cfg import rbw1_launch_env_cfg

torch.manual_seed(42)
cfg = rbw1_launch_env_cfg(play=False)
cfg.scene.num_envs = 8
cfg.seed = 42
# Use flat terrain so terrain generation is ultra-fast & deterministic on CPU while exercising all 30+ reward terms & CPG
cfg.scene.terrain.terrain_type = "plane"
cfg.scene.terrain.terrain_generator = None
cfg.curriculum.pop("terrain_levels", None)

env = ManagerBasedRlEnv(cfg=cfg, device="cpu")
obs, _ = env.reset()

gen = torch.Generator(device="cpu").manual_seed(12345)
twist_term = env.command_manager.get_term("twist")
cpg_term = env.command_manager.get_term("gait")

# 40-step schedule exercising: standing, launch, >6.5 m/s high-speed gallop, lateral/yaw drift, turning, braking, reset
records = {"term_names": list(env.reward_manager._term_names), "steps": []}
for step in range(40):
    if step < 5:
        twist_term.vel_command_b[:] = torch.tensor([0.0, 0.0, 0.0])
    elif step < 18:
        twist_term.vel_command_b[:] = torch.tensor([7.8, 0.0, 0.0])
    elif step < 26:
        twist_term.vel_command_b[:] = torch.tensor([4.5, 0.25, 0.35])
    elif step < 34:
        twist_term.vel_command_b[:] = torch.tensor([0.0, 0.0, 0.0])
    else:
        twist_term.vel_command_b[:] = torch.tensor([8.0, 0.0, 0.0])

    if step == 20:
        env._reset_idx(torch.tensor([0, 3], dtype=torch.long))

    act = 0.25 * torch.randn((env.num_envs, env.action_manager.total_action_dim), generator=gen)
    obs, rew, terminated, truncated, _ = env.step(act)
    records["steps"].append({
        "rew": rew.detach().clone(),
        "step_reward": env.reward_manager._step_reward.detach().clone(),
        "actor_obs": obs["actor"].detach().clone(),
        "critic_obs": obs["critic"].detach().clone(),
        "cpg_vref": cpg_term.v_ref.detach().clone(),
        "cpg_theta": cpg_term.theta.detach().clone(),
        "cpg_cmd": cpg_term.command.detach().clone(),
    })

torch.save(records, out_pt)
env.close()
"""


def test_item12_b3_all_flags_off_bit_identical_to_untouched_t18_bt(tmp_path: Path):
    if not REF_CODE.is_dir() or not ASSETS_DIR.is_dir():
        pytest.skip("Requires external REF_EXP_DIR and DHAV_ASSETS_DIR")

    b3_env = json.loads((REF_EXP_DIR / "arms" / "B3.json").read_text(encoding="utf-8"))
    b3_new = json.loads((ARMS_S3 / "B3.json").read_text(encoding="utf-8"))
    assert b3_env == b3_new, "B3.json must remain byte-for-byte identical in t18-speed-fixes"

    # Copy both code trees into tmp_path so neither GPU_Runner nor experiments/t18-speed-fixes gets asset symlinks
    ref_copy = tmp_path / "ref_code"
    new_copy = tmp_path / "new_code"
    shutil.copytree(REF_CODE, ref_copy)
    shutil.copytree(NEW_CODE, new_copy)
    _link_rbw1_assets(ref_copy)
    _link_rbw1_assets(new_copy)

    base_env = {k: v for k, v in os.environ.items() if not k.startswith("DARK_") and k != "XFARM_S6_SPEED_FIXES"}
    run_env = {
        **base_env,
        **b3_env,
        "CUDA_VISIBLE_DEVICES": "",
        "DHAV_ASSETS_DIR": str(ASSETS_DIR),
        "OMP_NUM_THREADS": "1",
        "MKL_NUM_THREADS": "1",
    }

    ref_pt = tmp_path / "ref_trace.pt"
    new_pt = tmp_path / "new_trace.pt"
    for label, cdir, out_file in (("ref", ref_copy, ref_pt), ("new", new_copy, new_pt)):
        res = subprocess.run(
            [sys.executable, "-c", _TRACE_DRIVER, str(cdir), str(out_file)],
            env=run_env,
            capture_output=True,
            text=True,
            timeout=180,
        )
        assert res.returncode == 0, f"{label} trace failed:\nSTDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}"

    ref = torch.load(ref_pt, map_location="cpu", weights_only=False)
    new = torch.load(new_pt, map_location="cpu", weights_only=False)

    assert ref["term_names"] == new["term_names"], f"Reward term names differ: {ref['term_names']} vs {new['term_names']}"
    assert len(ref["steps"]) == 40 and len(new["steps"]) == 40

    for t, (rs, ns) in enumerate(zip(ref["steps"], new["steps"])):
        for key in ("rew", "step_reward", "actor_obs", "critic_obs", "cpg_vref", "cpg_theta", "cpg_cmd"):
            diff = (rs[key] - ns[key]).abs().max().item()
            assert torch.equal(rs[key], ns[key]), (
                f"Non-identical {key} at step {t}: max |diff| = {diff:.3e}"
            )


def test_round_c_launch_fix_wheel_lead_and_cpg_gate():
    from types import SimpleNamespace
    from tpkg.mjlab.gait import cpg
    from tpkg.mjlab.tasks.velocity.mdp import launch as L

    B = 3
    th = torch.zeros(B, 4)
    r = torch.zeros(B)
    dr = torch.zeros(B)
    v_ref = torch.zeros(B)
    v_cmd = torch.full((B,), 8.0)
    latch = torch.zeros(B)

    # 1. wheel_lead = 0.0 is bit-identical to default advance()
    out_def = cpg.advance(th.clone(), r.clone(), dr.clone(), v_ref.clone(), v_cmd, 0.02,
                          0.08, 10.0, 2.5, 1.25, latch.clone(), 7.0, 2.5, rotary=2.0, b_max=5.0)
    out_off = cpg.advance(th.clone(), r.clone(), dr.clone(), v_ref.clone(), v_cmd, 0.02,
                          0.08, 10.0, 2.5, 1.25, latch.clone(), 7.0, 2.5, rotary=2.0, b_max=5.0,
                          v_wheel=torch.zeros(B), wheel_lead=0.0)
    for a, b in zip(out_def, out_off):
        assert torch.equal(a, b)

    # 2. With wheel_lead = 1.2 and stalled wheels (v_wheel = 0.4 m/s), v_ref caps at 1.6 m/s (< v_release = 2.5)
    th_s, r_s, dr_s, vr_s, la_s = th.clone(), r.clone(), dr.clone(), v_ref.clone(), latch.clone()
    v_wheel_stalled = torch.full((B,), 0.4)
    for _ in range(40):  # 0.8 s
        th_s, r_s, dr_s, vr_s, la_s = cpg.advance(
            th_s, r_s, dr_s, vr_s, v_cmd, 0.02, 0.08, 10.0, 2.5, 1.25, la_s, 7.0, 2.5,
            rotary=2.0, b_max=5.0, v_wheel=v_wheel_stalled, wheel_lead=1.2)
    assert torch.allclose(vr_s, torch.full((B,), 1.6), atol=1e-5)
    assert torch.all(la_s == 1.0)
    assert torch.all(cpg.launch_gate(la_s, vr_s, 2.5) == 0.0)

    # Once wheels accelerate to 2.0 m/s (2.0 + 1.2 = 3.2 >= v_release + 0.5 = 3.0), latch clears and v_ref reaches 8.0
    v_wheel_rolling = torch.full((B,), 2.0)
    for _ in range(60):  # 1.2 s more
        th_s, r_s, dr_s, vr_s, la_s = cpg.advance(
            th_s, r_s, dr_s, vr_s, v_cmd, 0.02, 0.08, 10.0, 2.5, 1.25, la_s, 7.0, 2.5,
            rotary=2.0, b_max=5.0, v_wheel=v_wheel_rolling, wheel_lead=1.2)
    assert torch.all(la_s == 0.0)
    assert torch.all(vr_s > 4.0)

    # 3. _roll_window fades 4-wheel launch penalties when CPG gate opens into gallop
    fake_gait = SimpleNamespace(gate=torch.tensor([0.0, 0.4, 1.0]))
    fake_cm = SimpleNamespace(_terms={"gait": fake_gait}, get_term=lambda k: fake_gait)
    fake_env = SimpleNamespace(command_manager=fake_cm)
    t_off = SimpleNamespace(window=torch.ones(3), cfg=SimpleNamespace(gate_by_cpg=False))
    t_on = SimpleNamespace(window=torch.ones(3), cfg=SimpleNamespace(gate_by_cpg=True))
    assert torch.equal(L._roll_window(fake_env, t_off), torch.ones(3))
    assert torch.allclose(L._roll_window(fake_env, t_on), torch.tensor([1.0, 0.6, 0.0]), atol=1e-6)


def test_round_c_env_cfg_8ms_stairs_drops_and_nostairs():
    from tpkg.mjlab.tasks.velocity.config.rbw1.launch_env_cfg import rbw1_launch_env_cfg

    rc_common = {
        "DARK_LAUNCH_BASE": "gait",
        "DARK_XMIN": "8.0",
        "DARK_XMAX": "8.0",
        "DARK_B_MAX": "5.0",
        "DARK_L_VNORM": "5.5",
        "DARK_SMOOTH_P": "2",
        "DARK_MERGED_DRIFT": "1",
        "DARK_LAUNCH_FIX": "1",
        "DARK_CPG_WHEEL_LEAD": "1.2",
        "DARK_CPG_LAUNCH": "7.0",
        "DARK_CPG_RELEASE": "2.5",
        "DARK_STUMBLE": "1.0",
        "DARK_FLATOR": "0.5",
    }
    with _env_vars({
        **rc_common,
        "DARK_TERRAINS": '{"flat": 0.25, "grass": 0.20, "bumps5": 0.10, "bumps10": 0.10, "obstacles10": 0.10, "stairs_up": 0.08, "stairs_steep": 0.07, "drop": 0.10}',
        "DARK_CLIMB_CAP": "2.2",
        "DARK_CLIMB_TERRAINS": "stairs_up,stairs_steep,drop",
    }):
        cfg_full = rbw1_launch_env_cfg(play=False)
    assert cfg_full.commands["twist"].ranges.lin_vel_x == (-0.5, 8.0)
    assert cfg_full.commands["gait"].b_max == 5.0
    assert cfg_full.commands["gait"].wheel_lead == pytest.approx(1.2)
    assert cfg_full.commands["launch"].gate_by_cpg is True
    assert set(cfg_full.commands["twist"].climb_terrains) == {"stairs_up", "stairs_steep", "drop"}
    assert cfg_full.commands["twist"].climb_vx_cap == pytest.approx(2.2)
    assert "wheel_stumble" in cfg_full.rewards
    assert "merged_drift" in cfg_full.rewards

    with _env_vars({
        **rc_common,
        "DARK_TERRAINS": '{"flat": 0.30, "grass": 0.25, "bumps5": 0.15, "bumps10": 0.10, "obstacles10": 0.10, "drop": 0.10}',
        "DARK_CLIMB_CAP": "2.2",
        "DARK_CLIMB_TERRAINS": "stairs_up,stairs_steep,drop",
    }):
        cfg_nostairs = rbw1_launch_env_cfg(play=False)
    assert cfg_nostairs.commands["twist"].ranges.lin_vel_x == (-0.5, 8.0)
    assert set(cfg_nostairs.commands["twist"].climb_terrains) == {"drop"}
    assert not any("stairs" in k for k in cfg_nostairs.scene.terrain.terrain_generator.sub_terrains)

