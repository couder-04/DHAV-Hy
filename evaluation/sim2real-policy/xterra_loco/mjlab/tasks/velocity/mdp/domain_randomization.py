"""xTerra-specific domain-randomization event wrappers.

mjlab's stock ``pseudo_inertia`` event draws every selected env from a single
range -- it cannot express a MIXTURE (most envs carrying a randomized payload, a
fixed fraction carrying none at all). This module adds that mixture on top of
``pseudo_inertia`` by splitting ``env_ids`` into two disjoint subsets and calling
the stock function once per subset. It also adds :class:`foot_impulse`, a
transient per-foot force disturbance.

Domain-randomisation magnitudes here are NOT scheduled on the training
iteration: every band applies in full from step 0.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from mjlab.envs.mdp.dr import Distribution, pseudo_inertia
from mjlab.managers.event_manager import RecomputeLevel, requires_model_fields
from mjlab.managers.scene_entity_config import SceneEntityCfg

if TYPE_CHECKING:
    from mjlab.envs import ManagerBasedRlEnv

_DEFAULT_ASSET_CFG = SceneEntityCfg("robot")
_ZERO_RANGE = (0.0, 0.0)


@requires_model_fields(
    "body_mass",
    "body_ipos",
    "body_inertia",
    "body_iquat",
    recompute=RecomputeLevel.set_const,
)
def pseudo_inertia_with_zero_frac(
    env: "ManagerBasedRlEnv",
    env_ids: torch.Tensor | None,
    alpha_range: tuple[float, float] = (0.0, 0.0),
    t1_range: tuple[float, float] = (0.0, 0.0),
    t2_range: tuple[float, float] = (0.0, 0.0),
    t3_range: tuple[float, float] = (0.0, 0.0),
    zero_frac: float = 0.0,
    fixed_zero: bool = False,
    distribution: Distribution | str = "uniform",
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> None:
    """``pseudo_inertia``, with ``zero_frac`` of ``env_ids`` pinned at nominal inertia.

    A "zero payload" env gets alpha=0 and t1=t2=t3=0 -- the unperturbed trunk,
    not a small draw from the low end of the range -- since a payload is what
    shifts the COM in the first place. The remaining envs are randomized over
    ``alpha_range``/``t*_range`` exactly as
    :func:`mjlab.envs.mdp.dr.pseudo_inertia` would do alone.

    ``fixed_zero=False``: the split is a fresh random permutation each call — one
    draw per run under ``mode="startup"``, but the zero set CHURNS every firing
    under ``mode="interval"``/``"reset"``. ``fixed_zero=True``: the FIRST
    ``round(n * zero_frac)`` of ``env_ids`` are the zero set — deterministic and
    stable across re-fires (the interval event always passes the full fleet in
    the same order), so those envs train nominal-only for the whole run.
    """
    if env_ids is None:
        env_ids = torch.arange(env.num_envs, device=env.device, dtype=torch.int)
    n = env_ids.numel()
    n_zero = round(n * zero_frac)
    if fixed_zero:
        zero_ids = env_ids[:n_zero]
        payload_ids = env_ids[n_zero:]
    else:
        perm = torch.randperm(n, device=env_ids.device)
        zero_ids = env_ids[perm[:n_zero]]
        payload_ids = env_ids[perm[n_zero:]]
    if zero_ids.numel() > 0:
        pseudo_inertia(
            env,
            zero_ids,
            alpha_range=_ZERO_RANGE,
            t1_range=_ZERO_RANGE,
            t2_range=_ZERO_RANGE,
            t3_range=_ZERO_RANGE,
            distribution=distribution,
            asset_cfg=asset_cfg,
        )
    if payload_ids.numel() > 0:
        pseudo_inertia(
            env,
            payload_ids,
            alpha_range=alpha_range,
            t1_range=t1_range,
            t2_range=t2_range,
            t3_range=t3_range,
            distribution=distribution,
            asset_cfg=asset_cfg,
        )


class foot_impulse:
    """Transient random forces on selected bodies.

    Same lifecycle as mjlab's :class:`~mjlab.envs.mdp.events.apply_body_impulse`
    (cooldown -> trigger -> sustain -> expire, per-env timers, wrench zeroed on
    expiry) with ONE deliberate difference:

    * **Magnitude, not per-axis box.** ``apply_body_impulse`` samples each of
      x/y/z uniformly from ``force_range``, so a "75 N" band is really a cube
      whose corner is ``sqrt(3) * 75 = 130`` N and whose sampled direction is
      biased toward the corners. Here the DIRECTION is uniform on the sphere and
      the MAGNITUDE uniform on ``[0, max_force_n]``, so ``max_force_n`` is the
      peak force in newtons and no direction is privileged. Each selected body
      draws independently.

    The full band applies from step 0; the magnitude is not scheduled on the
    training iteration.

    Use with ``mode="step"``. Zero torque is applied: the force acts at each
    body's CoM, which for a wheel is the contact-force line through the axle --
    the intent is an unmodelled shove/slip at the foot, not a spin-up of the
    wheel joint (that is what the wheel actuator's own DR is for).
    """

    def __init__(self, cfg, env: "ManagerBasedRlEnv"):
        params = cfg.params
        self._asset = env.scene[params["asset_cfg"].name]
        self._body_ids = params["asset_cfg"].body_ids
        self._num_bodies = (
            len(self._body_ids)
            if isinstance(self._body_ids, list)
            else self._asset.num_bodies
        )
        self._device = env.device
        self._step_dt = env.step_dt
        self._num_envs = env.num_envs

        self._cooldown_s: tuple[float, float] = params["cooldown_s"]
        self._time_remaining = torch.zeros(self._num_envs, device=self._device)
        self._active = torch.zeros(
            self._num_envs, device=self._device, dtype=torch.bool
        )
        # Pre-sample a cooldown so nothing fires at t=0 (matches apply_body_impulse).
        self._interval_time_left = self._sample_cooldown(self._num_envs)

    def _sample_cooldown(self, n: int) -> torch.Tensor:
        low, high = self._cooldown_s
        return torch.rand(n, device=self._device) * (high - low) + low

    def __call__(
        self,
        env: "ManagerBasedRlEnv",
        env_ids: torch.Tensor | None,
        asset_cfg: SceneEntityCfg,
        max_force_n: float,
        duration_s: tuple[float, float],
        cooldown_s: tuple[float, float],
    ) -> None:
        """Tick impulse state: expire what is done, trigger what is eligible.

        Args:
          env: Unused -- state lives on the instance.
          env_ids: Unused -- step events always tick every env.
          asset_cfg: Entity and body selection; ``body_ids`` picks the feet.
          max_force_n: Peak force magnitude (N).
          duration_s: ``(min, max)`` uniform sustain duration, seconds.
          cooldown_s: ``(min, max)`` uniform silence between impulses, seconds.
            Captured at init; the kwarg here is unused (same as mjlab's term).
        """
        del env, env_ids, asset_cfg, cooldown_s  # Unused at call time.
        dt = self._step_dt

        self._time_remaining[self._active] -= dt

        expired = self._active & (self._time_remaining <= 0)
        if expired.any():
            expired_ids = expired.nonzero(as_tuple=False).squeeze(-1)
            zeros = torch.zeros(
                (len(expired_ids), self._num_bodies, 3), device=self._device
            )
            self._asset.write_external_wrench_to_sim(
                zeros, zeros, env_ids=expired_ids, body_ids=self._body_ids
            )
            self._active[expired_ids] = False
            self._time_remaining[expired_ids] = 0.0
            self._interval_time_left[expired_ids] = self._sample_cooldown(
                len(expired_ids)
            )

        self._interval_time_left -= dt

        eligible = (~self._active) & (self._interval_time_left <= 0)
        if not eligible.any():
            return

        trigger_ids = eligible.nonzero(as_tuple=False).squeeze(-1)
        n = len(trigger_ids)
        size = (n, self._num_bodies, 3)

        # Uniform direction on the sphere: normalized isotropic Gaussian. The
        # 1e-8 floor guards the (astronomically unlikely) zero draw.
        direction = torch.randn(size, device=self._device)
        direction = direction / direction.norm(dim=-1, keepdim=True).clamp_min(1e-8)
        magnitude = torch.rand(
            (n, self._num_bodies, 1), device=self._device
        ) * max_force_n
        forces = direction * magnitude
        torques = torch.zeros_like(forces)

        self._asset.write_external_wrench_to_sim(
            forces, torques, env_ids=trigger_ids, body_ids=self._body_ids
        )

        dur_low, dur_high = duration_s
        self._time_remaining[trigger_ids] = (
            torch.rand(n, device=self._device) * (dur_high - dur_low) + dur_low
        )
        self._active[trigger_ids] = True
        self._interval_time_left[trigger_ids] = self._sample_cooldown(n)


def motor_gain(
    env: "ManagerBasedRlEnv",
    env_ids: torch.Tensor | None,
    gain_range: tuple[float, float] = (0.9, 1.1),
    voltage_range: tuple[float, float] | None = None,
    torque_const_range: tuple[float, float] | None = None,
    wheel_loop_range: tuple[float, float] | None = None,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> None:
    """Scale actuator gains and torque limits by a per-env factor.

    A 10% motor-gain spread covers the run-to-run variation the PDF asks for
    without turning the plant into a different robot.  Scales the PD gains,
    the continuous torque limit, and the DC-motor saturation effort together;
    the no-load speed is left untouched, because that is a motor property, not
    a gain.  The sampled factor is stored on the env as ``_xt_motor_gain`` so
    the privileged RMA observation ``e_t`` can read it.
    """
    asset = env.scene[asset_cfg.name]
    if env_ids is None:
        env_ids = torch.arange(env.num_envs, device=env.device, dtype=torch.int)
    n = env_ids.numel()
    gains = torch.empty(n, device=env.device, dtype=torch.float).uniform_(
        float(gain_range[0]), float(gain_range[1])
    )
    voltage = (
        torch.empty(n, device=env.device, dtype=torch.float).uniform_(
            float(voltage_range[0]), float(voltage_range[1]))
        if voltage_range is not None else torch.ones(n, device=env.device)
    )
    torque_const = (
        torch.empty(n, device=env.device, dtype=torch.float).uniform_(
            float(torque_const_range[0]), float(torque_const_range[1]))
        if torque_const_range is not None else torch.ones(n, device=env.device)
    )
    loop = (
        torch.empty(n, device=env.device, dtype=torch.float).uniform_(
            float(wheel_loop_range[0]), float(wheel_loop_range[1]))
        if wheel_loop_range is not None else torch.ones(n, device=env.device)
    )

    if not hasattr(env, "_xt_motor_gain"):
        env._xt_motor_gain = torch.ones(
            env.num_envs, 1, device=env.device, dtype=torch.float
        )
    env._xt_motor_gain[env_ids, 0] = gains
    if not hasattr(env, "_xt_voltage"):
        env._xt_voltage = torch.ones(env.num_envs, 1, device=env.device)
        env._xt_torque_const = torch.ones(env.num_envs, 1, device=env.device)
    env._xt_voltage[env_ids, 0] = voltage
    env._xt_torque_const[env_ids, 0] = torque_const

    base_sat = getattr(env, "_xt_motor_gain_base_sat", None)
    if base_sat is None:
        base_sat = {}
        env._xt_motor_gain_base_sat = base_sat
    base_vnl = getattr(env, "_xt_motor_gain_base_vnl", None)
    if base_vnl is None:
        base_vnl = {}
        env._xt_motor_gain_base_vnl = base_vnl

    for act in asset.actuators:
        is_wheel = any("_wheel_joint" in str(n) for n in getattr(act, "target_names", ()))
        g = gains * (loop if is_wheel else 1.0)
        if getattr(act, "stiffness", None) is not None:
            act.stiffness[env_ids] = (
                act.default_stiffness[env_ids] * g.unsqueeze(-1)
            )
        if getattr(act, "damping", None) is not None:
            act.damping[env_ids] = (
                act.default_damping[env_ids] * g.unsqueeze(-1)
            )
        if getattr(act, "force_limit", None) is not None:
            act.force_limit[env_ids] = (
                act.default_force_limit[env_ids]
                * gains.unsqueeze(-1) * torque_const.unsqueeze(-1)
            )
        sat = getattr(act, "saturation_effort", None)
        if sat is not None:
            key = id(act)
            if key not in base_sat:
                base_sat[key] = sat.clone()
            sat[env_ids] = (
                base_sat[key][env_ids]
                * gains.unsqueeze(-1)
                * voltage.unsqueeze(-1)
                * torque_const.unsqueeze(-1)
            )
        vnl = getattr(act, "velocity_limit_motor", None)
        if vnl is not None:
            key = id(act)
            if key not in base_vnl:
                base_vnl[key] = vnl.clone()
            vnl[env_ids] = base_vnl[key][env_ids] * voltage.unsqueeze(-1)
