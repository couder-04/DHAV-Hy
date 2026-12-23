"""Controlled stop: a decelerating speed reference, scheduled stops, braking rewards.

Why the robot slams to a halt today. The stick is the only thing the rewards read, so on the
tick it drops to zero every speed term flips to "be at rest now":

  overspeed            -0.5 (v - 0.1)^2                 -17 per second at 6 m/s
  no_command_motion    -0.005 (v^2 + sum wheel_speed^2) -98 per second at 6 m/s (70 rad/s wheels)
  track_lin_vel_x*     pay only within 0.1 m/s of rest
  launch_stand_pose    pays for the standing pose from the same tick

The cheapest answer to the second line is to lock the wheels. Meanwhile the gait generator
does not stop: its own speed reference ramps down at `accel` (2.5 m/s^2), so the legs keep
galloping for more than two seconds under a trunk the rewards want at rest and standing.

Under the first two lines a steady 2.4 s stop from 6 m/s costs 92 reward-seconds
(3.21 v0^3 / 3a). A fall forfeits what is left of the episode, at about 6 per second standing:
36 at most. The fall is the cheaper stop, and the policy takes it.

Measured. r8 (iteration 1000) in this env on the flat, stick to zero at 6.5 to 7.1 m/s:
wheels locked within two ticks, 39 to 53 deg of pitch, episode over in 0.20 to 0.30 s, 8 of 8.
V1 on the dash course: 1.75 m to rest from about 6 m/s, which is about 1 g, with 16 to 20 deg
of peak pitch against 7 to 9.5 deg in steady running.

What this module changes, all of it training side. Observations, actions and the exported
policy are untouched, so a checkpoint warm-starts directly.

  1. BrakeCommand holds v_ref, a forward-speed reference that follows the stick at once when
     it rises and falls at `accel` when it drops. It starts from the speed the robot really
     has, so a stick above the top speed costs no coasting. Its `command` is the twist
     command with x replaced by v_ref.
  2. The speed terms read that command instead of the stick (apply_brake, REF_TERMS), so
     through a stop they ask for the ramp and not for rest. Outside a ramp v_ref is the
     stick, bit for bit, and those terms are unchanged.
  3. The standing terms wait until the stop is over (STAND_TERMS, when_settled): the ramp
     has reached the stick and the gait generator has wound the legs down.
  4. Five terms shape the stop itself: brake_undershoot (shedding speed faster than the
     ramp), brake_pitch (the nose dive), brake_slip (locked or spinning wheels),
     brake_rear_load (hind wheels unloaded in their stance) and brake_straight.
  5. A share of episodes is told to stop from speed with time left to finish. The stock
     sampler only gets there when twist's 7 s resample draws a standing command during a
     run, about one episode in ten, with 3 s left.

The stick is still what the policy observes: zero, as on the course. It learns that a zero
stick at speed means "shed speed at `accel`", not "be at rest".

Rate. `accel` defaults to the gait generator's own ramp so trunk and legs wind down together.
Braking harder than the legs wind down brings back the mismatch described above. 2.5 m/s^2
needs a friction of 0.26, below the slickest ground the fleet trains on (0.3); from 6 m/s it
is 2.4 s and 7.2 m, inside the dash's 6 s stop phase and 30 m run-out. It is one fixed rate,
not a band: the policy cannot see which rate an episode drew, so a band would only be noise.

Not included: a term on COM jerk through the stop (launch_jerk with a braking window). The
legs gallop through the ramp and their stance impulses are the jerk; the term would charge the
gait for existing.

Env vars (read in apply_brake; nothing here runs unless DARK_BRAKE=1):
  DARK_BRAKE            1 turns the controlled stop on
  DARK_BRAKE_ACCEL      deceleration of the reference, m/s^2 (default: the gait's ramp, else 2.5)
  DARK_BRAKE_PROB       share of episodes with a scheduled stop (0.25)
  DARK_BRAKE_T0/T1      the stop comes this long after go, or after the episode start, s (2.0 / 5.0)
  DARK_BRAKE_UNDER      weight, brake_undershoot (-0.5)
  DARK_BRAKE_PITCH      weight, brake_pitch (-1.0)
  DARK_BRAKE_SLIP       weight, brake_slip (-1.0)
  DARK_BRAKE_REAR       weight, brake_rear_load (-1.5)
  DARK_BRAKE_STRAIGHT   weight, brake_straight (-0.5)
  DARK_BRAKE_CRITIC     1 adds (v_ref, braking) to the critic. This changes the critic input
                        size, and warm start is strict: an older checkpoint no longer loads.
Not to be confused with DARK_L_BRAKE, the weight of gait.brake_stop, which charges any speed
at a zero stick and so asks for the hardest stop there is. With DARK_BRAKE=1 that term is
made to wait for the end of the ramp like the other standing terms.

Logged per iteration under brake_log/: stop_time_s and stop_dist_m (to 0.1 m/s), v_at_stop,
pitch_peak_deg, ramp_err (mean |v - v_ref| on the ramp), rest_frac (stops that reached rest)
and fall_frac (stops that ended in a termination). At the start of a fine-tune fall_frac is
near 1, so the mean episode length drops by up to the stop share: mind `stop_len` in plan.json.
"""
from __future__ import annotations

import functools
import inspect
import math
import os
from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch
from mjlab.managers.command_manager import CommandTerm, CommandTermCfg
from mjlab.managers.curriculum_manager import CurriculumTermCfg
from mjlab.managers.observation_manager import ObservationTermCfg
from mjlab.managers.reward_manager import RewardTermCfg

if TYPE_CHECKING:
    from mjlab.envs import ManagerBasedRlEnv, ManagerBasedRlEnvCfg

WHEEL_R = 0.086
LEGS = ("FL", "FR", "RL", "RR")
# Speed terms that follow the reference through a stop. Each takes `command_name`.
REF_TERMS = ("track_lin_vel_x", "track_lin_vel_x_lin", "track_avg_lin_vel_xy", "overspeed", "x_lane",
             "x_rel_track", "soft_landing", "ground_reaction_force_moving")
# Standing terms that wait for the stop to be over.
STAND_TERMS = ("launch_stand_pose", "no_command_motion", "stand_still", "brake_stop")
STATS = ("stop_time_s", "stop_dist_m", "v_at_stop", "pitch_peak_deg", "ramp_err", "fall_frac", "rest_frac")


class BrakeCommand(CommandTerm):
    """Decelerating speed reference and the scheduled stop, layered on the twist command.

    Listed after launch, whose override it overrides, and before gait, which must see the
    stop on the same tick.
    """

    cfg: "BrakeCommandCfg"

    def __init__(self, cfg: "BrakeCommandCfg", env: "ManagerBasedRlEnv"):
        super().__init__(cfg, env)
        n, dev = self.num_envs, self.device
        self.robot = env.scene["robot"]
        self._twist = None
        self.v_ref = torch.zeros(n, device=dev)
        self.ramping = torch.zeros(n, dtype=torch.bool, device=dev)   # v_ref still above the stick
        self.tail = torch.zeros(n, device=dev)
        self.window = torch.zeros(n, device=dev)                      # ramping, plus tail_s after it
        self.fresh = torch.ones(n, dtype=torch.bool, device=dev)
        # scheduled stop
        self.stop = torch.zeros(n, dtype=torch.bool, device=dev)
        self.t_stop = torch.full((n,), float("inf"), device=dev)
        self.hit = torch.zeros(n, dtype=torch.bool, device=dev)       # the stop has been commanded
        # log of the stop in progress
        self.t_on = torch.zeros(n, device=dev)
        self.p_on = torch.zeros(n, 2, device=dev)
        self.v_on = torch.zeros(n, device=dev)
        self.t_rest = torch.full((n,), -1.0, device=dev)
        self.d_rest = torch.zeros(n, device=dev)
        self.pitch_peak = torch.zeros(n, device=dev)
        self.err_sum = torch.zeros(n, device=dev)
        self.err_n = torch.zeros(n, device=dev)
        self.stats = {k: float("nan") for k in STATS}
        self.axle_ids = self.robot.find_sites(tuple(f"{l}_axle" for l in LEGS), preserve_order=True)[0]
        self.wheel_jids = self.robot.find_joints(tuple(f"{l}_wheel_joint" for l in LEGS), preserve_order=True)[0]
        self.metrics["stop_active"] = torch.zeros(n, device=dev)

    # --- neighbours ----------------------------------------------------------
    @property
    def twist(self):
        if self._twist is None:
            self._twist = self._env.command_manager.get_term(self.cfg.twist_name)
        return self._twist

    def _neighbour(self, name: str, attr: str):
        """Another command term, or None when this task has none or it lacks `attr`."""
        m = self._env.command_manager
        if name not in m.active_terms:
            return None
        t = m.get_term(name)
        return t if hasattr(t, attr) else None

    # --- what the rewards read -----------------------------------------------
    @property
    def command(self) -> torch.Tensor:
        """The twist command with x replaced by the reference: (v_ref, vy, wz)."""
        return torch.cat((self.v_ref.unsqueeze(1), self.twist.vel_command_b[:, 1:]), dim=1)

    def settled(self) -> torch.Tensor:
        """1 once the stop is over: the ramp has reached the stick and the legs have wound down.

        The gait generator has its own speed reference and keeps cycling the legs until it
        falls below about 0.3 m/s. Asking for the standing pose before that pits the policy
        against its own feed-forward.
        """
        busy = self.ramping
        g = self._neighbour(self.cfg.gait_name, "v_ref")
        if g is not None:
            busy = busy | (g.v_ref > self.cfg.v_legs_off)
        return (~busy).float()

    # --- command term --------------------------------------------------------
    def _resample_command(self, env_ids: torch.Tensor) -> None:
        n = len(env_ids)
        if n == 0:
            return
        self._finish(env_ids)
        c, dev = self.cfg, self.device
        self.stop[env_ids] = torch.rand(n, device=dev) < c.prob
        run = c.run_s[0] + torch.rand(n, device=dev) * (c.run_s[1] - c.run_s[0])
        t0 = torch.zeros(n, device=dev)
        la = self._neighbour(c.launch_name, "t_go")
        if la is not None:                      # a standing launch: count from its go signal
            t0 = torch.where(la.active[env_ids], la.t_go[env_ids], t0)
        # Always leave reserve_s to finish the stop inside the episode.
        latest = max(float(self._env.cfg.episode_length_s) - c.reserve_s, 0.0)
        self.t_stop[env_ids] = (t0 + run).clamp(max=latest)
        self.hit[env_ids] = False
        self.fresh[env_ids] = True
        self.v_ref[env_ids] = 0.0
        self.ramping[env_ids] = False
        self.tail[env_ids] = 0.0
        self.window[env_ids] = 0.0
        self.t_rest[env_ids] = -1.0
        self.d_rest[env_ids] = 0.0
        self.pitch_peak[env_ids] = 0.0
        self.err_sum[env_ids] = 0.0
        self.err_n[env_ids] = 0.0

    def _update_command(self) -> None:
        c = self.cfg
        dt = self._env.step_dt
        tw = self.twist.vel_command_b
        t = self._env.episode_length_buf.float() * dt
        d = self.robot.data
        v = d.root_link_lin_vel_b[:, 0]

        # Scheduled stop: the stick goes to zero and stays there to the end of the episode,
        # over launch's hold and over twist's own resampling.
        hit = self.stop & (t >= self.t_stop)
        new = hit & ~self.hit
        self.t_on = torch.where(new, t, self.t_on)
        self.v_on = torch.where(new, v, self.v_on)
        self.p_on = torch.where(new.unsqueeze(1), d.root_link_pos_w[:, :2], self.p_on)
        tw[hit, :2] = 0.0
        # The gait's heading hold adds its correction to this slot and subtracts it again next
        # tick to recover the stick. Writing that correction back is a zero stick as the hold
        # sees it; a plain zero would read as a yaw command of minus the correction and reset
        # the hold.
        g = self._neighbour(c.gait_name, "wz_added")
        tw[hit, 2] = g.wz_added[hit] if g is not None else 0.0
        self.hit = hit

        # Reference: up with the stick at once, down at `accel`. A new descent starts from the
        # speed the robot has when that is below the old stick (a stick above the top speed).
        cx = tw[:, 0]
        self.v_ref = torch.where(self.fresh, cx, self.v_ref)
        start = (cx < self.v_ref - 1e-4) & ~self.ramping
        self.v_ref = torch.where(start, torch.minimum(self.v_ref, torch.maximum(v, cx)), self.v_ref)
        self.v_ref = torch.maximum(cx, self.v_ref - c.accel * dt)
        self.ramping = self.v_ref > cx + 1e-4
        self.tail = torch.where(self.ramping, torch.full_like(self.tail, c.tail_s), (self.tail - dt).clamp(min=0.0))
        self.window = (self.ramping | (self.tail > 1e-6)).float()     # 1e-6: float residue of the countdown
        self.fresh[:] = False

    def _update_metrics(self) -> None:
        d = self.robot.data
        t = self._env.episode_length_buf.float() * self._env.step_dt
        v = d.root_link_lin_vel_b[:, 0]
        pitch = torch.asin(d.projected_gravity_b[:, 0].clamp(-1.0, 1.0)).abs() * 180.0 / math.pi
        self.pitch_peak = torch.where(self.hit, torch.maximum(self.pitch_peak, pitch), self.pitch_peak)
        ramp = self.hit & self.ramping
        self.err_sum += ramp.float() * (v - self.v_ref).abs()
        self.err_n += ramp.float()
        rest = self.hit & (self.t_rest < 0.0) & (d.root_link_lin_vel_b[:, :2].norm(dim=1) < self.cfg.v_rest)
        self.t_rest = torch.where(rest, t - self.t_on, self.t_rest)
        self.d_rest = torch.where(rest, (d.root_link_pos_w[:, :2] - self.p_on).norm(dim=1), self.d_rest)
        self.metrics["stop_active"] = self.hit.float()

    def _finish(self, env_ids: torch.Tensor) -> None:
        """Fold the stops that just ended into slow running averages for the log."""
        done = env_ids[self.hit[env_ids]]
        if len(done) == 0:
            return
        k = 0.05

        def ema(name, val):
            cur = self.stats[name]
            self.stats[name] = val if math.isnan(cur) else cur + k * (val - cur)

        ema("v_at_stop", float(self.v_on[done].mean()))
        ema("pitch_peak_deg", float(self.pitch_peak[done].mean()))
        ema("ramp_err", float((self.err_sum[done] / self.err_n[done].clamp(min=1.0)).mean()))
        got = self.t_rest[done] >= 0.0
        ema("rest_frac", float(got.float().mean()))
        if got.any():
            ema("stop_time_s", float(self.t_rest[done][got].mean()))
            ema("stop_dist_m", float(self.d_rest[done][got].mean()))
        tm = getattr(self._env, "termination_manager", None)
        if tm is not None:                      # ended by anything but the clock: a fall or a strike
            ema("fall_frac", float((~tm.time_outs[done]).float().mean()))


@dataclass(kw_only=True)
class BrakeCommandCfg(CommandTermCfg):
    resampling_time_range: tuple[float, float] = (1.0e9, 1.0e9)  # only at reset
    twist_name: str = "twist"
    launch_name: str = "launch"
    gait_name: str = "gait"
    accel: float = 2.5                       # deceleration of the reference, m/s^2
    prob: float = 0.25                       # share of episodes with a scheduled stop
    run_s: tuple[float, float] = (2.0, 5.0)  # the stop comes this long after go / episode start
    reserve_s: float = 3.5                   # time always left after the stop: 6 m/s / 2.5 m/s^2 + settle
    tail_s: float = 0.5                      # braking terms stay on this long after the ramp ends
    v_legs_off: float = 0.35                 # gait reference below which the legs have stopped cycling
    v_rest: float = 0.1                      # speed that counts as stopped (xfarm's stop_speed_mps)

    def build(self, env: "ManagerBasedRlEnv") -> BrakeCommand:
        return BrakeCommand(self, env)


# --- rewards ---------------------------------------------------------------
def _term(env, name: str) -> BrakeCommand:
    return env.command_manager.get_term(name)


def _wheel_normal(env, sensor_name: str) -> torch.Tensor:
    """Tick-averaged normal load per wheel [B,4]."""
    data = env.scene[sensor_name].data
    f = data.force_history.mean(dim=2) if data.force_history is not None else data.force
    return f[..., 2].abs()


def when_settled(func, brake_name: str = "brake"):
    """Wrap a standing reward term so that it stays silent until the stop is over."""
    @functools.wraps(func)
    def wrapped(env, *a, **kw):
        return func(env, *a, **kw) * _term(env, brake_name).settled()
    return wrapped


def brake_undershoot(env, margin: float = 0.2, max_err: float = 3.0, brake_name: str = "brake"):
    """Below the decelerating reference: max(0, v_ref - v - margin)^2 while it ramps.

    The mirror of overspeed. Being under the ramp means the robot has shed speed faster than
    `accel` on average, so this is the deceleration limit written on velocity. Written on
    acceleration it would charge every stride of the gallop, whose stance impulses swing the
    COM acceleration by more than the limit. A locked-wheel stop from 6 m/s sits at the 3 m/s
    clamp for most of the ramp.
    """
    t = _term(env, brake_name)
    v = env.scene["robot"].data.root_link_lin_vel_b[:, 0]
    return t.ramping.float() * (t.v_ref - v - margin).clamp(min=0.0, max=max_err).square()


def brake_pitch(env, dead: float = 0.17, span: float = 0.10, brake_name: str = "brake"):
    """Trunk pitch beyond what running itself produces, through the stop.

    V1 pitches 7 to 9.5 deg (0.17 rad) at every steady speed and 16 to 20 deg in the dash
    that ends in a stop. The deadband leaves the first alone and charges the dive.
    """
    t = _term(env, brake_name)
    th = torch.asin(env.scene["robot"].data.projected_gravity_b[:, 0].clamp(-1.0, 1.0)).abs()
    return t.window * ((th - dead).clamp(min=0.0) / span).square().clamp(max=9.0)


def brake_slip(env, sensor_name: str, deadband: float = 0.15, max_slip: float = 2.0, brake_name: str = "brake"):
    """Rim speed against hub speed on loaded wheels through the stop: a locked wheel slides.

    Same measure as launch_slip. Sliding friction is below rolling grip on real ground, so a
    locked wheel both stops later and lets the robot yaw.
    """
    t = _term(env, brake_name)
    d = env.scene["robot"].data
    q = d.root_link_quat_w
    w, x, y, z = q[:, 0], q[:, 1], q[:, 2], q[:, 3]
    fx, fy = 1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y + w * z)
    hub = d.site_lin_vel_w[:, t.axle_ids]
    v_fwd = hub[..., 0] * fx.unsqueeze(1) + hub[..., 1] * fy.unsqueeze(1)
    slip = (v_fwd - d.joint_vel[:, t.wheel_jids] * WHEEL_R).abs()
    slip = (slip - deadband).clamp(min=0.0, max=max_slip)
    return t.window * (slip * (_wheel_normal(env, sensor_name) > 5.0).float()).mean(dim=1)


def brake_rear_load(env, sensor_name: str, share: float = 0.12, brake_name: str = "brake"):
    """Hind axle's share of the load must stay above `share` while the hind legs are in stance.

    The mirror of launch_front_load: braking moves load forward, and a rear axle carrying
    nothing is the start of a nose-over. Counted only while the gait schedules the hind legs
    down, or a bound, which lifts them every stride, would be charged for its own footfall.
    """
    t = _term(env, brake_name)
    n = _wheel_normal(env, sensor_name)
    rear = n[:, 2:].sum(dim=1) / n.sum(dim=1).clamp(min=1.0)
    g = t._neighbour(t.cfg.gait_name, "contact_des")
    down = g.contact_des[:, 2:].min(dim=1).values if g is not None else 1.0
    return t.window * down * ((share - rear).clamp(min=0.0) / share)


def brake_straight(env, yaw_span: float = 0.5, slip_span: float = 0.3, brake_name: str = "brake"):
    """Yaw rate and sideslip against the stick through the stop.

    directional_progress and off_direction switch off with the stick, so without this nothing
    holds the line while the load sits on the front wheels and the rear is free to step out.
    """
    t = _term(env, brake_name)
    d = env.scene["robot"].data
    cmd = t.twist.vel_command_b
    e = ((d.root_link_ang_vel_b[:, 2] - cmd[:, 2]) / yaw_span).square()
    e = e + ((d.root_link_lin_vel_b[:, 1] - cmd[:, 1]) / slip_span).square()
    return t.window * e.clamp(max=8.0)


# --- observation (critic only) and log -------------------------------------
def brake_state(env, brake_name: str = "brake"):
    """(v_ref, braking) [B,2]. Privileged: on the robot only the stick is known."""
    t = _term(env, brake_name)
    return torch.stack((t.v_ref, t.ramping.float()), dim=1)


def brake_log(env, env_ids, brake_name: str = "brake"):
    t = _term(env, brake_name)
    return {k: torch.tensor(0.0 if math.isnan(v) else v, device=env.device) for k, v in t.stats.items()}


# --- wiring ----------------------------------------------------------------
def _takes(func, arg: str) -> bool:
    try:
        target = func.__call__ if inspect.isclass(func) else func
        return arg in inspect.signature(target).parameters
    except (TypeError, ValueError):
        return False


def apply_brake(cfg: "ManagerBasedRlEnvCfg", name: str = "brake") -> "ManagerBasedRlEnvCfg":
    """Add the controlled stop to a built training env cfg. Call after apply_launch."""
    e = os.environ.get
    gait = cfg.commands.get("gait")
    twist = "twist"
    term = BrakeCommandCfg(
        twist_name=twist,
        accel=float(e("DARK_BRAKE_ACCEL") or getattr(gait, "accel", 2.5)),
        prob=float(e("DARK_BRAKE_PROB", "0.25")),
        run_s=(float(e("DARK_BRAKE_T0", "2.0")), float(e("DARK_BRAKE_T1", "5.0"))))
    cmds = {}
    for k, c in cfg.commands.items():
        if k == "gait":
            cmds[name] = term
        cmds[k] = c
    cmds.setdefault(name, term)
    cfg.commands = cmds

    r = cfg.rewards
    skipped = []
    for k in REF_TERMS:
        if k not in r:
            continue
        if r[k].params.get("command_name", twist) != twist or not _takes(r[k].func, "command_name"):
            skipped.append(k)
            continue
        r[k].params = {**r[k].params, "command_name": name}
    for k in STAND_TERMS:
        if k not in r:
            continue
        if not inspect.isfunction(r[k].func):
            skipped.append(k)
            continue
        r[k].func = when_settled(r[k].func, name)
    if skipped:
        print(f"[brake] left on the raw stick, check by hand: {skipped}", flush=True)

    wheels = "wheels_ground_contact"
    for k, func, var, default, params in (
            ("brake_undershoot", brake_undershoot, "DARK_BRAKE_UNDER", "-0.5", {}),
            ("brake_pitch", brake_pitch, "DARK_BRAKE_PITCH", "-1.0", {}),
            ("brake_slip", brake_slip, "DARK_BRAKE_SLIP", "-1.0", {"sensor_name": wheels}),
            ("brake_rear_load", brake_rear_load, "DARK_BRAKE_REAR", "-1.5", {"sensor_name": wheels}),
            ("brake_straight", brake_straight, "DARK_BRAKE_STRAIGHT", "-0.5", {})):
        w = float(e(var, default))
        if w != 0.0:
            r[k] = RewardTermCfg(func=func, weight=w, params={**params, "brake_name": name})

    cfg.curriculum = {**cfg.curriculum, "brake_log": CurriculumTermCfg(func=brake_log, params={"brake_name": name})}
    if e("DARK_BRAKE_CRITIC", "0") == "1":
        cfg.observations["critic"].terms["brake"] = ObservationTermCfg(
            func=brake_state, params={"brake_name": name}, clip=(-100.0, 100.0))
    return cfg
