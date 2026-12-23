"""Unit tests of mdp/brake.py on a fake env (no simulator): reference, scheduled stop, gates, reward terms.

usage: test_brake_ref.py <tree>
"""
import math
import sys
from pathlib import Path
from types import SimpleNamespace as NS

sys.path.insert(0, str(Path(sys.argv[1]) / "dark"))
import torch  # noqa: E402

from xterra_loco.mjlab.tasks.velocity.mdp import brake as B  # noqa: E402

N, DT = 4, 0.02


def make(gait=True, launch=False, ep=10.0, **cfgkw):
    data = NS(root_link_lin_vel_b=torch.zeros(N, 3), root_link_pos_w=torch.zeros(N, 3),
              projected_gravity_b=torch.tensor([[0.0, 0.0, -1.0]]).repeat(N, 1),
              root_link_ang_vel_b=torch.zeros(N, 3), root_link_quat_w=torch.tensor([[1.0, 0, 0, 0]]).repeat(N, 1),
              site_lin_vel_w=torch.zeros(N, 4, 3), joint_vel=torch.zeros(N, 16))
    robot = NS(data=data, find_sites=lambda names, preserve_order: ([0, 1, 2, 3], names),
               find_joints=lambda names, preserve_order: ([3, 7, 11, 15], names))
    twist = NS(vel_command_b=torch.zeros(N, 3))
    terms = {"twist": twist}
    if gait:
        terms["gait"] = NS(v_ref=torch.zeros(N), wz_added=torch.zeros(N), contact_des=torch.ones(N, 4))
    if launch:
        terms["launch"] = NS(active=torch.zeros(N, dtype=torch.bool), t_go=torch.zeros(N))
    cm = NS(active_terms=list(terms), get_term=lambda n: terms[n])
    wheels = NS(data=NS(force_history=torch.zeros(N, 4, 4, 3), force=torch.zeros(N, 4, 3)))
    env = NS(num_envs=N, device="cpu", step_dt=DT, scene={"robot": robot, "wheels_ground_contact": wheels},
             episode_length_buf=torch.zeros(N, dtype=torch.long), cfg=NS(episode_length_s=ep),
             command_manager=cm, termination_manager=NS(time_outs=torch.ones(N, dtype=torch.bool)))
    term = B.BrakeCommand(B.BrakeCommandCfg(prob=0.0, **cfgkw), env)
    terms["brake"] = term
    cm.active_terms = list(terms)
    term._resample_command(torch.arange(N))
    return env, term, twist, data, terms


def tick(env, term, stick=None, v=None, n=1):
    for _ in range(n):
        if stick is not None:
            env.command_manager.get_term("twist").vel_command_b[:, 0] = stick
        if v is not None:
            env.scene["robot"].data.root_link_lin_vel_b[:, 0] = v
        env.episode_length_buf += 1
        term._update_metrics()
        term._update_command()


def close(a, b, tol=1e-4):
    return bool((torch.as_tensor(a, dtype=torch.float) - torch.as_tensor(b, dtype=torch.float)).abs().max() < tol)


ok = []


def check(name, cond):
    ok.append(bool(cond))
    print(("PASS  " if cond else "FAIL  ") + name)


# 1. a rise passes through on the same tick
env, t, tw, d, _ = make()
tick(env, t, stick=0.0, v=0.0)
tick(env, t, stick=5.0, v=0.0)
check("rise passes through at once", close(t.v_ref, 5.0) and not t.ramping.any())

# 2. stop from a tracked speed: 2.5 m/s^2, 5 m/s -> 0 in exactly 2.0 s, then the 0.5 s tail
tick(env, t, stick=5.0, v=5.0, n=5)
seq = []
for k in range(130):
    tick(env, t, stick=0.0, v=5.0)
    seq.append((float(t.v_ref[0]), bool(t.ramping[0]), float(t.window[0])))
check("first tick of a stop is one step down", close(seq[0][0], 5.0 - 2.5 * DT))
check("ramp is linear at accel", all(abs(seq[k][0] - max(5.0 - 2.5 * DT * (k + 1), 0.0)) < 1e-4 for k in range(130)))
k_end = next(k for k, s in enumerate(seq) if not s[1])
check("ramp ends after 2.0 s (100 ticks)", k_end == 99)
check("window stays open through tail_s after the ramp (0.5 s counted from its last tick), then closes",
      all(s[2] == 1.0 for s in seq[:k_end + 24]) and all(s[2] == 0.0 for s in seq[k_end + 24:]))

# 3. stick above the top speed: the descent starts from the measured speed
env, t, tw, d, _ = make()
tick(env, t, stick=8.0, v=6.0, n=3)
tick(env, t, stick=0.0, v=6.0)
check("stick 8, speed 6: reference starts at 6, not 8", close(t.v_ref, 6.0 - 2.5 * DT))

# 4. robot faster than the stick: the descent starts from the stick
env, t, tw, d, _ = make()
tick(env, t, stick=6.0, v=6.8, n=3)
tick(env, t, stick=0.0, v=6.8)
check("stick 6, speed 6.8: reference starts at 6", close(t.v_ref, 6.0 - 2.5 * DT))

# 5. partial decrease holds at the new stick; a second decrease ramps again
env, t, tw, d, _ = make()
tick(env, t, stick=6.0, v=6.0, n=3)
tick(env, t, stick=3.0, v=6.0, n=80)
check("6 -> 3 settles on 3 and stops ramping", close(t.v_ref, 3.0) and not t.ramping.any())
tick(env, t, stick=0.0, v=3.0, n=10)
check("3 -> 0 ramps again", close(t.v_ref, 3.0 - 2.5 * DT * 10) and t.ramping.all())

# 6. stick raised above the reference in mid ramp
env, t, tw, d, _ = make()
tick(env, t, stick=6.0, v=6.0, n=3)
tick(env, t, stick=0.0, v=6.0, n=40)                      # v_ref = 4.0
tick(env, t, stick=5.0, v=4.0)
check("mid-ramp rise to 5 is taken at once", close(t.v_ref, 5.0) and not t.ramping.any())

# 7. stick moved to a lower nonzero value in mid ramp: keep descending, no restart
env, t, tw, d, _ = make()
tick(env, t, stick=6.0, v=6.0, n=3)
tick(env, t, stick=0.0, v=6.0, n=40)                      # v_ref = 4.0
tick(env, t, stick=2.0, v=1.0)                            # speed far below: must not re-clamp
check("mid-ramp change of target keeps the ramp", close(t.v_ref, 4.0 - 2.5 * DT))
tick(env, t, stick=2.0, v=1.0, n=60)
check("...and lands on the new stick", close(t.v_ref, 2.0) and not t.ramping.any())

# 8. forward to reverse ramps through zero
env, t, tw, d, _ = make()
tick(env, t, stick=3.0, v=3.0, n=3)
tick(env, t, stick=-0.5, v=3.0, n=200)
check("3 -> -0.5 ends on -0.5", close(t.v_ref, -0.5) and not t.ramping.any())

# 9. command property
tw.vel_command_b[:, 1] = 0.2
tw.vel_command_b[:, 2] = -0.3
check("command is (v_ref, vy, wz)", close(t.command, torch.tensor([[-0.5, 0.2, -0.3]]).repeat(N, 1)))

# 10. scheduled stop: zero stick held against rewrites, heading-hold slot kept consistent, others untouched
env, t, tw, d, terms = make()
t.stop[:] = torch.tensor([True, True, False, False])
t.t_stop[:] = 1.0
terms["gait"].wz_added[:] = 0.03
for k in range(49):                                       # up to t = 0.98 s
    tw.vel_command_b[:] = torch.tensor([5.0, 0.1, 0.2])
    d.root_link_lin_vel_b[:, 0] = 5.0
    env.episode_length_buf += 1
    t._update_metrics(); t._update_command()
check("before t_stop the stick is untouched", close(tw.vel_command_b, torch.tensor([[5.0, 0.1, 0.2]]).repeat(N, 1)))
for k in range(30):
    tw.vel_command_b[:] = torch.tensor([5.0, 0.1, 0.2])   # twist / launch rewrite it every tick
    env.episode_length_buf += 1
    t._update_metrics(); t._update_command()
check("after t_stop: stop envs get x = y = 0", close(tw.vel_command_b[:2, :2], 0.0))
check("after t_stop: wz slot = the heading hold's own correction (a zero stick to the CPG)",
      close(tw.vel_command_b[:2, 2], 0.03))
check("envs without a stop keep their stick", close(tw.vel_command_b[2:], torch.tensor([[5.0, 0.1, 0.2]]).repeat(2, 1)))
check("stop envs ramp, others do not", t.ramping[:2].all() and not t.ramping[2:].any())
check("reference after 30 stop ticks", close(t.v_ref[:2], 5.0 - 2.5 * DT * 30) and close(t.v_ref[2:], 5.0))

# 11. settled(): waits for the ramp and for the gait generator's own reference
env, t, tw, d, terms = make()
tick(env, t, stick=6.0, v=6.0, n=3)
tick(env, t, stick=0.0, v=6.0, n=10)
terms["gait"].v_ref[:] = 5.7
check("not settled while ramping", close(t.settled(), 0.0))
tick(env, t, stick=0.0, v=0.0, n=300)
terms["gait"].v_ref[:] = 1.2
check("not settled while the legs still cycle (gait v_ref 1.2)", close(t.settled(), 0.0))
terms["gait"].v_ref[:] = 0.2
check("settled once ramp and legs are done", close(t.settled(), 1.0))
env, t, tw, d, terms = make(gait=False)
tick(env, t, stick=0.0, v=0.0, n=2)
check("no gait term: settled when not ramping", close(t.settled(), 1.0))

# 12. reset: reference cleared, stop time counted from go and capped to leave the reserve
env, t, tw, d, terms = make(launch=True, ep=10.0, run_s=(2.0, 5.0))
t.cfg.prob = 1.0
terms["launch"].active[:] = torch.tensor([True, True, False, False])
terms["launch"].t_go[:] = torch.tensor([1.0, 4.0, 1.0, 4.0])
torch.manual_seed(0)
t._resample_command(torch.arange(N))
ts = t.t_stop
check("all envs scheduled at prob 1", t.stop.all())
check("launch env: stop is 2-5 s after go", 3.0 <= float(ts[0]) <= 6.0)
check("late go is capped at episode - reserve (6.5 s)", close(ts[1], 6.5))
check("non-launch env: stop is 2-5 s after the episode start", 2.0 <= float(ts[2]) <= 5.0 and 2.0 <= float(ts[3]) <= 5.0)
tick(env, t, stick=4.0, v=0.0)
check("first tick after reset takes the stick, no ramp", close(t.v_ref, 4.0) and not t.ramping.any())

# 13. reward terms
env, t, tw, d, terms = make()
tick(env, t, stick=5.0, v=5.0, n=3)
tick(env, t, stick=0.0, v=5.0)                             # v_ref 4.95, ramping
d.root_link_lin_vel_b[:, 0] = torch.tensor([4.9, 4.0, 0.0, 6.0])
u = B.brake_undershoot(env)
check("undershoot: 0 inside the margin, quadratic, clamped at 3 m/s, 0 above the ramp",
      close(u, torch.tensor([0.0, (4.95 - 4.0 - 0.2) ** 2, 9.0, 0.0]), 1e-3))
d.projected_gravity_b[:, 0] = torch.tensor([math.sin(0.15), math.sin(0.342), -math.sin(0.342), math.sin(1.0)])
p = B.brake_pitch(env)
check("pitch: silent in the running envelope, charges the dive either way, clamped",
      close(p, torch.tensor([0.0, ((0.342 - 0.17) / 0.1) ** 2, ((0.342 - 0.17) / 0.1) ** 2, 9.0]), 1e-3))
# slip: hub moving 5 m/s forward; wheels 0: rolling (58.14 rad/s), 1: locked, 2: locked but unloaded, 3: small slip
d.site_lin_vel_w[:, :, 0] = 5.0
d.joint_vel[:, [3, 7, 11, 15]] = torch.tensor([[5.0 / B.WHEEL_R] * 4, [0.0] * 4, [0.0] * 4, [(5.0 - 0.1) / B.WHEEL_R] * 4])
fh = env.scene["wheels_ground_contact"].data.force_history
fh[:, :, :, 2] = 80.0
fh[2] = 0.0
s = B.brake_slip(env, sensor_name="wheels_ground_contact")
check("slip: rolling 0, locked = clamp 2.0, unloaded 0, inside deadband 0", close(s, torch.tensor([0.0, 2.0, 0.0, 0.0]), 1e-3))
# rear load: env0 even, env1 rear unloaded in stance, env2 rear unloaded but scheduled swing, env3 airborne
fh[:] = 0.0
fh[0, :, :, 2] = 80.0
fh[1, :2, :, 2] = 160.0
fh[2, :2, :, 2] = 160.0
terms["gait"].contact_des[2, 2:] = 0.0
terms["gait"].contact_des[3, 2:] = 0.0
rl = B.brake_rear_load(env, sensor_name="wheels_ground_contact")
check("rear load: even 0, stoppie in stance 1, hind legs in scheduled swing 0, flight 0",
      close(rl, torch.tensor([0.0, 1.0, 0.0, 0.0]), 1e-3))
d.root_link_ang_vel_b[:, 2] = torch.tensor([0.0, 0.5, 0.0, 5.0])
d.root_link_lin_vel_b[:, 1] = torch.tensor([0.0, 0.0, 0.3, 0.0])
st = B.brake_straight(env)
check("straight: yaw rate and sideslip against the stick, clamped at 8", close(st, torch.tensor([0.0, 1.0, 1.0, 8.0]), 1e-3))
tick(env, t, stick=0.0, v=0.0, n=200)                      # ramp and tail over
check("all braking terms are silent outside the window",
      close(B.brake_undershoot(env), 0.0) and close(B.brake_pitch(env), 0.0) and close(B.brake_straight(env), 0.0)
      and close(B.brake_slip(env, sensor_name="wheels_ground_contact"), 0.0)
      and close(B.brake_rear_load(env, sensor_name="wheels_ground_contact"), 0.0))

# 14. when_settled wrapper
terms["gait"].v_ref[:] = torch.tensor([0.0, 0.0, 3.0, 3.0])
wrapped = B.when_settled(lambda env, scale=1.0: torch.full((N,), 2.0) * scale)
check("when_settled: passes through when settled, zero while the legs wind down",
      close(wrapped(env, scale=3.0), torch.tensor([6.0, 6.0, 0.0, 0.0])))
check("brake_state is (v_ref, ramping)", tuple(B.brake_state(env).shape) == (N, 2))

print(f"\n{sum(ok)}/{len(ok)} passed")
sys.exit(0 if all(ok) else 1)
