"""Observable sprint transitions; kind -1 sustained, 0 stop, 1 downshift, 2/3 turn."""
import jax.numpy as jp


def sprint_command(cruise, age, run_steps, recovery_steps, kind, ramp_rate, previous,
                   dt, low_speed=2.0, turn_rate=0.25):
    recovery = (age % (run_steps + recovery_steps)) >= run_steps
    # Turn pulses last at most one second at 50 Hz; a long high-speed arc
    # would simply leave the finite training tile before recovery is sampled.
    recovery = recovery & ((kind < 2) | ((age % (run_steps + recovery_steps) - run_steps) < int(round(1.0 / dt))))
    vx = jp.where(kind == 0, 0.0, jp.where(kind == 1, low_speed, cruise[0]))
    wz = jp.where(kind == 2, turn_rate, jp.where(kind == 3, -turn_rate, 0.0))
    changed = cruise.at[0].set(vx).at[1].set(0.0).at[2].set(wz)
    target = jp.where(recovery, changed, cruise)
    ramped = previous[0] + jp.clip(target[0] - previous[0], -ramp_rate * dt, ramp_rate * dt)
    target = target.at[0].set(jp.where(ramp_rate > 0, ramped, target[0]))
    return jp.where(kind >= 0, target, cruise)
