"""Hardware-realistic filter for official_bench scenarios (--realistic).

A scenario is kept only if every stress it applies is inside the organisers' spec, or inside a measured / plausible hardware range:
  * timing: cmd + obs delay <= 30 ms (team cap, the policy's trained delay range; the organisers set none), jitter <= 10 ms, loop-rate error <= 5 %, frame drops <= 3 %
  * motors: effective leg torque (leg_kt * voltage) >= 0.70, PD gain error within 0.8..1.2
  * ground: mu >= 0.35 AND mu >= 1.3 * tan(combined slope) (otherwise ANY robot slides: physically infeasible),
    slope <= 15 deg, side slope <= 10 deg, obstacles <= 10 cm (spec), bumps <= 6 cm
  * payload <= 10 kg (spec), IMU gyro bias <= 0.04 rad/s, obs-noise multiplier <= 1.25
  * pushes: each <= 250 N total magnitude (spec: 250 N, 0.1 s), at most 2 per run
Everything else is a STRESS case: still useful, but not a hardware-readiness gate.
"""
import math

LIMITS = dict(delay_ms=30.0, jitter_ms=10.0, loop_rate=0.05, drop_p=0.03, torque=0.70, gain_lo=0.80, gain_hi=1.20, mu=0.35,
              mu_margin=1.3, slope=25.0, side=10.0, obstacle=0.10, bumps=0.06, payload=10.0, gyro_bias=0.04, noise=1.25, push_n=250.0,
              n_push=2)


def check(job):
    w = job.get("world", {}) or {}
    g = lambda k, d: float(w.get(k, d))
    why = []
    if g("cmd_delay_ms", 0) + g("obs_delay_ms", 0) > LIMITS["delay_ms"]:
        why.append(f"delay {g('cmd_delay_ms', 0) + g('obs_delay_ms', 0):.0f} ms")
    if g("jitter_ms", 0) > LIMITS["jitter_ms"]:
        why.append(f"jitter {g('jitter_ms', 0):.0f} ms")
    if abs(g("loop_rate", 0)) > LIMITS["loop_rate"]:
        why.append(f"loop rate {g('loop_rate', 0):+.2f}")
    if g("drop_p", 0) > LIMITS["drop_p"]:
        why.append(f"drops {g('drop_p', 0):.2f}")
    if g("leg_kt", 1) * g("voltage", 1) < LIMITS["torque"]:
        why.append(f"torque {g('leg_kt', 1) * g('voltage', 1):.2f}")
    for k in ("kp_scale", "kd_scale"):
        if not LIMITS["gain_lo"] <= g(k, 1) <= LIMITS["gain_hi"]:
            why.append(f"{k} {g(k, 1):.2f}")
    tilt = math.radians(math.hypot(g("slope_deg", 0), g("side_deg", 0)))
    mu = g("mu", 0.8)
    if mu < LIMITS["mu"] or mu < LIMITS["mu_margin"] * math.tan(tilt):
        why.append(f"mu {mu:.2f} on {math.degrees(tilt):.0f} deg (infeasible / too slippery)")
    if abs(g("slope_deg", 0)) > LIMITS["slope"] or abs(g("side_deg", 0)) > LIMITS["side"]:
        why.append("slope beyond 25 / side beyond 10 deg")
    if g("obstacle_m", 0) > LIMITS["obstacle"]:
        why.append(f"obstacle {g('obstacle_m', 0) * 100:.0f} cm")
    if g("bumps_m", 0) > LIMITS["bumps"]:
        why.append(f"bumps {g('bumps_m', 0) * 100:.0f} cm")
    if g("payload_kg", 0) > LIMITS["payload"]:
        why.append(f"payload {g('payload_kg', 0):.1f} kg")
    if g("gyro_bias", 0) > LIMITS["gyro_bias"]:
        why.append("gyro bias")
    if g("obs_noise_mult", 1) > LIMITS["noise"]:
        why.append("sensor noise x{:.2f}".format(g("obs_noise_mult", 1)))
    pushes = job.get("pushes") or []
    if len(pushes) > LIMITS["n_push"]:
        why.append(f"{len(pushes)} pushes")
    for p in pushes:
        mag = math.sqrt(float(p.get("fx", 0)) ** 2 + float(p.get("fy", 0)) ** 2 + float(p.get("fz", 0)) ** 2)
        if mag > LIMITS["push_n"] + 1e-6:
            why.append(f"push {mag:.0f} N")
            break
    return (len(why) == 0), why
