"""Runs on the laptop: MuJoCo physics and live frames, with the policy answering from the Pi."""
import argparse
import json
import socket
import struct
import sys
import time

from .pi_agent import HEADER, recv_exact

BUDGET_MS = 20.0
MAX_OVER_BUDGET = 0.01      # a moment's hiccup is fine; a Pi that can't keep up is not
ANSWER = struct.Struct("<16f3fff")


class PiRefused(ConnectionError):
    """The Pi answered with a refusal instead of an action, for example a history size that doesn't match."""


class RemotePolicy:
    """Looks like a policy to the simulator. Each act() asks the Pi and waits, so physics waits too."""

    def __init__(self, sock, limits, delay_steps=0):
        self.sock = sock
        self.pending = [[0.0] * 16 for _ in range(delay_steps)]      # the controlled delay, added here in the simulator
        self.sticks, self.reset_asked, self.pi_ms = (0.0, 0.0, 0.0), False, 0.0
        self.sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        self._send(struct.pack("<3f", *limits))

    def _send(self, payload):
        self.sock.sendall(HEADER.pack(len(payload)) + payload)

    def reset(self, **_):
        pass

    def act(self, obs):
        import numpy as np
        self._send(np.asarray(obs, dtype=np.float32).tobytes())
        raw = recv_exact(self.sock, HEADER.unpack(recv_exact(self.sock, HEADER.size))[0])
        if len(raw) != ANSWER.size:
            raise PiRefused(raw.decode("utf-8", errors="replace"))
        answer = ANSWER.unpack(raw)
        self.sticks, self.reset_asked, self.pi_ms = answer[16:19], bool(answer[19]), answer[20]
        self.pending.append(answer[:16])
        return np.array(self.pending.pop(0), dtype=np.float64)

    def finish(self) -> dict:
        self.sock.sendall(HEADER.pack(0))
        return json.loads(recv_exact(self.sock, HEADER.unpack(recv_exact(self.sock, HEADER.size))[0]))


def verdict(summary: dict | None, error: str | None, steps_wanted: int, falls_seen: int = 0) -> dict:
    """PASS only if the policy ran correctly on the Pi. A fall is the policy's result, reported but not a link failure."""
    reasons = []
    if error:
        reasons.append(error)
    if summary is not None:
        if summary["steps"] < steps_wanted:
            reasons.append(f"finished only {summary['steps']} of {steps_wanted} steps")
        if summary["bad_output"]:
            reasons.append(f"{summary['bad_output']} steps gave NaN or infinite actions")
        if summary["over_budget"] > MAX_OVER_BUDGET * max(summary["steps"], 1):
            reasons.append(f"missed the {BUDGET_MS:g} ms budget on {summary['over_budget']} of {summary['steps']} steps; worst {summary['worst_ms']} ms")
    elif not error:
        reasons.append("no summary from the Pi")
    return {"pass": not reasons, "reasons": reasons, "falls": falls_seen, "summary": summary}


def _pose(sim):
    """Base position (x, y) and heading (rad) in the world, from the MuJoCo state."""
    import math
    d, base = sim.d, sim.rb.base_id
    R = d.xmat[base].reshape(3, 3)
    return float(d.xpos[base][0]), float(d.xpos[base][1]), math.atan2(R[1, 0], R[0, 0])


def _hud(tel, drift, pi_ms):
    """Text for the viewer: live speed, commanded speed, and drift away from the straight line the run started on."""
    import math
    c = tel.cmd
    speed = math.hypot(tel.vx, tel.vy)
    left = (f"speed   {tel.vx:+.2f} m/s (forward)\n"
            f"cmd     {c[0]:+.2f} m/s\n"
            f"error   {tel.vx - c[0]:+.2f} m/s\n"
            f"sideways {tel.vy:+.2f} m/s (cmd {c[1]:+.2f})\n"
            f"total   {speed:.2f} m/s\n"
            f"yaw rate {tel.wz:+.2f} rad/s (cmd {c[2]:+.2f})")
    right = (f"side drift  {drift[0]:+.2f} m\n"
             f"heading drift {drift[1]:+.1f} deg\n"
             f"distance    {drift[2]:.1f} m\n"
             f"Pi step     {pi_ms:.1f} ms (budget {BUDGET_MS:g})")
    return left, right


def drive(sim, remote, seconds, viewer=False) -> tuple[int, int]:
    """Step physics until time is up. Returns (steps, falls). Frames show as they're computed."""
    steps, falls = 0, 0
    total = int(seconds / sim.dt)
    context = None
    if viewer:
        import mujoco
        import mujoco.viewer
        context = mujoco.viewer.launch_passive(sim.m, sim.d)
        context.cam.trackbodyid = sim.rb.base_id
        context.cam.type = mujoco.mjtCamera.mjCAMERA_TRACKING
        context.cam.distance = 3.0
    origin = _pose(sim)
    start = time.perf_counter()
    try:
        while steps < total and (context is None or context.is_running()):
            tel = sim.step(tuple(remote.sticks))
            steps += 1
            if tel.fell or remote.reset_asked:
                falls += bool(tel.fell)
                remote.reset_asked = False
                sim.reset()
                origin = _pose(sim)
            if context is not None:
                import math
                import mujoco
                x, y, yaw = _pose(sim)
                dx, dy = x - origin[0], y - origin[1]
                c, sn = math.cos(origin[2]), math.sin(origin[2])
                along, side = dx * c + dy * sn, -dx * sn + dy * c     # distance along, and sideways off, the starting heading
                turned = (math.degrees(yaw - origin[2]) + 180.0) % 360.0 - 180.0
                if steps % 5 == 0:      # 10 updates a second is enough to read
                    left, right = _hud(tel, (side, turned, along), remote.pi_ms)
                    context.set_texts([
                        (mujoco.mjtFontScale.mjFONTSCALE_150, mujoco.mjtGridPos.mjGRID_TOPLEFT, "LIVE", left),
                        (mujoco.mjtFontScale.mjFONTSCALE_150, mujoco.mjtGridPos.mjGRID_TOPRIGHT, "DRIFT", right),
                    ])
                context.sync()
                wait = steps * sim.dt - (time.perf_counter() - start)
                if wait > 0:
                    time.sleep(wait)
    finally:
        if context is not None:
            context.close()
    return steps, falls


def run(args) -> dict:
    from xfarm.teleop import TeleopSim
    sim = TeleopSim(args.policy, args.env, deploy=args.deploy)
    limits = (sim.limits.vx_max, sim.limits.vy_max, sim.limits.wz_max)
    steps_wanted = int(args.seconds / sim.dt)
    summary, error, falls = None, None, 0
    try:
        with socket.create_connection((args.host, args.port), timeout=args.timeout) as sock:
            sock.settimeout(args.timeout)
            remote = RemotePolicy(sock, limits, delay_steps=round(args.delay_ms / (sim.dt * 1000)))
            sim.policy = remote
            _, falls = drive(sim, remote, args.seconds, viewer=args.viewer)
            summary = remote.finish()
    except PiRefused as e:
        error = f"the Pi refused to run: {e}"
    except (OSError, ConnectionError, struct.error) as e:
        error = f"lost the Pi: {e}"
    return verdict(summary, error, steps_wanted, falls)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--policy", required=True)
    ap.add_argument("--deploy")
    ap.add_argument("--env", default="flat_tracking")
    ap.add_argument("--host", required=True)
    ap.add_argument("--port", type=int, default=7641)
    ap.add_argument("--seconds", type=float, default=30.0)
    ap.add_argument("--timeout", type=float, default=10.0)
    ap.add_argument("--viewer", action="store_true")
    ap.add_argument("--delay-ms", type=float, default=0.0, help="apply each action this much later, to test delay")
    a = ap.parse_args(argv)
    result = run(a)
    print(json.dumps(result))
    print("PASS" if result["pass"] else "FAIL: " + "; ".join(result["reasons"]))
    return 0 if result["pass"] else 1


if __name__ == "__main__":
    sys.exit(main())
