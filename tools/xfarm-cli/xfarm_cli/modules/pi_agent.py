#!/usr/bin/env python3
"""Runs on the Raspberry Pi: the policy and the USB gamepad. The laptop runs physics and sends observations.

One self-contained file, copied over SSH. The laptop waits for each answer, so network delay can't change the
robot's behaviour. Only the Pi's own compute time is checked against the 50 Hz budget.

Each exchange: the laptop sends an observation (float32), the Pi answers
action (16 float32), sticks vx/vy/yaw (3 float32), reset flag (float32), compute time in ms (float32).
A zero-length message ends the run, and the Pi answers with a JSON summary.
"""
import argparse
import json
import math
import os
import socket
import struct
import time

BUDGET_MS = 20.0
HEADER = struct.Struct("<I")
DEADZONE = 0.08


def recv_exact(sock, n):
    data = b""
    while len(data) < n:
        chunk = sock.recv(n - len(data))
        if not chunk:
            raise ConnectionError("the other side closed the connection")
        data += chunk
    return data


def recv_message(sock):
    size = HEADER.unpack(recv_exact(sock, HEADER.size))[0]
    return recv_exact(sock, size) if size else b""


def send_message(sock, payload):
    sock.sendall(HEADER.pack(len(payload)) + payload)


class Pad:
    """USB gamepad: left stick vx/vy, right stick X yaw, button 1 resets."""

    def __init__(self, yaw_axis=None):
        os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
        os.environ.setdefault("SDL_AUDIODRIVER", "dummy")
        import pygame
        pygame.init()
        pygame.joystick.init()
        if pygame.joystick.get_count() == 0:
            raise RuntimeError("no USB gamepad found on the Pi")
        self.pg, self.js = pygame, pygame.joystick.Joystick(0)
        self.js.init()
        self.yaw_axis = yaw_axis if yaw_axis is not None else (3 if self.js.get_numaxes() > 3 else 2)

    def read(self):
        self.pg.event.pump()
        dz = lambda v: 0.0 if abs(v) < DEADZONE else float(v)  # noqa: E731
        vx = max(0.0, -dz(self.js.get_axis(1)))
        reset = bool(self.js.get_button(1)) if self.js.get_numbuttons() > 1 else False
        return (vx, -dz(self.js.get_axis(0)), -dz(self.js.get_axis(self.yaw_axis))), reset


class FixedSticks:
    """No gamepad: for testing the link without hardware."""

    def __init__(self, sticks):
        self.sticks = sticks

    def read(self):
        return tuple(self.sticks), False


class Stats:
    def __init__(self):
        self.steps, self.over_budget, self.worst_ms, self.bad_output, self.total_ms = 0, 0, 0.0, 0, 0.0

    def add(self, ms, finite):
        self.steps += 1
        self.total_ms += ms
        self.worst_ms = max(self.worst_ms, ms)
        self.over_budget += ms > BUDGET_MS
        self.bad_output += not finite

    def summary(self):
        return {"steps": self.steps, "over_budget": self.over_budget, "worst_ms": round(self.worst_ms, 2),
                "mean_ms": round(self.total_ms / max(self.steps, 1), 2), "bad_output": self.bad_output}


def obs_layout(obs_dim, history):
    """Velocity commands are the first term: 3 values per history frame, oldest first."""
    if obs_dim != 60 * history:
        raise ValueError(f"expected {60 * history} observations for a history of {history}, got {obs_dim}")
    return history


def serve(conn, net, pad, history, torch):
    """Answer until the laptop ends the run. Commands in the observation are replaced by the gamepad's."""
    stats = Stats()
    frames = None
    limit = None
    conn.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
    while True:
        payload = recv_message(conn)
        if not payload:
            send_message(conn, json.dumps(stats.summary()).encode())
            return stats
        if limit is None:
            limit = struct.unpack_from("<3f", payload)      # the first message carries the stick limits
            continue
        if frames is None:       # the first observation tells whether this history size matches the policy's input
            try:
                obs_layout(len(payload) // 4, history)
            except ValueError as e:
                send_message(conn, f"REFUSED: {e}. The Pi was started with --history {history}; deploy.yaml says otherwise.".encode())
                raise
        (sticks, reset) = pad.read()
        obs = torch.frombuffer(bytearray(payload), dtype=torch.float32).clone()
        command = [sticks[i] * limit[i] for i in range(3)]
        if frames is None or reset:
            frames = [[0.0, 0.0, 0.0] for _ in range(history)]
        frames = frames[1:] + [command]
        obs[:3 * history] = torch.tensor([v for f in frames for v in f], dtype=torch.float32)
        t0 = time.perf_counter()
        with torch.no_grad():
            action = net(obs.unsqueeze(0))[0]
        ms = (time.perf_counter() - t0) * 1000
        values = action.tolist()
        stats.add(ms, all(math.isfinite(v) for v in values))
        send_message(conn, struct.pack("<16f3fff", *values, *sticks, float(reset), ms))


def warm_up(net, history, torch, rounds=10):
    """The first inference is far slower than the rest (about 0.5 s on a Pi), and would count as a missed 20 ms step."""
    try:
        with torch.no_grad():
            for _ in range(rounds):
                net(torch.zeros(1, 60 * history))
    except Exception:       # a wrong size is reported properly at the first observation
        pass


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--policy", required=True)
    ap.add_argument("--history", type=int, required=True)
    ap.add_argument("--port", type=int, default=7641)
    ap.add_argument("--no-pad", default=None, help="vx,vy,yaw stick fractions. For testing with no gamepad")
    ap.add_argument("--threads", type=int, default=1)
    a = ap.parse_args(argv)
    import torch
    torch.set_num_threads(a.threads)
    net = torch.jit.load(a.policy, map_location="cpu").eval()
    warm_up(net, a.history, torch)
    pad = FixedSticks([float(x) for x in a.no_pad.split(",")]) if a.no_pad else Pad()
    with socket.socket() as srv:
        srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        srv.bind(("0.0.0.0", a.port))
        srv.listen(1)
        print("READY", flush=True)
        conn, _ = srv.accept()
        with conn:
            try:
                stats = serve(conn, net, pad, a.history, torch)
            except ValueError as e:
                raise SystemExit(f"REFUSED: {e}")
    print(json.dumps(stats.summary()), flush=True)


if __name__ == "__main__":
    main()
