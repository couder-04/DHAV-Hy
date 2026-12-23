#!/usr/bin/env python3
"""The robot's onboard computer, on the Pi: sensors in, 16 motor targets out, on its own 50 Hz clock.

It never waits for anyone. Each tick it takes the NEWEST sensor packet the body (body.py on the Mac) has sent,
reads the command (USB stick on the Pi, else the Mac's virtual radio), runs the policy and sends targets back.
It sees nothing the real robot could not sense.

  python onboard.py --policy ~/xterra/dark/submission/final.pt

Safety, as on a robot: no sensors for 0.1 s -> send nothing (the motors hold their last targets);
no command for 0.5 s -> command 0 0 0.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import platform
import queue
import select
import shutil
import signal
import socket
import statistics
import sys
import threading
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import emulate  # noqa: E402
import realism  # noqa: E402
import wire  # noqa: E402
from hwload import LoadSim, resolve_load_sim  # noqa: E402
from pacing import LinkMonitor  # noqa: E402

SENSOR_TIMEOUT = 0.1
RADIO_TIMEOUT = 0.5
HANDSHAKE_RUN_ID = 0
STOCK_PI4_FREQ_MHZ = 1500.0
CU_WHEEL_SPEEDUP_FACTOR = 1.17


def conservative_pi4_factor(torch_version: str | None = None, freq_mhz: float | None = None,
                            machine: str | None = None) -> tuple[float, list[str]]:
    """Multiplier (>= 1.0) converting measured compute_ms on a boosted/+cu Pi 4 to conservative stock 1500 MHz +cpu."""
    if torch_version is None:
        import torch
        torch_version = torch.__version__
    arch = machine if machine is not None else platform.machine()
    fac = 1.0
    warns: list[str] = []
    if arch == "aarch64" and "+cu" in torch_version:
        fac *= CU_WHEEL_SPEEDUP_FACTOR
        warns.append(f"PyTorch {torch_version} (+cu wheel) is ~17% faster at 1T than stock +cpu; "
                     f"scaling compute estimate by {CU_WHEEL_SPEEDUP_FACTOR:.2f}x")
    if freq_mhz is not None and freq_mhz > STOCK_PI4_FREQ_MHZ + 25.0:
        clk_fac = freq_mhz / STOCK_PI4_FREQ_MHZ
        fac *= clk_fac
        warns.append(f"CPU clock {freq_mhz:.0f} MHz exceeds stock RPi 4B {STOCK_PI4_FREQ_MHZ:.0f} MHz; "
                     f"scaling compute estimate by {clk_fac:.2f}x")
    return fac, warns


def brain_machine() -> str:
    """What the handshake reports as the brain's own hardware, e.g. "Linux/aarch64" on a Pi 4.

    The Mac cannot derive this: lane C's physics runs on someone else's laptop, so comparing the laptops says
    nothing about whether the three boards are alike."""
    return f"{platform.system()}/{platform.machine()}"


def brain_torch_version() -> str:
    try:
        import torch
        return str(torch.__version__)
    except Exception:
        return ""


def read_pi_health(sysfs_root: Path = Path("/sys")) -> dict:
    """Read CPU temperature, frequency, and Pi undervoltage flag from sysfs (safe on non-Pi hosts: returns Nones)."""
    temp_c = freq_mhz = undervolt = None
    tf = sysfs_root / "class" / "thermal" / "thermal_zone0" / "temp"
    if tf.is_file():
        try:
            temp_c = float(tf.read_text().strip()) / 1000.0
        except OSError:
            pass
    cpuf = sysfs_root / "devices" / "system" / "cpu" / "cpu0" / "cpufreq"
    for fn in ("cpuinfo_cur_freq", "scaling_cur_freq"):
        ff = cpuf / fn
        if ff.is_file():
            try:
                freq_mhz = float(ff.read_text().strip()) / 1000.0
                break
            except OSError:
                pass
    hwm = sysfs_root / "class" / "hwmon"
    if hwm.is_dir():
        for af in sorted(hwm.glob("*/in0_lcrit_alarm")):
            try:
                undervolt = int(af.read_text().strip())
                break
            except (OSError, ValueError):
                pass
    return {"temp_c": temp_c, "freq_mhz": freq_mhz, "undervolt": undervolt}


class HealthMonitor:
    """1 Hz background sampler so the 50 Hz tick() never blocks on sysfs."""

    def __init__(self, sysfs_root: Path = Path("/sys")):
        self.sysfs_root = sysfs_root
        self.latest = {"temp_c": None, "freq_mhz": None, "undervolt": None}
        self.max_temp_c: float | None = None
        self.min_freq_mhz: float | None = None
        self.max_freq_mhz: float | None = None
        self.undervolt_events = 0

    def sample_once(self) -> dict:
        h = read_pi_health(self.sysfs_root)
        self.latest = h
        if h["temp_c"] is not None:
            self.max_temp_c = h["temp_c"] if self.max_temp_c is None else max(self.max_temp_c, h["temp_c"])
        if h["freq_mhz"] is not None:
            self.min_freq_mhz = h["freq_mhz"] if self.min_freq_mhz is None else min(self.min_freq_mhz, h["freq_mhz"])
            self.max_freq_mhz = h["freq_mhz"] if self.max_freq_mhz is None else max(self.max_freq_mhz, h["freq_mhz"])
        if h["undervolt"] == 1:
            self.undervolt_events += 1
        return h

    def run(self, stop: threading.Event, period: float = 1.0) -> None:
        while not stop.is_set():
            self.sample_once()
            stop.wait(period)

    def summary(self) -> dict:
        return {"temp_c": self.latest["temp_c"], "max_temp_c": self.max_temp_c,
                "freq_mhz": self.latest["freq_mhz"], "min_freq_mhz": self.min_freq_mhz,
                "max_freq_mhz": self.max_freq_mhz, "undervolt_events": self.undervolt_events}


def apply_thread_rt(cpu: int | None = None, rt_priority: int = 0) -> dict:
    """Apply per-thread CPU affinity and/or SCHED_FIFO priority to the calling thread only."""
    warnings: list[str] = []
    cpu_pinned = None
    rt_applied = None
    tid = threading.get_native_id() if hasattr(threading, "get_native_id") else 0
    if cpu is not None:
        if hasattr(os, "sched_setaffinity"):
            try:
                os.sched_setaffinity(tid, {int(cpu)})
                cpu_pinned = int(cpu)
            except OSError as e:
                warnings.append(f"sched_setaffinity(cpu={cpu}) failed: {e}")
        else:
            warnings.append("sched_setaffinity unavailable on this OS")
    if rt_priority and rt_priority > 0:
        if hasattr(os, "sched_setscheduler") and hasattr(os, "SCHED_FIFO"):
            try:
                os.sched_setscheduler(tid, os.SCHED_FIFO, os.sched_param(int(rt_priority)))
                rt_applied = int(rt_priority)
            except OSError as e:
                warnings.append(f"sched_setscheduler(SCHED_FIFO={rt_priority}) failed: {e}")
        else:
            warnings.append("SCHED_FIFO unavailable on this OS")
    return {"cpu_pinned": cpu_pinned, "rt_priority_applied": rt_applied, "warnings": warnings}


RAM_DIR = Path("/dev/shm")


class RamStagedFile:
    """A log file kept in RAM (/dev/shm) while the robot runs, copied to its real path afterwards.

    A write to the Pi's SD card blocks whenever the kernel is flushing that file (every 5 s by default): tens of
    ms usually, once 2.2 s in the HIL rig. Without a writable /dev/shm (macOS), with log_ram "off", or for a path
    already in it, the file is written in place. A run killed with SIGKILL leaves its log in /dev/shm.
    """

    def __init__(self, path, log_ram: str = "auto"):
        self.final = Path(path).expanduser()
        self.final.parent.mkdir(parents=True, exist_ok=True)
        ram = log_ram == "auto" and RAM_DIR.is_dir() and os.access(RAM_DIR, os.W_OK)
        if ram and RAM_DIR.resolve() not in self.final.resolve().parents:
            self.path = RAM_DIR / f"xterra_{os.getpid()}_{self.final.name}"
        else:
            self.path = self.final

    @property
    def staged(self) -> bool:
        return self.path != self.final

    def commit(self) -> None:
        if not self.staged or not self.path.exists():
            return
        try:
            shutil.copyfile(self.path, self.final)
            self.path.unlink()
        except OSError as e:
            print(f"[onboard] could not copy {self.path} to {self.final} ({e}); the log is still in RAM", flush=True)


class TickLogger:
    """The per-tick CSV and the 1 Hz status line, written from their own thread, so formatting and stdout (often
    a file on the SD card under nohup) stay out of the control loop."""

    HEADER = ["tick", "run_id", "sensor_seq", "t_sim", "sensor_age_ms", "compute_ms", "over_budget",
              "temp_c", "freq_mhz", "undervolt", "pi_dwell_ms", "pi_wake_ms", "pi_prep_ms"]

    def __init__(self, path: str | None, status_fn=None, period_s: float = 1.0):
        self._q: queue.SimpleQueue = queue.SimpleQueue()
        self._status_fn = status_fn
        self._period = float(period_s)
        self._stop = threading.Event()
        self._f = self._w = None
        if path:
            p = Path(path).expanduser()
            p.parent.mkdir(parents=True, exist_ok=True)
            self._f = open(p, "w", newline="")
            self._w = csv.writer(self._f)
            self._w.writerow(self.HEADER)
        self._th = threading.Thread(target=self._run, daemon=True, name="onboard-log")
        self._th.start()

    def put(self, row: tuple) -> None:
        """(tick, run_id, sensor_seq, t_sim, age_ms, compute_ms, over_budget, temp_c, freq_mhz, undervolt, dwell_ms,
        wake_ms, prep_ms)"""
        if self._f is not None:
            self._q.put(row)

    @staticmethod
    def _fmt(r) -> list:
        tick, rid, seq, t_sim, age, cms, over, temp, freq, uv, dwell, wake, prep = r
        return [tick, rid, seq, f"{t_sim:.4f}", f"{age:.2f}", f"{cms:.3f}", int(over),
                f"{temp:.1f}" if temp is not None else "", f"{freq:.0f}" if freq is not None else "",
                "" if uv is None else uv, f"{dwell:.3f}" if dwell >= 0.0 else "", f"{wake:.3f}", f"{prep:.3f}"]

    def _flush_rows(self) -> None:
        if self._f is None:
            return
        while True:
            try:
                row = self._q.get_nowait()
            except queue.Empty:
                break
            self._w.writerow(self._fmt(row))
        self._f.flush()

    def _run(self) -> None:
        while not self._stop.wait(self._period):
            self._flush_rows()
            if self._status_fn is not None:
                print(self._status_fn(), flush=True)
        self._flush_rows()
        if self._f is not None:
            self._f.close()

    def close(self) -> None:
        self._stop.set()
        self._th.join(5.0)


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--policy", required=True, help="TorchScript final.pt (deploy.yaml next to it)")
    ap.add_argument("--deploy", default=None, help="deploy.yaml (default: next to the policy)")
    ap.add_argument("--listen", default="0.0.0.0")
    ap.add_argument("--sensor-port", type=int, default=wire.SENSOR_PORT)
    ap.add_argument("--target-port", type=int, default=wire.TARGET_PORT, help="port the body listens on")
    ap.add_argument("--threads", type=int, default=1, help="torch threads (1 is fastest and required on +cu* Pi wheels)")
    ap.add_argument("--cmd-mode", choices=("auto", "radio", "stick"), default="auto",
                    help="command source: auto follows the Mac's Radio.mode (radio for bench, stick for --stick)")
    ap.add_argument("--clock", choices=("auto", "wall", "sim"), default="auto",
                    help="auto follows Sensors.flags (sim-clock for headless HIL, 50 Hz wall-clock for live driving)")
    ap.add_argument("--cpu", type=int, default=None, help="pin the policy thread to one CPU core (e.g. 3 on Pi 4)")
    ap.add_argument("--rt-priority", type=int, default=0, help="SCHED_FIFO priority (1..99, needs sudo/CAP_SYS_NICE)")
    ap.add_argument("--reset-policy-per-run", action="store_true",
                    help="reset internal TorchScript buffers on new run_id (default off, matching organisers/hardware)")
    realism.add_onboard_arguments(ap)
    ap.add_argument("--log", default="onboard_ticks.csv", help="per-tick CSV ('' = off)")
    ap.add_argument("--log-ram", choices=("auto", "off"), default="auto",
                    help="auto: write the logs in /dev/shm (RAM) while running and copy them to --log on exit, so the "
                         "SD card is never written during a run; off: write --log directly")
    ap.add_argument("--link-ping", action="store_true",
                    help="log a 1 Hz ping to the Mac during the run (default off: no extra process next to the loop)")
    ap.add_argument("--duration", type=float, default=None, help="stop after this many seconds")
    # USB stick on the Pi (same mapping and flags as rpi4/pi_live.py)
    ap.add_argument("--js", default=None, help="joystick device (default: first /dev/input/js*; 'none' = off)")
    ap.add_argument("--vx-axis", type=int, default=1)
    ap.add_argument("--vx-sign", type=float, default=-1.0)
    ap.add_argument("--vy-axis", type=int, default=0)
    ap.add_argument("--vy-sign", type=float, default=-1.0)
    ap.add_argument("--wz-axis", type=int, default=3)
    ap.add_argument("--wz-sign", type=float, default=-1.0)
    ap.add_argument("--vx-throttle", action="store_true")
    ap.add_argument("--rc-map", choices=("split_smooth", "org_0to1", "org_linear"), default="split_smooth",
                    help="stick curve: split_smooth | org_0to1 (imp.txt 0..1->vx_max) | org_linear (raw [-1,1]->[lo,hi])")
    ap.add_argument("--deadzone", type=float, default=0.06)
    emulate.add_cli(ap)
    ap.add_argument("--inject-delay-ms", type=float, default=0.0,
                    help="DEBUG ONLY: sleep this many ms after policy compute on every --every-th tick "
                         "(included in compute_ms/dwell_ms). Never leave on for a scored bench.")
    ap.add_argument("--every", type=int, default=50,
                    help="with --inject-delay-ms: inject on every N-th non-cache tick (default 50)")
    a = ap.parse_args(argv)
    realism.resolve(a)
    return a


class Onboard:
    def __init__(self, a, controller):
        self.a = a
        self.c = controller
        self.dt = controller.policy_dt
        self.sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.sock.bind((a.listen, a.sensor_port))
        self.sock.setblocking(False)
        self.rx_stamped = wire.enable_rx_timestamps(self.sock)
        self.sensor_port = self.sock.getsockname()[1]
        self.target_port = a.target_port
        self.sens, self.sens_t, self.body_ip = None, 0.0, None
        self.sens_rx_wall = 0.0                  # kernel arrival of self.sens (time.time() clock)
        self.sens_read_wall = 0.0                # when Python read it (same clock)
        self.last_cmd, self.last_src = np.zeros(3, np.float32), "none"
        self.radio, self.radio_t = None, 0.0
        self._ns, self._nr = wire.Newest(), wire.Newest()
        self.run_id = None
        self._stick_latched = False
        self._stick_run_id = None
        self._pad_prev = 0  # last Xbox A/B/X/Y bitmask for rising-edge pad_bits
        self.seq = 0
        self.ticks = self.sent = self.overruns = 0
        self._pending_sim_tick = False
        # Idempotent sim-clock ticks: (run_id, sensor_seq) -> Targets. Resends after a Mac pause must not
        # re-run the policy or the observation history drifts vs the real robot.
        self._tick_cache: dict[tuple[int, int], wire.Targets] = {}
        self.cache_hits = 0
        self.compute_ms: list[float] = []
        self.age_ms: list[float] = []
        self.dwell_ms: list[float] = []
        self.wake_ms: list[float] = []
        self.prep_ms: list[float] = []
        self.inject_delay_ms = max(0.0, float(getattr(a, "inject_delay_ms", 0.0) or 0.0))
        self.inject_every = max(1, int(getattr(a, "every", 50) or 50))
        self._inject_ticks = 0
        # None on a board. An EmuBrain replays a card's Pi timing instead of reporting this machine's own.
        self.emu = emulate.from_args(a, policy=a.policy)
        try:
            import gates as _gates
            self.policy_hashes = _gates.hashes(a.policy)
        except Exception:
            self.policy_hashes = {}
        self.health = HealthMonitor()
        self.load = LoadSim(enabled=resolve_load_sim(getattr(a, "load_sim", "off")),
                            buf_kb=getattr(a, "load_sim_kb", 256))
        link_ping = bool(getattr(a, "link_ping", False))
        log_ram = getattr(a, "log_ram", "auto")
        self.ping_log = (RamStagedFile(Path(a.log).expanduser().with_suffix(".ping.csv"), log_ram)
                         if a.log and link_ping else None)
        self.link = LinkMonitor("", csv_path=self.ping_log.path if self.ping_log else None, enabled=link_ping)
        self.pi_live = None
        if a.js != "none":
            self._start_joystick()

    def _start_joystick(self):
        sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "rpi4"))
        import pi_live
        pi_live.DRIVE["lim"] = pi_live.limits_from_deploy(self.a.policy)
        threading.Thread(target=pi_live.joystick_thread, args=(self.a,), daemon=True).start()
        self.pi_live = pi_live

    def _drain(self):
        while True:
            try:
                b, addr, t_rx = wire.recv_stamped(self.sock, self.rx_stamped)
            except (BlockingIOError, InterruptedError):
                return
            m = wire.unpack(b)
            if isinstance(m, wire.Sensors) and self._ns.accept(m):
                self.sens, self.sens_t, self.body_ip = m, time.monotonic(), addr[0]
                self.sens_rx_wall, self.sens_read_wall = t_rx, time.time()
                self.link.set_peer(addr[0])
                if m.flags & wire.FLAG_TICK_REQ:
                    self._pending_sim_tick = True
            elif isinstance(m, wire.Radio) and self._nr.accept(m):
                self.radio, self.radio_t = m, time.monotonic()

    def _load_sim_state(self) -> str:
        """What the handshake reports: whether the onboard-load daemons are actually running on this machine
        (hw / off), not the flag as typed. `auto` is on only on the Pi, and the Mac cannot know which it reached.

        An emulated brain reports the load the *card's* board carried while it was measured: the replayed
        compute time is the time under that load, and running these threads here would only slow the laptop."""
        if self.emu is not None and self.emu.card_load_sim:
            return self.emu.card_load_sim
        load = getattr(self, "load", None)
        if load is not None:
            return "hw" if load.enabled else "off"
        return str(getattr(self.a, "load_sim", "off") or "off")

    def _handshake(self, run_id: int, s) -> wire.Handshake:
        """The identity reply. The brain tail goes on only when the sensor packet asked for it, so an older Mac
        still gets the 66-byte body it matches on."""
        sha = str((getattr(self, "policy_hashes", None) or {}).get("final_pt") or "")
        hs = wire.Handshake(run_id, self.seq, sha, threads=int(getattr(self.a, "threads", 1) or 1),
                            load_sim=self._load_sim_state())
        if s is not None and (s.flags & wire.FLAG_WANT_BRAIN):
            hs.machine = brain_machine()
            hs.python = platform.python_version()
            hs.torch_version = brain_torch_version()
            # An emulated brain says so here, and names the card it replays. Passing for a board would turn a
            # screening run into a readiness verdict without anyone choosing that.
            if self.emu is not None:
                hs.rig, hs.card_sha = "emu", self.emu.card_sha
                hs.machine = self.emu.card_machine or hs.machine
            else:
                hs.rig = "pi"
        return hs

    def _is_sim_clock(self) -> bool:
        clk = getattr(self.a, "clock", "auto")
        if clk == "sim":
            return True
        if clk == "wall":
            return False
        return bool(self.sens is not None and (self.sens.flags & wire.FLAG_SIM_CLOCK))

    def command(self):
        """(cmd_vel[3], cmd_pose[3], source). Respects explicit radio/stick mode so a plugged-in controller
        cannot hijack scripted benchmarks and releasing the stick in stick mode cannot fall back to scripted radio."""
        pose = self.c.nominal_pose
        rad_fresh = (self.radio is not None and time.monotonic() - self.radio_t < RADIO_TIMEOUT
                     and (self.run_id is None or self.radio.run_id == self.run_id))
        forced = getattr(self.a, "cmd_mode", "auto")
        if forced == "radio":
            mode = wire.CMD_MODE_RADIO
        elif forced == "stick":
            mode = wire.CMD_MODE_STICK
        elif rad_fresh and self.radio.mode != wire.CMD_MODE_AUTO:
            mode = self.radio.mode
        else:
            mode = wire.CMD_MODE_AUTO

        stick_ok = self.pi_live is not None and self.pi_live.JOY["dev"] is not None
        active_rid = self.run_id if self.run_id is not None else (self.radio.run_id if self.radio is not None else None)
        if not stick_ok or active_rid != self._stick_run_id:
            self._stick_latched = False
            self._stick_run_id = active_rid
        if mode == wire.CMD_MODE_STICK:
            if stick_ok:
                return np.asarray(self.pi_live.map_axes(self.a, self.pi_live.JOY["axes"]), np.float32), pose, "stick"
            return np.zeros(3, np.float32), pose, "none"
        if mode == wire.CMD_MODE_AUTO and stick_ok:
            stick_cmd = np.asarray(self.pi_live.map_axes(self.a, self.pi_live.JOY["axes"]), np.float32)
            if np.any(np.abs(stick_cmd) > 0.0):
                self._stick_latched = True
            if self._stick_latched or not rad_fresh:
                return stick_cmd, pose, "stick"
        if rad_fresh:
            cmd = self.radio.cmd
            p = cmd[3:6] if self.c.has_pose_cmd and np.any(cmd[3:6]) else pose
            return cmd[:3].astype(np.float32), np.asarray(p, np.float32), "radio"
        return np.zeros(3, np.float32), pose, "none"

    def _pad_edge_bits(self) -> float:
        """Rising edges on Xbox A/B/X/Y (linux js buttons 0..3) as wire.PAD_* bits, else -1 if no stick."""
        if self.pi_live is None or self.pi_live.JOY.get("dev") is None:
            return -1.0
        btns = self.pi_live.JOY.get("buttons") or {}
        cur = 0
        if btns.get(0):
            cur |= wire.PAD_A
        if btns.get(1):
            cur |= wire.PAD_B
        if btns.get(2):
            cur |= wire.PAD_X
        if btns.get(3):
            cur |= wire.PAD_Y
        edges = cur & ~self._pad_prev
        self._pad_prev = cur
        return float(edges) if edges else -1.0

    def _step_current(self, log=None, check_timeout: bool = True) -> float | None:
        now = time.monotonic()
        self.ticks += 1
        s = self.sens
        if s is None or (check_timeout and now - self.sens_t > SENSOR_TIMEOUT):
            return None
        if s.run_id == HANDSHAKE_RUN_ID:
            self.seq += 1
            # Advertise inject settings on a Targets reply first (legacy Mac connectivity probe).
            hs_cmd = np.array([self.inject_delay_ms, float(self.inject_every), 0.0], dtype=np.float32)
            hs_msg = wire.Targets(HANDSHAKE_RUN_ID, self.seq, s.seq, 0.0, s.t_send, self.c.default_targets(),
                                  hs_cmd, wire.SRC_NONE, t_sim_echo=s.t_sim, act_mode=wire.ACT_DAMP)
            self.sock.sendto(wire.pack(hs_msg), (self.body_ip, self.target_port))
            # v4 handshake message (policy sha / threads / load_sim); Mac compares when job.execution is set.
            self.sock.sendto(wire.pack(self._handshake(HANDSHAKE_RUN_ID, s)), (self.body_ip, self.target_port))
            return 0.0
        if s.run_id != self.run_id:
            self.c.reset()                       # fresh run: empty outer history (module state follows reset_policy_state)
            self.run_id = s.run_id
            self._tick_cache.clear()
            self._emit_hs_on_next_tick = True
        if getattr(self, "_emit_hs_on_next_tick", False) and (s.flags & wire.FLAG_TICK_REQ):
            # Emit handshake just before the first Targets of a new run (Mac drains either order).
            self._emit_hs_on_next_tick = False
            self.seq += 1
            self.sock.sendto(wire.pack(self._handshake(s.run_id, s)), (self.body_ip, self.target_port))

        cache_key = (int(s.run_id), int(s.seq))
        if (s.flags & wire.FLAG_TICK_REQ) and cache_key in self._tick_cache:
            cached = self._tick_cache[cache_key]
            # New Targets.seq so Newest accepts the resend; keep original t_echo / timings (no re-infer).
            self.seq += 1
            msg = wire.Targets(cached.run_id, self.seq, cached.sensor_seq, cached.compute_ms, cached.t_echo,
                               cached.targets, cached.cmd, cached.src, t_sim_echo=cached.t_sim_echo,
                               act_mode=cached.act_mode, dwell_ms=cached.dwell_ms,
                               max_temp_c=cached.max_temp_c)
            self.sock.sendto(wire.pack(msg), (self.body_ip, self.target_port))
            self.sent += 1
            self.cache_hits += 1
            return float(msg.compute_ms)
        cmd_vel, cmd_pose, src = self.command()
        # the two parts of the Pi's time that are not the policy: the packet waiting in the socket for this thread,
        # and this loop getting round to it. An emulated brain draws both from its board's I/O card: this
        # machine's socket wake-up is its own, and the robot does not have it.
        if self.emu is not None:
            wake, prep = self.emu.io_ms()
            emu_target = self.emu.target_compute_ms()
        else:
            wake = max(0.0, (self.sens_read_wall - self.sens_rx_wall) * 1e3) if self.rx_stamped else 0.0
            prep = max(0.0, (time.monotonic() - self.sens_t) * 1e3)
            emu_target = None
        t0 = time.perf_counter()
        out = self.c.step(s.q, s.dq, s.quat_wxyz, s.gyro, cmd_vel, cmd_pose)
        # Injected sleep is inside the timed window so compute_ms / dwell_ms include it (HW overrun check).
        if self.inject_delay_ms > 0.0:
            self._inject_ticks += 1
            if self._inject_ticks % self.inject_every == 0:
                time.sleep(self.inject_delay_ms * 1e-3)
        cms = (time.perf_counter() - t0) * 1e3
        emu_dwell = -1.0
        if self.emu is not None:
            # The card's compute replaces this machine's, unless this machine was slower: understating the
            # robot would score the policy against hardware nobody has.
            cms = self.emu.note(cms, emu_target)
            emu_dwell = wake + prep + cms
            if self.emu.mode == "sleep":
                # Spend the board's whole sensor-to-reply time, so the reply the Mac times is backed by real
                # elapsed time and needs no allowance from it.
                spent = (time.monotonic() - self.sens_t) * 1e3
                if emu_dwell > spent:
                    time.sleep((emu_dwell - spent) * 1e-3)
        # Per imp.txt ("On RC loss, the robot goes to the stance position defined in the repo"):
        # when command is absent/lost (src == "none"), send fixed repo stance targets rather than RL balancing.
        if src == "none":
            tgts = self.c.default_targets()
            act_mode = wire.ACT_DAMP
        else:
            tgts = out.targets
            act_mode = wire.ACT_ACTIVE
        self.seq += 1
        dwell = self._dwell_ms(cms) if s.flags & wire.FLAG_WANT_DWELL else -1.0
        if dwell >= 0.0 and emu_dwell >= 0.0:
            # In sleep mode the two agree by construction; in declare mode the card's time is the longer one.
            dwell = max(dwell, emu_dwell)
        hl = self.emu.health() if self.emu is not None else self.health.latest
        mt = hl["temp_c"] if self.emu is not None else self.health.max_temp_c
        max_temp = float(mt) if mt is not None else -1.0
        pad_bits = self._pad_edge_bits()
        msg = wire.Targets(s.run_id, self.seq, s.seq, cms, s.t_send, tgts, cmd_vel,
                           {"stick": wire.SRC_STICK, "radio": wire.SRC_RADIO}.get(src, wire.SRC_NONE),
                           t_sim_echo=s.t_sim, act_mode=act_mode, dwell_ms=dwell, max_temp_c=max_temp,
                           pad_bits=pad_bits)
        if s.flags & wire.FLAG_TICK_REQ:
            self._tick_cache[cache_key] = msg
            # keep the cache small: only the last few tick ids matter for pause-resend
            if len(self._tick_cache) > 8:
                for k in sorted(self._tick_cache)[: len(self._tick_cache) - 8]:
                    self._tick_cache.pop(k, None)
        self.sock.sendto(wire.pack(msg), (self.body_ip, self.target_port))
        self.sent += 1
        self.last_cmd, self.last_src = cmd_vel, src
        age = (now - self.sens_t) * 1e3
        self.compute_ms.append(cms)
        self.age_ms.append(age)
        if dwell >= 0.0:
            self.dwell_ms.append(dwell)
        self.wake_ms.append(wake)
        self.prep_ms.append(prep)
        if log is not None:
            log.put((self.ticks, s.run_id, s.seq, s.t_sim, age, cms, cms > self.dt * 1e3,
                     hl["temp_c"], hl["freq_mhz"], hl["undervolt"], dwell, wake, prep))
        return cms

    def _dwell_ms(self, cms: float) -> float:
        """Kernel arrival of the current sensor packet -> now, in ms.

        Falls back to the time since Python read it when the wall clock looks stepped: that one cannot be
        shorter than the true dwell, nor (in this loop) a second longer."""
        by_read = (time.monotonic() - self.sens_t) * 1e3
        by_kernel = (time.time() - self.sens_rx_wall) * 1e3
        d = by_kernel if by_read - 1.0 <= by_kernel <= by_read + 1000.0 else by_read
        return max(d, cms)

    def tick(self, log=None):
        self._drain()
        self._step_current(log)

    def run(self, stop: threading.Event):
        rt_info = apply_thread_rt(getattr(self.a, "cpu", None), getattr(self.a, "rt_priority", 0))
        for w in rt_info["warnings"]:
            print(f"[onboard] note: {w}", flush=True)
        h_stop = threading.Event()
        self.health.sample_once()
        threading.Thread(target=self.health.run, args=(h_stop,), daemon=True).start()
        self.link.start()
        if self.load.enabled:
            print(f"[onboard] onboard load: {', '.join(f'{k} {v:g} Hz' for k, v in self.load.rates.items())}, "
                  f"{self.load.buf_kb} KiB each (compute_ms includes their cache contention)", flush=True)
        self.load.start()
        tick_log = RamStagedFile(self.a.log, getattr(self.a, "log_ram", "auto")) if self.a.log else None
        if tick_log is not None and tick_log.staged:
            print(f"[onboard] logging to RAM ({tick_log.path}); copied to {tick_log.final} on exit", flush=True)
        log = TickLogger(tick_log.path if tick_log else None, status_fn=self.summary_line)
        t_end = time.monotonic() + self.a.duration if self.a.duration else None
        next_t = time.monotonic()
        try:
            while not stop.is_set() and (t_end is None or time.monotonic() < t_end):
                if self.emu is not None and self.emu.stop_reason:
                    # Stop answering. The Mac's pause budget runs out, the lane reports INTERRUPTED, and the
                    # reason is in this brain's log: no further job on this lane would be worth scoring.
                    print(f"[onboard] STOPPING: {self.emu.stop_reason}", file=sys.stderr, flush=True)
                    break
                self._drain()
                if self._is_sim_clock():
                    if self._pending_sim_tick:
                        self._pending_sim_tick = False
                        cms = self._step_current(log, check_timeout=False)
                        if cms is not None and cms > self.dt * 1e3:
                            self.overruns += 1
                    else:
                        select.select([self.sock], [], [], 0.02)
                    now = time.monotonic()
                    next_t = now
                else:
                    self._step_current(log)
                    next_t += self.dt
                    now = time.monotonic()
                    if now > next_t:                 # overran: start the next tick now, never burst to catch up
                        self.overruns += 1
                        next_t = now
                    else:
                        time.sleep(next_t - now)
        finally:
            h_stop.set()
            self.load.close()
            self.link.close()
            log.close()
            for staged in (tick_log, self.ping_log):
                if staged is not None:
                    staged.commit()

    def summary_line(self) -> str:
        if not self.compute_ms:
            return f"[onboard] waiting for sensors on :{self.sensor_port} (ticks {self.ticks})"
        c = self.compute_ms[-50:]
        cmd, src = self.last_cmd, self.last_src  # command() latches stick state; only the control thread calls it
        hl = self.health.latest
        hw = ""
        if hl["temp_c"] is not None:
            hw += f"  temp {hl['temp_c']:.0f}C"
        if hl["freq_mhz"] is not None:
            hw += f" {hl['freq_mhz']:.0f}MHz"
        if hl["undervolt"] == 1:
            hw += " UNDERVOLT!"
        return (f"[onboard] sent {self.sent}  compute ms med {statistics.median(c):.1f} max {max(c):.1f}  "
                f"over 20ms {sum(x > self.dt * 1e3 for x in self.compute_ms)}  overruns {self.overruns}  "
                f"cmd {np.round(cmd, 2).tolist()} ({src}){hw}")

    def report(self) -> str:
        if not self.compute_ms:
            return "[onboard] no sensor packets received."
        c = np.array(self.compute_ms)
        over = int((c > self.dt * 1e3).sum())
        hs = self.health.summary()
        hw = ""
        if hs["max_temp_c"] is not None:
            hw = (f"\n[onboard] health: max temp {hs['max_temp_c']:.1f} C, min/max freq "
                  f"{hs['min_freq_mhz']}/{hs['max_freq_mhz']} MHz, undervolt alarms {hs['undervolt_events']}")
        fac, f_warns = conservative_pi4_factor(freq_mhz=hs["max_freq_mhz"] or hs["freq_mhz"])
        if getattr(self.a, "cpu", None) is not None or getattr(self.a, "rt_priority", 0):
            f_warns.append("RT priority / CPU pinning was enabled; real evaluation will not isolate cores or grant SCHED_FIFO")
        ls = self.load.summary()
        load_txt = ""
        if ls["enabled"]:
            load_txt = (f"\n[onboard] onboard load: {ls['buf_kb']} KiB x "
                        f"{sum(ls['wakeups'].values())} daemon wake-ups ({ls['wakeups']}), "
                        f"late {sum(ls['late_wakeups'].values())}")
        else:
            f_warns.append("onboard load simulation was off; the real Pi also runs the 200 Hz motor and IMU "
                           "daemons, which contend for its single 1 MB L2 cache (--load-sim hw)")
        fair_txt = ""
        if fac > 1.01 or f_warns:
            c_stock = c * fac
            over_stock = int((c_stock > self.dt * 1e3).sum())
            fair_txt = (f"\n[onboard] stock-Pi4 (1500 MHz +cpu) scaled compute ms: median {np.median(c_stock):.2f}  "
                        f"p99 {np.percentile(c_stock, 99):.2f}  over 20 ms: {over_stock}")
            for fw in f_warns:
                fair_txt += f"\n[onboard] FAIRNESS WARNING: {fw}"
        if self.dwell_ms:
            d = np.array(self.dwell_ms)
            fair_txt += (f"\n[onboard] sensor arrival -> targets sent ms ({'kernel' if self.rx_stamped else 'read'}"
                         f" stamp): median {np.median(d):.2f}  p99 {np.percentile(d, 99):.2f}  max {d.max():.2f}")
        if self.wake_ms:
            st = lambda x: f"{np.median(x):.2f} / {np.percentile(x, 99):.2f} / {np.max(x):.2f}"   # noqa: E731
            tail = ("Every one of these is REPLAYED from the card, not measured here"
                    if self.emu is not None else
                    "Compute is REAL on the robot; wake-up + prep stand in for its sensor read (UDP here, "
                    "CAN there)")
            fair_txt += (f"\n[onboard] Pi time per tick, ms (median / p99 / max): socket wake-up {st(self.wake_ms)}"
                         f"{'' if self.rx_stamped or self.emu is not None else ' (no kernel stamps: counted in prep)'}"
                         f", loop prep {st(self.prep_ms)}, policy compute {st(c)}. {tail}")
        inj = ""
        if self.inject_delay_ms > 0.0:
            inj = (f"\n[onboard] INJECT DELAY was ON: {self.inject_delay_ms:g} ms every {self.inject_every} ticks "
                   f"— not a scored result")
        if self.emu is not None:
            inj += "\n" + "\n".join(self.emu.report_lines())
        return (f"[onboard] ticks {self.ticks}, targets sent {self.sent}\n"
                f"[onboard] policy compute ms: median {np.median(c):.2f}  p99 {np.percentile(c, 99):.2f}  "
                f"max {c.max():.2f}   over the {self.dt * 1e3:.0f} ms budget: {over} ({100 * over / len(c):.1f} %)\n"
                f"[onboard] loop overruns: {self.overruns}   sensor age at use ms: median "
                f"{np.median(self.age_ms):.1f}{hw}{load_txt}{fair_txt}{inj}")

    def write_sidecar(self, hashes: dict) -> Path | None:
        """`<log stem>_run.json` next to the tick CSV: the facts a reader of that CSV cannot recover from it.

        `hil.py card compute --from-ticks` needs to know which policy ran, and whether the board's other
        daemons were running while it did. Taking either on trust would let a card be mislabelled."""
        log = str(getattr(self.a, "log", "") or "")
        if not log:
            return None
        ls = self.load.summary()
        out = {
            "policy": str(self.a.policy),
            "policy_sha256": str(hashes.get("final_pt") or ""),
            "deploy_sha": str(hashes.get("deploy_yaml") or ""),
            "threads": int(getattr(self.a, "threads", 1) or 1),
            "load_sim": "hw" if ls["enabled"] else "off",
            "load_sim_kb": int(ls.get("buf_kb") or 0),
            "machine": brain_machine(),
            "python": platform.python_version(),
            "torch": brain_torch_version(),
            "rig": "emu" if self.emu is not None else "pi",
            "ticks": int(self.ticks),
            "targets_sent": int(self.sent),
            "inject_delay_ms": float(getattr(self.a, "inject_delay_ms", 0.0) or 0.0),
            "emu": self.emu.summary() if self.emu is not None else None,
            "created_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        }
        p = Path(log).expanduser()
        p = p.with_name(f"{p.stem}_run.json")
        try:
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(json.dumps(out, indent=2, default=str) + "\n")
        except OSError as e:
            print(f"[onboard] could not write {p} ({e})", flush=True)
            return None
        print(f"[onboard] run record: {p}", flush=True)
        return p


def main(argv=None):
    a = parse_args(argv)
    from controller import OnboardController
    import gates
    import yaml
    try:
        import runtime as RT
        if RT.xterra_live_active():
            print(
                "WARNING: xterra-live is running on this Pi; it adds Pi load the robot will not have (RIG). "
                "Stop it before scoring: sudo systemctl stop xterra-live",
                flush=True,
            )
    except Exception:  # noqa: BLE001
        pass
    c = OnboardController(a.policy, a.deploy, threads=a.threads, reset_policy_state=a.reset_policy_per_run,
                          history_init=a.history_init)
    yml = Path(a.deploy).expanduser() if a.deploy else Path(a.policy).expanduser().with_name("deploy.yaml")
    cfg = yaml.safe_load(yml.read_text()) if yml.is_file() else {}
    gate = gates.refuse_or_warn(a.policy, cfg)
    for w in gate["warnings"]:
        print(f"[onboard] WARNING: {w}", flush=True)
    if gate["errors"]:
        raise SystemExit("[onboard] REFUSING to start: " + "; ".join(gate["errors"]))
    if float(getattr(a, "inject_delay_ms", 0.0) or 0.0) > 0.0:
        print("\n" + "!" * 72, flush=True)
        print(f"[onboard] *** INJECT DELAY ON: {a.inject_delay_ms:g} ms every {a.every} ticks ***", flush=True)
        print("[onboard] *** DEBUG ONLY — scored benches will REFUSE while this is running ***", flush=True)
        print("!" * 72 + "\n", flush=True)
    ob = Onboard(a, c)
    if ob.emu is not None:
        print("\n" + "!" * 72, flush=True)
        for line in ob.emu.report_lines():
            print(line, flush=True)
        print("!" * 72 + "\n", flush=True)
    h = gate["hashes"]
    print(f"[onboard] {Path(a.policy).name}: {c.num_one_step_obs} x {c.num_obs_history // c.num_one_step_obs} obs, "
          f"{1 / c.policy_dt:.0f} Hz, pose command {'yes' if c.has_pose_cmd else 'no'}; listening on "
          f"{a.listen}:{ob.sensor_port}", flush=True)
    print(f"[onboard] hashes final.pt={h['final_pt'][:16]}… deploy.yaml={h['deploy_yaml'][:16]}…", flush=True)
    try:
        import torch
        print(f"[onboard] python {sys.version.split()[0]}  torch {torch.__version__}", flush=True)
    except Exception:  # noqa: BLE001
        print(f"[onboard] python {sys.version.split()[0]}  torch ?", flush=True)
    stop = threading.Event()
    signal.signal(signal.SIGTERM, lambda *_: stop.set())
    try:
        ob.run(stop)
    except KeyboardInterrupt:
        pass
    print(ob.report(), flush=True)
    ob.write_sidecar(h)


if __name__ == "__main__":
    main()
