import socket
import threading
import time
from pathlib import Path

import numpy as np
import pytest

import wire

XT = Path(__file__).resolve().parents[3]
POLICY = str(XT / "dark" / "submission" / "final.pt")


class FakeBody:
    """Plays the Mac: sends Sensors at 200 Hz to the onboard loop and collects the Targets it returns."""

    def __init__(self, sensor_port, run_id=1):
        self.rx = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.rx.bind(("127.0.0.1", 0))
        self.rx.settimeout(0.01)
        self.sensor_port = sensor_port
        self.run_id = run_id
        self.sent = {}            # seq -> t_send
        self.got = []             # (t_recv, Targets)
        self.sending = True
        self.stop = False

    @property
    def target_port(self):
        return self.rx.getsockname()[1]

    def run(self):
        seq = 0
        nxt = time.monotonic()
        while not self.stop:
            now = time.monotonic()
            if self.sending and now >= nxt:
                seq += 1
                t = time.time()
                self.sent[(self.run_id, seq)] = t
                m = wire.Sensors(self.run_id, seq, t, np.zeros(16), np.zeros(16), np.array([1.0, 0, 0, 0]),
                                 np.zeros(3))
                self.rx.sendto(wire.pack(m), ("127.0.0.1", self.sensor_port))
                nxt += 0.005
            try:
                b = self.rx.recv(2048)
                m = wire.unpack(b)
                if isinstance(m, wire.Targets):
                    self.got.append((time.monotonic(), m))
            except socket.timeout:
                pass


@pytest.fixture
def loop():
    from controller import OnboardController
    from onboard import Onboard, parse_args
    ctrl = OnboardController(POLICY)
    resets = []
    orig = ctrl.reset
    ctrl.reset = lambda: (resets.append(1), orig())[1]
    a = parse_args(["--policy", POLICY, "--listen", "127.0.0.1", "--sensor-port", "0", "--js", "none",
                    "--log", ""])
    ob = Onboard(a, ctrl)
    body = FakeBody(ob.sensor_port)
    ob.target_port = body.target_port            # replies go to the fake body's port
    stop = threading.Event()
    threads = [threading.Thread(target=ob.run, args=(stop,), daemon=True),
               threading.Thread(target=body.run, daemon=True)]
    for t in threads:
        t.start()
    yield ob, body, resets
    stop.set(); body.stop = True
    for t in threads:
        t.join(2)


def test_loopback_rate_and_echo(loop):
    ob, body, _ = loop
    time.sleep(2.2)
    got = [m for t, m in body.got if t > body.got[0][0] + 0.2] if body.got else []
    assert 85 <= len(got) <= 105, len(got)          # ~2 s at 50 Hz
    latest = max(s for (_, s) in body.sent)
    assert all(m.sensor_seq >= 1 for m in got)
    for m in got:
        assert body.sent[(m.run_id, m.sensor_seq)] == pytest.approx(m.t_echo, abs=1e-6)
    assert got[-1].sensor_seq >= latest - 12       # used fresh sensors (within ~3 policy ticks of the newest)


def test_silence_stops_output(loop):
    ob, body, _ = loop
    time.sleep(0.6)
    body.sending = False
    t_stop = time.monotonic()
    time.sleep(0.6)
    late = [t for t, _ in body.got if t > t_stop + 0.15]
    assert late == []


def test_new_run_resets_controller(loop):
    ob, body, resets = loop
    time.sleep(0.5)
    n0 = len(resets)
    body.run_id = 2
    time.sleep(0.5)
    assert len(resets) == n0 + 1
    assert body.got[-1][1].run_id == 2


def test_log_folder_is_created(tmp_path):
    from controller import OnboardController
    from onboard import Onboard, parse_args
    log = tmp_path / "new" / "dir" / "ticks.csv"
    a = parse_args(["--policy", POLICY, "--listen", "127.0.0.1", "--sensor-port", "0", "--js", "none",
                    "--log", str(log), "--duration", "0.1"])
    Onboard(a, OnboardController(POLICY)).run(threading.Event())
    assert log.exists()
    assert log.read_text().startswith("tick,run_id,sensor_seq,")


def test_logs_are_written_in_ram_and_copied_on_exit(tmp_path, monkeypatch, capsys):
    import onboard
    from controller import OnboardController
    shm = tmp_path / "shm"
    shm.mkdir()
    monkeypatch.setattr(onboard, "RAM_DIR", shm)
    log = tmp_path / "sd" / "ticks.csv"
    a = onboard.parse_args(["--policy", POLICY, "--listen", "127.0.0.1", "--sensor-port", "0", "--js", "none",
                            "--log", str(log), "--duration", "0.1"])
    ob = onboard.Onboard(a, OnboardController(POLICY))
    assert not ob.link.enabled and ob.ping_log is None        # no ping process unless --link-ping
    ob.run(threading.Event())
    assert "logging to RAM" in capsys.readouterr().out
    assert log.read_text().startswith("tick,run_id,")
    assert list(shm.iterdir()) == []                            # the RAM copy is gone once it is on disk
    assert not log.with_suffix(".ping.csv").exists()

    off = onboard.RamStagedFile(log, "off")
    assert off.path == log and not off.staged
    already = onboard.RamStagedFile(shm / "x.csv", "auto")      # a --log inside /dev/shm stays where it is
    assert not already.staged


def test_tick_logger_writes_from_its_own_thread(tmp_path, capsys):
    import csv
    from onboard import TickLogger
    path = tmp_path / "new" / "ticks.csv"
    lg = TickLogger(str(path), status_fn=lambda: "[onboard] status", period_s=0.05)
    lg.put((1, 5, 2, 0.02, 1.5, 5.25, False, 50.0, 1500.0, 0, 5.75, 0.4, 0.1))
    lg.put((2, 5, 3, 0.04, 1.5, 25.0, True, None, None, None, -1.0, 0.0, 0.2))
    time.sleep(0.2)
    assert len(path.read_text().splitlines()) == 3      # on disk before close: flushed by the thread
    lg.close()
    rows = list(csv.reader(path.open()))
    assert rows[0] == TickLogger.HEADER
    assert rows[1] == ["1", "5", "2", "0.0200", "1.50", "5.250", "0", "50.0", "1500", "0", "5.750", "0.400", "0.100"]
    assert rows[2][6] == "1" and rows[2][7:11] == ["", "", "", ""]
    assert "[onboard] status" in capsys.readouterr().out
    TickLogger(None).close()                             # --log "": nothing to write, still stops


def _recv_targets(rx, timeout=0.5):
    """Drain v4 Handshake messages; return the next Targets."""
    rx.settimeout(timeout)
    while True:
        m = wire.unpack(rx.recv(2048))
        if isinstance(m, wire.Targets):
            return m


def test_dwell_is_reported_only_when_asked_and_counts_a_late_read():
    import select
    from controller import OnboardController
    from onboard import Onboard, parse_args

    a = parse_args(["--policy", POLICY, "--listen", "127.0.0.1", "--sensor-port", "0", "--js", "none", "--log", ""])
    ob = Onboard(a, OnboardController(POLICY))
    rx = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    rx.bind(("127.0.0.1", 0))
    rx.settimeout(0.5)
    ob.target_port = rx.getsockname()[1]
    try:
        replies = []
        for seq, flags in ((1, wire.FLAG_SIM_CLOCK | wire.FLAG_TICK_REQ | wire.FLAG_WANT_DWELL),
                           (2, wire.FLAG_SIM_CLOCK | wire.FLAG_TICK_REQ)):
            s = wire.Sensors(5, seq, time.perf_counter(), np.zeros(16), np.zeros(16), np.array([1.0, 0, 0, 0]),
                             np.zeros(3), flags=flags)
            rx.sendto(wire.pack(s), ("127.0.0.1", ob.sensor_port))
            select.select([ob.sock], [], [], 0.2)
            time.sleep(0.06)                             # the loop reads it late, as during a stall
            ob.tick()
            replies.append(_recv_targets(rx))
        asked, plain = replies
        assert asked.dwell_ms >= asked.compute_ms
        if ob.rx_stamped:
            assert asked.dwell_ms >= 55.0                # kernel arrival, not the late read
            assert ob.wake_ms[0] >= 55.0                 # ... and the split puts that wait in the socket wake-up
        assert ob.prep_ms[0] < 50.0
        assert plain.dwell_ms == -1.0
        assert ob.dwell_ms == [pytest.approx(asked.dwell_ms, abs=1e-3)]   # the wire carries float32
    finally:
        rx.close()
        ob.sock.close()


def test_radio_mode_ignores_plugged_joystick_and_stick_mode_ignores_radio():
    import types
    from controller import OnboardController
    from onboard import Onboard, parse_args
    a = parse_args(["--policy", POLICY, "--listen", "127.0.0.1", "--sensor-port", "0", "--js", "none", "--log", ""])
    ob = Onboard(a, OnboardController(POLICY))
    try:
        # Attach a fake plugged-in joystick deflected full forward
        ob.pi_live = types.SimpleNamespace(
            JOY={"dev": "/dev/input/js0", "axes": {1: -1.0}},
            map_axes=lambda _a, _ax: [8.0, 0.0, 0.0],
        )
        ob.radio = wire.Radio(run_id=1, seq=1, cmd=np.array([3.5, 0.0, 0.0, 0.0, 0.0, 0.0], np.float32),
                              mode=wire.CMD_MODE_RADIO)
        ob.radio_t = time.monotonic()

        # In CMD_MODE_RADIO, plugged-in stick MUST NOT override scripted radio command
        cmd, _, src = ob.command()
        assert src == "radio"
        np.testing.assert_allclose(cmd, [3.5, 0.0, 0.0])

        # In CMD_MODE_STICK, stick drives; if stick is unplugged, command drops to 0 ('none'), NEVER scripted 3.5 m/s
        ob.radio = wire.Radio(run_id=1, seq=2, cmd=np.array([3.5, 0.0, 0.0, 0.0, 0.0, 0.0], np.float32),
                              mode=wire.CMD_MODE_STICK)
        ob.radio_t = time.monotonic()
        cmd, _, src = ob.command()
        assert src == "stick"
        np.testing.assert_allclose(cmd, [8.0, 0.0, 0.0])

        ob.pi_live.JOY["dev"] = None
        cmd, _, src = ob.command()
        assert src == "none"
        np.testing.assert_allclose(cmd, [0.0, 0.0, 0.0])

        # In CMD_MODE_AUTO, a plugged-in stick sitting untouched at centre does NOT hijack fresh radio;
        # once moved off centre it latches onto the stick for the run.
        ob.pi_live.JOY["dev"] = "/dev/input/js0"
        ob.pi_live.map_axes = lambda _a, _ax: [0.0, 0.0, 0.0]
        ob.radio = wire.Radio(run_id=2, seq=1, cmd=np.array([2.5, 0.0, 0.0, 0.0, 0.0, 0.0], np.float32),
                              mode=wire.CMD_MODE_AUTO)
        ob.radio_t = time.monotonic()
        cmd, _, src = ob.command()
        assert src == "radio"
        np.testing.assert_allclose(cmd, [2.5, 0.0, 0.0])

        ob.pi_live.map_axes = lambda _a, _ax: [4.0, 0.0, 0.0]
        cmd, _, src = ob.command()
        assert src == "stick"
        np.testing.assert_allclose(cmd, [4.0, 0.0, 0.0])

        # Releasing back to centre after latching stays on stick (0.0 m/s), not radio (2.5 m/s)
        ob.pi_live.map_axes = lambda _a, _ax: [0.0, 0.0, 0.0]
        cmd, _, src = ob.command()
        assert src == "stick"
        np.testing.assert_allclose(cmd, [0.0, 0.0, 0.0])
    finally:
        ob.sock.close()


def test_pi_health_reads_sysfs_and_tracks_peaks(tmp_path):
    from onboard import HealthMonitor, read_pi_health

    tz = tmp_path / "class" / "thermal" / "thermal_zone0"
    cpuf = tmp_path / "devices" / "system" / "cpu" / "cpu0" / "cpufreq"
    hwm = tmp_path / "class" / "hwmon" / "hwmon1"
    tz.mkdir(parents=True); cpuf.mkdir(parents=True); hwm.mkdir(parents=True)
    (tz / "temp").write_text("54250\n")
    (cpuf / "scaling_cur_freq").write_text("1800000\n")
    (hwm / "in0_lcrit_alarm").write_text("0\n")

    h = read_pi_health(tmp_path)
    assert h == {"temp_c": pytest.approx(54.25), "freq_mhz": pytest.approx(1800.0), "undervolt": 0}

    mon = HealthMonitor(sysfs_root=tmp_path)
    mon.sample_once()
    (tz / "temp").write_text("71500\n")
    (cpuf / "scaling_cur_freq").write_text("1500000\n")
    (hwm / "in0_lcrit_alarm").write_text("1\n")
    mon.sample_once()
    s = mon.summary()
    assert s["max_temp_c"] == pytest.approx(71.5)
    assert s["min_freq_mhz"] == pytest.approx(1500.0)
    assert s["undervolt_events"] == 1


def test_apply_thread_rt_handles_missing_privileges_cleanly():
    from onboard import apply_thread_rt
    info = apply_thread_rt(cpu=0, rt_priority=10)
    assert "cpu_pinned" in info and "rt_priority_applied" in info and isinstance(info["warnings"], list)


def test_sim_clock_mode_steps_once_per_tick_request_even_when_caller_is_slow():
    from controller import OnboardController
    from onboard import Onboard, parse_args

    a = parse_args(["--policy", POLICY, "--listen", "127.0.0.1", "--sensor-port", "0", "--js", "none", "--log", ""])
    ob = Onboard(a, OnboardController(POLICY))
    rx = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    rx.bind(("127.0.0.1", 0))
    rx.settimeout(0.5)
    ob.target_port = rx.getsockname()[1]
    stop = threading.Event()
    th = threading.Thread(target=ob.run, args=(stop,), daemon=True)
    th.start()
    got = []
    try:
        seq = 0
        # Send 5 sim-clock ticks spaced 70 ms apart in wall time (~0.28x real time), plus non-tick sensor packets
        for k in range(5):
            t_sim = round(k * 0.02, 4)
            # Intermediate sensor packet WITHOUT FLAG_TICK_REQ: must NOT trigger a policy step
            seq += 1
            s_idle = wire.Sensors(9, seq, time.perf_counter(), np.zeros(16), np.zeros(16),
                                  np.array([1.0, 0, 0, 0]), np.zeros(3), t_sim=t_sim, flags=wire.FLAG_SIM_CLOCK)
            rx.sendto(wire.pack(s_idle), ("127.0.0.1", ob.sensor_port))
            time.sleep(0.035)
            # Tick-request packet: MUST trigger exactly one policy step and reply immediately
            seq += 1
            s_tick = wire.Sensors(9, seq, time.perf_counter(), np.zeros(16), np.zeros(16),
                                  np.array([1.0, 0, 0, 0]), np.zeros(3), t_sim=t_sim,
                                  flags=wire.FLAG_SIM_CLOCK | wire.FLAG_TICK_REQ)
            rx.sendto(wire.pack(s_tick), ("127.0.0.1", ob.sensor_port))
            m = _recv_targets(rx)
            assert isinstance(m, wire.Targets)
            got.append(m)
            time.sleep(0.035)
        # Ensure no extra wall-clock packets arrived in the socket (Handshake may trail; drain it)
        rx.settimeout(0.05)
        try:
            while True:
                m = wire.unpack(rx.recv(2048))
                assert isinstance(m, wire.Handshake)
        except socket.timeout:
            pass
    finally:
        stop.set()
        th.join(2)
        rx.close()
        ob.sock.close()

    assert len(got) == 5
    assert [round(m.t_sim_echo, 4) for m in got] == [0.0, 0.02, 0.04, 0.06, 0.08]


def test_rc_loss_outputs_repo_stance_targets_and_handshake_run0_does_not_step_policy():
    import select
    from controller import OnboardController
    from onboard import Onboard, parse_args

    c = OnboardController(POLICY)
    step_calls = []
    orig_step = c.step
    c.step = lambda *args, **kw: (step_calls.append(1), orig_step(*args, **kw))[1]

    a = parse_args(["--policy", POLICY, "--listen", "127.0.0.1", "--sensor-port", "0", "--js", "none", "--log", ""])
    ob = Onboard(a, c)
    rx = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    rx.bind(("127.0.0.1", 0))
    rx.settimeout(0.5)
    ob.target_port = rx.getsockname()[1]
    try:
        # 1. Handshake run_id=0 replies with default stance targets WITHOUT stepping or priming the policy
        hs = wire.Sensors(0, 1, time.perf_counter(), np.ones(16), np.ones(16),
                          np.array([1.0, 0, 0, 0]), np.array([2.0, -1.0, 0.5]),
                          flags=wire.FLAG_SIM_CLOCK | wire.FLAG_TICK_REQ)
        rx.sendto(wire.pack(hs), ("127.0.0.1", ob.sensor_port))
        select.select([ob.sock], [], [], 0.2)
        ob.tick()
        m0 = _recv_targets(rx)
        assert isinstance(m0, wire.Targets) and m0.run_id == 0
        assert len(step_calls) == 0 and not c.primed
        np.testing.assert_allclose(m0.targets, c.default_targets(), atol=1e-6)

        # 2. Active run_id=5 WITH NO RADIO (RC loss -> src == 'none'): outputs repo stance targets (imp.txt line 24)
        s_nolink = wire.Sensors(5, 2, time.perf_counter(), c.default_joint_pos + 0.25, np.full(16, 1.5),
                                np.array([0.98, 0.2, 0.0, 0.0]), np.array([1.5, -1.2, 0.8]))
        rx.sendto(wire.pack(s_nolink), ("127.0.0.1", ob.sensor_port))
        select.select([ob.sock], [], [], 0.2)
        ob.tick()
        m_rc_lost = _recv_targets(rx)
        assert m_rc_lost.src == wire.SRC_NONE
        assert m_rc_lost.act_mode == wire.ACT_DAMP
        np.testing.assert_allclose(m_rc_lost.targets, c.default_targets(), atol=1e-6)
    finally:
        rx.close()
        ob.sock.close()


def test_conservative_pi4_factor_flags_cu_wheel_and_1800mhz_boost():
    from onboard import conservative_pi4_factor

    fac, warns = conservative_pi4_factor("2.15.0+cu132", 1800.0, machine="aarch64")
    assert fac == pytest.approx(1.2 * 1.17, abs=0.01)
    assert len(warns) == 2

    fac_stock, warns_stock = conservative_pi4_factor("2.15.0+cpu", 1500.0, machine="aarch64")
    assert fac_stock == pytest.approx(1.0)
    assert warns_stock == []
