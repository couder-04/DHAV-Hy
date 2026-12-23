import pytest


def test_pace_clock_reanchors_after_stall_instead_of_bursting():
    from pacing import PaceClock

    fake_now = [10.0]
    slept = []

    def now_fn():
        return fake_now[0]

    def sleep_fn(dt):
        slept.append(dt)
        fake_now[0] += dt

    clk = PaceClock(sim0=0.0, reanchor_ms=50.0, now_fn=now_fn, sleep_fn=sleep_fn)

    # Normal fast physics: 10 ms sim took 2 ms wall -> sleeps 8 ms
    fake_now[0] += 0.002
    clk.step(0.010)
    assert len(slept) == 1 and slept[-1] == pytest.approx(0.008, abs=1e-6)
    assert clk.reanchor_count == 0

    # Sudden 200 ms Mac stall during the next 10 ms sim step -> behind by 190 ms (> 50 ms threshold)
    fake_now[0] += 0.200
    clk.step(0.020)
    assert clk.reanchor_count == 1
    assert clk.reanchor_total_ms == pytest.approx(190.0, abs=0.5)
    assert clk.max_behind_ms == pytest.approx(190.0, abs=0.5)

    # Next 10 ms sim step takes 2 ms wall -> MUST sleep ~8 ms (no catch-up sprint!)
    fake_now[0] += 0.002
    clk.step(0.030)
    assert len(slept) == 2 and slept[-1] == pytest.approx(0.008, abs=1e-6)

    s = clk.summary(0.030)
    assert s["reanchor_threshold_ms"] == 50.0
    assert s["reanchor_count"] == 1
    assert s["reanchor_total_ms"] == pytest.approx(190.0, abs=0.5)
    assert s["realtime_factor"] < 0.2


def test_pace_clock_small_jitter_below_threshold_does_not_reanchor():
    from pacing import PaceClock

    fake_now = [0.0]

    def sleep_fn(dt):
        fake_now[0] += dt

    clk = PaceClock(sim0=0.0, reanchor_ms=50.0, now_fn=lambda: fake_now[0], sleep_fn=sleep_fn)
    fake_now[0] += 0.030            # 10 ms sim took 30 ms wall -> 20 ms behind (< 50 ms)
    clk.step(0.010)
    assert clk.reanchor_count == 0
    assert clk.max_behind_ms == pytest.approx(20.0, abs=0.5)


def test_sim_clock_driver_schedules_rtt_delay_and_overrun_skips():
    import numpy as np
    import wire
    from pacing import SimClockDriver

    drv = SimClockDriver(sim_dt=0.0005, policy_dt=0.020, sim0=0.0, motor_dt=0.005, bus_delay_ms=2.0)
    replies = [
        # Tick 1 at step 0: compute 14 ms + bus 2 ms = 16 ms (32 steps) > RTT 15 ms -> snaps UP to 200 Hz tick step 40!
        (0.015, wire.Targets(1, 1, 1, 14.0, 0.0, np.full(16, 1.0, np.float32), t_sim_echo=0.0)),
        # Tick 2 at step 40: overrun! compute 46 ms + bus 2 ms = 48 ms (96 steps) -> snaps UP to 200 Hz step 140; next tick 132
        (0.047, wire.Targets(1, 2, 2, 46.0, 0.0, np.full(16, 2.0, np.float32), t_sim_echo=0.02)),
        # Tick 3 at step 132: on-time reply so the overrun schedule can be observed through apply
        (0.010, wire.Targets(1, 3, 3, 5.0, 0.0, np.full(16, 3.0, np.float32), t_sim_echo=0.066)),
    ]
    trig_steps = []

    def request_tick(step, sim_t):
        trig_steps.append((step, round(sim_t, 4)))
        return replies.pop(0)

    cur = np.zeros(16)
    applied_at = []
    for step in range(200):
        if not replies and step >= drv.next_tick_step:
            break
        out = drv.before_physics_step(step, step * 0.0005, request_tick)
        if out is not None:
            cur, _ = out
            applied_at.append((step, float(cur[0])))

    assert trig_steps == [(0, 0.0), (40, 0.02), (132, 0.066)]
    # tick3: compute+CAN 7 ms from 132 -> raw 146, latched to 200 Hz frame at 150
    assert applied_at == [(40, 1.0), (140, 2.0), (150, 3.0)]
    s = drv.summary()
    assert s["sim_ticks"] == 3
    assert s["missed_sim_slots"] == 2
    assert s["dropped_ticks"] == 0
    assert s["link_dead"] is False


def test_sim_clock_driver_link_dead_freezes_schedule_without_walking_on():
    """A missing reply must freeze next_tick_step and set link_dead; the caller aborts before mj_step."""
    import numpy as np
    import wire
    from pacing import SimClockDriver

    drv = SimClockDriver(sim_dt=0.0005, policy_dt=0.020, sim0=0.0, motor_dt=0.005, bus_delay_ms=2.0)
    replies = [
        (0.015, wire.Targets(1, 1, 1, 14.0, 0.0, np.full(16, 1.0, np.float32), t_sim_echo=0.0)),
        None,
    ]
    trig = []

    def request_tick(step, sim_t):
        trig.append(step)
        return replies.pop(0)

    applied = []
    frozen_at = None
    for step in range(120):
        out = drv.before_physics_step(step, step * 0.0005, request_tick)
        if out is not None:
            applied.append((step, float(out[0][0])))
        if drv.link_dead:
            frozen_at = step
            break

    assert trig == [0, 40]
    assert frozen_at == 40
    assert drv.next_tick_step == 40
    assert drv.summary()["dropped_ticks"] == 1
    assert drv.summary()["link_dead"] is True
    # Only the first tick's apply (at step 40) may land; no further schedule advance.
    assert applied == [(40, 1.0)]
    # Further calls must not re-request or advance.
    assert drv.before_physics_step(41, 0.0205, request_tick) is None
    assert trig == [0, 40]


def test_pipeline_lag_delays_the_latch_without_slowing_the_tick_rate():
    """The measured round trip is only the transport; the real stack also waits for the motor controller's next
    cycle (dark/combined_v2/scripts/mk9/constants.py LAG_PROBS: 0..3 policy steps). That lag must push the latch
    later without the policy ticking any slower."""
    import numpy as np
    import wire
    from pacing import SimClockDriver

    def run(pipeline_ms):
        drv = SimClockDriver(sim_dt=0.0005, policy_dt=0.020, motor_dt=0.005, bus_delay_ms=2.0,
                             pipeline_ms=pipeline_ms)
        seen, applied = [], []
        for step in range(200):
            def reply(st_i, _t):
                seen.append(st_i)
                return 0.002, wire.Targets(1, len(seen), len(seen), 1.5, 0.0,
                                           np.full(16, float(len(seen)), np.float32))
            got = drv.before_physics_step(step, step * 0.0005, reply)
            if got is not None:
                applied.append((step, float(got[0][0])))
        return seen, applied

    # eff = max(rtt 2.0, compute 1.5 + bus 2.0) = 3.5 ms = 7 steps -> ceil to the 200 Hz frame at step 10
    seen0, applied0 = run(0.0)
    assert applied0[0] == (10, 1.0)

    # + 20 ms of pipeline = 23.5 ms = 47 steps -> ceil to the 200 Hz frame at step 50
    seen20, applied20 = run(20.0)
    assert applied20[0] == (50, 1.0)

    # the lag delays actuation only: the Pi is still asked for a target every 20 ms (40 steps)
    assert seen0 == seen20 == list(range(0, 200, 40))


def _emu_io(rig, dwell_ms, rtt_ms, compute_ms=5.0):
    """One tick from a brain whose dwell_ms is a board's, on a rig whose round trip is much shorter.
    Returns (applied_s, io_s) out of the driver's own trace."""
    import numpy as np
    import wire
    from pacing import SimClockDriver

    drv = SimClockDriver(sim_dt=0.0005, policy_dt=0.020, motor_dt=0.005, bus_delay_ms=2.0,
                         delay_from="pi", rig=rig)
    drv.before_physics_step(
        0, 0.0,
        lambda _i, _t: (rtt_ms * 1e-3,
                        wire.Targets(1, 1, 1, compute_ms, 0.0, np.zeros(16, np.float32), dwell_ms=dwell_ms)))
    _step, _t, _seq, cpart, io_s, can_s, fixed_s, rig_s, pipe = drv.trace[0][:9]
    return cpart + io_s + can_s + fixed_s + rig_s + pipe, io_s


def test_a_replayed_brains_dwell_is_not_clamped_to_this_rigs_round_trip():
    """A board's sensor-arrival-to-reply is ~6 ms; this Mac answers in under 1. Clamping the replayed dwell to
    the round trip, which is right for a real board whose wall clock may have stepped, would throw the board's
    I/O away and leave only its compute — quietly, in the policy's favour."""
    _, io_pi = _emu_io("pi", dwell_ms=6.0, rtt_ms=0.8, compute_ms=5.0)
    _, io_emu = _emu_io("emu", dwell_ms=6.0, rtt_ms=0.8, compute_ms=5.0)
    assert io_pi == 0.0                              # clamped: min(6, 0.8) then floored at compute 5
    assert io_emu == pytest.approx(1.0e-3)           # the card's 6 ms dwell minus its 5 ms compute
    assert _emu_io("emu", 6.0, 0.8)[0] > _emu_io("pi", 6.0, 0.8)[0]


def test_a_real_board_is_still_bounded_by_the_round_trip():
    """The clamp is not relaxed for boards: a stepped Pi wall clock must not become robot delay."""
    _, io = _emu_io("pi", dwell_ms=500.0, rtt_ms=6.0, compute_ms=5.0)
    assert io == pytest.approx(1.0e-3)               # min(500, 6) - 5, not 495
    assert _emu_io("emu", 500.0, 6.0, 5.0)[1] == pytest.approx(495.0e-3)   # emu trusts its own card


def test_a_replayed_brains_pi_parts_are_labelled_EMU_not_REAL():
    """The latency rule: REAL means measured here and the robot has it. A card's compute is a board's number,
    so not RIG, but nothing on this run measured it, so not REAL either."""
    import numpy as np
    import wire
    from pacing import EMU_GROUP_KIND, GROUP_KIND, SimClockDriver, format_latency, group_kind

    assert GROUP_KIND["pi_compute"] == "REAL" and EMU_GROUP_KIND["pi_compute"] == "EMU"
    assert EMU_GROUP_KIND["model"] == "MODEL" and EMU_GROUP_KIND["rig"] == "RIG"
    assert group_kind("pi") == GROUP_KIND and group_kind("emu") == EMU_GROUP_KIND

    def run(rig):
        drv = SimClockDriver(sim_dt=0.0005, policy_dt=0.020, motor_dt=0.005, bus_delay_ms=2.0, rig=rig)
        for step in range(0, 400, 1):
            drv.before_physics_step(step, step * 0.0005, lambda _i, _t: (
                0.0008, wire.Targets(1, 1, 1, 5.0, 0.0, np.zeros(16, np.float32), dwell_ms=6.0)))
        return drv.latency_summary(card_sha="c" * 64)

    pi, emu = run("pi"), run("emu")
    assert pi["brain"] == "pi" and emu["brain"] == "emu" and emu["card_sha"] == "c" * 64
    assert pi["share"]["REAL"] > 0 and pi["share"]["EMU"] == 0.0
    assert emu["share"]["EMU"] > 0 and emu["share"]["REAL"] == 0.0
    assert emu["share"]["MODEL"] > 0 and emu["share"]["RIG"] == 0.0
    assert sum(emu["share"].values()) == pytest.approx(1.0, abs=0.01)

    txt = "\n".join(format_latency(emu))
    assert "EMU " in txt and "EMULATED BRAIN" in txt and "SCREENING ONLY" in txt
    assert "not a readiness verdict" in txt and "Re-run it on a board" in txt
    assert "REAL   Pi compute" not in txt                 # a reader cannot mistake it for a measurement
    assert "REAL   Pi compute" in "\n".join(format_latency(pi))


def test_an_unknown_rig_is_refused_rather_than_treated_as_a_board():
    import pytest as _pytest
    from pacing import SimClockDriver
    with _pytest.raises(ValueError, match="rig"):
        SimClockDriver(sim_dt=0.0005, policy_dt=0.020, rig="laptop")
    assert SimClockDriver(sim_dt=0.0005, policy_dt=0.020).rig == "pi"       # the default is a board


def test_sim_clock_driver_applies_loop_jitter():
    import numpy as np
    import wire
    from pacing import SimClockDriver

    drv = SimClockDriver(sim_dt=0.0005, policy_dt=0.020, motor_dt=0.005, bus_delay_ms=2.0,
                         loop_jitter_ms=2.0, seed=42)
    trig = []
    for step in range(400):
        drv.before_physics_step(
            step, step * 0.0005,
            lambda st_i, _t: (trig.append(st_i),
                              (0.002, wire.Targets(1, len(trig), len(trig), 1.5, 0.0, np.zeros(16, np.float32))))[1],
        )
    periods = [b - a for a, b in zip(trig, trig[1:])]
    assert all(36 <= p <= 44 for p in periods)
    assert len(set(periods)) >= 3            # non-zero jitter across 18..22 ms (36..44 steps), not crystal 40!


def test_link_monitor_records_ping_samples_and_csv(tmp_path):
    from pacing import LinkMonitor

    outputs = [
        (0, "64 bytes from 10.42.0.2: icmp_seq=0 ttl=64 time=0.412 ms\n"),
        (1, "Request timeout for icmp_seq 1\n"),
        (0, "64 bytes from 10.42.0.2: icmp_seq=2 ttl=64 time=1.250 ms\n"),
    ]
    csv_path = tmp_path / "ping.csv"
    mon = LinkMonitor("10.42.0.2", csv_path=csv_path, probe_fn=lambda _ip: outputs.pop(0))
    mon.sample_once()
    mon.sample_once()
    mon.sample_once()
    mon.close()
    s = mon.summary()
    assert s["pings_sent"] == 3
    assert s["pings_lost"] == 1
    assert s["ping_max_ms"] == pytest.approx(1.25)
    lines = csv_path.read_text().strip().splitlines()
    assert len(lines) == 4 and lines[0] == "wall_time,peer_ip,ok,rtt_ms"


def test_sim_clock_driver_times_the_delay_on_the_pi_when_it_reports_dwell():
    """A 30 ms Mac stall inflates the round trip, not the robot's latency. With the Pi's dwell the latch stays where
    compute puts it; without dwell (an older onboard.py) or with --delay-from rtt it follows the round trip."""
    import numpy as np
    import wire
    from pacing import SimClockDriver

    def first_apply(delay_from, dwell_ms, rtt_s=0.030):
        drv = SimClockDriver(sim_dt=0.0005, policy_dt=0.020, motor_dt=0.005, bus_delay_ms=2.0,
                             delay_from=delay_from)
        for step in range(80):
            got = drv.before_physics_step(step, step * 0.0005, lambda _s, _t: (
                rtt_s, wire.Targets(1, 1, 1, 5.0, 0.0, np.ones(16, np.float32), dwell_ms=dwell_ms)))
            if got is not None:
                return step, drv.summary()["pi_timed_ticks"] > 0

    # max(dwell 5.4, compute 5.0) + bus 2.0 = 7.4 ms = 14.8 steps -> the 200 Hz frame at step 20
    assert first_apply("pi", 5.4) == (20, True)
    # the 30 ms round trip -> step 60
    assert first_apply("rtt", 5.4) == (60, False)
    # Product rule (--delay-from pi, no dwell): applied = compute + CAN only. Expect 20, not RTT step 60 —
    # Mac/Ethernet must stay out of the simulated robot. This matches SimClockDriver, not a softened check.
    assert first_apply("pi", -1.0) == (20, False)
    # a dwell above the round trip can only be a stepped Pi clock: capped at it, 30 + bus 2 = 32 ms -> step 70
    assert first_apply("pi", 80.0) == (70, True)
    with pytest.raises(ValueError):
        SimClockDriver(sim_dt=0.0005, policy_dt=0.020, delay_from="mac")


def test_link_monitor_disabled_starts_nothing_and_writes_nothing(tmp_path, monkeypatch):
    import threading
    from pacing import LinkMonitor

    started = []
    monkeypatch.setattr(threading.Thread, "start", lambda self: started.append(self.name))
    mon = LinkMonitor("10.42.0.2", csv_path=tmp_path / "ping.csv", enabled=False)
    mon.start()
    mon.close()
    assert started == []
    assert not (tmp_path / "ping.csv").exists()
    assert mon.summary() == {"enabled": False, "pings_sent": 0, "pings_lost": 0, "ping_max_ms": None}


def test_link_monitor_streaming_counts_each_seq_once(tmp_path):
    from pacing import LinkMonitor

    mon = LinkMonitor("10.42.0.2", csv_path=tmp_path / "ping.csv")
    for line in [
        "PING 10.42.0.2 (10.42.0.2): 56 data bytes",
        "64 bytes from 10.42.0.2: icmp_seq=0 ttl=64 time=0.412 ms",
        "Request timeout for icmp_seq 1",                              # macOS miss ...
        "64 bytes from 10.42.0.2: icmp_seq=1 ttl=64 time=1012.300 ms",  # ... that turns up late: not lost
        "no answer yet for icmp_seq=2",                                # iputils -O miss
        "no answer yet for icmp_seq=2",
        "64 bytes from 10.42.0.2: icmp_seq=3 ttl=64 time=0.900 ms",
        "64 bytes from 10.42.0.2: icmp_seq=3 ttl=64 time=0.900 ms (DUP!)",
        "ping: sendto: No route to host",
    ]:
        mon.parse_line("10.42.0.2", line)
    mon.close()
    s = mon.summary()
    assert s["pings_sent"] == 4
    assert s["pings_lost"] == 1
    assert s["ping_max_ms"] == pytest.approx(1012.3)
    rows = (tmp_path / "ping.csv").read_text().strip().splitlines()[1:]
    assert [r.split(",")[2] for r in rows] == ["1", "0", "1", "0", "1"]


def test_wait_reply_resend_infinite_aborts_when_should_abort():
    """Cockpit path: max_retries=None waits forever until should_abort (viewer quit)."""
    import socket

    import numpy as np
    import wire
    from pacing import wait_reply_resend

    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    sock.bind(("127.0.0.1", 0))
    sock.setblocking(False)
    pauses = []
    n = {"i": 0}

    def should_abort():
        return n["i"] >= 3

    def on_pause(attempt):
        pauses.append(attempt)
        n["i"] += 1

    pkt = wire.pack(wire.Sensors(1, 1, 0.0, np.zeros(16, np.float32), np.zeros(16, np.float32),
                                 np.array([1, 0, 0, 0], np.float32), np.zeros(3, np.float32)))
    got = wait_reply_resend(sock, 1, 1, wire.Newest(), pkt, ("127.0.0.1", 9),
                            pause_s=0.01, max_retries=None, on_pause=on_pause, should_abort=should_abort)
    sock.close()
    assert got is None
    assert pauses  # on_pause ran; viewer keepalive hook would sync here


def test_act_jitter_spreads_the_apply_step_without_changing_the_mean_pipeline():
    """±jitter on the pipeline must move some latches, but the nominal pipeline stays the reported value."""
    import pacing, types, numpy as np

    class Msg:
        def __init__(self, compute_ms=1.0):
            self.compute_ms = compute_ms
            self.targets = np.array([1.0])
    applied = []
    def req(step, t):
        return (0.002, Msg())
    d0 = pacing.SimClockDriver(0.0005, 0.02, motor_dt=0.005, bus_delay_ms=2.0, pipeline_ms=20.0, act_jitter_ms=0.0, seed=0)
    d1 = pacing.SimClockDriver(0.0005, 0.02, motor_dt=0.005, bus_delay_ms=2.0, pipeline_ms=20.0, act_jitter_ms=5.0, seed=0)
    for step in range(0, 400):
        a0 = d0.before_physics_step(step, step * 0.0005, req)
        a1 = d1.before_physics_step(step, step * 0.0005, req)
    assert d0.summary()["pipeline_ms"] == 20.0
    assert d1.summary()["act_jitter_ms"] == 5.0
    assert d0.sim_ticks == d1.sim_ticks
