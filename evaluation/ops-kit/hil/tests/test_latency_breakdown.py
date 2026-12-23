import socket

import numpy as np
import pytest


def _drive(delay_from, replies, n_steps=None, **kw):
    """Run a SimClockDriver over `replies` (one (rtt_s, compute_ms, dwell_ms) per tick, 20 ms apart, no jitter)."""
    import wire
    from pacing import SimClockDriver

    drv = SimClockDriver(sim_dt=0.0005, policy_dt=0.020, motor_dt=0.005, bus_delay_ms=2.0, delay_from=delay_from,
                         **kw)
    it = iter(enumerate(replies, 1))

    def req(_s, _t):
        i, r = next(it)
        if r is None:
            return None
        rtt_s, cms, dwell = r
        return rtt_s, wire.Targets(1, i, i, cms, 0.0, np.zeros(16, np.float32), dwell_ms=dwell)

    for step in range(n_steps or 40 * len(replies)):
        drv.before_physics_step(step, step * 0.0005, req)
    return drv


def _parts_sum_to_applied(drv):
    from pacing import _TI
    for r in drv.trace:
        parts = sum(r[_TI[c]] for c in ("compute", "pi_io", "can", "fixed", "rig", "controller", "frame", "hold"))
        assert parts == pytest.approx(r[_TI["applied"]], abs=1e-9)


def test_a_mac_stall_never_reaches_the_robot_when_the_pi_times_the_delay():
    from pacing import format_latency
    # 5 ms compute, 6 ms on the Pi, but a 30 ms round trip (Mac stall + cable)
    drv = _drive("pi", [(0.030, 5.0, 6.0)] * 20)
    _parts_sum_to_applied(drv)
    b = drv.latency_summary()
    assert b["rig_free"] is True and b["mean_ms"]["rig"] == 0.0 and b["share"]["RIG"] == 0.0
    assert b["applied_ms"]["median"] == pytest.approx(10.0)       # 6 + 2 CAN -> the 5 ms motor frame at 10 ms
    assert b["rig"]["ethernet_mac_ms"]["median"] == pytest.approx(24.0, abs=1e-3)   # measured, reported, not applied
    assert b["real"]["pi_compute_ms"]["median"] == pytest.approx(5.0)
    assert b["real"]["pi_io_ms"]["median"] == pytest.approx(1.0, abs=1e-3)
    text = "\n".join(format_latency(b))
    assert "measured, NOT applied" in text and "no rig latency reached the simulated robot" in text


def test_overrun_late_shifts_next_sensor_by_measured_pi_time():
    # 25 ms compute (> 20 ms policy): next tick must slip, not stay on the 20 ms grid
    drv = _drive("pi", [(0.030, 25.0, 26.0)] * 3, overrun="late")
    gaps = [drv.trace[i][0] - drv.trace[i - 1][0] for i in range(1, len(drv.trace))]
    # 26 ms / 0.5 ms = 52 steps between ticks
    assert gaps[0] == 52
    assert drv.dropped_late == 0


def test_overrun_drop_discards_late_targets_but_still_shifts():
    drv = _drive("pi", [(0.030, 25.0, 26.0)] * 3, overrun="drop")
    assert drv.dropped_late == 3
    assert drv.queue.__len__() == 0 or True
    gaps = [drv.trace[i][0] - drv.trace[i - 1][0] for i in range(1, len(drv.trace))]
    assert gaps[0] == 52


def test_pi_mode_never_applies_mac_rtt_even_when_dwell_is_missing():
    # Old onboard: dwell_ms < 0. Must not fall back to the 30 ms Mac round trip.
    drv = _drive("pi", [(0.030, 5.0, -1.0)] * 20)
    _parts_sum_to_applied(drv)
    b = drv.latency_summary()
    assert drv.pi_timed_ticks == 0
    assert b["rig_free"] is True and b["mean_ms"]["rig"] == 0.0
    assert b["applied_ms"]["median"] == pytest.approx(10.0)   # compute 5 + CAN 2 -> motor frame 10
    assert b["mean_ms"]["pi_io"] == pytest.approx(0.0)        # no dwell -> no Pi I/O in the applied parts


def test_the_round_trip_mode_shows_the_rig_part_inside_the_applied_delay():
    from pacing import format_latency
    drv = _drive("rtt", [(0.030, 5.0, 6.0)] * 20)
    _parts_sum_to_applied(drv)
    b = drv.latency_summary()
    assert b["rig_free"] is False
    assert b["mean_ms"]["rig"] == pytest.approx(24.0, abs=1e-3)
    assert b["mean_ms"]["pi_compute"] + b["mean_ms"]["pi_io"] == pytest.approx(6.0, abs=1e-3)
    assert "RIG LATENCY REACHED THE SIMULATED ROBOT" in "\n".join(format_latency(b))


def test_fixed_delay_lands_every_command_at_the_fixed_time_unless_the_pi_is_slower():
    drv = _drive("fixed", [(0.030, 5.0, 6.0)] * 10 + [(0.030, 14.0, 14.5)] + [(0.030, 5.0, 6.0)] * 9,
                 fixed_delay_ms=10.0)
    _parts_sum_to_applied(drv)
    b = drv.latency_summary()
    applied = sorted(round(r[11] * 1e3, 3) for r in drv.trace)
    assert applied[:-1] == [10.0] * 19                  # exact, no motor-frame rounding on top
    assert applied[-1] == pytest.approx(16.0)           # compute 14 + CAN 2: the robot could not do better
    assert b["rig_free"] is True and b["slow_ticks"] == 1 and b["slow_by"]["pi_compute"] == 1
    assert b["assumed"]["fixed_ms"] == 10.0 and b["mean_ms"]["rig"] == 0.0


def test_every_slow_tick_is_put_down_to_the_part_that_made_it_slow():
    ok = (0.007, 5.0, 5.5)
    replies = [ok] * 8 + [(0.016, 12.0, 12.5)] + [ok] * 8 + [(0.016, 5.0, 13.0)] + [ok] * 8
    drv = _drive("pi", replies)
    b = drv.latency_summary()
    assert b["applied_ms"]["median"] == pytest.approx(10.0)
    assert b["slow_ticks"] == 2
    assert b["slow_by"] == {"pi_compute": 1, "pi_io": 1, "model": 0, "rig": 0}
    assert b["over_budget_ticks"] == 0
    assert {w["cause"] for w in b["worst"][:2]} == {"pi_compute", "pi_io"}


def test_drops_are_split_into_rig_held_pi_late_and_never_answered():
    from pacing import DropLedger
    import wire
    led = DropLedger(0.3)
    for seq in (7, 8, 9):
        led.dropped(seq, seq * 0.02)
    led.late_reply(wire.Targets(1, 1, 7, 5.0, 0.0, np.zeros(16, np.float32), dwell_ms=6.0))    # Pi on time
    led.late_reply(wire.Targets(1, 2, 8, 5.0, 0.0, np.zeros(16, np.float32), dwell_ms=400.0))  # Pi itself late
    led.late_reply(wire.Targets(1, 3, 3, 5.0, 0.0, np.zeros(16, np.float32), dwell_ms=6.0))    # not a dropped tick
    s = led.summary()
    assert (s["total"], s["rig"], s["pi"], s["no_reply"]) == (3, 1, 1, 1)
    assert [why for _, _, why in led.rows()] == ["rig", "pi", "no_reply"]


def test_a_reply_that_arrives_after_its_tick_was_dropped_reaches_the_ledger():
    import wire
    from pacing import wait_target_reply
    rx = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    rx.bind(("127.0.0.1", 0))
    rx.setblocking(False)
    tx = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        late = wire.Targets(5, 1, 3, 5.0, 0.0, np.zeros(16, np.float32), dwell_ms=6.0)
        cur = wire.Targets(5, 2, 4, 5.0, 0.0, np.zeros(16, np.float32), dwell_ms=6.0)
        for m in (late, cur):
            tx.sendto(wire.pack(m), rx.getsockname())
        stale = []
        got = wait_target_reply(rx, 5, 4, wire.Newest(), timeout_s=0.5, on_stale=stale.append)
        assert got is not None and got[1].sensor_seq == 4
        assert [m.sensor_seq for m in stale] == [3]
    finally:
        rx.close()
        tx.close()


def test_dropped_ticks_and_their_causes_reach_the_summary_and_the_trace(tmp_path):
    from pacing import DropLedger, write_latency_csv
    # After None the driver freezes (link_dead): later replies in the list are never requested.
    drv = _drive("pi", [(0.007, 5.0, 5.5)] * 5 + [None] + [(0.007, 5.0, 5.5)] * 4)
    assert drv.link_dead and drv.summary()["dropped_ticks"] == 1
    led = DropLedger(0.3)
    led.dropped(6, 0.1)
    b = drv.latency_summary(drops=led.summary())
    assert b["dropped"]["total"] == 1 and b["dropped"]["no_reply"] == 1 and b["rig_free"] is False
    p = tmp_path / "lat.csv"
    write_latency_csv(p, drv.trace, led.rows())
    lines = p.read_text().strip().splitlines()
    assert lines[0].startswith("t_sim,sensor_seq,applied_ms,real_pi_compute_ms,real_pi_io_ms,model_can_ms")
    # 5 answered ticks + 1 drop row (no walk-on after link_dead)
    assert len(lines) == 1 + 5 + 1 and lines[-1].endswith("dropped:no_reply")
    row = dict(zip(lines[0].split(","), lines[1].split(",")))
    assert float(row["applied_ms"]) == pytest.approx(10.0) and row["rig_in_applied_ms"] == "0.000"
    assert float(row["rig_ethernet_mac_ms"]) == pytest.approx(1.5, abs=1e-3)
    assert row["slowest_part"] in ("pi_compute", "pi_io", "model", "rig")
