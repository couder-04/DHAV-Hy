"""Idempotent sim-clock ticks: resending the same sensor_seq must not re-run the policy."""
from __future__ import annotations

import types

import numpy as np
import pytest


def test_onboard_resends_cached_targets_for_the_same_tick(monkeypatch):
    import wire
    from onboard import Onboard

    sent = []

    class FakeSock:
        def sendto(self, b, addr):
            sent.append(wire.unpack(b))

        def getsockname(self):
            return ("0.0.0.0", 47010)

    class FakeCtrl:
        policy_dt = 0.02
        num_one_step_obs = 60
        num_obs_history = 60
        has_pose_cmd = False
        nominal_pose = np.zeros(3, np.float32)

        def reset(self):
            self.resets = getattr(self, "resets", 0) + 1

        def default_targets(self):
            return np.zeros(16, np.float32)

        def step(self, *a, **k):
            self.steps = getattr(self, "steps", 0) + 1
            return types.SimpleNamespace(targets=np.full(16, self.steps, np.float32))

    a = types.SimpleNamespace(policy="x", deploy=None, listen="0.0.0.0", sensor_port=0,
                              target_port=47011, js="none", clock="sim", log="",
                              link_ping=False, log_ram="off", load_sim="off", load_sim_kb=0,
                              cmd_mode="auto", duration=None, cpu=None, rt_priority=0,
                              inject_delay_ms=0.0, every=50)
    c = FakeCtrl()
    ob = Onboard.__new__(Onboard)
    ob.a, ob.c = a, c
    ob.sock = FakeSock()
    ob.target_port = 47011
    ob.body_ip = "127.0.0.1"
    ob.sens_t = 0.0
    ob.sens_rx_wall = ob.sens_read_wall = 0.0
    ob.rx_stamped = False
    ob.run_id = None
    ob.seq = 0
    ob.ticks = ob.sent = ob.overruns = ob.cache_hits = 0
    ob._tick_cache = {}
    ob.compute_ms, ob.age_ms, ob.dwell_ms = [], [], []
    ob.wake_ms, ob.prep_ms = [], []
    ob.inject_delay_ms = 0.0
    ob.inject_every = 50
    ob._inject_ticks = 0
    ob.emu = None                                   # a board, not a replayed one
    ob.health = types.SimpleNamespace(max_temp_c=None, latest={"temp_c": None, "freq_mhz": None, "undervolt": None})
    ob.radio = wire.Radio(7, 1, np.array([1, 0, 0, 0, 0, 0], np.float32), mode=wire.CMD_MODE_RADIO)
    ob.radio_t = 100.0
    ob.pi_live = None
    ob._stick_latched = False
    ob._stick_run_id = None
    import time
    monkeypatch.setattr(time, "monotonic", lambda: 100.0)
    monkeypatch.setattr(time, "perf_counter", lambda: 100.0)

    s = wire.Sensors(7, 3, 1.0, np.zeros(16, np.float32), np.zeros(16, np.float32),
                     np.array([1, 0, 0, 0], np.float32), np.zeros(3, np.float32),
                     t_sim=0.0, flags=wire.FLAG_SIM_CLOCK | wire.FLAG_TICK_REQ | wire.FLAG_WANT_DWELL)
    ob.sens = s
    cms1 = ob._step_current(check_timeout=False)
    assert c.steps == 1 and cms1 is not None
    assert sent[-1].sensor_seq == 3 and sent[-1].targets[0] == 1.0
    echo0 = sent[-1].t_echo
    # Mac would stamp a new t_send on a pause-resend; Pi must keep the original echo for latency.
    s.t_send = 9.9
    s.t_sim = 9.9
    cms2 = ob._step_current(check_timeout=False)
    assert c.steps == 1 and ob.cache_hits == 1
    assert sent[-1].sensor_seq == 3 and sent[-1].targets[0] == 1.0
    assert sent[-1].seq != sent[-2].seq  # Newest must accept the resend
    assert sent[-1].t_echo == pytest.approx(echo0)
    assert sent[-1].t_echo != pytest.approx(9.9)
