import dataclasses
import socket
import time

import numpy as np
import pytest

import wire


def _sensors(seq=7, run=3):
    rng = np.random.default_rng(seq)
    return wire.Sensors(run_id=run, seq=seq, t_send=123.25, q=rng.normal(size=16), dq=rng.normal(size=16),
                        quat_wxyz=np.array([1.0, 0.0, 0.0, 0.0]), gyro=rng.normal(size=3))


def _assert_same(a, b):
    assert type(a) is type(b)
    for k, v in vars(a).items():
        if isinstance(v, np.ndarray):
            np.testing.assert_allclose(getattr(b, k), v, rtol=0, atol=1e-6)
        else:
            assert getattr(b, k) == v, k


def test_roundtrip_each_kind():
    msgs = [
        _sensors(),
        wire.Sensors(run_id=3, seq=8, t_send=456.5, q=np.ones(16), dq=np.zeros(16),
                     quat_wxyz=np.array([1.0, 0.0, 0.0, 0.0]), gyro=np.zeros(3),
                     t_sim=1.24, flags=wire.FLAG_SIM_CLOCK | wire.FLAG_TICK_REQ),
        wire.Targets(run_id=3, seq=9, sensor_seq=7, compute_ms=4.5, t_echo=123.25, targets=np.arange(16.0),
                     cmd=np.array([5.5, -0.25, 0.5]), src=wire.SRC_STICK, t_sim_echo=1.24,
                     act_mode=wire.ACT_DAMP),
        wire.Radio(run_id=3, seq=2, cmd=np.array([1.0, 0.0, 0.5, 0.0, 0.0, 0.0]), mode=wire.CMD_MODE_STICK),
        wire.Handshake(run_id=0, seq=1, policy_sha256="a" * 64, threads=1, load_sim="hw"),
    ]
    assert wire.PROTO == 4
    for m in msgs:
        _assert_same(m, wire.unpack(wire.pack(m)))


def test_v3_sensor_target_bodies_still_decode():
    """Sensor/target layouts stay byte-identical to v3; only the proto byte differs."""
    m = _sensors()
    packed = bytearray(wire.pack(m))
    packed[0] = wire.PROTO_LEGACY  # pretend an old peer sent PROTO=3
    u = wire.unpack(bytes(packed))
    assert isinstance(u, wire.Sensors)
    np.testing.assert_allclose(u.q, m.q)


def test_handshake_mismatch_refuses_when_execution_present():
    hs = wire.Handshake(0, 1, "abc", threads=1, load_sim="off")
    assert wire.check_execution(hs, None) is None
    assert wire.check_execution(hs, {}) is None
    assert wire.check_execution(None, {"policy_sha256": "abc"}) is not None
    assert "mismatch" in (wire.check_execution(hs, {"policy_sha256": "zzz"}) or "")
    assert wire.check_execution(hs, {"policy_sha256": "abc", "threads": 1, "load_sim": "off"}) is None
    assert "threads" in (wire.check_execution(hs, {"policy_sha256": "abc", "threads": 4}) or "")


def test_handshake_brain_tail_roundtrips_and_an_old_pi_reads_as_unreported():
    """The tail carries what the Mac cannot derive: the brain's own arch, python, torch, and whether it is a
    board at all. An older onboard.py sends the 66-byte body and must still be accepted."""
    hs = wire.Handshake(0, 1, "a" * 64, threads=1, load_sim="hw", machine="Linux/aarch64", python="3.11.2",
                        torch_version="2.15.0+cpu", card_sha="b" * 64, rig="pi")
    with_tail = wire.pack(hs)
    _assert_same(hs, wire.unpack(with_tail))
    old = wire.pack(wire.Handshake(0, 1, "a" * 64, threads=1, load_sim="hw"))
    assert len(old) == len(with_tail) - 137                # 32 + 16 + 24 + 64 + 1
    u = wire.unpack(old)
    assert (u.machine, u.python, u.torch_version, u.card_sha, u.rig) == ("", "", "", "", "")
    assert not u.is_emu                                    # unreported is not "emulator"
    assert wire.unpack(with_tail[:-2]) is None             # neither size: rejected


def test_handshake_rig_says_emulator_apart_from_a_board():
    emu = wire.unpack(wire.pack(wire.Handshake(0, 1, "a" * 64, rig="emu", card_sha="c" * 64)))
    assert emu.rig == "emu" and emu.is_emu and emu.card_sha == "c" * 64
    assert not wire.unpack(wire.pack(wire.Handshake(0, 1, "a" * 64, rig="pi"))).is_emu


def test_handshake_tail_truncates_rather_than_refusing_a_long_field():
    """Nothing in the tail is load-bearing beyond comparison, so an over-long triple is cut, not rejected."""
    hs = wire.Handshake(0, 1, "a" * 64, machine="Linux/" + "x" * 80, python="3" * 40, rig="pi")
    u = wire.unpack(wire.pack(hs))
    assert len(u.machine) == 32 and len(u.python) == 16 and u.rig == "pi"


def test_bad_bytes_return_none():
    good = wire.pack(_sensors())
    assert wire.unpack(good[:-3]) is None                 # truncated
    assert wire.unpack(b"") is None
    assert wire.unpack(bytes([good[0] ^ 0xFF]) + good[1:]) is None   # wrong protocol byte


def test_newest_drops_stale_and_duplicates():
    n = wire.Newest()
    assert [n.accept(_sensors(seq=s)) for s in (5, 3, 5, 6)] == [True, False, False, True]


def test_newest_new_run_resets():
    n = wire.Newest()
    assert n.accept(_sensors(seq=9, run=1))
    assert n.accept(_sensors(seq=1, run=2))
    assert n.new_run                                       # tells the caller a fresh run started


def test_targets_dwell_roundtrips_and_an_old_pi_reads_as_unset():
    t = wire.Targets(run_id=3, seq=9, sensor_seq=7, compute_ms=4.5, t_echo=1.0, targets=np.arange(16.0),
                     t_sim_echo=1.24, dwell_ms=5.75, max_temp_c=61.5)
    with_dwell = wire.pack(t)
    _assert_same(t, wire.unpack(with_dwell))
    old = wire.pack(dataclasses.replace(t, dwell_ms=-1.0, max_temp_c=-1.0))  # no dwell trailer
    assert len(old) == len(with_dwell) - 8                 # dwell + max_temp (2 floats)
    assert wire.unpack(old).dwell_ms == -1.0
    # dwell-only trailer (older Pi): Mac still accepts and leaves max_temp unset
    dwell_only = with_dwell[:-4]
    u = wire.unpack(dwell_only)
    assert u.dwell_ms == pytest.approx(5.75)
    assert u.max_temp_c == pytest.approx(-1.0)
    assert wire.unpack(with_dwell[:-2]) is None            # neither size: rejected


def test_targets_pad_bits_trailer():
    t = wire.Targets(run_id=3, seq=9, sensor_seq=7, compute_ms=4.5, t_echo=1.0, targets=np.arange(16.0),
                     t_sim_echo=1.24, dwell_ms=5.75, max_temp_c=61.5, pad_bits=float(wire.PAD_Y | wire.PAD_B))
    packed = wire.pack(t)
    u = wire.unpack(packed)
    assert u.pad_bits == pytest.approx(float(wire.PAD_Y | wire.PAD_B))
    # without pad_bits (>=0) the third float is omitted
    bare = wire.pack(dataclasses.replace(t, pad_bits=-1.0))
    assert len(packed) == len(bare) + 4
    assert wire.unpack(bare).pad_bits == pytest.approx(-1.0)


def test_recv_stamped_gives_the_arrival_time_not_the_read_time():
    rx = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    tx = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        rx.bind(("127.0.0.1", 0))
        rx.setblocking(False)
        stamped = wire.enable_rx_timestamps(rx)
        t_send = time.time()
        tx.sendto(b"tick", rx.getsockname())
        time.sleep(0.08)                                   # the reader is late, as in a stalled control loop
        b, addr, t_rx = wire.recv_stamped(rx, stamped)
        assert b == b"tick" and addr[0] == "127.0.0.1"
        if stamped:
            assert -0.005 < t_rx - t_send < 0.04
        else:
            assert t_rx - t_send >= 0.08
        with pytest.raises(BlockingIOError):
            wire.recv_stamped(rx, stamped)
    finally:
        rx.close()
        tx.close()


def test_load_sim_is_compared_as_whether_the_load_runs():
    """The Pi reports what it resolved (hw / off). A job that pins the load must meet a Pi that runs it."""
    on, off = wire.Handshake(0, 1, "abc", threads=1, load_sim="hw"), wire.Handshake(0, 1, "abc", threads=1, load_sim="off")
    assert wire.check_execution(on, {"policy_sha256": "abc", "load_sim": "hw"}) is None
    assert wire.check_execution(off, {"policy_sha256": "abc", "load_sim": "off"}) is None
    assert "load_sim mismatch" in (wire.check_execution(off, {"policy_sha256": "abc", "load_sim": "hw"}) or "")
    assert "load_sim mismatch" in (wire.check_execution(on, {"policy_sha256": "abc", "load_sim": "off"}) or "")
    for unpinned in (None, "", "auto"):                    # a job that does not pin it is not checked
        assert wire.check_execution(on, {"policy_sha256": "abc", "load_sim": unpinned}) is None
        assert wire.check_execution(off, {"policy_sha256": "abc", "load_sim": unpinned}) is None
    old = wire.Handshake(0, 1, "abc", threads=1, load_sim="auto")      # an older onboard.py reports its flag
    assert wire.check_execution(old, {"policy_sha256": "abc", "load_sim": "hw"}) is None
