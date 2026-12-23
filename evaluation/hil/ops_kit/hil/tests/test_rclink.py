import numpy as np

from rclink import RCLink

LIM = {"vx": (-0.5, 8.0), "vy": (-1.0, 1.0), "wz": (-3.0, 3.0)}


def test_disabled_link_is_transparent():
    rc = RCLink(LIM, enabled=False)
    out = rc.tick(0.0, [3.3333, -0.4444, 1.1111])
    np.testing.assert_allclose(out, [3.3333, -0.4444, 1.1111], atol=1e-6)


def test_channels_arrive_quantised_to_11_bits():
    rc = RCLink(LIM, bits=11)
    q = rc.quantise([3.3333, -0.4444, 1.1111])
    step_vx = 8.5 / 2047
    assert abs(q[0] - 3.3333) <= step_vx          # within one transmitter step of what the thumb asked for
    assert q[0] != np.float32(3.3333)             # but not the exact value: the radio cannot send it
    # every reachable vx is on the 2048-step grid
    levels = {round(float((rc.quantise([v, 0, 0])[0] + 0.5) / 8.5 * 2047)) for v in np.linspace(-0.5, 8.0, 500)}
    assert len(levels) <= 2048
    for v in np.linspace(-0.5, 8.0, 50):
        assert abs(rc.quantise([v, 0, 0])[0] - v) <= step_vx / 2 + 1e-6


def test_commands_arrive_only_after_the_rf_latency():
    rc = RCLink(LIM, latency_ms=20.0, jitter_ms=0.0, drop_prob=0.0)
    assert rc.tick(0.000, [8.0, 0, 0]) is None    # nothing has reached the robot yet
    assert rc.tick(0.010, [8.0, 0, 0]) is None
    out = rc.tick(0.020, [8.0, 0, 0])
    np.testing.assert_allclose(out, rc.quantise([8.0, 0, 0]), atol=1e-6)


def test_the_robot_flies_the_old_command_while_the_frame_is_in_flight():
    rc = RCLink(LIM, latency_ms=20.0, jitter_ms=0.0, drop_prob=0.0)
    for k in range(5):                            # settle: 8 m/s is being obeyed
        rc.tick(k * 0.02, [8.0, 0, 0])
    held = rc.tick(0.10, [0.0, 0, 0])             # pilot slams the stick to zero
    assert held[0] > 7.0                          # the robot is still doing 8 m/s for one frame
    # one frame later the stop has landed: within a transmitter step of zero, which an 11-bit channel across an
    # asymmetric [-0.5, 8.0] range cannot encode exactly, so stick centre is never quite a standstill command
    stopped = rc.tick(0.12, [0.0, 0, 0])[0]
    assert stopped != 0.0 and abs(stopped) <= 8.5 / 2047


def test_dropout_bursts_report_rc_loss_then_recover():
    rc = RCLink(LIM, latency_ms=0.0, jitter_ms=0.0, drop_prob=1.0, drop_burst_ms=(100.0, 100.0))
    assert rc.tick(0.0, [8.0, 0, 0]) is None      # burst starts immediately
    assert rc.tick(0.05, [8.0, 0, 0]) is None     # still inside the 100 ms blackout
    rc.drop_prob = 0.0
    out = rc.tick(0.11, [8.0, 0, 0])
    np.testing.assert_allclose(out, rc.quantise([8.0, 0, 0]), atol=1e-6)
    s = rc.summary()
    assert s["dropout_bursts"] == 1 and s["frames_lost"] == 2 and s["max_burst_ms"] == 100.0
    assert 0.0 < s["loss_fraction"] < 1.0


def test_link_margin_falls_with_distance_downrange():
    def loss_at(dist):
        rc = RCLink(LIM, latency_ms=0.0, jitter_ms=0.0, drop_prob=0.01, drop_burst_ms=(40.0, 150.0), seed=3)
        for k in range(4000):
            rc.tick(k * 0.02, [8.0, 0, 0], dist_m=dist)
        return rc.summary()["loss_fraction"]
    near, far = loss_at(0.0), loss_at(100.0)
    assert 0.0 < near < far                        # 100 m downrange drops noticeably more than at the start line
    assert far > 2 * near
