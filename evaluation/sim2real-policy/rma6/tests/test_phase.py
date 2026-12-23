import numpy as np
from rma6.phase import FRAME_DIM, HISTORY, build_frame, gait_params, history_term_major, mirror_frame, phase_clock
from rma6.warmstart import OLD_HISTORY, NEW_HISTORY, expand_first_layer
import torch


def test_frame_76():
    f = build_frame(np.zeros(60), 0.3, 2.0, 0.55, 0.06, "TROT_ROLL")
    assert f.shape == (76,)


def test_phase_clock_diagonal():
    p = phase_clock(0.0).reshape(4, 2)
    assert np.allclose(p[0], [0, 1])
    assert np.allclose(p[1], [0, -1])
    assert np.allclose(p[2], [0, -1])
    assert np.allclose(p[3], [0, 1])


def test_gait_onehot():
    g = gait_params(2, .55, .06, "GALLOP")
    assert np.allclose(g[3:], [0, 0, 0, 1, 0])


def test_mirror_involution():
    f = build_frame(np.arange(60, dtype=np.float32), 0.4, 2, .55, .06, 2)
    assert np.allclose(mirror_frame(mirror_frame(f)), f, atol=1e-6)


def test_history_shape():
    a = np.stack([build_frame(np.zeros(60), 0, 1.5, .55, .06) for _ in range(HISTORY)])
    assert history_term_major(a).shape == (HISTORY * FRAME_DIM,)


def test_warmstart_columns():
    w = torch.ones(4, 60 * 25 + 16)
    nw, _ = expand_first_layer(w)
    assert nw.shape == (4, NEW_HISTORY + 16)
    assert torch.all(nw[:, :OLD_HISTORY] == 1)
    assert torch.all(nw[:, OLD_HISTORY:NEW_HISTORY] == 0)
    assert torch.all(nw[:, NEW_HISTORY:] == 1)
