"""Fade method B read-out (s2-c3, D21): which fades of the bank the H1 core leans on.

Method A (T* per guess from the data, then a fade set from it) was deleted on 25 Nov (test plan 15.4 / 20.1 #11:
delete retired paths instead of writing tests for them). It read raw push labels with no clock or world (P1-14 c),
and no run of the new screen uses it. Method C (learned fades on the legacy SequenceGuesser) went the same day.

T_eff = sum w_i T_i / sum w_i, w_i = the first layer's weight mass on fade i: compared with the fades the theory
cards expect for each guess.
"""
import numpy as np

from deep.s1 import sense


def t_eff_from_bank(first_layer_weight, n_ch, n_raw, n_thin, bank=sense.FADE_BANK_S):
    """Method B read-out: T_eff = sum w_i T_i / sum w_i, with w_i = the first layer's weight mass on fade i."""
    W = np.abs(np.asarray(first_layer_weight))
    start = n_ch * (n_raw + n_thin)
    w = np.array([W[:, start + i * n_ch: start + (i + 1) * n_ch].sum() for i in range(len(bank))])
    return float(np.sum(w * np.array(bank)) / max(w.sum(), 1e-12)), w.tolist()
