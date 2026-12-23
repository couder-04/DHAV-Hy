"""Check H1 logit calibration, physical sigma floors, and NaN-safe loss gradients.

usage: python -m tests.s2.test_guesser_p1            (or: from tests.s2 import test_guesser_p1; test_guesser_p1.run())
Tiny synthetic tensors only: no data, no training, no simulator.
"""

import math
import sys
import traceback
from pathlib import Path

import numpy as np
import torch

from deep.s2 import losses, networks

CHECKS = []
SL = {"F1": (0, 60), "F2": (60, 108), "F3": (108, 120)}       # 6 channels: 10 raw + 8 thin rows + 2 fades
KINDS = ["gauss", "bern", "gauss", "gauss", "bern"]           # interleaved, so g / b indexing is exercised


def check(name):
    def deco(fn):
        CHECKS.append((name, fn))
        return fn
    return deco


def small(**kw):
    torch.manual_seed(0)
    return networks.Guesser(
        networks.GuesserConfig(
            n_in=120, n_ch=6, kinds=KINDS, slices=SL, hidden=(16, 8), n_next=5, n_act=3, **kw
        )
    )


def seq_models(kinds=KINDS, **kw):
    """SequenceGuesser (gru) and the episode candidates A (tcn) and B (mtgru) on 6 channels."""
    out = {}
    c = networks.GuesserConfig(
        n_in=108,
        n_ch=6,
        kinds=kinds,
        slices={"F1": (0, 60), "F2": (60, 108)},
        hidden=(16, 8),
        temporal="gru",
        gru_hidden=8,
        n_next=5,
        n_act=3,
        **kw,
    )
    out["gru"] = networks.SequenceGuesser(c, 108)
    for arch in ("tcn", "mtgru"):
        c = networks.GuesserConfig(
            n_in=0, n_ch=6, kinds=kinds, slices={}, n_next=5, n_act=3, extra={"arch": arch}, **kw
        )
        out[arch] = networks.build(c, 0)
    return out


def const_heads(model, logsig=None, logit=None):
    """Zero the head weights; bias sets every mu to 0, every logsig / logit to the given value."""
    heads = model.heads if hasattr(model, "heads") else model.core.heads
    ng, nb = len(model.gauss_indices), len(model.bern_indices)
    with torch.no_grad():
        heads.lin.weight.zero_()
        heads.lin.bias.zero_()
        if logsig is not None:
            heads.lin.bias[ng:2 * ng] = torch.as_tensor(logsig, dtype=torch.float32)
        if logit is not None:
            heads.lin.bias[2 * ng:2 * ng + nb] = logit


# ----------------------------------------------------------------------------- (f) logit_shift
@check("logit_shift: logit = logit(0.1) + log 9, shift = -log 9 -> p = 0.1 (1e-6), H1 + gru + A + B")
def _():
    lg = math.log(0.1 / 0.9) + math.log(9.0)                  # the weighted-BCE optimum for p = 0.1, w = 9
    models = {"H1": small(), **seq_models()}
    for name, m in models.items():
        m.eval()
        const_heads(m, logit=lg)
        raw = networks.to_units(
            m,
            {"mu": torch.zeros(4, 3), "logsig": torch.zeros(4, 3), "logit": torch.full((4, 2), lg)},
        )["p"]
        assert torch.allclose(raw, torch.full_like(raw, 0.5), atol=1e-6), (name, "shift 0 must give raw p", raw)
        networks.set_logit_shift(m, [-math.log(9.0)] * 2)
        assert torch.all(m.sc.logit_shift[m.gauss_indices] == 0), "gauss slots must stay 0"
        if name == "H1":
            p = m.predict(torch.randn(4, 120), torch.randn(4, 3))["p"]
        else:
            p = m.predict(torch.randn(2, 7, 108), torch.randn(2, 7, 6), torch.randn(2, 7, 3))["p"]
        assert torch.allclose(p.double(), torch.full_like(p.double(), 0.1), atol=1e-6, rtol=0), (name, p)
        # the buffer travels in the state dict; an old state dict without it loads with shift 0 (old behaviour)
        sd = m.state_dict()
        assert "sc.logit_shift" in sd
        m2 = type(m)(m.config, *([] if name == "H1" else [108 if name == "gru" else 0]))
        m2.load_state_dict(sd)
        assert torch.equal(m2.sc.logit_shift, m.sc.logit_shift)
        sd.pop("sc.logit_shift")
        m2.load_state_dict(sd)
        assert torch.all(m2.sc.logit_shift == 0)
    try:
        networks.set_logit_shift(models["H1"], [0.0] * 3)
        raise AssertionError("a shift of the wrong length must fail")
    except ValueError:
        pass
    return f"p = 0.1 within 1e-6 on {', '.join(models)}"


@check("logit_shift: log(p) + log w is the weighted-BCE optimum; head_losses scores the honest p from the buffer")
def _():
    y = torch.tensor([1.0] + [0.0] * 9)                       # base rate 0.1, w = 9
    w = torch.tensor(9.0)
    l = torch.tensor(math.log(0.1 / 0.9) + math.log(9.0), requires_grad=True)
    torch.nn.functional.binary_cross_entropy_with_logits(l.expand(10), y, pos_weight=w).backward()
    assert abs(float(l.grad)) < 1e-6, f"gradient {float(l.grad)} at the claimed optimum"
    m = small()
    o = m(torch.randn(10, 120), torch.randn(10, 3))
    Y = torch.cat([torch.randn(10, 1), y[:, None], torch.randn(10, 2), y[:, None]], 1)
    s0, _ = losses.head_losses(m, o, Y)
    shift = -torch.log(torch.tensor([9.0, 3.0]))
    s1, n1 = losses.head_losses(m, o, Y, logit_shift=shift)  # explicit shift (old call) ...
    networks.set_logit_shift(m, shift)
    s2, n2 = losses.head_losses(m, o, Y)  # ... equals the buffer, and is not added twice
    s3, _ = losses.head_losses(m, o, Y, logit_shift=shift)
    assert torch.equal(s1, s2) and torch.equal(s1, s3) and torch.equal(n1, n2)
    assert not torch.allclose(s0[3:], s1[3:]), "the shift must change the yes/no scores"
    assert torch.equal(s0[:3], s1[:3]), "the shift must not touch the gauss scores"
    return "grad at optimum < 1e-6; buffer == explicit shift"


# ----------------------------------------------------------------------------- (e) sigma floor
@check("sigma_floor: a per-head physical floor sets the minimum logsig to log(floor / y_s) exactly")
def _():
    ys = torch.tensor([2.0, 0.5, 1.0])                        # train sd per gauss head (physical units)
    floor = [0.02, 0.05, 1e-9]                                # third is below e^-7 * y_s: the floor REPLACES -7
    want = torch.tensor([math.log(0.02 / 2.0), math.log(0.05 / 0.5), -20.0])   # (contract e): raw -20 > log(1e-9)
    out = {}
    for name, kw in {"none": {}, "floor": {"sigma_floor": floor}}.items():
        m = small(**kw)
        m.sc.y_s[m.gauss_indices] = ys
        const_heads(m, logsig=-20.0)                          # far below every bound
        x = torch.randn(6, 120)
        o = m(x, torch.randn(6, 3))
        Y = torch.zeros(6, 5)                                 # standardised label 0 = mu: z = 0, nll = logsig + c
        s, n = losses.head_losses(m, o, Y)
        out[name] = (s[:3] / n[:3]).double() - 0.5 * math.log(2 * math.pi)
        sig = m.predict(x, torch.randn(6, 3))["sigma"]
        if name == "none":
            assert torch.allclose(out[name], torch.full((3,), -7.0, dtype=torch.float64), atol=1e-6), out[name]
            assert torch.allclose(sig, math.exp(-7.0) * ys, rtol=1e-6)
            assert losses.logsig_lo(m) is None
        else:
            assert torch.allclose(out[name], want.double(), atol=1e-6), (out[name], want)
            assert torch.allclose(sig[:, :2], torch.tensor(floor[:2]).expand(6, 2), rtol=1e-6), sig
            assert torch.allclose(losses.logsig_lo(m)[:2], want[:2], atol=1e-6)
            assert abs(float(losses.logsig_lo(m)[2]) - math.log(1e-9)) < 1e-6
            # below the floor the logsig gets no gradient; above it, the usual one
            const_heads(m, logsig=[-20.0, 1.0, 1.0])
            for p in m.parameters():
                p.grad = None
            losses.loss(m, m(x, torch.randn(6, 3)), torch.randn(6, 5).abs())[0].backward()
            gb = m.core.heads.lin.bias.grad[3:6]
            assert gb[0] == 0 and gb[1] != 0 and gb[2] != 0, gb
    # the floor holds where the old bounds did not: y_s tiny (log(floor / y_s) > 5, the old top cap) and c_k = 0
    m = small(sigma_floor=[0.01, 0.05, 0.1])
    m.sc.y_s[m.gauss_indices] = torch.tensor(
        [1e-6, 100.0, 1.0]
    )  # 0.01 / 1e-6: lo = 9.2 > 5; 0.05 / 100: lo = -7.6 < -7
    const_heads(m, logsig=-20.0)
    x = torch.randn(6, 120)
    sig = m.predict(x, torch.randn(6, 3))["sigma"]
    assert torch.allclose(sig, torch.tensor([0.01, 0.05, 0.1]).expand(6, 3), rtol=1e-5), sig
    m.sc.calib[m.gauss_indices] = 0.0  # a perfect validation fit: c_k = 0
    sig = m.predict(x, torch.randn(6, 3))["sigma"]
    assert torch.allclose(sig, torch.tensor([0.01, 0.05, 0.1]).expand(6, 3), rtol=1e-5), sig
    # MDN: each component is floored the same way
    m = small(mdn=2, sigma_floor=floor)
    m.sc.y_s[m.gauss_indices] = ys
    o = m(torch.randn(4, 120), torch.randn(4, 3))
    o["logsig_m"] = torch.full_like(o["logsig_m"], -20.0)
    o["logsig_m_raw"] = o["logsig_m"]
    o["mu_m"] = torch.zeros_like(o["mu_m"])
    s, n = losses.head_losses(m, o, torch.zeros(4, 5))
    assert torch.allclose((s[:3] / n[:3]).double() - 0.5 * math.log(2 * math.pi), want.double(), atol=1e-5)
    for bad in ([0.1, 0.1], [0.1, 0.0, 0.1], [0.1, float("nan"), 0.1]):
        try:
            losses.logsig_lo(small(sigma_floor=bad))
            raise AssertionError(f"sigma_floor {bad} must fail")
        except ValueError:
            pass
    return "min logsig " + ", ".join(f"{v:.4f}" for v in out["floor"].tolist()) + " (none: -7 each)"


# ----------------------------------------------------------------------------- NaN safety + tensor parts
@check("loss: finite loss and finite grads with NaN labels (gauss, bern, MDN, H5 next frames, gru, A, B)")
def _():
    torch.manual_seed(1)
    n_ok = 0
    for name, kw in {"H1+H2+H5": dict(h2_filters=2, h5_summary=4), "MDN": dict(mdn=2),
                     "floor": dict(sigma_floor=[0.01, 0.01, 0.01])}.items():
        m = small(**kw)
        x = torch.randn(8, 120, requires_grad=True)
        o = m(x, torch.randn(8, 3))
        Y = torch.cat([torch.randn(8, 1), (torch.rand(8, 1) < 0.3).float(), torch.randn(8, 2),
                       (torch.rand(8, 1) < 0.3).float()], 1)
        Y[0, 0], Y[1, 1], Y[2, 2], Y[3, 4] = float("nan"), float("nan"), float("nan"), float("nan")
        Y[:, 3] = float("nan")                                # a head with no label in the batch
        nxt = torch.randn(8, 5)
        nxt[4, 1], nxt[5, 2] = float("nan"), float("inf")     # blow-up frames
        hn = torch.tensor([1, 1, 1, 1, 1, 1, 0, 0], dtype=torch.bool)
        l, parts = losses.loss(
            m,
            o,
            Y,
            next_targets=losses.NextFrameTargets(nxt, hn),
            positive_weight=torch.tensor([2.0, 3.0]),
        )
        l.backward()
        assert torch.isfinite(l), (name, l)
        assert all(torch.isfinite(p.grad).all() for p in m.parameters() if p.grad is not None), name
        assert torch.isfinite(x.grad).all(), name
        assert all(torch.is_tensor(v) and not v.requires_grad for v in parts.values()), (name, parts)
        if "H5" in name:
            assert "next" in parts and torch.isfinite(parts["next"])
        s, c = losses.head_losses(m, m(x, torch.randn(8, 3)), Y)
        assert torch.isfinite(s).all() and c[2] == 0, (s, c)
        n_ok += 1
    for name, m in seq_models().items():
        f12, ch, act = torch.randn(2, 9, 108), torch.randn(2, 9, 6), torch.randn(2, 9, 3)
        o = m(f12, ch, act)
        Y = torch.randn(2, 9, 5)
        Y[..., 1], Y[..., 4] = (torch.rand(2, 9) < 0.3).float(), (torch.rand(2, 9) < 0.3).float()
        Y[0, :4, 0], Y[1, 5:, 4] = float("nan"), float("nan")
        l, parts = losses.loss(m, o, Y)
        l.backward()
        assert torch.isfinite(l) and all(torch.isfinite(p.grad).all() for p in m.parameters()
                                         if p.grad is not None), name
        n_ok += 1
    return f"{n_ok} model variants finite"


@check("loss: backward through torch.where with NaN in the unused branch gives finite grads (and the naive form not)")
def _():
    mu = torch.zeros(4, 3, requires_grad=True)
    ls = torch.zeros(4, 3, requires_grad=True)
    lg = torch.zeros(4, 2, requires_grad=True)
    m = small(sigma_floor=[0.01, 0.01, 0.01])
    Y = torch.randn(4, 5)
    Y[:, 1] = Y[:, 4] = 1.0
    Y[0], Y[1, 2] = float("nan"), float("nan")                # a full row and one entry
    l, _ = losses.loss(m, {"mu": mu, "logsig": ls, "logit": lg}, Y)
    l.backward()
    assert torch.isfinite(l) and torch.isfinite(mu.grad).all() and torch.isfinite(ls.grad).all() \
        and torch.isfinite(lg.grad).all()
    assert torch.all(mu.grad[0] == 0) and mu.grad[1, 1] == 0 and mu.grad[1, 0] != 0   # config col 2 = gauss 1
    # control: masking only after the maths (NaN in the unused branch) poisons the gradient
    mu2 = torch.zeros(4, 3, requires_grad=True)
    yg = Y[:, [0, 2, 3]]
    ok = torch.isfinite(yg)
    bad = torch.where(ok, (yg - mu2) ** 2, torch.zeros_like(yg)).sum()
    bad.backward()
    assert torch.isfinite(bad) and not torch.isfinite(mu2.grad).all(), "control should show the NaN leak"
    # same for H5: the old multiply mask gives a NaN loss, the where mask does not
    m = small(h5_summary=4)
    o = m(torch.randn(4, 120), torch.randn(4, 3))
    nxt = torch.randn(4, 5)
    nxt[3] = float("nan")
    hn = torch.tensor([1, 1, 1, 0], dtype=torch.bool)
    l, parts = losses.loss(m, o, torch.zeros(4, 5), next_targets=losses.NextFrameTargets(nxt, hn))
    l.backward()
    assert torch.isfinite(parts["next"]) and all(torch.isfinite(p.grad).all() for p in m.parameters()
                                                 if p.grad is not None)
    old = (((o["next"].detach() - nxt) ** 2) * hn.float().unsqueeze(-1)).sum()
    assert not torch.isfinite(old), "control: the old multiply mask should give NaN"
    return "where-masked grads finite; naive control leaks NaN as expected"


@check(
    "Scalers.fit with a next-frame mask uses real, finite H5 targets"
)
def _():
    m = small(h5_summary=4)
    rng = np.random.default_rng(0)
    X, Y, A = rng.normal(size=(6, 120)), rng.normal(size=(6, 5)), rng.normal(size=(6, 3))
    NX = rng.normal(size=(6, 5))
    NX[5] = 0.0                                               # fake final zero row
    NX[4, 0] = 1e6                                            # stays in (finite); only has_nxt drops a row
    NX[3, 1] = np.inf
    with np.errstate(invalid="ignore"):                       # inf - inf in nanstd: the old path, on purpose
        m.sc.fit(networks.ScalerSamples(X, Y, NX.copy(), A), KINDS)
    old_m = m.sc.nx_m.clone()
    hn = np.array([1, 1, 1, 1, 0, 0], bool)
    m.sc.fit(networks.ScalerSamples(X, Y, NX.copy(), A, hn), KINDS)
    want = np.nanmean(np.where(hn[:, None] & np.isfinite(NX), NX, np.nan), 0)
    assert np.allclose(m.sc.nx_m.numpy(), want, atol=1e-6) and torch.isfinite(m.sc.nx_s).all()
    assert not torch.isfinite(old_m).all(), "default path keeps the old behaviour (inf stays in)"
    return "nx_m from 4 real rows"


def run():
    """Run every check; returns [(name, status, note)]."""
    res = []
    for name, fn in CHECKS:
        try:
            res.append((name, "pass", fn() or ""))
        except Exception as e:                                # noqa: BLE001 - report every failure, keep going
            res.append((name, "FAIL", f"{type(e).__name__}: {e}\n{traceback.format_exc()}"))
    return res


if __name__ == "__main__":
    results = run()
    for name, status, msg in results:
        print(f"[{status}] {name}" + (f"\n       {msg}" if msg else ""))
    sys.exit(int(any(s == "FAIL" for _, s, _ in results)))
