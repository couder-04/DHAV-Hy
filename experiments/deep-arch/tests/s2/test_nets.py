"""Check episode network sizes, causality, streaming parity, and NaN-safe gradients.

Compare scan and loop recurrences and check float32 arithmetic under bf16 autocast.
Slow fades with a timescale of at least 10.3 s would round their keep factor to 1 in bf16.

usage: python -m tests.s2.test_nets            (or: from tests.s2 import test_nets; test_nets.run())
Tiny synthetic tensors only: no data, no training, no simulator.
"""

import math
import sys
import traceback
from dataclasses import replace
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

from deep.s2 import losses, networks
from deep.s2.networks import blocks, registry

CHECKS = []
KINDS = ["gauss", "bern", "gauss", "gauss", "bern"]           # interleaved, so g / b indexing is exercised
N_CH = 12
STREAM = [k for k in networks.ARCHS]  # every arm has reset + step (attn_full: KV cache)


def check(name):
    def deco(fn):
        CHECKS.append((name, fn))
        return fn
    return deco


def cfg(arch, n_ch=N_CH, kinds=KINDS, **extra):
    return networks.GuesserConfig(
        n_in=0, n_ch=n_ch, kinds=kinds, slices={}, n_next=5, n_act=3, extra={"arch": arch, **extra}
    )


def model(arch, seed=0, *, sigma_floor=None, **extra):
    torch.manual_seed(seed)
    m = networks.build(replace(cfg(arch, **extra), sigma_floor=sigma_floor), 0)
    with torch.no_grad():                                     # non-trivial channel scalers
        m.ch_m.copy_(torch.linspace(-0.5, 0.5, N_CH))
        m.ch_s.copy_(torch.linspace(0.5, 2.0, N_CH))
    return m


def stream(m, x):
    """reset(B) + step per frame -> dict of (B, T, ...) like forward."""
    m.reset(x.shape[0])
    outs = [m.step(x[:, t]) for t in range(x.shape[1])]
    return {k: torch.stack([o[k] for o in outs], 1) for k in outs[0]}


KEYS = ("mu", "logsig", "logsig_raw", "logit")


def maxdiff(a, b, keys=KEYS):
    return max((a[k] - b[k]).abs().max().item() for k in keys if k in a)


# ----------------------------------------------------------------------------- sizes
@check("registry: screen arms within 5 % of 0.40 M at 12 / 60 / 84 channels; mlp5 and attn_full listed apart")
def check_counts():
    kinds = ["gauss"] * 42 + ["bern"] * 11
    notes = []
    for n_ch in (12, 60, 84):
        w = networks.weight_counts(
            networks.GuesserConfig(n_in=0, n_ch=n_ch, kinds=kinds, slices={}, extra={})
        )
        assert set(w) == set(networks.ARCHS)
        for name, (n, s, screen) in w.items():
            if screen:
                assert (
                    abs(n / registry.TARGET - 1) <= registry.TOL
                ), f"{name} at {n_ch} ch: {n} weights"
        notes.append(f"{n_ch} ch: " + ", ".join(f"{k} {v[0] / 1e3:.0f}k" for k, v in w.items()))
    assert {k for k, a in networks.ARCHS.items() if not a.is_screened} == {"mlp5", "attn_full"}
    assert {"tcn_store", "lru_wide", "mtgru_spread", "mlp5", "attn_full"} <= set(networks.ARCHS)
    return "; ".join(notes)


@check("build writes the scale into c.extra; a rebuild from that cfg (build or the class) loads strictly; scale 1 = 24 Nov dims")
def check_scale_roundtrip():
    for arch in networks.ARCHS:
        c = cfg(arch)
        m = networks.build(c, 0)
        assert "scale" in c.extra
        c2 = networks.GuesserConfig.from_dict(c.to_dict())
        m2 = networks.build(c2, 0)
        m2.load_state_dict(m.state_dict(), strict=True)
        type(m)(networks.GuesserConfig.from_dict(c.to_dict()), 0).load_state_dict(
            m.state_dict(), strict=True
        )  # class built from the cfg
    old = {"tcn": lambda m: m.stem.out_features == 144 and m.fuse[0].out_features == 256,
           "mtgru": lambda m: m.fast.hidden_size == 152 and m.stem.out_features == 96,
           "lru": lambda m: m.stem.out_features == 150 and m.blocks[0].ffn[0].out_features == 224,
           "tok": lambda m: m.tok.out_features == 96 and "enc.layers.1.self_attn.in_proj_weight" in m.state_dict()}
    for arch, ok in old.items():
        assert ok(networks.build(cfg(arch, scale=1.0), 0)), arch
    return "9 arms round-trip (build and the class itself); tcn/mtgru/lru/tok at scale 1 have the round 1c shapes"


# ----------------------------------------------------------------------------- scans
@check(
    "scan == loop (linear_scan_loop): T 1..3000, a in (0, 1) and near 1, product and log forms, h0, values, gradients"
)
def check_scan():
    g = torch.Generator().manual_seed(0)
    worst = 0.0
    for T in (1, 2, 3, 7, 64, 650, 3000):
        for near in (False, True):
            u = torch.rand(3, T, 5, generator=g)
            a = 1 - 10 ** (-1 - 4 * u) if near else u
            b = torch.randn(3, T, 5, generator=g)
            h0 = torch.randn(3, 5, generator=g)
            for z in (None, h0):
                ref, got = blocks.linear_scan_loop(a, b, z), blocks.linear_scan(a, b, z)
                err = ((got - ref).abs().max() / ref.abs().max().clamp_min(1)).item()
                worst = max(worst, err)
                assert err < 1e-5, (T, near, z is None, err)
                la = a.log()                                  # the log form (EMA bank, LRU) on the same a
                got = blocks.linear_scan(None, b, z, log_keep=la)
                err = ((got - ref).abs().max() / ref.abs().max().clamp_min(1)).item()
                worst = max(worst, err)
                assert err < 1e-5, ("log", T, near, z is None, err)
    a = torch.rand(2, 300, 4, generator=g).requires_grad_()
    b = torch.randn(2, 300, 4, generator=g).requires_grad_()
    w = torch.randn(2, 300, 4, generator=g)
    ga = torch.autograd.grad((blocks.linear_scan_loop(a, b) * w).sum(), (a, b))
    gs = torch.autograd.grad((blocks.linear_scan(a, b) * w).sum(), (a, b))
    gerr = max(((x - y).abs().max() / x.abs().max()).item() for x, y in zip(ga, gs))
    la = a.detach().log().requires_grad_()
    gl_ref = torch.autograd.grad((blocks.linear_scan_loop(la.exp(), b) * w).sum(), (la, b))
    gl = torch.autograd.grad((blocks.linear_scan(None, b, log_keep=la) * w).sum(), (la, b))
    gerr = max([gerr] + [((x - y).abs().max() / x.abs().max()).item() for x, y in zip(gl_ref, gl)])
    assert gerr < 1e-5, gerr
    # a fixed slow fade (20 s) over 3000 steps against float64: the log form keeps 2^k eps out of the products
    a20 = torch.full((1, 3000, 1), math.exp(-0.02 / 20.0))
    b20 = torch.randn(1, 3000, 1, generator=g) + 3.0
    h, ref = 0.0, []
    for t in range(3000):
        h = math.exp(-0.02 / 20.0) * h + b20[0, t, 0].double().item()
        ref.append(h)
    ref = torch.tensor(ref, dtype=torch.float64)
    e_prod = ((blocks.linear_scan(a20, b20)[0, :, 0].double() - ref).abs() / ref.abs()).max().item()
    la20 = torch.full((1, 3000, 1), -0.02 / 20.0)                # as the EMA bank passes it: log a, not a rounded
    e_log = (
        ((blocks.linear_scan(None, b20, log_keep=la20)[0, :, 0].double() - ref).abs() / ref.abs())
        .max()
        .item()
    )
    assert e_log < 2e-6, e_log
    return (f"worst relative error {worst:.1e}, gradients {gerr:.1e}; fixed 20 s fade, 3000 steps vs float64: "
            f"products {e_prod:.1e}, log form {e_log:.1e}")


def _old_slow_fades(x, fades_s=blocks.FADES_S):
    """The 24 Nov form: one causal T x T convolution (float64 here, as the reference)."""
    x = x.double()
    B, T, C = x.shape
    a = torch.tensor([math.exp(-blocks.TICK_PERIOD_S / f) for f in fades_s], dtype=x.dtype)
    k = (1 - a).view(-1, 1) * a.view(-1, 1) ** torch.arange(T - 1, -1, -1, dtype=x.dtype)
    w = k.repeat(C, 1).unsqueeze(1)
    s = F.conv1d(F.pad(x.transpose(1, 2), (T - 1, 0)), w, groups=C).view(B, C, len(fades_s), T)
    corr = 1 - a.view(-1, 1) ** torch.arange(1, T + 1, dtype=x.dtype)
    return (s / corr).permute(0, 3, 2, 1).reshape(B, T, len(fades_s) * C)


@check("EMA bank: scan == the old T x T convolution (float64) == loop == streaming fades_step")
def check_fades():
    torch.manual_seed(1)
    x = torch.randn(2, 700, 6) + 2.0
    ref = _old_slow_fades(x).float()
    scan, loop = blocks.slow_fades(x), blocks.slow_fades(x, is_scan_enabled=False)
    st, outs = None, []
    for t in range(x.shape[1]):
        st, o = blocks.fades_step(st, x[:, t], t)
        outs.append(o)
    stp = torch.stack(outs, 1)
    errs = [(y - ref).abs().max().item() for y in (scan, loop, stp)]
    # scan (log form) and step (exact 1 - a) are near the float64 values; the plain loop rounds a: 6e-6 at 700 steps
    assert errs[0] < 2e-6 and errs[2] < 5e-6 and errs[1] < 1e-5, errs
    assert (scan - stp).abs().max() < 5e-6
    return "max abs error vs float64, scan / loop / step: " + " / ".join(f"{e:.1e}" for e in errs)


# ----------------------------------------------------------------------------- D on SDPA
@check("D: SDPA layers equal nn.TransformerEncoderLayer / nn.MultiheadAttention with the same weights (train + eval)")
def check_tok_reference():
    m = model("tok")
    d = m.q.shape[1]
    layer = nn.TransformerEncoderLayer(d, 4, 2 * d, dropout=0.0, batch_first=True, norm_first=True)
    enc = nn.TransformerEncoder(layer, 2, enable_nested_tensor=False)
    mix = nn.TransformerEncoderLayer(d, 4, 2 * d, dropout=0.0, batch_first=True, norm_first=True)
    cross = nn.MultiheadAttention(d, 4, batch_first=True)
    sd = m.state_dict()
    for name, mod in (("enc", enc), ("mix", mix), ("cross", cross)):
        mod.load_state_dict({k[len(name) + 1:]: v for k, v in sd.items() if k.startswith(name + ".")}, strict=True)
    torch.manual_seed(2)
    N, S = 6, 22
    tok = torch.randn(N, S, d)
    t = torch.tensor([0, 3, 9, 10, 30, 60])
    ages = torch.cat([m.row_age, torch.zeros(4)])
    pad = ages.view(1, -1) > t.view(-1, 1).float()
    q = m.q.unsqueeze(0).expand(N, -1, -1)
    worst = 0.0
    for train in (True, False):
        for mod in (m, enc, mix, cross):
            mod.train(train)
        with torch.no_grad():
            h_ref = enc(tok, src_key_padding_mask=pad)
            g_ref = mix(cross(q, h_ref, h_ref, key_padding_mask=pad, need_weights=False)[0])
            h = m.enc(tok, ~pad)
            g = m.mix(blocks.mha(m.cross, q, h, ~pad))
        keep = ~pad                                           # padded token outputs are never read (keys masked)
        worst = max(worst, (h - h_ref).abs()[keep].max().item(), (g - g_ref).abs().max().item())
    assert worst < 1e-5, worst
    return f"max abs diff {worst:.1e}"


# ----------------------------------------------------------------------------- per arm
def _causal_diff(m, train):
    m.train(train)
    torch.manual_seed(3)
    x = torch.randn(3, 80, N_CH)
    x2 = x.clone()
    t0 = 50
    x2[0, t0 + 1:] = torch.randn(80 - t0 - 1, N_CH) * 5      # change the future of episode 0
    x2[0, t0 + 5, :3] = float("nan")
    x2[1] = torch.randn(80, N_CH)                             # change another batch member entirely
    with torch.no_grad():
        o1, o2 = m(None, x), m(None, x2)
    d0 = max((o1[k][0, :t0 + 1] - o2[k][0, :t0 + 1]).abs().max().item() for k in KEYS if k in o1)
    d2 = max((o1[k][2] - o2[k][2]).abs().max().item() for k in KEYS if k in o1)
    return d0, d2


@check("causality per arm: a new future (and NaN) or another batch member changes no earlier output (<= 1e-6)")
def check_causal():
    notes = []
    for arch in networks.ARCHS:
        m = model(arch)
        for train in (True, False):
            d0, d2 = _causal_diff(m, train)
            assert d0 <= 1e-6 and d2 <= 1e-6, (arch, train, d0, d2)
        notes.append(arch)
    # the check can fail: the non-causal attention reads the future
    d0, _ = _causal_diff(model("attn_full", attn_causal=False), False)
    assert d0 > 1e-3, f"non-causal attention passed the causality check ({d0})"
    return f"{len(notes)} arms, train and eval; non-causal attention caught (diff {d0:.2f})"


@check("streaming parity per arm: reset(B) + step(x_t) equals forward within 1e-5 over 650 steps (past 600)")
def check_parity():
    torch.manual_seed(4)
    x = torch.randn(2, 650, N_CH) * 1.5
    x[1, 100, 2] = float("nan")                               # a missing value is filled the same way in both forms
    notes = []
    for arch in STREAM:
        m = model(arch).eval()
        with torch.no_grad():
            ob, os_ = m(None, x), stream(m, x)
        d = maxdiff(ob, os_)
        assert d < 1e-5, (arch, d)
        notes.append(f"{arch} {d:.1e}")
    return ", ".join(notes)


@check("parity on small sigma and rare p: |d log sigma| and |d logit| < 1e-5, relative p error < 1e-4")
def check_parity_relative():
    torch.manual_seed(5)
    x = torch.randn(2, 120, N_CH)
    notes = []
    for arch in STREAM:
        m = model(arch).eval()
        ng = len(m.gauss_indices)
        with torch.no_grad():                                 # sigma ~ e^-6 (standardised), p ~ 1e-4
            m.heads.lin.bias[ng:2 * ng] -= 6.0
            m.heads.lin.bias[2 * ng:] -= 9.0
            ob, os_ = m(None, x), stream(m, x)
            pb, ps = torch.sigmoid(ob["logit"]), torch.sigmoid(os_["logit"])
        dls = (ob["logsig_raw"] - os_["logsig_raw"]).abs().max().item()
        dlg = (ob["logit"] - os_["logit"]).abs().max().item()
        rp = ((pb - ps).abs() / pb).max().item()
        assert ob["logsig_raw"].mean() < -4 and pb.mean() < 1e-3, arch
        assert dls < 1e-5 and dlg < 1e-5 and rp < 1e-4, (arch, dls, dlg, rp)
        notes.append(f"{arch} {max(dls, dlg):.1e}")
    return ", ".join(notes)


@check("reset per arm: a second episode after reset(B) equals a fresh forward (same and new B); a skipped reset is caught; "
       "step before reset raises; mixture heads stream too")
def check_reset():
    torch.manual_seed(10)
    x1, x2, x3 = torch.randn(2, 90, N_CH), torch.randn(2, 70, N_CH) * 2, torch.randn(3, 40, N_CH)
    notes = []
    for arch in STREAM:
        m = model(arch).eval()
        try:
            networks.build(cfg(arch), 0).step(x1[:, 0])
            raise AssertionError(f"{arch}: step before reset did not raise")
        except RuntimeError:
            pass
        with torch.no_grad():
            stream(m, x1)
            d3 = maxdiff(m(None, x3), stream(m, x3))          # reset to a new batch size
            stream(m, x1)
            d2 = maxdiff(m(None, x2), stream(m, x2))          # reset after a full episode on the same B
            outs = [m.step(x2[:, t]) for t in range(x2.shape[1])]   # no reset: the state of x2 carries on
            leak = maxdiff(m(None, x2), {k: torch.stack([o[k] for o in outs], 1) for k in outs[0]})
        assert d2 < 1e-5 and d3 < 1e-5, (arch, d2, d3)
        assert leak > 1e-3, f"{arch}: a skipped reset was not seen ({leak:.1e})"
        notes.append(f"{arch} leak {leak:.2f}")
    for arch in ("tcn_store", "lru_wide", "tok"):               # mixture heads (c.mdn = 3): every output key streams
        torch.manual_seed(0)
        mixture_config = replace(cfg(arch), mdn=3)
        m = networks.build(mixture_config, 0).eval()
        with torch.no_grad():
            ob, os_ = m(None, x1), stream(m, x1)
        keys = ("mu", "logsig", "logit", "logit_pi", "mu_m", "logsig_m_raw")
        assert all(k in ob for k in keys), sorted(ob)
        d = maxdiff(ob, os_, keys)
        assert d < 1e-5, (arch, "mdn", d)
    return "reset clean for all arms; without reset outputs move: " + ", ".join(notes)


@check("scan=False (the G0 fallback loop) gives the same forward as the scan for every arm")
def check_fallback():
    torch.manual_seed(6)
    x = torch.randn(2, 200, N_CH)
    worst = 0.0
    for arch in networks.ARCHS:
        a, b = model(arch).eval(), model(arch, scan=False).eval()
        b.load_state_dict(a.state_dict())
        with torch.no_grad():
            worst = max(worst, maxdiff(a(None, x), b(None, x)))
    assert worst < 1e-5, worst
    return f"max abs diff {worst:.1e}"


@check("NaN safety per arm: NaN / inf frames and NaN labels give a finite loss and finite gradients (sigma floor on)")
def check_nan_backward():
    torch.manual_seed(7)
    x = torch.randn(2, 60, N_CH)
    x[0, 10:13, 1] = float("nan")
    x[1, 20, 4] = float("inf")
    x[1, 30, 5] = -float("inf")
    y = torch.randn(2, 60, len(KINDS))
    y[..., 1] = (y[..., 1] > 0).float()
    y[..., 4] = (y[..., 4] > 1).float()
    y[0, 5:9] = float("nan")
    y[1, :, 2] = float("nan")                                 # a head with no label at all in one episode
    notes = []
    for arch in networks.ARCHS:
        m = model(arch, sigma_floor=[0.05, 0.05, 0.05])
        m.train()
        if arch.startswith("lru"):                            # fades at the a -> 1 clamp: sqrt(1 - a^2) near 0
            with torch.no_grad():
                for blk in m.blocks:
                    blk.log_lam[: blk.log_lam.numel() // 2] = 30.0
        o = m(None, x)
        loss, _ = losses.loss(m, o, y)
        loss.backward()
        bad = [n for n, p in m.named_parameters() if p.grad is not None and not torch.isfinite(p.grad).all()]
        assert torch.isfinite(loss) and not bad, (arch, loss.item(), bad[:3])
        notes.append(arch)
    return f"{len(notes)} arms finite"


# ----------------------------------------------------------------------------- bf16
@check("bf16: slow fades (T >= 10.3 s) stay float32 under autocast: EMA bank, LRU fade a, GRU gates, stores, heads")
def check_bf16():
    a103 = math.exp(-0.02 / 10.3)
    assert torch.tensor(a103).bfloat16().item() == 1.0       # the danger: bf16 rounds this fade to "never forget"
    fades = (10.3, 15.0, 20.0)
    x = torch.zeros(1, 501, 1, dtype=torch.bfloat16)
    x[0, 0, 0] = 1.0                                          # an impulse, exact in bf16
    with torch.autocast("cpu", dtype=torch.bfloat16):
        s = blocks.slow_fades(x, fades)
    assert s.dtype == torch.float32
    for i, T in enumerate(fades):
        a = math.exp(-0.02 / T)
        want = (1 - a) * a ** 500 / (1 - a ** 501)            # the impulse 10 s later
        got = s[0, 500, i].item()
        assert abs(got / want - 1) < 1e-4, (T, got, want)
    # LRU: a unit set to a 20 s fade at its start gate
    for arch in ("lru", "lru_wide"):
        blk = model(arch).blocks[0]
        r0 = 0.5 if arch == "lru" else 0.25
        with torch.no_grad():
            blk.gate_a.weight.zero_()
            blk.gate_a.bias.fill_(math.log(r0 / (1 - r0)))
            lam = math.exp(-0.02 / 20.0) ** (1 / (blk.gate_exponent * r0))
            blk.log_lam.fill_(math.log(lam / (1 - lam)))
            u = torch.randn(1, 5, blk.gate_a.in_features).bfloat16()
            with torch.autocast("cpu", dtype=torch.bfloat16):
                a, v = blk.coeffs(u)
        assert a.dtype == torch.float32 and v.dtype == torch.float32
        assert (a < 1).all() and (a - math.exp(-0.001)).abs().max() < 1e-6, (arch, a.max().item())
    # mtgru_spread: the slowest unit starts at z = 1 - 0.02/20 = 0.999
    m = model("mtgru_spread")
    hs = m.slow.hidden_size
    z = torch.sigmoid(m.slow.bias_ih_l0[hs:2 * hs] + m.slow.bias_hh_l0[hs:2 * hs])
    assert abs(z[-1].item() - 0.999) < 1e-6 and abs(z[0].item() - 0.9) < 1e-6, (z[0].item(), z[-1].item())
    # every arm: GRUs, stores and heads see and give float32 under autocast; the forward stays finite
    torch.manual_seed(8)
    x = torch.randn(2, 64, N_CH)
    for arch in networks.ARCHS:
        m = model(arch).eval()
        seen = []
        mods = [m.heads] + [
            getattr(m, n)
            for n in ("fast", "slow", "store")
            if isinstance(getattr(m, n, None), (nn.GRU, networks.EvidenceStore))
        ]
        hooks = [mod.register_forward_hook(lambda mod, i, o, seen=seen: seen.append(
            (mod, i[0].dtype, (o[0] if isinstance(o, tuple) else o if torch.is_tensor(o) else o["mu"]).dtype)))
            for mod in mods]
        with torch.no_grad(), torch.autocast("cpu", dtype=torch.bfloat16):
            o = m(None, x)
            m.reset(2)
            os_ = m.step(x[:, 0])
        for h in hooks:
            h.remove()
        # The store may read a bf16 matmul output, but it accumulates in float32.
        assert seen and all(o == torch.float32 for _, _, o in seen), (arch, seen)
        assert all(
            i == torch.float32 for mod, i, _ in seen if not isinstance(mod, networks.EvidenceStore)
        ), (arch, seen)
        assert {type(mod) for mod, _, _ in seen} == {type(mod) for mod in mods}, (arch, seen)
        assert o["logsig"].dtype == torch.float32 and os_["logit"].dtype == torch.float32, arch
        assert all(torch.isfinite(o[k]).all() for k in KEYS if k in o), arch
    return "bf16 rounds exp(-0.02/10.3) to 1.0; nets keep it: impulse after 10 s matches fp32 for T = 10.3 / 15 / 20 s"


# ----------------------------------------------------------------------------- arms' own maths
@check("tcn_store: the stores are running sums P = 1 + sum w, b = sum w z (read b/P, 1/sqrt P, log P)")
def check_store():
    st = networks.EvidenceStore(4, 3)
    torch.manual_seed(9)
    h = torch.randn(2, 30, 4)
    out = st(h)
    w = F.softplus(st.w(h))
    P = 1 + w.cumsum(1)
    b = (w * st.z(h)).cumsum(1)
    want = torch.cat([b / P, P.rsqrt(), P.log()], -1)
    assert (out - want).abs().max() < 1e-6
    assert (out[..., 3:6] <= 1).all() and (out[..., 3:6].diff(dim=1) <= 1e-7).all()   # 1/sqrt(P) only falls
    return "stores = closed form; posterior spread never grows"


@check("lru_wide: same start fades as lru, the gate reaches 4x faster fades (lru 2x)")
def check_lru_wide():
    for arch, top in (("lru", 2.0), ("lru_wide", 4.0)):
        blk = model(arch).blocks[0]
        la0 = (
            blk.gate_exponent * torch.sigmoid(blk.gate_a.bias) * F.logsigmoid(blk.log_lam)
        )  # weights' part ~ 0 at u = 0
        la1 = blk.gate_exponent * F.logsigmoid(blk.log_lam)  # r = 1
        ratio = (la1 / la0).median().item()
        assert abs(ratio - top) < 0.1 * top, (arch, ratio)
        tau0 = (-0.02 / la0).detach()
        assert 0.1 < tau0.min() and tau0.max() < 40, (arch, tau0.min().item(), tau0.max().item())
    return "fastest fade / start fade: lru 2x, lru_wide 4x; start fades within 0.2-20 s"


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
