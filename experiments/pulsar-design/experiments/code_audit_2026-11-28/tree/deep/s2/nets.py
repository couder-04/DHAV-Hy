"""Stage 2 candidate networks (24 Nov design, page 12; build contract D, 25 Nov): sequence models with memory over seconds.

All arms take the same inputs as guesser.SequenceGuesser, forward(f12, ch, act) on whole padded episodes
(B, T, ...), but read only ch (the per-step channel stream from features.py, any channel count c.n_ch; f12 may be
empty or None), and return the same per-step outputs (mu, logsig, logsig_raw, logit), so train.py, the loss, the
per-guess selection and the report are shared with H1. All are causal: the output at step t only uses steps <= t.

Every arm also streams: reset(B) once per episode, then step(x_t) with one frame (B, n_ch) per policy step. The
streamed outputs equal forward() to 1e-5 (tests/s2/test_nets.py). That is the form the robot runs.

  A  tcn           raw stream -> 4 dilated causal convs (receptive field 31 steps = 0.62 s) + 4 slow averages (0.25-5 s)
  A+ tcn_store     A + learned evidence stores: P = 1 + sum w, b = sum w z; reads b/P, 1/sqrt(P), log P
  B  mtgru         raw stream -> causal conv -> fast GRU -> slow GRU (update gate starts near "keep": long memory)
  B+ mtgru_spread  B with the slow gate spread per unit: fades log-uniform 0.2-20 s at the start
  C  lru           raw stream -> 3 gated diagonal-recurrence blocks (a learned fade per unit, gated by the input)
  C+ lru_wide      C with the gate range doubled: the input gate can make a fade 4x faster than its start, not 2x
  D  tok           22 tokens per step (10 F1 rows, 8 F2 rows, 4 slow averages) -> 2 attention layers -> 8 group queries
  -  mlp5          baseline: the 5 newest frames -> MLP (no memory past 0.1 s)
  -  attn_full     offline reference: causal self-attention over the whole episode (cost grows with T)

Precision (contract C): recurrences, averages, the fade coefficients and the heads (log sigma) run in float32 with
autocast switched off, so bf16 never rounds a slow fade a = exp(-0.02 / T) to 1.0 (that happens for T >= 10.3 s).
Matmuls and convolutions outside those parts may run in bf16 under autocast.

Size: the screen arms are sized to 0.40 M weights (TARGET, within TOL) for the actual channel count and heads, by
one width scale per arm (solve_scale). The scale is written into c.extra["scale"], so a checkpoint rebuilds the same
shapes. extra["scale"] = 1.0 gives the 24 Nov sizes (round 1c checkpoints).

Simplified against the reports (to keep one shared head, so only the trunk differs): one Heads layer for all
guesses (no grouped heads), no H5 next-frame head, Gaussian or mixture heads as in H1 (no histogram heads).
"""
from dataclasses import dataclass, replace
import functools
import json
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from deep.s2 import guesser as GS
from deep.s1 import sense

DT = 0.02                                       # one policy step
FADES_S = (0.25, 1.0, 2.5, 5.0)
TARGET, TOL = 400_000, 0.05                     # screen arms: weights within 5 % of 0.40 M


# ----------------------------------------------------------------------------- fp32 recurrences
def no_amp(x):
    """Context with autocast off on x's device: what runs inside stays float32."""
    return torch.autocast(device_type=x.device.type, enabled=False)


def _loop_ref(a, b, h0=None):
    """Reference: h_t = a_t h_{t-1} + b_t along dim 1, h_{-1} = h0 (or 0). One Python step per t (slow, exact order)."""
    with no_amp(b):
        a, b = torch.broadcast_tensors(a.float(), b.float())
        h = torch.zeros_like(b[:, 0]) if h0 is None else h0.float().expand_as(b[:, 0])
        hs = []
        for t in range(b.shape[1]):
            h = a[:, t] * h + b[:, t]
            hs.append(h)
        return torch.stack(hs, 1)


def linear_scan(a, b, h0=None, log_a=None):
    """Same recurrence as _loop_ref as an associative scan (Hillis-Steele): log2(T) passes, float32.

    Element t holds the map h -> A h + B. Joining it with the element d steps earlier gives
    A = A_t A_{t-d}, B = A_t B_{t-d} + B_t. After the passes B_t = h_t.
    With log_a (log a, <= 0) the products are sums of logs and A = exp(sum): repeated float32 products of a slow
    fade (a near 1) lose about 2^k eps after k passes (3e-5 at 512 steps); the log form loses about k eps."""
    with no_amp(b):
        if log_a is not None:
            la, b = torch.broadcast_tensors(log_a.float(), b.float())
            la = la.contiguous()
        else:
            a, b = torch.broadcast_tensors(a.float(), b.float())
        if h0 is not None:
            a0 = la[:, :1].exp() if log_a is not None else a[:, :1]
            b = torch.cat([b[:, :1] + a0 * h0.float().unsqueeze(1), b[:, 1:]], 1)
        T, d = b.shape[1], 1
        while d < T:
            if log_a is not None:
                b = torch.cat([b[:, :d], b[:, d:] + la[:, d:].exp() * b[:, :-d]], 1)
                if 2 * d < T:                          # the last pass needs no new A
                    la = torch.cat([la[:, :d], la[:, d:] + la[:, :-d]], 1)
            else:
                b = torch.cat([b[:, :d], b[:, d:] + a[:, d:] * b[:, :-d]], 1)
                if 2 * d < T:
                    a = torch.cat([a[:, :d], a[:, d:] * a[:, :-d]], 1)
            d *= 2
        return b


def recur(a, b, scan=True, log_a=None):
    """h_t = a_t h_{t-1} + b_t: the scan, or the loop (scan=False, the G0 fallback). log_a: see linear_scan."""
    if scan:
        return linear_scan(a, b, log_a=log_a)
    return _loop_ref(log_a.exp() if a is None else a, b)


# ----------------------------------------------------------------------------- slow averages (EMA bank)
def _fade_log_a(fades_s, device):
    return torch.tensor([-DT / f for f in fades_s], device=device, dtype=torch.float32)     # log a, (n_f,)


def slow_fades(x, fades_s=FADES_S, scan=True):
    """Bias-corrected exponential averages of x (B, T, C) over each fade: (B, T, n_fade * C), fade-major. Causal.

    s_t = a s_{t-1} + (1 - a) x_t, out_t = s_t / (1 - a^(t+1)), as a scan in float32 (no T x T convolution)."""
    with no_amp(x):
        x = x.float()
        B, T, C = x.shape
        la = _fade_log_a(fades_s, x.device)
        nf = len(fades_s)
        b = (-torch.expm1(la)).view(1, 1, nf, 1) * x.unsqueeze(2)                 # (1 - a) x, exact for a near 1
        s = recur(None, b.reshape(B, T, nf * C), scan, log_a=la.repeat_interleave(C).view(1, 1, nf * C))
        corr = -torch.expm1(la.view(1, nf) * torch.arange(1, T + 1, device=x.device, dtype=torch.float32).view(T, 1))
        return (s.view(B, T, nf, C) / corr.view(1, T, nf, 1)).reshape(B, T, nf * C)


def fades_step(st, x, t, fades_s=FADES_S):
    """One step of slow_fades: st (B, n_f * C) or None at t = 0, x (B, C) -> (new state, output)."""
    with no_amp(x):
        x = x.float()
        la = _fade_log_a(fades_s, x.device)
        nf, C = len(fades_s), x.shape[1]
        k = (-torch.expm1(la)).repeat_interleave(C)                            # 1 - a, exact for a near 1
        xx = x.repeat(1, nf)                                                    # fade-major, as slow_fades
        # s + (1 - a)(x - s): the same recurrence, but a near 1 is not rounded to float32 (a fixed rounding of a
        # adds up over steps: 6e-6 at 700 steps for the 5 s fade; this form stays at the scan's 1e-6)
        st = k * xx if st is None else st + k * (xx - st)
        corr = (-torch.expm1(la * (t + 1))).repeat_interleave(C)
        return st, st / corr


def log_age(B, T, device, dtype=torch.float32):
    """log(1 + seconds since the episode start), (B, T, 1): tells the net how much history it has."""
    t = torch.arange(T, device=device, dtype=dtype) * DT
    return torch.log1p(t).view(1, T, 1).expand(B, T, 1)


def age_step(B, t, device, dtype=torch.float32):
    return torch.full((B, 1), math.log1p(t * DT), device=device, dtype=dtype)


# ----------------------------------------------------------------------------- building blocks
class CausalConv(nn.Module):
    def __init__(self, c_in, c_out, k, dilation=1, groups=1):
        super().__init__()
        self.pad = (k - 1) * dilation
        self.conv = nn.Conv1d(c_in, c_out, k, dilation=dilation, groups=groups)

    def forward(self, x):                       # (B, T, C) -> (B, T, C_out)
        y = self.conv(F.pad(x.transpose(1, 2), (self.pad, 0)))
        return y.transpose(1, 2)

    def zero_state(self, B, ref):
        return ref.new_zeros(B, self.conv.in_channels, self.pad)

    def step(self, x, buf):                     # x (B, C), buf (B, C, pad) = the last pad inputs -> (B, C_out), buf
        w = torch.cat([buf.to(x.dtype), x.unsqueeze(-1)], -1)                # (B, C, pad + 1): one output exactly
        return self.conv(w)[..., 0], w[..., 1:]


def gather_rows(x, ages):
    """Rows of x (B, T, C) delayed by each age (frames back): (B, T, R, C); older than the start -> 0."""
    T = x.shape[1]
    idx = torch.arange(T, device=x.device).view(T, 1) - ages.long().view(1, -1)               # (T, R)
    return x[:, idx.clamp_min(0)] * (idx >= 0).view(1, T, -1, 1).to(x.dtype)


def ring_rows(buf, x, ages, t):
    """Streaming gather_rows: buf (B, D, C) of the last D frames (newest last) -> new buf, rows (B, R, C)."""
    buf = torch.cat([buf[:, 1:], x.unsqueeze(1).to(buf.dtype)], 1)
    D = buf.shape[1]
    ok = (ages.long() <= t).to(buf.dtype).view(1, -1, 1)
    return buf, buf[:, D - 1 - ages.long()] * ok


def mha(m: nn.MultiheadAttention, xq, xkv, keep=None, causal=False):
    """nn.MultiheadAttention's weights through F.scaled_dot_product_attention (fused kernels).
    keep (N, S) bool: True = this key may be read (the opposite of key_padding_mask)."""
    E, H = m.embed_dim, m.num_heads
    W, bias = m.in_proj_weight, m.in_proj_bias
    q = F.linear(xq, W[:E], bias[:E])
    k = F.linear(xkv, W[E:2 * E], bias[E:2 * E])
    v = F.linear(xkv, W[2 * E:], bias[2 * E:])
    N, L, S = xq.shape[0], xq.shape[1], xkv.shape[1]
    q, k, v = (z.reshape(N, -1, H, E // H).transpose(1, 2) for z in (q, k, v))
    mask = None if keep is None else keep.view(N, 1, 1, S)
    o = F.scaled_dot_product_attention(q, k, v, attn_mask=mask, is_causal=causal and mask is None)
    return m.out_proj(o.transpose(1, 2).reshape(N, L, E))


class PreNormLayer(nn.Module):
    """nn.TransformerEncoderLayer(norm_first=True, dropout=0, relu) with the same weight names, on SDPA."""

    def __init__(self, d, n_head, ff):
        super().__init__()
        self.self_attn = nn.MultiheadAttention(d, n_head, batch_first=True)
        self.linear1, self.linear2 = nn.Linear(d, ff), nn.Linear(ff, d)
        self.norm1, self.norm2 = nn.LayerNorm(d), nn.LayerNorm(d)

    def ff(self, x):
        return x + self.linear2(F.relu(self.linear1(self.norm2(x))))

    def forward(self, x, keep=None, causal=False):
        a = self.norm1(x)
        return self.ff(x + mha(self.self_attn, a, a, keep, causal))

    def step(self, x, kv):
        """x (B, 1, d), kv = (K, V) of all earlier steps (B, H, t, d_h) or None -> output, new kv. Causal only."""
        m = self.self_attn
        E, H = m.embed_dim, m.num_heads
        a = self.norm1(x)
        q, k, v = F.linear(a, m.in_proj_weight, m.in_proj_bias).chunk(3, -1)
        q, k, v = (z.reshape(x.shape[0], 1, H, E // H).transpose(1, 2) for z in (q, k, v))
        if kv is not None:
            k, v = torch.cat([kv[0], k], 2), torch.cat([kv[1], v], 2)
        o = F.scaled_dot_product_attention(q, k, v)
        o = m.out_proj(o.transpose(1, 2).reshape(x.shape[0], 1, E))
        return self.ff(x + o), (k, v)


class Encoder(nn.Module):
    """Holds layers under the name nn.TransformerEncoder uses, so 24 Nov checkpoints of D still load."""

    def __init__(self, layers):
        super().__init__()
        self.layers = nn.ModuleList(layers)

    def forward(self, x, keep=None, causal=False):
        for layer in self.layers:
            x = layer(x, keep, causal)
        return x


def scale_of(c, s=None):
    """The width scale: s if given, else c.extra["scale"] (written by build), else 1 (the 24 Nov sizes).
    So a class built straight from a saved cfg, not through build(), gets the same shapes."""
    return float(c.extra.get("scale", 1.0) if s is None else s)


def _r(x, m=1):
    return max(m, int(round(x / m)) * m)


# ----------------------------------------------------------------------------- shared base
class Base(nn.Module):
    """Scalers, channel normalisation, heads and the streaming frame shared by every arm."""

    def __init__(self, c: GS.Cfg, n_f12, n_trunk):
        super().__init__()
        self.c = c
        self.scan = bool(c.extra.get("scan", True))         # False: the loop (_loop_ref), the G0 fallback
        self.sc = GS.Scalers(n_f12, len(c.kinds), c.n_next, c.n_act)
        self.register_buffer("ch_m", torch.zeros(c.n_ch))
        self.register_buffer("ch_s", torch.ones(c.n_ch))
        self.g = [i for i, k in enumerate(c.kinds) if k == "gauss"]
        self.b = [i for i, k in enumerate(c.kinds) if k == "bern"]
        self.heads = GS.Heads(n_trunk, c.kinds, c.mdn)
        self._st, self._t = None, 0

    def chn(self, ch):
        return torch.nan_to_num((ch - self.ch_m) / self.ch_s, nan=0.0).clamp(-10, 10)

    def head(self, h):
        """Heads in float32 (log sigma and logits are never bf16)."""
        with no_amp(h):
            return self.heads(h.float())

    def forward(self, f12, ch, act=None):
        return self.head(self.trunk(self.chn(ch)))

    def reset(self, B, device=None):
        """Start B new episodes (streaming). The state lives on the model, not in the state dict."""
        p = next(self.parameters())
        ref = torch.zeros((), device=device or p.device, dtype=torch.float32)
        self._st, self._t = self.zero_state(B, ref), 0

    def step(self, x, act=None):
        """One frame per episode, x (B, n_ch) raw channels -> head outputs (B, ...) for this step, as forward()[:, t]."""
        if self._st is None:
            raise RuntimeError("call reset(B) before step()")
        h, self._st = self.trunk_step(self.chn(x), self._st, self._t)
        self._t += 1
        return self.head(h)

    @torch.no_grad()
    def predict(self, f12, ch, act=None):
        return GS.to_units(self, self.forward(f12, ch, act))

    @torch.no_grad()
    def predict_step(self, x, act=None):
        return GS.to_units(self, self.step(x, act))


# ----------------------------------------------------------------------------- A: TCN (+ stores)
class EvidenceStore(nn.Module):
    """Learned evidence stores (the Bayes form for a constant read through Gaussian evidence):
    w_t = softplus(.) >= 0 (how much this step counts, by event, not by frame), z_t = a reading,
    P_t = 1 + sum w, b_t = sum w z (cumulative sums in float32); reads b/P, 1/sqrt(P), log P."""

    def __init__(self, n_in, n_store):
        super().__init__()
        self.w, self.z = nn.Linear(n_in, n_store), nn.Linear(n_in, n_store)
        with torch.no_grad():
            self.w.bias.fill_(-4.0)                          # start: each frame adds ~0.02, i.e. ~1 per second

    def _wz(self, h):
        w = F.softplus(self.w(h.float()))
        return w, w * self.z(h.float())

    @staticmethod
    def _read(P, b):
        return torch.cat([b / P, P.rsqrt(), P.log()], -1)

    def forward(self, h):                       # (B, T, n_in) -> (B, T, 3 n_store)
        with no_amp(h):
            w, wz = self._wz(h)
            return self._read(1.0 + w.cumsum(1), wz.cumsum(1))

    def step(self, h, st):                      # h (B, n_in), st (P, b) or None
        with no_amp(h):
            w, wz = self._wz(h)
            P, b = (1.0 + w, wz) if st is None else (st[0] + w, st[1] + wz)
            return self._read(P, b), (P, b)


class TCN(Base):
    """A: dilated causal convs (fast) + slow averages (slow) -> fusion -> heads. With n_store > 0: tcn_store."""

    def __init__(self, c, n_f12, s=None, n_store=0):         # s = 1: d 144, slow 96, fuse 256 (~403k at 60 ch)
        s = scale_of(c, s)
        d, slow, fuse = _r(144 * s), _r(96 * s), _r(256 * s)
        super().__init__(c, n_f12, fuse)
        self.stem = nn.Linear(c.n_ch, d)
        self.blocks = nn.ModuleList(CausalConv(d, d, 3, dil) for dil in (1, 2, 4, 8))
        self.norms = nn.ModuleList(nn.LayerNorm(d) for _ in range(4))
        self.deriv = CausalConv(c.n_ch, 32, 3)
        self.slow = GS.mlp((4 * c.n_ch + 1, 128, slow), "elu", last_act=True)
        self.store = EvidenceStore(d, n_store) if n_store else None
        self.fuse = GS.mlp((d + 32 + slow + 3 * n_store, fuse), "elu", last_act=True)

    def trunk(self, x):
        h = self.stem(x)
        for conv, norm in zip(self.blocks, self.norms):
            h = norm(h + F.gelu(conv(h)))                          # residual: the receptive field grows 1+2(1+2+4+8)=31
        s = self.slow(torch.cat([slow_fades(x, scan=self.scan), log_age(*x.shape[:2], x.device)], -1))
        parts = [h, F.gelu(self.deriv(x)), s] + ([self.store(h)] if self.store is not None else [])
        return self.fuse(torch.cat(parts, -1))

    def zero_state(self, B, ref):
        return {"conv": [blk.zero_state(B, ref) for blk in self.blocks],
                "deriv": self.deriv.zero_state(B, ref), "fade": None, "store": None}

    def trunk_step(self, x, st, t):
        h = self.stem(x)
        bufs = []
        for conv, norm, buf in zip(self.blocks, self.norms, st["conv"]):
            y, buf = conv.step(h, buf)
            h = norm(h + F.gelu(y))
            bufs.append(buf)
        fade, sf = fades_step(st["fade"], x, t)
        s = self.slow(torch.cat([sf, age_step(x.shape[0], t, x.device)], -1))
        dv, dbuf = self.deriv.step(x, st["deriv"])
        parts = [h, F.gelu(dv), s]
        store = None
        if self.store is not None:
            rd, store = self.store.step(h, st["store"])
            parts.append(rd)
        return self.fuse(torch.cat(parts, -1)), {"conv": bufs, "deriv": dbuf, "fade": fade, "store": store}


class TCNStore(TCN):
    def __init__(self, c, n_f12, s=None, n_store=16):
        super().__init__(c, n_f12, s, n_store)


# ----------------------------------------------------------------------------- B: multi-timescale GRU
class MTGRU(Base):
    """B: fast GRU on conv features, slow GRU on [features, fast state]; slow update gate starts near keep.

    PyTorch GRU: h' = (1 - z) n + z h, gates (r, z, n). z ~ sigmoid(b) near 1 keeps memory ~ 1/(1-z) steps.
    spread=False: every slow unit starts at 100 steps (2 s). spread=True (mtgru_spread): unit i starts at a fade
    tau_i log-spaced over 0.2 ... 20 s (evenly in log, so the whole range is covered at any width)."""

    def __init__(self, c, n_f12, s=None, slow_keep_steps=100.0, spread=False):   # s = 1: d 96, hf 152, hs 152 (~400k)
        s = scale_of(c, s)
        d, hf, hs = _r(96 * s), _r(152 * s), _r(152 * s)
        super().__init__(c, n_f12, 128)
        self.stem = nn.Linear(c.n_ch + 1, d)
        self.conv = CausalConv(d, d, 5)
        self.fast = nn.GRU(d, hf, batch_first=True)
        self.slow = nn.GRU(d + hf, hs, batch_first=True)
        self.out = GS.mlp((hf + hs, 128), "elu", last_act=True)
        with torch.no_grad():
            if spread:
                tau = torch.exp(torch.linspace(math.log(0.2), math.log(20.0), hs))
                bz = torch.log(tau / DT - 1.0)                     # z = 1 - DT / tau at the start
            else:
                bz = torch.full((hs,), math.log(slow_keep_steps - 1.0))   # z = 1 - 1/slow_keep_steps at the start
            for name in ("bias_ih_l0", "bias_hh_l0"):
                getattr(self.slow, name)[hs:2 * hs].copy_(bz.to(getattr(self.slow, name)) / 2)

    def _feat(self, x, age):
        return F.gelu(self.stem(torch.cat([x, age], -1)))

    def trunk(self, x):
        h = F.gelu(self.conv(self._feat(x, log_age(*x.shape[:2], x.device))))
        with no_amp(h):                                            # GRU gates in float32 (slow z up to 0.999)
            h = h.float()
            hf, _ = self.fast(h)
            hs, _ = self.slow(torch.cat([h, hf], -1))
        return self.out(torch.cat([hf, hs], -1))

    def zero_state(self, B, ref):
        return {"conv": self.conv.zero_state(B, ref), "hf": None, "hs": None}

    def trunk_step(self, x, st, t):
        y, buf = self.conv.step(self._feat(x, age_step(x.shape[0], t, x.device)), st["conv"])
        h = F.gelu(y)
        with no_amp(h):
            h = h.float().unsqueeze(1)
            hf, hf_n = self.fast(h, st["hf"])
            hs, hs_n = self.slow(torch.cat([h, hf], -1), st["hs"])
        return self.out(torch.cat([hf, hs], -1)[:, 0]), {"conv": buf, "hf": hf_n, "hs": hs_n}


class MTGRUSpread(MTGRU):
    def __init__(self, c, n_f12, s=None):
        super().__init__(c, n_f12, s, spread=True)


# ----------------------------------------------------------------------------- C: gated diagonal recurrence
class LRUBlock(nn.Module):
    """Gated diagonal recurrence (RG-LRU style): h_t = a_t h_{t-1} + sqrt(1 - a_t^2) (i_t x_t), a_t = lam^(c r_t).

    r_t = sigmoid(gate) in (0, 1). lam is set so a = a0 at the start gate r0, i.e. log a_t = (r_t / r0) log a0:
    the gate can make a fade up to 1/r0 times faster than its start and arbitrarily slower.
    lru: c 8, r0 0.5 (2x). lru_wide: c 16, r0 0.25 (4x, the range doubled), same start fades."""

    def __init__(self, d, ff, c_gate=8.0, r0=0.5):
        super().__init__()
        self.conv = CausalConv(d, d, 4, groups=d)
        self.gate_a, self.gate_i = nn.Linear(d, d), nn.Linear(d, d)
        # start fades log-uniform in 0.2 ... 20 s: lam = a0^(1 / (c r0))
        tau = torch.exp(torch.empty(d).uniform_(math.log(0.2), math.log(20.0)))
        lam = torch.exp(-DT / tau) ** (1.0 / (c_gate * r0))
        self.log_lam = nn.Parameter(torch.log(lam / (1 - lam)))
        self.c_gate = c_gate
        if r0 != 0.5:
            with torch.no_grad():
                self.gate_a.bias.add_(math.log(r0 / (1 - r0)))     # sigmoid(gate) starts near r0
        self.ffn = GS.mlp((d, ff, d), "elu")
        self.n1, self.n2 = nn.LayerNorm(d), nn.LayerNorm(d)

    def log_coeffs(self, u):
        """(log a, v) in float32 with autocast off: a slow a must not round to 1."""
        with no_amp(u):
            u = u.float()
            log_a = self.c_gate * torch.sigmoid(self.gate_a(u)) * F.logsigmoid(self.log_lam.float())   # log a <= 0
            log_a = log_a.clamp(max=-1e-6)                                 # a < 1 in float32 too
            v = torch.sqrt((-torch.expm1(2 * log_a)).clamp_min(1e-12)) * torch.sigmoid(self.gate_i(u)) * u  # 1 - a^2
            return log_a, v

    def coeffs(self, u):
        """(a, v) in float32."""
        log_a, v = self.log_coeffs(u)
        return log_a.exp(), v

    def _ff(self, x):
        return x + self.ffn(self.n2(x))

    def forward(self, x, scan=True):
        log_a, v = self.log_coeffs(self.conv(self.n1(x)))
        return self._ff(x + recur(None, v, scan, log_a=log_a))

    def zero_state(self, B, ref):
        return {"conv": self.conv.zero_state(B, ref), "h": None}

    def step(self, x, st):
        u, buf = self.conv.step(self.n1(x), st["conv"])
        log_a, v = self.log_coeffs(u)
        with no_amp(v):                                  # a h = h + (a - 1) h: a near 1 is not rounded
            h = v if st["h"] is None else st["h"] + torch.expm1(log_a) * st["h"] + v
        return self._ff(x + h), {"conv": buf, "h": h}


class LRU(Base):
    """C: 3 gated diagonal-recurrence blocks; heads read the first and the last block."""

    def __init__(self, c, n_f12, s=None, c_gate=8.0, r0=0.5):         # s = 1: d 150, ff 224 (~403k)
        s = scale_of(c, s)
        d, ff = _r(150 * s), _r(224 * s)
        super().__init__(c, n_f12, 128)
        self.stem = nn.Linear(c.n_ch + 1, d)
        self.blocks = nn.ModuleList(LRUBlock(d, ff, c_gate, r0) for _ in range(3))
        self.out = GS.mlp((2 * d, 128), "elu", last_act=True)

    def trunk(self, x):
        h = self.stem(torch.cat([x, log_age(*x.shape[:2], x.device)], -1))
        h1 = self.blocks[0](h, self.scan)
        h3 = self.blocks[2](self.blocks[1](h1, self.scan), self.scan)
        return self.out(torch.cat([h1, h3], -1))

    def zero_state(self, B, ref):
        return [blk.zero_state(B, ref) for blk in self.blocks]

    def trunk_step(self, x, st, t):
        h = self.stem(torch.cat([x, age_step(x.shape[0], t, x.device)], -1))
        h1, s0 = self.blocks[0].step(h, st[0])
        h2, s1 = self.blocks[1].step(h1, st[1])
        h3, s2 = self.blocks[2].step(h2, st[2])
        return self.out(torch.cat([h1, h3], -1)), [s0, s1, s2]


class LRUWide(LRU):
    def __init__(self, c, n_f12, s=None):
        super().__init__(c, n_f12, s, c_gate=16.0, r0=0.25)


# ----------------------------------------------------------------------------- D: tokens per step
def sense_thin(c):
    return c.extra.get("thin_every", 5)


class Tokens(Base):
    """D: per step, 22 tokens (F1 rows, F2 rows, 4 slow averages) -> 2 self-attention layers -> 8 group queries."""

    def __init__(self, c, n_f12, s=None, n_q=8):                       # s = 1: d 96 (~380k at 60 ch; the solver gives ~0.40 M)
        s = scale_of(c, s)
        d = _r(96 * s, 4)
        super().__init__(c, n_f12, 128)
        self.n_rows = c.n_raw + c.n_thin
        ages = sense.ages(c.n_raw, c.n_thin, sense_thin(c))
        self.register_buffer("row_age", torch.tensor(ages, dtype=torch.float32))   # frames back, per F1/F2 row
        self.depth = max(ages) + 1                                    # frames the streaming ring keeps
        self.tok = nn.Linear(c.n_ch, d)
        self.kind = nn.Parameter(torch.zeros(2 + len(FADES_S), d))     # F1 / F2 / one per slow fade (distinct tokens)
        self.step_age = nn.Linear(1, d)                               # episode age, as A-C get it
        self.age_emb = nn.Linear(1, d)
        self.enc = Encoder(PreNormLayer(d, 4, 2 * d) for _ in range(2))
        self.q = nn.Parameter(torch.randn(n_q, d) * 0.02)
        self.cross = nn.MultiheadAttention(d, 4, batch_first=True)
        self.mix = PreNormLayer(d, 4, 2 * d)
        self.out = GS.mlp((n_q * d, 128), "elu", last_act=True)

    def _core(self, rows, slow, t):
        """rows (N, R, C), slow (N, 4, C), t (N,) step index -> (N, 128). One step of N (episode, time) pairs."""
        N, d = rows.shape[0], self.q.shape[1]
        tok = self.tok(torch.cat([rows, slow.to(rows.dtype)], 1))   # (N, 22, d)
        kinds = torch.cat([self.kind[0].expand(self.c.n_raw, d), self.kind[1].expand(self.c.n_thin, d),
                           self.kind[2:]], 0)
        ages = torch.cat([self.row_age, torch.zeros(len(FADES_S), device=rows.device)])
        tok = tok + kinds + self.age_emb(torch.log1p(ages).unsqueeze(-1))
        tok = tok + self.step_age(torch.log1p(t.float() * DT).unsqueeze(-1)).unsqueeze(1)
        # rows older than the episode are start fill: hidden from attention (age-0 rows and averages always visible)
        keep = ages.view(1, -1) <= t.view(-1, 1).float()
        h = self.enc(tok, keep)
        g = mha(self.cross, self.q.unsqueeze(0).expand(N, -1, -1).to(h.dtype), h, keep)
        return self.out(self.mix(g).flatten(1))

    def trunk(self, x):
        B, T, C = x.shape
        rows = gather_rows(x, self.row_age)                                          # (B, T, rows, C)
        slow = slow_fades(x, scan=self.scan).reshape(B, T, len(FADES_S), C)
        t = torch.arange(T, device=x.device).repeat(B)
        h = self._core(rows.reshape(B * T, -1, C), slow.reshape(B * T, -1, C), t)
        return h.reshape(B, T, -1)

    def zero_state(self, B, ref):
        return {"buf": ref.new_zeros(B, self.depth, self.c.n_ch), "fade": None}

    def trunk_step(self, x, st, t):
        B, C = x.shape
        buf, rows = ring_rows(st["buf"], x, self.row_age, t)
        fade, sf = fades_step(st["fade"], x, t)
        h = self._core(rows.to(x.dtype), sf.view(B, len(FADES_S), C), torch.full((B,), t, device=x.device))
        return h, {"buf": buf, "fade": fade}


# ----------------------------------------------------------------------------- baselines and the offline reference
class MLP5(Base):
    """Baseline: the 5 newest frames (zeros before the start) + log age -> MLP (c.hidden) -> heads."""

    N_FRAMES = 5

    def __init__(self, c, n_f12, s=None):
        s = scale_of(c, s)
        hid = tuple(_r(h * s) for h in c.hidden)
        super().__init__(c, n_f12, hid[-1])
        self.register_buffer("row_age", torch.arange(self.N_FRAMES, dtype=torch.float32))
        self.net = GS.mlp((self.N_FRAMES * c.n_ch + 1,) + hid, c.act, last_act=True)

    def trunk(self, x):
        B, T, _ = x.shape
        rows = gather_rows(x, self.row_age).reshape(B, T, -1)
        return self.net(torch.cat([rows, log_age(B, T, x.device, x.dtype)], -1))

    def zero_state(self, B, ref):
        return ref.new_zeros(B, self.N_FRAMES, self.c.n_ch)

    def trunk_step(self, x, st, t):
        buf, rows = ring_rows(st, x, self.row_age, t)
        return self.net(torch.cat([rows.flatten(1).to(x.dtype), age_step(x.shape[0], t, x.device, x.dtype)], -1)), buf


class AttnFull(Base):
    """Offline reference: self-attention over the whole episode (every earlier step is a key), cost ~ T^2.

    Inputs per step: the frame, log age, and sin/cos of the time (periods 0.04-100 s) so keys know how old they are.
    extra["attn_causal"] = False reads the future too (a non-causal ceiling, never a candidate; no step())."""

    PERIODS = torch.logspace(math.log10(0.04), math.log10(100.0), 16)

    def __init__(self, c, n_f12, s=None, n_layer=3, n_head=4):          # s = 1: d 128 (~0.44 M at 60 ch: listed apart)
        s = scale_of(c, s)
        d = _r(128 * s, n_head)
        super().__init__(c, n_f12, 128)
        self.causal = bool(c.extra.get("attn_causal", True))
        self.register_buffer("periods", self.PERIODS.clone())
        self.stem = nn.Linear(c.n_ch + 1, d)
        self.temb = nn.Linear(2 * len(self.PERIODS), d)
        self.layers = nn.ModuleList(PreNormLayer(d, n_head, 2 * d) for _ in range(n_layer))
        self.norm = nn.LayerNorm(d)
        self.out = GS.mlp((d, 128), "elu", last_act=True)

    def _embed(self, x, t_steps):                # x (B, T, C), t_steps (T,) float
        ph = 2 * math.pi * (t_steps * DT).view(-1, 1) / self.periods.view(1, -1)
        te = torch.cat([ph.sin(), ph.cos()], -1).unsqueeze(0)
        age = torch.log1p(t_steps * DT).view(1, -1, 1).expand(x.shape[0], -1, 1)
        return self.stem(torch.cat([x, age.to(x.dtype)], -1)) + self.temb(te.to(x.dtype))

    def trunk(self, x):
        h = self._embed(x, torch.arange(x.shape[1], device=x.device, dtype=torch.float32))
        for layer in self.layers:
            h = layer(h, causal=self.causal)
        return self.out(self.norm(h))

    def zero_state(self, B, ref):
        if not self.causal:
            raise RuntimeError("attn_full with attn_causal=False reads the future: it has no streaming form")
        return [None] * len(self.layers)

    def trunk_step(self, x, st, t):
        h = self._embed(x.unsqueeze(1), torch.full((1,), float(t), device=x.device))
        kv = []
        for layer, c in zip(self.layers, st):
            h, c = layer.step(h, c)
            kv.append(c)
        return self.out(self.norm(h))[:, 0], kv


# ----------------------------------------------------------------------------- registry
@dataclass(frozen=True)
class Arch:
    cls: type
    screen: bool            # sized to TARGET +- TOL and compared in the screen
    parity: bool            # streaming parity is a gate (S1A); attn_full is a reference, checked but not gated
    note: str


ARCHS = {
    "tcn": Arch(TCN, True, True, "A: dilated causal convs + 4 slow averages"),
    "tcn_store": Arch(TCNStore, True, True, "A + learned evidence stores (b/P, 1/sqrt P, log P)"),
    "mtgru": Arch(MTGRU, True, True, "B: fast GRU -> slow GRU, slow keep 2 s at the start"),
    "mtgru_spread": Arch(MTGRUSpread, True, True, "B with slow fades log-spaced 0.2-20 s"),
    "lru": Arch(LRU, True, True, "C: 3 gated diagonal recurrences (scan), gate range 2x"),
    "lru_wide": Arch(LRUWide, True, True, "C with the gate range doubled (4x)"),
    "tok": Arch(Tokens, True, True, "D: 22 tokens per step, 2 attention layers, 8 queries"),
    "mlp5": Arch(MLP5, False, True, "baseline: 5 newest frames -> MLP (listed apart)"),
    "attn_full": Arch(AttnFull, False, False, "offline reference: whole-episode causal attention (listed apart)"),
}


def _count(name, c, n_f12, s):
    with torch.device("meta"):
        return GS.n_params(ARCHS[name].cls(c, n_f12, s=s))


@functools.lru_cache(maxsize=256)
def _solve(name, ckey, n_f12):
    c = GS.Cfg(**json.loads(ckey))
    lo, hi = 0.05, 8.0
    for _ in range(40):                          # weights rise with s (step-wise): find the step that crosses TARGET
        mid = 0.5 * (lo + hi)
        if _count(name, c, n_f12, mid) < TARGET:
            lo = mid
        else:
            hi = mid
    return min((lo, hi), key=lambda s: abs(_count(name, c, n_f12, s) - TARGET))


def solve_scale(c: GS.Cfg, n_f12=0, name=None):
    """Width scale s for arm `name` so its weight count is closest to TARGET for this channel count and heads."""
    name = name or c.extra["arch"]
    d = c.todict()
    d["extra"] = {k: v for k, v in d["extra"].items() if k != "scale"}
    return _solve(name, json.dumps(d, sort_keys=True, default=str), n_f12)


def build(c: GS.Cfg, n_f12):
    """The arm c.extra["arch"]. Screen arms get the width scale that gives 0.40 M weights unless extra["scale"] is
    set; the scale used is written back into c.extra (the saved cfg then rebuilds the same shapes)."""
    name = c.extra["arch"]
    spec = ARCHS[name]
    s = c.extra.get("scale")
    if s is None:
        s = solve_scale(c, n_f12, name) if spec.screen else 1.0
    c.extra = {**c.extra, "scale": float(s)}
    return spec.cls(c, n_f12, s=float(s))


def weight_counts(c: GS.Cfg, n_f12=0, names=None):
    """{arm: (weights, scale, screen)} for this channel count and heads (built on the meta device, no memory)."""
    out = {}
    for name in names or ARCHS:
        cc = replace(c, extra={k: v for k, v in c.extra.items() if k != "scale"} | {"arch": name})
        s = solve_scale(cc, n_f12, name) if ARCHS[name].screen else 1.0
        out[name] = (_count(name, cc, n_f12, s), s, ARCHS[name].screen)
    return out
