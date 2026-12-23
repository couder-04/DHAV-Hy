"""The Stage 2 guesser (D20): H1 core with switches, plus the rivals of page s2-h1v.

H1 core   features (F1 | F2 | F3 | count) -> scale -> MLP -> heads       (s2-h1m)
H2 switch time filters (Conv1d over F1's newest frames) feed the MLP
H3 switch a GRU over the frames replaces F3                               (SequenceGuesser, temporal="gru": RETIRED)
fade C    learned fades a = sigmoid(theta) per channel replace F3         (SequenceGuesser, temporal="ema": RETIRED)
H4 switch physics channels in the frames (sense.physics_channels; a data option, not a model part)
H5 switch a summary m; a decoder f(newest frame, action, mu, m) predicts the next frame (training loss)
heads     amounts: mean + log spread (Gaussian NLL) or a mixture (MDN); yes/no: a logit (cross-entropy)
rival     cross-attention: one learned query per guess over frame tokens

Every model keeps its scalers as buffers, so a checkpoint is usable on its own.

RETIRED 25 Nov (test plan 15.4 / 20.1 #11): the legacy sequence path (SequenceGuesser with temporal "gru" / "ema",
LearnedEMA). No run trains it any more (train.py refuses net.temporal and fade method C; the job's sequence arms are
nets.py through trainer.py). The classes stay only because checks owned elsewhere still build them
(tests/run_tests.py "guesser" sizes, test_guesser_p1, test_fix_p1 P1-05); delete them together with those checks.
"""
from dataclasses import dataclass, field, asdict
import math
import warnings

import numpy as np

import torch
import torch.nn as nn
import torch.nn.functional as F

ACTS = {"elu": nn.ELU, "relu": nn.ReLU, "silu": nn.SiLU, "tanh": nn.Tanh}
LOG_SIG = (-7.0, 5.0)


@dataclass
class Cfg:
    n_in: int                       # feature width (after layer ablation)
    n_ch: int                       # channels per frame
    kinds: list                     # per guess: "gauss" or "bern"
    slices: dict                    # layer -> (start, end) in the feature vector
    n_raw: int = 10
    n_thin: int = 8
    hidden: tuple = (256, 128)
    act: str = "elu"
    arch: str = "mlp"               # "mlp" | "attention"
    h2_filters: int = 0             # 0 = H2 off; else filters per kernel
    h2_kernels: tuple = (2, 3, 5)   # 2 ~ a derivative, longer ~ lags
    h5_summary: int = 0             # 0 = H5 off; else size of the summary m
    h5_hidden: int = 128
    h5_weight: float = 0.5
    mdn: int = 0                    # 0 = one Gaussian; else mixture components
    learned_fill: bool = False      # fake F1/F2 rows (mask = 0) replaced by a learned row each (needs use_mask)
    attn_d: int = 64
    attn_head_hidden: int = 64
    temporal: str = ""              # "" | "gru" | "ema"  (retired SequenceGuesser only)
    gru_hidden: int = 64
    ema_fades: tuple = (1.0, 3.0)   # start values of the learned fades (s)
    n_next: int = 38
    n_act: int = 16
    sigma_floor: list = None        # per gauss head (config order), physical units (targets.SIGMA_FLOOR); None = -7
    extra: dict = field(default_factory=dict)

    def todict(self):
        return asdict(self)


def mlp(sizes, act, last_act=False):
    layers = []
    for i in range(len(sizes) - 1):
        layers.append(nn.Linear(sizes[i], sizes[i + 1]))
        if i < len(sizes) - 2 or last_act:
            layers.append(ACTS[act]())
    return nn.Sequential(*layers)


class Heads(nn.Module):
    """Gaussian (or mixture) heads for amounts, logits for yes/no, in one linear layer."""

    def __init__(self, n_h, kinds, mdn):
        super().__init__()
        self.g = [i for i, k in enumerate(kinds) if k == "gauss"]
        self.b = [i for i, k in enumerate(kinds) if k == "bern"]
        self.mdn = mdn
        per = 3 * mdn if mdn else 2
        self.lin = nn.Linear(n_h, per * len(self.g) + len(self.b))

    def forward(self, h):
        o = self.lin(h)
        ng = len(self.g)
        out = {}
        if self.mdn:
            M = self.mdn
            gm = o[..., : 3 * M * ng].reshape(*o.shape[:-1], ng, 3, M)
            out["logit_pi"], out["mu_m"] = gm[..., 0, :], gm[..., 1, :]
            out["logsig_m_raw"] = gm[..., 2, :]               # unclamped: a per-head floor replaces -7 (contract e)
            out["logsig_m"] = gm[..., 2, :].clamp(*LOG_SIG)
            pi = out["logit_pi"].softmax(-1)
            mu = (pi * out["mu_m"]).sum(-1)
            var = (pi * (out["logsig_m"].exp() ** 2 + out["mu_m"] ** 2)).sum(-1) - mu ** 2
            out["mu"], out["logsig"] = mu, 0.5 * var.clamp_min(1e-12).log()
            rest = o[..., 3 * M * ng:]
        else:
            out["mu"], out["logsig"] = o[..., :ng], o[..., ng:2 * ng].clamp(*LOG_SIG)
            out["logsig_raw"] = o[..., ng:2 * ng]             # unclamped: a per-head floor replaces -7 (contract e)
            rest = o[..., 2 * ng:]
        out["logit"] = rest
        return out


class Core(nn.Module):
    """Normalised features -> trunk -> heads (+ H2 filters, + H5 summary and decoder)."""

    def __init__(self, c: Cfg):
        super().__init__()
        self.c = c
        n_in = c.n_in
        f1 = c.slices.get("F1")
        self.f1 = f1
        if c.h2_filters and f1:
            self.convs = nn.ModuleList(nn.Conv1d(c.n_ch, c.h2_filters, k) for k in c.h2_kernels)
            n_conv = sum(c.h2_filters * (c.n_raw - k + 1) for k in c.h2_kernels)
            n_in = n_in + n_conv
        else:
            self.convs = None
        self.trunk = mlp((n_in,) + tuple(c.hidden), c.act, last_act=True)
        self.heads = Heads(c.hidden[-1], c.kinds, c.mdn)
        if c.h5_summary:
            self.summary = nn.Linear(c.hidden[-1], c.h5_summary)
            n_g = sum(k == "gauss" for k in c.kinds)
            n_dec = (c.n_ch if f1 else 0) + c.n_act + n_g + c.h5_summary
            self.decoder = mlp((n_dec, c.h5_hidden, c.n_next), c.act)
        else:
            self.summary = None

    def forward(self, xn, act_n=None):
        parts = [xn]
        if self.convs is not None:
            a, b = self.f1
            f1 = xn[..., a:b].reshape(-1, self.c.n_raw, self.c.n_ch).transpose(1, 2)   # (B, C, time)
            parts += [F.elu(conv(f1)).flatten(1) for conv in self.convs]
            parts = [parts[0].reshape(-1, parts[0].shape[-1])] + parts[1:]
        h = self.trunk(torch.cat(parts, -1))
        out = self.heads(h)
        if self.summary is not None:
            m = self.summary(h)
            out["summary"] = m
            dec = [m, out["mu"]]
            if self.f1:
                a, b = self.f1
                dec.insert(0, xn.reshape(-1, xn.shape[-1])[:, b - self.c.n_ch:b])   # the newest frame
            if act_n is None:
                act_n = torch.zeros(h.shape[0], self.c.n_act, device=h.device)
            dec.insert(1, act_n.reshape(h.shape[0], -1))
            out["next"] = self.decoder(torch.cat(dec, -1))
        return out


class Scalers(nn.Module):
    def __init__(self, n_in, n_y, n_next, n_act):
        super().__init__()
        for name, n in (("x", n_in), ("y", n_y), ("nx", n_next), ("a", n_act)):
            self.register_buffer(f"{name}_m", torch.zeros(n))
            self.register_buffer(f"{name}_s", torch.ones(n))
        self.register_buffer("calib", torch.ones(n_y))      # c_k, set after training (gauss only)
        # honest p = sigmoid(logit + shift), read at the bern slots only (like calib at the gauss slots);
        # weighted BCE learns logit(p) + log w, so the trainer sets shift = -log w (set_logit_shift)
        self.register_buffer("logit_shift", torch.zeros(n_y))

    def _load_from_state_dict(self, sd, prefix, *args, **kw):
        k = prefix + "logit_shift"
        if k not in sd:                                     # checkpoints from before the buffer: shift 0, as then
            sd[k] = torch.zeros_like(self.logit_shift)
        super()._load_from_state_dict(sd, prefix, *args, **kw)

    def fit(self, X, Y, NX, A, kinds, has_nxt=None):
        import numpy as np
        if has_nxt is not None:                             # H5 targets: real next frames with finite values only
            NX = np.where(np.asarray(has_nxt, bool)[:, None] & np.isfinite(NX), NX, np.nan)
        for name, v in (("x", X), ("nx", NX), ("a", A)):
            with np.errstate(all="ignore"), warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)   # an all-NaN column: mean 0, std 1, not NaN
                m, sd = np.nanmean(v, 0), np.nanstd(v, 0)
            getattr(self, f"{name}_m").copy_(torch.tensor(np.nan_to_num(m, nan=0.0)))
            getattr(self, f"{name}_s").copy_(torch.tensor(np.nan_to_num(sd, nan=1.0)).clamp_min(1e-6))
        g = [i for i, k in enumerate(kinds) if k == "gauss"]
        ym, ys = np.zeros(Y.shape[1]), np.ones(Y.shape[1])
        ym[g], ys[g] = np.nanmean(Y[:, g], 0), np.maximum(np.nanstd(Y[:, g], 0), 1e-6)
        self.y_m.copy_(torch.tensor(ym))
        self.y_s.copy_(torch.tensor(ys))


class Guesser(nn.Module):
    """Feature-path model: H1 core (mlp) or the cross-attention rival."""

    def __init__(self, c: Cfg):
        super().__init__()
        self.c = c
        self.sc = Scalers(c.n_in, len(c.kinds), c.n_next, c.n_act)
        self.g = [i for i, k in enumerate(c.kinds) if k == "gauss"]
        self.b = [i for i, k in enumerate(c.kinds) if k == "bern"]
        if c.learned_fill:
            if not ("mask" in c.slices and "F1" in c.slices and "F2" in c.slices):
                raise ValueError("learned_fill needs use_mask and both F1 and F2")
            m = c.slices["mask"]
            self.fill_param = nn.Parameter(torch.zeros(m[1] - m[0], c.n_ch))
        if c.arch == "mlp":
            self.core = Core(c)
        elif c.arch == "attention":
            self.core = Attention(c)
        else:
            raise ValueError(c.arch)

    def norm_x(self, x):
        xn = ((x - self.sc.x_m) / self.sc.x_s).clamp(-10, 10)
        m = self.c.slices.get("mask")
        if m is not None:
            xn = torch.cat([xn[:, :m[0]], x[:, m[0]:m[1]], xn[:, m[1]:]], -1)   # the mask stays 0/1
            if self.c.learned_fill:
                xn = self._learned_fill(xn, x[:, m[0]:m[1]])
        return xn

    def _learned_fill(self, xn, mask):
        """Masked rows (fill) -> a learned row per slot: xn_row = m * xn_row + (1 - m) * p_row."""
        a = self.c.slices["F1"][0]
        n_rows = mask.shape[1]
        rows = xn[:, a:a + n_rows * self.c.n_ch].reshape(-1, n_rows, self.c.n_ch)
        m = mask.unsqueeze(-1)
        rows = m * rows + (1 - m) * self.fill_param
        return torch.cat([xn[:, :a], rows.flatten(1), xn[:, a + n_rows * self.c.n_ch:]], -1)

    def forward(self, x, act=None):
        act_n = None if act is None else (act - self.sc.a_m) / self.sc.a_s
        return self.core(self.norm_x(x), act_n)

    @torch.no_grad()
    def predict(self, x, act=None):
        """Real units: mu and sigma for amounts (sigma calibrated by c_k), p for yes/no."""
        o = self.forward(x, act)
        return to_units(self, o)


def to_units(model, o):
    """The one place p is made honest: p = sigmoid(logit + logit_shift). sigma keeps the per-head floor, also after
    c_k (a c_k < 1, or 0 on a perfect validation fit, never takes sigma below the floor)."""
    sc, g, b = model.sc, model.g, model.b
    mu = o["mu"] * sc.y_s[g] + sc.y_m[g]
    sig = _floored(model, o["logsig"], raw=o.get("logsig_raw")).exp() * sc.y_s[g] * sc.calib[g]
    fl = _floor_phys(model)
    if fl is not None:
        sig = torch.maximum(sig, fl.to(sig.dtype))
    p = torch.sigmoid(o["logit"] + sc.logit_shift[b])
    return {"mu": mu, "sigma": sig, "p": p, "summary": o.get("summary")}


def set_logit_shift(model, shift):
    """shift per bern head (model order), e.g. -log(pos_weight); stored in the checkpoint's state dict."""
    sc = model.sc
    shift = torch.as_tensor(shift, dtype=sc.logit_shift.dtype, device=sc.logit_shift.device).reshape(-1)
    if len(shift) != len(model.b):
        raise ValueError(f"logit_shift has {len(shift)} values for {len(model.b)} yes/no heads")
    sc.logit_shift[model.b] = shift


def migrate_checkpoint(ckpt):
    """A checkpoint from before the logit_shift buffer kept the shift at top level (ckpt["logit_shift"], one value per
    bern head); its state dict then loads with shift 0 and p comes out uncorrected. Moves it into the state dict
    (sc.logit_shift at the bern slots) and drops the top-level key, so the shift lives in one place. In place."""
    sd, old = ckpt.get("state_dict", {}), ckpt.get("logit_shift")
    if old is None:
        return ckpt
    if "sc.logit_shift" in sd:
        raise ValueError("checkpoint has logit_shift both at top level and in the state dict: which one is right?")
    kinds = ckpt["cfg"]["kinds"]
    b = [i for i, k in enumerate(kinds) if k == "bern"]
    old = torch.as_tensor(old, dtype=torch.float32).reshape(-1)
    if len(old) != len(b):
        raise ValueError(f"checkpoint logit_shift has {len(old)} values for {len(b)} yes/no heads")
    shift = torch.zeros(len(kinds))
    shift[b] = old
    sd["sc.logit_shift"] = shift
    ckpt.pop("logit_shift")
    return ckpt


def _floor_phys(model):
    """Cfg.sigma_floor as a tensor on the scalers' device (physical units), or None. Cached per (device, dtype,
    values), so it is not copied to the GPU every batch and a changed sigma_floor is not served stale."""
    fl = getattr(model.c, "sigma_floor", None)
    if fl is None or not model.g:
        return None
    ys = model.sc.y_s
    key = (ys.device, ys.dtype, tuple(float(x) for x in fl))
    cache = model.__dict__.setdefault("_floor_t", {})
    f = cache.get(key)
    if f is None:
        f = torch.as_tensor(np.asarray(fl, dtype=np.float64), dtype=ys.dtype).reshape(-1)
        if len(f) != len(model.g) or not (torch.isfinite(f) & (f > 0)).all():
            raise ValueError(f"sigma_floor needs {len(model.g)} finite values > 0 (one per gauss head), got {fl}")
        f = cache[key] = f.to(ys.device)
    return f


def logsig_lo(model):
    """Lower bound of log sigma per gauss head, standardised units: log(floor / y_s), or None (global -7 only).

    With a floor this bound REPLACES -7 (contract e): _floored clamps the unclamped head output (logsig_raw) to
    [lo, max(5, lo)], so sigma >= floor in physical units whatever y_s is. Not capped at the top bound.
    """
    f = _floor_phys(model)
    if f is None:
        return None
    return f.log() - model.sc.y_s[model.g].log()


def _floored(model, logsig, mix=False, raw=None):
    """logsig (..., Kg), or a mixture's logsig_m (..., Kg, M) with mix=True, clamped from below per head.
    raw: the head's unclamped log sigma; with a floor it is used, so the floor replaces -7 instead of max(-7, floor)."""
    lo = logsig_lo(model)
    if lo is None:
        return logsig
    lo = lo.unsqueeze(-1) if mix else lo
    x = logsig if raw is None else raw
    return torch.clamp(x, min=lo, max=torch.clamp(lo, min=LOG_SIG[1]))


class Attention(nn.Module):
    """One learned query per guess over frame tokens (F1 rows, F2 rows, F3 rows): alpha_k(age) is readable."""

    def __init__(self, c: Cfg):
        super().__init__()
        self.c = c
        d = c.attn_d
        self.rows = []
        for name in ("F1", "F2", "F3"):
            if name in c.slices:
                a, b = c.slices[name]
                self.rows += [(a + i * c.n_ch, a + (i + 1) * c.n_ch) for i in range((b - a) // c.n_ch)]
        self.count = c.slices.get("count")
        both = "F1" in c.slices and "F2" in c.slices
        self.mask = c.slices.get("mask") if both else None                   # fake tokens get logit -inf
        self.key, self.val = nn.Linear(c.n_ch, d), nn.Linear(c.n_ch, d)
        self.pos = nn.Parameter(torch.zeros(len(self.rows), d))
        K = len(c.kinds)
        self.q = nn.Parameter(torch.randn(K, d) / math.sqrt(d))
        self.guess_emb = nn.Parameter(torch.zeros(K, d))
        n_in = d + (1 if self.count else 0)
        self.head = mlp((n_in, c.attn_head_hidden, 2), c.act)
        self.kinds = c.kinds

    def forward(self, xn, act_n=None):
        tok = torch.stack([xn[:, a:b] for a, b in self.rows], 1)             # (B, n_tok, C)
        k, v = self.key(tok) + self.pos, self.val(tok) + self.pos
        att = torch.einsum("kd,btd->bkt", self.q, k) / math.sqrt(self.c.attn_d)
        if self.mask is not None:
            real = xn[:, self.mask[0]:self.mask[1]] > 0.5                     # F1/F2 tokens; F3 tokens always real
            real = torch.cat([real, torch.ones(real.shape[0], len(self.rows) - real.shape[1], dtype=torch.bool,
                                               device=real.device)], 1)
            att = att.masked_fill(~real.unsqueeze(1), float("-inf"))
        alpha = att.softmax(-1)                                               # (B, K, n_tok)
        z = torch.einsum("bkt,btd->bkd", alpha, v) + self.guess_emb
        if self.count:
            z = torch.cat([z, xn[:, self.count[0]:self.count[1]].unsqueeze(1).expand(-1, z.shape[1], -1)], -1)
        o = self.head(z)                                                      # (B, K, 2)
        g = [i for i, kk in enumerate(self.kinds) if kk == "gauss"]
        b = [i for i, kk in enumerate(self.kinds) if kk == "bern"]
        return {"mu": o[:, g, 0], "logsig": o[:, g, 1].clamp(*LOG_SIG), "logsig_raw": o[:, g, 1], "logit": o[:, b, 0],
                "alpha": alpha}


class LearnedEMA(nn.Module):
    """RETIRED (fade method C): a = sigmoid(theta) per fade and channel, bias-corrected like option C."""

    def __init__(self, n_ch, fades_s, dt=0.02):
        super().__init__()
        a = torch.tensor([math.exp(-dt / T) for T in fades_s]).unsqueeze(1).repeat(1, n_ch)
        self.theta = nn.Parameter(torch.log(a / (1 - a)))

    def fades_s(self, dt=0.02):
        a = torch.sigmoid(self.theta)
        return -dt / torch.log(a)

    def forward(self, x):                                                      # x (B, T, C) -> (B, T, n_fade * C)
        a = torch.sigmoid(self.theta)                                         # (n_fade, C)
        s = torch.zeros(x.shape[0], *a.shape, device=x.device)
        out = []
        apow = torch.ones_like(a)
        for t in range(x.shape[1]):
            s = a * s + (1 - a) * x[:, t].unsqueeze(1)
            apow = apow * a
            out.append((s / (1 - apow)).flatten(1))
        return torch.stack(out, 1)


class SequenceGuesser(nn.Module):
    """RETIRED: whole-episode model for H3 (GRU in place of F3) and fade method C (learned fades in place of F3)."""

    def __init__(self, c: Cfg, n_f12):
        super().__init__()
        self.c = c
        if c.temporal == "gru":
            self.temporal, n_t = nn.GRU(c.n_ch, c.gru_hidden, batch_first=True), c.gru_hidden
        elif c.temporal == "ema":
            self.temporal, n_t = LearnedEMA(c.n_ch, c.ema_fades), c.n_ch * len(c.ema_fades)
        else:
            raise ValueError(c.temporal)
        slices = dict(c.slices)
        slices["F3"] = (n_f12, n_f12 + n_t)
        slices.pop("count", None)
        c2 = Cfg(**{**c.todict(), "n_in": n_f12 + n_t, "slices": slices})
        self.core = Core(c2)
        self.sc = Scalers(n_f12, len(c.kinds), c.n_next, c.n_act)
        self.register_buffer("ch_m", torch.zeros(c.n_ch))
        self.register_buffer("ch_s", torch.ones(c.n_ch))
        self.g = [i for i, k in enumerate(c.kinds) if k == "gauss"]
        self.b = [i for i, k in enumerate(c.kinds) if k == "bern"]

    def forward(self, f12, ch, act=None):
        B, T = f12.shape[:2]
        x1 = ((f12 - self.sc.x_m) / self.sc.x_s).clamp(-10, 10)
        chn = (ch - self.ch_m) / self.ch_s
        if self.c.temporal == "gru":
            tf, _ = self.temporal(chn)
        else:
            tf = self.temporal(chn).clamp(-10, 10)
        xn = torch.cat([x1, tf], -1).reshape(B * T, -1)
        act_n = None if act is None else ((act - self.sc.a_m) / self.sc.a_s).reshape(B * T, -1)
        o = self.core(xn, act_n)
        return {k: (v.reshape(B, T, *v.shape[1:]) if torch.is_tensor(v) else v) for k, v in o.items()}

    @torch.no_grad()
    def predict(self, f12, ch, act=None):
        return to_units(self, self.forward(f12, ch, act))


# ----------------------------------------------------------------------------- losses
def _gauss_nll(model, o, y):
    """Per-entry Gaussian (or mixture) NLL in standardised units and the label mask; NaN labels -> 0, masked.

    log sigma is clamped from below by the per-head floor (Cfg.sigma_floor, in place of -7), else by -7 (LOG_SIG).
    """
    sc, g, c = model.sc, model.g, model.c
    yg = (y[..., g] - sc.y_m[g]) / sc.y_s[g]
    ok = torch.isfinite(yg)
    yg = torch.where(ok, yg, torch.zeros_like(yg))         # before any maths: where() alone leaks NaN into grads
    if c.mdn:
        mask = ok.unsqueeze(-1)
        ls = _floored(model, o["logsig_m"], mix=True, raw=o.get("logsig_m_raw"))
        ls = torch.where(mask, ls, 0.0)
        lp = torch.where(mask, o["logit_pi"], 0.0).log_softmax(-1)
        z = (yg.unsqueeze(-1) - torch.where(mask, o["mu_m"], 0.0)) / ls.exp()
        nll = -torch.logsumexp(lp - 0.5 * z ** 2 - ls - 0.5 * math.log(2 * math.pi), -1)
    else:
        ls = _floored(model, o["logsig"], raw=o.get("logsig_raw"))
        ls = torch.where(ok, ls, 0.0)
        z = (yg - torch.where(ok, o["mu"], 0.0)) / ls.exp()
        nll = 0.5 * z ** 2 + ls + 0.5 * math.log(2 * math.pi)
    return torch.where(ok, nll, torch.zeros_like(nll)), ok   # NaN * 0 = NaN, so where, not a multiply


def _masked_bce(logit, target, pos_weight=None):
    ok = torch.isfinite(target)
    ce = F.binary_cross_entropy_with_logits(torch.where(ok, logit, 0.0), torch.where(ok, target, 0.0),
                                            pos_weight=pos_weight, reduction="none")
    return torch.where(ok, ce, 0.0), ok


def loss(model, o, y, nxt=None, has_nxt=None, pos_weight=None):
    """Gaussian (or mixture) NLL for amounts, class-weighted cross-entropy for yes/no, + H5 next-frame MSE.

    Labels may hold NaN (e.g. height when the ground ray misses): those entries are left out.
    Returns (total, parts); parts are detached tensors (no host sync here: the caller converts once per epoch).
    """
    sc, g, b, c = model.sc, model.g, model.b, model.c
    parts = {}
    if g:
        nll, ok = _gauss_nll(model, o, y)
        parts["nll"] = nll.sum() / ok.sum().clamp_min(1)
    if b:
        pw = pos_weight if pos_weight is not None else torch.ones(len(b), device=y.device)
        ce, ok = _masked_bce(o["logit"], y[..., b], pw)
        parts["ce"] = ce.sum() / ok.sum().clamp_min(1)
    if c.h5_summary and nxt is not None and "next" in o:
        tgt = (nxt - sc.nx_m) / sc.nx_s
        pred = o["next"].reshape(tgt.shape)
        m = torch.isfinite(tgt)                             # blow-up frames may hold NaN / inf
        if has_nxt is not None:
            m = m & has_nxt.bool().unsqueeze(-1)
        sq = (pred - torch.where(m, tgt, torch.zeros_like(tgt))) ** 2
        parts["next"] = c.h5_weight * torch.where(m, sq, torch.zeros_like(sq)).sum() / m.sum().clamp_min(1)
    return sum(parts.values()), {k: v.detach() for k, v in parts.items()}


def head_losses(model, o, y, logit_shift=None):
    """Per-head summed loss and count, for model selection: Gaussian/mixture NLL per amount (standardised units) and
    UNWEIGHTED log loss per yes/no head. Returns (sums, counts), one entry per guess in model order (g then b).

    Yes/no heads are scored on the honest p: the model's logit_shift buffer, or logit_shift (per bern head) if given.
    """
    sc, g, b = model.sc, model.g, model.b
    sums, cnts = [], []
    if g:
        nll, ok = _gauss_nll(model, o, y)
        dims = tuple(range(nll.dim() - 1))
        sums.append(nll.sum(dims)), cnts.append(ok.sum(dims))
    if b:
        lg = o["logit"] + (sc.logit_shift[b] if logit_shift is None else logit_shift)   # weighted BCE: -log w
        ce, ok = _masked_bce(lg, y[..., b])
        dims = tuple(range(ce.dim() - 1))
        sums.append(ce.sum(dims)), cnts.append(ok.sum(dims))
    return torch.cat(sums), torch.cat(cnts)


def prior_losses(model, y):
    """The same per-head losses for the train-mean predictor (mu = 0, sigma = 1 standardised; p = train base rate)."""
    sc, g, b = model.sc, model.g, model.b
    out = []
    if g:
        yg = (y[:, g] - sc.y_m[g].cpu().numpy()) / sc.y_s[g].cpu().numpy()
        out.append(np.nanmean(0.5 * yg ** 2 + 0.5 * math.log(2 * math.pi), 0))
    if b:
        yb = y[:, b]
        p = np.clip(model.base_rate, 1e-4, 1 - 1e-4)
        out.append(np.nanmean(-(yb * np.log(p) + (1 - yb) * np.log(1 - p)), 0))
    return np.concatenate(out)


def n_params(model):
    return sum(p.numel() for p in model.parameters())
