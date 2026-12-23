"""GPU-batched, per-env-stateful donor experts (HIGH sprint TCN, MID gallop MLP).

These re-implement, for N envs at once, the input preparation that
code/build_v4_supervisor.py performs for its experts:

  _prep      (~L477-493): command ring xc (12 x 3) and own-action ring xh (12 x 16)
                          substituted into obs rows 0:18 and 246:342 while the expert runs.
  _tcn_push  (~L509-524): the HIGH 25-frame ring (tcn_ring, 50 x 60, double buffered), fed every
                          tick whether or not HIGH runs, with cmd floored at high_floor and
                          own history in curr[41:57].
  _high      (~L526-530): HIGH forward on x_e and ring25 = tcn_ring[p_tcn : p_tcn + 25].
  _mid       (~L505-507): MID cmd clamped to mid_cap on the upper side only.
  step 8     (~L958-970): xh[e, p] and xh[e, p + 6] <- own output if ran else applied; ran_prev;
                          p_x advances mod 6 every tick.

Per-env state replaces V4's scalars: p_x, p_tcn, tcn_valid, ran_prev, xc, xh are all (N, ...) tensors.

The HIGH forward is re-implemented from the HighFast buffers (no TorchScript call on the batched
path), with a batch dimension. The index buffers ix1..ix3 address the time-major (25, 60) ring
exactly as HighFast does with batch 1.

Call protocol per tick (all envs, every tick):
    a = donor.act(obs360, active)          # active: (N,) bool, rows where the expert runs
    ... env applies action `applied` ...
    donor.observe_applied(applied, active) # ran == active for the rows that ran
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import Tensor

# Constants from the V4 supervisor defaults (build_v4_supervisor.py L68 mid_cap, L85 high_floor).
MID_CAP: float = 7.5
HIGH_FLOOR: float = 5.5

# Newest-frame indices of the 60-d per-tick vector (final.pt buffer curr_idx, verified):
# [0:3] cmd(vx,vy,wz), [3:6] angvel, [6:9] grav, [9:25] joint_pos, [25:41] joint_vel,
# [41:57] last_action, [57:60] 6x3 tail. CMD_NEW = obs[15:18] is the newest cmd frame.
CMD_NEW = slice(15, 18)
TCN_LEN = 25
TCN_RING = 50
ACT_DIM = 16


def _load_final(final_pt_path: str):
    return torch.jit.load(final_pt_path, map_location="cpu").eval()


def _elu(x: Tensor) -> Tensor:
    return F.elu(x, 1.0)


class _HistoryMixin:
    """Shared V4 bookkeeping for one expert: command ring xc, own-action ring xh, p_x, ran_prev."""

    def _init_hist(self, num_envs: int, device) -> None:
        self.register_buffer("xh", torch.zeros(num_envs, 12, 16, device=device), persistent=False)
        self.register_buffer("xc", torch.zeros(num_envs, 12, 3, device=device), persistent=False)
        self.register_buffer("ran_prev", torch.zeros(num_envs, dtype=torch.bool, device=device), persistent=False)
        self.register_buffer("p_x", torch.zeros(num_envs, dtype=torch.long, device=device), persistent=False)
        self.register_buffer("a_last", torch.zeros(num_envs, 16, device=device), persistent=False)

    def _reset_hist(self, env_ids: Tensor) -> None:
        self.xh[env_ids] = 0.0
        self.xc[env_ids] = 0.0
        self.ran_prev[env_ids] = False
        self.p_x[env_ids] = 0
        self.a_last[env_ids] = 0.0

    def _prep_x(self, obs: Tensor, active: Tensor, clamp_vx: float | None) -> Tensor:
        """V4 _prep for every row; command ring only advances on active rows.

        Returns x_e (N, 360): obs with cmd block 0:18 and own-history block 246:342 substituted.
        """
        n = obs.shape[0]
        ar = torch.arange(n, device=obs.device)
        p = self.p_x
        cmd = obs[:, CMD_NEW].clone()
        if clamp_vx is not None:
            cmd[:, 0] = torch.clamp(cmd[:, 0], max=clamp_vx)
        slots = torch.arange(12, device=obs.device)
        # Re-entry (not ran_prev): fill all 12 slots. Otherwise write slots p and p + 6.
        write = (
            (~self.ran_prev)[:, None] | (slots[None, :] == p[:, None]) | (slots[None, :] == (p + 6)[:, None])
        ) & active[:, None]
        self.xc.copy_(torch.where(write[:, :, None], cmd[:, None, :], self.xc))
        cmd_hist = self.xc[ar[:, None], p[:, None] + 1 + torch.arange(6, device=obs.device)[None, :]]
        own_hist = self.xh[ar[:, None], p[:, None] + torch.arange(6, device=obs.device)[None, :]]
        x_e = obs.clone()
        x_e[:, 0:18] = cmd_hist.reshape(n, 18)
        x_e[:, 246:342] = own_hist.reshape(n, 96)
        return x_e

    def _observe_hist(self, applied: Tensor, ran: Tensor) -> None:
        """V4 step 8 for every row: own output where ran, applied action otherwise."""
        n = applied.shape[0]
        ar = torch.arange(n, device=applied.device)
        p = self.p_x
        own = torch.where(ran[:, None], self.a_last, applied)
        self.xh[ar, p] = own
        self.xh[ar, p + 6] = own
        self.ran_prev.copy_(ran)
        self.p_x.copy_((p + 1) % 6)


class BatchedHigh(_HistoryMixin, torch.nn.Module):
    """Per-env stateful, batched re-implementation of final.pt's high_net (HighFast) + V4 HIGH bookkeeping."""

    def __init__(self, final_pt_path: str, num_envs: int, device) -> None:
        super().__init__()
        m = _load_final(final_pt_path)
        hn = m.high_net
        sd = {k: v.detach().clone().float() for k, v in hn.state_dict().items()}
        for name in ("ix1", "ix2", "ix3"):
            self.register_buffer(name, sd[name].long().to(device))
        for name in (
            "cw1",
            "cb1",
            "cw2",
            "cb2",
            "cw3",
            "cb3",
            "fw",
            "fb",
            "w0",
            "b0",
            "wz",
            "w1",
            "b1",
            "w2",
            "b2",
            "w3",
            "b3",
        ):
            self.register_buffer(name, sd[name].to(device))
        self.n1, self.n2, self.n3 = int(hn.n1), int(hn.n2), int(hn.n3)
        self.k1, self.k2, self.k3 = int(hn.k1), int(hn.k2), int(hn.k3)
        self.register_buffer("curr_idx", m.curr_idx.detach().clone().long().to(device))
        self.num_envs = num_envs
        self.high_floor = HIGH_FLOOR

        self._init_hist(num_envs, device)
        self.register_buffer("tcn_ring", torch.zeros(num_envs, TCN_RING, 60, device=device), persistent=False)
        self.register_buffer("p_tcn", torch.zeros(num_envs, dtype=torch.long, device=device), persistent=False)
        self.register_buffer("tcn_valid", torch.zeros(num_envs, dtype=torch.bool, device=device), persistent=False)
        self.register_buffer("_ar", torch.arange(num_envs, device=device), persistent=False)
        self.register_buffer("_slots", torch.arange(TCN_RING, device=device), persistent=False)
        self.register_buffer("_win", torch.arange(TCN_LEN, device=device), persistent=False)

    # ------------------------------------------------------------------ pure forward
    def forward(self, x_e: Tensor, ring25: Tensor) -> Tensor:
        """Batched HighFast: x_e (B, 360), ring25 (B, 25, 60) oldest-first -> (B, 16)."""
        b = x_e.shape[0]
        r = ring25.reshape(b, -1)
        x = r.index_select(1, self.ix1).view(b, self.n1, self.k1)
        h = _elu(F.linear(x, self.cw1, self.cb1))
        x = h.reshape(b, -1).index_select(1, self.ix2).view(b, self.n2, self.k2)
        h = _elu(F.linear(x, self.cw2, self.cb2))
        x = h.reshape(b, -1).index_select(1, self.ix3).view(b, self.n3, self.k3)
        h = _elu(F.linear(x, self.cw3, self.cb3))
        z = F.linear(h.reshape(b, -1), self.fw, self.fb)
        a = _elu(F.linear(x_e, self.w0, self.b0) + F.linear(z, self.wz))
        a = _elu(F.linear(a, self.w1, self.b1))
        a = _elu(F.linear(a, self.w2, self.b2))
        return F.linear(a, self.w3, self.b3)

    # ------------------------------------------------------------------ stateful API
    @torch.no_grad()
    def reset(self, env_ids: Tensor, obs360: Tensor) -> None:
        """(Re)prime HIGH state for env_ids from their current obs rows (V4 reset / re-entry).

        Histories are zeroed, and the 25-frame ring is filled with this tick's curr frame, as V4's
        lazy first-tick fill would do (with own history = 0). Calling act() on the same obs in the
        same tick therefore matches V4 exactly.
        """
        env_ids = env_ids.to(self.curr_idx.device).long()
        obs = obs360.to(self.curr_idx.device).float()
        curr = obs.index_select(1, self.curr_idx).clone()
        curr[:, 0] = torch.clamp(curr[:, 0], min=self.high_floor)
        curr[:, 41:57] = 0.0
        self.tcn_ring[env_ids] = curr[:, None, :].expand(-1, TCN_RING, -1)
        self.p_tcn[env_ids] = 0
        self.tcn_valid[env_ids] = True
        self._reset_hist(env_ids)

    @torch.no_grad()
    def act(self, obs360: Tensor, active: Tensor) -> Tensor:
        """obs360 (N, 360) with applied-action history; active (N,) bool. Returns (N, 16) raw HIGH outputs
        (zeros on inactive rows). Must be called once per tick for all rows (the TCN ring runs every tick)."""
        obs = obs360.float()
        ar = self._ar
        # --- _tcn_push (every row, every tick)
        curr = obs.index_select(1, self.curr_idx).clone()
        curr[:, 0] = torch.clamp(curr[:, 0], min=self.high_floor)
        p = self.p_x
        curr[:, 41:57] = self.xh[ar, p + 5]
        inv = ~self.tcn_valid
        pt = self.p_tcn
        mask = inv[:, None] | (self._slots[None, :] == pt[:, None]) | (self._slots[None, :] == (pt + TCN_LEN)[:, None])
        self.tcn_ring.copy_(torch.where(mask[:, :, None], curr[:, None, :], self.tcn_ring))
        self.p_tcn.copy_(torch.where(inv, torch.zeros_like(pt), (pt + 1) % TCN_LEN))
        self.tcn_valid.fill_(True)
        p0 = self.p_tcn
        ring25 = self.tcn_ring[ar[:, None], p0[:, None] + self._win[None, :]]
        # --- _prep (active rows only update the command ring)
        x_e = self._prep_x(obs, active, clamp_vx=None)
        out = self.forward(x_e, ring25)
        out = torch.where(active[:, None], out, torch.zeros_like(out))
        self.a_last.copy_(out)
        return out

    @torch.no_grad()
    def observe_applied(self, applied: Tensor, ran: Tensor) -> None:
        """After the env step: xh[p] <- own output where ran, else applied; ran_prev <- ran; p_x advances."""
        self._observe_hist(applied.float(), ran.bool())


class BatchedMid(_HistoryMixin, torch.nn.Module):
    """Per-env stateful, batched frozen copy of final.pt's V3 mid_net (pure MLP) + V4 MID bookkeeping."""

    def __init__(self, final_pt_path: str, num_envs: int, device) -> None:
        super().__init__()
        m = _load_final(final_pt_path)
        sd = {k: v.detach().clone().float() for k, v in m.mid_net.state_dict().items()}
        self.register_buffer("w0", sd["0.weight"].to(device))
        self.register_buffer("b0", sd["0.bias"].to(device))
        self.register_buffer("w1", sd["2.weight"].to(device))
        self.register_buffer("b1", sd["2.bias"].to(device))
        self.register_buffer("w2", sd["4.weight"].to(device))
        self.register_buffer("b2", sd["4.bias"].to(device))
        self.register_buffer("w3", sd["6.weight"].to(device))
        self.register_buffer("b3", sd["6.bias"].to(device))
        self.mid_cap = MID_CAP
        self.num_envs = num_envs
        self._init_hist(num_envs, device)

    def forward(self, x_e: Tensor) -> Tensor:
        a = _elu(F.linear(x_e, self.w0, self.b0))
        a = _elu(F.linear(a, self.w1, self.b1))
        a = _elu(F.linear(a, self.w2, self.b2))
        return F.linear(a, self.w3, self.b3)

    @torch.no_grad()
    def reset(self, env_ids: Tensor, obs360: Tensor | None = None) -> None:
        """(Re)prime MID state for env_ids (V4 reset): histories zeroed, re-entry fill on next run."""
        self._reset_hist(env_ids.to(self.xh.device).long())

    @torch.no_grad()
    def act(self, obs360: Tensor, active: Tensor) -> Tensor:
        obs = obs360.float()
        x_e = self._prep_x(obs, active, clamp_vx=self.mid_cap)
        out = self.forward(x_e)
        out = torch.where(active[:, None], out, torch.zeros_like(out))
        self.a_last.copy_(out)
        return out

    @torch.no_grad()
    def observe_applied(self, applied: Tensor, ran: Tensor) -> None:
        self._observe_hist(applied.float(), ran.bool())


# final.pt roll_net state, as TorchScript code shows it (submodule path, attribute names).
# _ROLL_WRITTEN: every attribute its forward assigns; inactive rows are restored to these after each call.
_ROLL_WRITTEN = (
    ("", ("pend_b", "r_cmd", "r_gyro", "r_grav", "r_q", "r_dq", "r_la", "r_pose")),
    (
        "base",
        (
            "blend",
            "cnt",
            "cool",
            "dbg",
            "e_int",
            "lead",
            "lead_cnt",
            "mode",
            "pl_avg",
            "scmd",
            "u_steer",
            "v_avg",
            "v_b",
            "v_est",
            "v_s",
            "v_w",
            "vy_f",
            "y_off",
            "yaw",
        ),
    ),
    ("base.base", ("gate", "phase")),
    ("base.sprint", ("ext", "k", "mirrored")),
    ("base.sprint.inner.inner", ("gate", "phase")),
)
# Attributes that V4 _reset_roll_state zeroes (build_v3_composite.py L81-92; roll_net._reset and base._reset bodies).
# inner.inner.vx_hist is left out: the net never reads or writes it.
_ROLL_V4_RESET = (
    ("", ("r_cmd", "r_gyro", "r_grav", "r_q", "r_dq", "r_la", "r_pose", "pend_b")),
    (
        "base",
        (
            "mode",
            "cnt",
            "blend",
            "scmd",
            "cool",
            "v_est",
            "v_avg",
            "yaw",
            "pl_avg",
            "vy_s",
            "vy_f",
            "y_off",
            "e_int",
            "lead",
            "lead_cnt",
        ),
    ),
    ("base.base", ("phase", "gate", "vx_hist")),
    ("base.sprint", ("k", "mirrored", "ext")),
    ("base.sprint.inner.inner", ("phase", "gate")),
)


def _roll_refs(root, groups) -> list:
    """(submodule, attribute name) pairs for a (path, names) table of the roll net."""
    out = []
    for path, names in groups:
        mod = root
        for part in path.split(".") if path else []:
            mod = getattr(mod, part)
        out.extend((mod, name) for name in names)
    return out


class BatchedRoll(_HistoryMixin, torch.nn.Module):
    """Per-env stateful, batched wrapper of final.pt's roll_net (TorchScript, natively batched) + V4 ROLL bookkeeping.

    The net must always be called with the full batch: a batch-size change makes it reset every env.
    V4 calls roll_net only on running ticks, so rows not running keep their state (restored after each call).
    Re-entry (not ran_prev) mirrors build_v4_supervisor._roll: _reset_roll_state for that row (_reset_rows)
    and zeroing of the newest action frame x_e[326:342].
    """

    def __init__(self, final_pt_path: str, num_envs: int, device) -> None:
        super().__init__()
        m = torch.jit.load(final_pt_path, map_location=device).eval()  # maps saved state tensors too
        self.roll_net = m.roll_net
        self.register_buffer("curr_idx", m.curr_idx.detach().clone().long().to(device))
        self.num_envs = num_envs
        self._init_hist(num_envs, device)
        self._reset_refs = _roll_refs(self.roll_net, _ROLL_V4_RESET)
        self._state_refs = _roll_refs(self.roll_net, _ROLL_WRITTEN)
        # The net only resizes its top-level rings and base.mode on a batch change; base.base and the sprint
        # states would stay (1,) and broadcast across envs. One zero-input call sizes all state to N.
        with torch.no_grad():
            self.roll_net(torch.zeros(num_envs, 360, device=device))

    def forward(self, x_e: Tensor) -> Tensor:
        return self.roll_net(x_e)

    @torch.no_grad()
    def _reset_rows(self, m: Tensor) -> None:
        """Per-row _reset_roll_state: zero the V4-reset state of the rows in m (all other rows untouched)."""
        for mod, name in self._reset_refs:
            t = getattr(mod, name)
            t.masked_fill_(m.view((-1,) + (1,) * (t.dim() - 1)), 0)

    @torch.no_grad()
    def reset(self, env_ids: Tensor, obs360: Tensor | None = None) -> None:
        """Histories zeroed and re-entry armed: the next active tick resets the net's state for these envs."""
        self._reset_hist(env_ids.to(self.xh.device).long())

    @torch.no_grad()
    def act(self, obs360: Tensor, active: Tensor) -> Tensor:
        """obs360 (N, 360), active (N,) bool. Returns (N, 16) raw ROLL outputs (zeros on inactive rows).
        Must be called once per tick for all rows (the net is evaluated on every row)."""
        obs = obs360.float()
        n = obs.shape[0]
        x_e = self._prep_x(obs, active, clamp_vx=None)
        re_entry = active & (~self.ran_prev)
        self._reset_rows(re_entry)
        x_e[:, 326:342] = torch.where(re_entry[:, None], torch.zeros_like(x_e[:, 326:342]), x_e[:, 326:342])
        saved = [getattr(mod, name).clone() for mod, name in self._state_refs]
        out = self.roll_net(x_e).reshape(n, ACT_DIM)
        for (mod, name), old in zip(self._state_refs, saved):
            cur = getattr(mod, name)
            cur.copy_(torch.where(active.view((-1,) + (1,) * (old.dim() - 1)), cur, old))
        out = torch.where(active[:, None], out, torch.zeros_like(out))
        self.a_last.copy_(out)
        return out

    @torch.no_grad()
    def observe_applied(self, applied: Tensor, ran: Tensor) -> None:
        self._observe_hist(applied.float(), ran.bool())
