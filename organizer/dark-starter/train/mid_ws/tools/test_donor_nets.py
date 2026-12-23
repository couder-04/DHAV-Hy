"""Parity tests for code/training_envs/donor_nets.py against final.pt (scalar TorchScript reference).

Run: python code/tools/test_donor_nets.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import torch

CODE_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CODE_DIR))
from training_envs.donor_nets import HIGH_FLOOR, MID_CAP, BatchedHigh, BatchedMid, BatchedRoll  # noqa: E402

FINAL_PT = str(CODE_DIR.parent / "policy" / "final.pt")
torch.set_num_threads(2)
TOL = 1e-5
RESULTS: list[tuple[str, float, bool]] = []


def _record(name: str, diff: float, tol: float = TOL) -> None:
    ok = diff < tol
    RESULTS.append((name, diff, ok))
    print(f"[{'PASS' if ok else 'FAIL'}] {name}: max abs diff = {diff:.3e} (tol {tol:g})", flush=True)


# ----------------------------------------------------------------- V4 scalar reference (literal copy)
class RefHigh:
    """Literal per-env transcription of V4 bookkeeping for HIGH (build_v4_supervisor.py)."""

    def __init__(self, hn):
        self.hn = hn
        self.tcn_ring = torch.zeros(50, 60)
        self.p_tcn = 0
        self.tcn_valid = False
        self.xh = torch.zeros(12, 16)
        self.xc = torch.zeros(12, 3)
        self.ran_prev = False
        self.p_x = 0
        self.a_e = torch.zeros(16)
        self.curr_idx = None

    def reset(self):
        # _reset_v4: p_x=0, xh/xc zeroed, ran_prev False, tcn_valid False (lazy prime on next push)
        self.p_x = 0
        self.xh.zero_()
        self.xc.zero_()
        self.a_e.zero_()
        self.ran_prev = False
        self.tcn_valid = False

    @torch.no_grad()
    def act(self, obs, active):
        p = self.p_x
        cx, cy, cz = obs[15].item(), obs[16].item(), obs[17].item()
        # _tcn_push(max(high_floor, c_ref), vy_raw, wz_eff, p)
        curr = torch.index_select(obs, 0, self.curr_idx).clone()
        curr[0] = max(HIGH_FLOOR, cx)
        curr[1] = cy
        curr[2] = cz
        curr[41:57] = self.xh[p + 5]
        if not self.tcn_valid:
            self.tcn_ring.copy_(curr.unsqueeze(0).expand(50, 60))
            self.p_tcn = 0
            self.tcn_valid = True
        else:
            pt = self.p_tcn
            self.tcn_ring[pt].copy_(curr)
            self.tcn_ring[pt + 25].copy_(curr)
            self.p_tcn = (pt + 1) % 25
        if not active:
            self.a_e.zero_()
            return self.a_e.clone()
        # _high -> _prep(2, cx, cy, cz, p)
        if not self.ran_prev:
            for i in range(12):
                self.xc[i, 0].fill_(cx)
                self.xc[i, 1].fill_(cy)
                self.xc[i, 2].fill_(cz)
        else:
            for s in (p, p + 6):
                self.xc[s, 0].fill_(cx)
                self.xc[s, 1].fill_(cy)
                self.xc[s, 2].fill_(cz)
        x_e = obs.clone()
        x_e[0:18] = self.xc[p + 1 : p + 7].reshape(-1)
        x_e[246:342] = self.xh[p : p + 6].reshape(-1)
        p0 = self.p_tcn
        ring25 = self.tcn_ring[p0 : p0 + 25].unsqueeze(0)
        self.a_e.copy_(self.hn(x_e.reshape(1, 360), ring25).reshape(16))
        return self.a_e.clone()

    def observe(self, applied, ran):
        # step 8
        p = self.p_x
        out = self.a_e if ran else applied
        self.xh[p] = out
        self.xh[p + 6] = out
        self.ran_prev = ran
        self.p_x = (p + 1) % 6


class RefMid:
    """Literal per-env transcription of V4 MID bookkeeping (cmd clamped to mid_cap, no TCN)."""

    def __init__(self, mid):
        self.mid = mid
        self.xh = torch.zeros(12, 16)
        self.xc = torch.zeros(12, 3)
        self.ran_prev = False
        self.p_x = 0
        self.a_e = torch.zeros(16)

    @torch.no_grad()
    def act(self, obs, active):
        p = self.p_x
        if not active:
            self.a_e.zero_()
            return self.a_e.clone()
        cx = min(obs[15].item(), MID_CAP)
        cy, cz = obs[16].item(), obs[17].item()
        if not self.ran_prev:
            for i in range(12):
                self.xc[i] = torch.tensor([cx, cy, cz])
        else:
            for s in (p, p + 6):
                self.xc[s] = torch.tensor([cx, cy, cz])
        x_e = obs.clone()
        x_e[0:18] = self.xc[p + 1 : p + 7].reshape(-1)
        x_e[246:342] = self.xh[p : p + 6].reshape(-1)
        self.a_e.copy_(self.mid(x_e.reshape(1, 360)).reshape(16))
        return self.a_e.clone()

    def observe(self, applied, ran):
        p = self.p_x
        out = self.a_e if ran else applied
        self.xh[p] = out
        self.xh[p + 6] = out
        self.ran_prev = ran
        self.p_x = (p + 1) % 6


class RefRoll:
    """Literal per-env transcription of V4 ROLL bookkeeping (build_v4_supervisor.py _prep/_roll, step 8),
    with its own batch-1 roll_net instance and the V4 _reset_roll_state on re-entry."""

    def __init__(self, roll_net):
        self.rn = roll_net
        self.xh = torch.zeros(12, 16)
        self.xc = torch.zeros(12, 3)
        self.ran_prev = False
        self.p_x = 0
        self.a_e = torch.zeros(16)
        with torch.no_grad():
            roll_net(torch.zeros(1, 360))  # creates the state attributes (batch 1); reset on first activation

    def reset_roll_state(self):
        # roll_net._reset / base._reset are not exported to Python: their bodies (printed from final.pt)
        # are transcribed as in-place zeroing of the same tensors, then the V3 extras of _reset_roll_state.
        rn = self.rn
        for name in ("r_cmd", "r_gyro", "r_grav", "r_q", "r_dq", "r_la", "r_pose", "pend_b"):
            getattr(rn, name).zero_()
        for name in (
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
        ):
            getattr(rn.base, name).zero_()
        rn.base.base.phase.zero_()
        rn.base.base.gate.zero_()
        rn.base.base.vx_hist.zero_()
        rn.base.sprint.k.zero_()
        rn.base.sprint.mirrored.zero_()
        rn.base.sprint.ext.zero_()
        rn.base.sprint.inner.inner.phase.zero_()
        rn.base.sprint.inner.inner.gate.zero_()
        rn.base.sprint.inner.inner.vx_hist.zero_()

    @torch.no_grad()
    def act(self, obs, active):
        p = self.p_x
        if not active:
            self.a_e.zero_()
            return self.a_e.clone()
        cmd = obs[15:18].clone()
        if not self.ran_prev:
            for i in range(12):
                self.xc[i] = cmd
        else:
            for s in (p, p + 6):
                self.xc[s] = cmd
        x_e = obs.clone()
        x_e[0:18] = self.xc[p + 1 : p + 7].reshape(-1)
        x_e[246:342] = self.xh[p : p + 6].reshape(-1)
        if not self.ran_prev:
            self.reset_roll_state()
            x_e[326:342] = 0.0
        self.a_e.copy_(self.rn(x_e.reshape(1, 360)).reshape(16))
        return self.a_e.clone()

    def observe(self, applied, ran):
        p = self.p_x
        out = self.a_e if ran else applied
        self.xh[p] = out
        self.xh[p + 6] = out
        self.ran_prev = ran
        self.p_x = (p + 1) % 6


# ----------------------------------------------------------------- tests
def test_forward_parity(ref_m, device):
    g = torch.Generator().manual_seed(1)
    bh = BatchedHigh(FINAL_PT, num_envs=4, device=device)
    obs = torch.randn(256, 360, generator=g) * 0.5
    ring = torch.randn(256, 25, 60, generator=g) * 0.5
    with torch.no_grad():
        ref = torch.cat([ref_m.high_net(obs[i : i + 1], ring[i : i + 1]) for i in range(256)], 0)
        out = bh.forward(obs.to(device), ring.to(device)).cpu()
    _record(f"[{device}] 1. HIGH forward parity (256 rows, distinct rings)", (out - ref).abs().max().item())


def _make_seq(seed: int, n: int, t_len: int):
    g = torch.Generator().manual_seed(seed)
    obs0 = torch.randn(n, 360, generator=g) * 0.5
    steps = torch.randn(t_len, n, 360, generator=g) * 0.05
    obs = obs0.unsqueeze(0) + torch.cumsum(steps, dim=0)
    active = torch.rand(t_len, n, generator=g) < 0.7
    rand_applied = torch.randn(t_len, n, 16, generator=g)
    use_own = torch.rand(t_len, n, generator=g) < 0.5
    return obs, active, rand_applied, use_own


def test_sequence_parity(ref_m, device):
    n, t_len, rst_t, rst_env = 8, 300, 150, 3
    obs_seq, active_seq, rand_applied, use_own = _make_seq(seed=2, n=n, t_len=t_len)
    bh = BatchedHigh(FINAL_PT, num_envs=n, device=device)
    refs = [RefHigh(ref_m.high_net) for _ in range(n)]
    for r in refs:
        r.curr_idx = ref_m.curr_idx.clone()
    # Initial state: V4 starts with tcn_valid False and zeroed rings.
    for e in range(n):
        refs[e].reset()
    bh._reset_hist(torch.arange(n, device=device))
    bh.tcn_valid.zero_()
    max_diff = 0.0
    mag = 0.0
    with torch.no_grad():
        for t in range(t_len):
            obs = obs_seq[t]
            act = active_seq[t]
            if t == rst_t:
                bh.reset(torch.tensor([rst_env], device=device), obs[rst_env : rst_env + 1].to(device))
                refs[rst_env].reset()
            out_b = bh.act(obs.to(device), act.to(device)).cpu()
            out_r = torch.stack([refs[e].act(obs[e], bool(act[e])) for e in range(n)])
            max_diff = max(max_diff, (out_b - out_r).abs().max().item())
            mag = max(mag, out_r.abs().max().item())
            ran = act
            applied = rand_applied[t].clone()
            sel = ran & use_own[t]
            applied[sel] = out_r[sel]
            bh.observe_applied(applied.to(device), ran.to(device))
            for e in range(n):
                refs[e].observe(applied[e], bool(ran[e]))
    _record(f"[{device}] 2. HIGH sequence parity (8 envs x 300 ticks, reset env3@150)", max_diff)
    print(f"      (info: max |HIGH output| over sequence = {mag:.3f})", flush=True)

    # Slot independence: perturb env 5 (obs, active pattern, applied) and check env 2 is bit-identical.
    def run_batched(perturb: bool):
        bhx = BatchedHigh(FINAL_PT, num_envs=n, device=device)
        outs = []
        with torch.no_grad():
            for t in range(t_len):
                obs = obs_seq[t].clone()
                act = active_seq[t].clone()
                applied = rand_applied[t].clone()
                if perturb:
                    obs[5] = obs[5] + 0.7 * torch.sin(torch.arange(360, dtype=torch.float32) + t)
                    act[5] = ~act[5]
                if t == rst_t:
                    bhx.reset(torch.tensor([rst_env], device=device), obs[rst_env : rst_env + 1].to(device))
                o = bhx.act(obs.to(device), act.to(device))
                outs.append(o[2].cpu().clone())
                sel = act & use_own[t]
                sel[5] = False
                applied = torch.where(sel[:, None], o.cpu(), applied)
                bhx.observe_applied(applied.to(device), act.to(device))
        return torch.stack(outs)

    base = run_batched(False)
    pert = run_batched(True)
    indep = (base - pert).abs().max().item()
    _record(f"[{device}] 2b. slot independence (perturb env5, env2 outputs)", indep, tol=1e-30)


def test_mid(ref_m, device):
    bm = BatchedMid(FINAL_PT, num_envs=16, device=device)
    g = torch.Generator().manual_seed(3)
    # (a) fresh state: V4 zeroes own history and fills cmd ring from the newest cmd frame
    obs = torch.randn(16, 360, generator=g) * 0.5
    obs[:, 15] = torch.rand(16, generator=g) * 9.0
    bm.reset(torch.arange(16, device=device))
    with torch.no_grad():
        out = bm.act(obs.to(device), torch.ones(16, dtype=torch.bool, device=device)).cpu()
        x_ref = obs.clone()
        x_ref[:, 0:18] = obs[:, 15:18].repeat(1, 6)
        x_ref[:, 0:18:3] = torch.minimum(x_ref[:, 0:18:3], torch.tensor(MID_CAP))
        x_ref[:, 246:342] = 0.0
        ref = torch.cat([ref_m.mid_net(x_ref[i : i + 1]) for i in range(16)], 0)
    _record(
        f"[{device}] 3a. MID fresh-state vs final.pt mid_net (cmd clamp, zero own history)",
        (out - ref).abs().max().item(),
    )

    # (b) clamp effect: cmd_vx = 9 must equal cmd_vx = 7.5 in the same slots
    obs9 = obs.clone()
    obs9[:, 15] = 9.0
    obs75 = obs.clone()
    obs75[:, 15] = MID_CAP
    bm.reset(torch.arange(16, device=device))
    with torch.no_grad():
        o9 = bm.act(obs9.to(device), torch.ones(16, dtype=torch.bool, device=device)).cpu()
    bm.reset(torch.arange(16, device=device))
    with torch.no_grad():
        o75 = bm.act(obs75.to(device), torch.ones(16, dtype=torch.bool, device=device)).cpu()
        raw9 = ref_m.mid_net(obs9[0:1])
        raw75 = ref_m.mid_net(obs75[0:1])
    _record(f"[{device}] 3b. MID clamp: BatchedMid(vx=9) vs BatchedMid(vx=7.5)", (o9 - o75).abs().max().item())
    print(
        f"      (info: unclamped raw final.pt mid_net(vx=9) vs (vx=7.5) row0 diff = "
        f"{(raw9 - raw75).abs().max().item():.3e})",
        flush=True,
    )

    # (c) stateful sequence vs scalar reference, 4 envs x 120 ticks, cmd up to 9 m/s
    n, t_len = 4, 120
    obs_seq, active_seq, rand_applied, use_own = _make_seq(seed=4, n=n, t_len=t_len)
    obs_seq[:, :, 15] = obs_seq[:, :, 15].abs() * 1.6 + 2.0
    bm = BatchedMid(FINAL_PT, num_envs=n, device=device)
    refs = [RefMid(ref_m.mid_net) for _ in range(n)]
    max_diff = 0.0
    with torch.no_grad():
        for t in range(t_len):
            act = active_seq[t]
            out_b = bm.act(obs_seq[t].to(device), act.to(device)).cpu()
            out_r = torch.stack([refs[e].act(obs_seq[t][e], bool(act[e])) for e in range(n)])
            max_diff = max(max_diff, (out_b - out_r).abs().max().item())
            applied = rand_applied[t].clone()
            sel = act & use_own[t]
            applied[sel] = out_r[sel]
            bm.observe_applied(applied.to(device), act.to(device))
            for e in range(n):
                refs[e].observe(applied[e], bool(act[e]))
    _record(f"[{device}] 3c. MID sequence parity (4 envs x 120 ticks, cmd up to 9)", max_diff)


def test_roll(device):
    """4 envs x 80 ticks; env2 leaves ROLL at tick 40 and re-enters at tick 50 (and env3 flickers)."""
    n, t_len = 4, 80
    g = torch.Generator().manual_seed(5)
    obs_seq = torch.randn(1, n, 360, generator=g) * 0.5 + torch.cumsum(
        torch.randn(t_len, n, 360, generator=g) * 0.05, 0
    )
    obs_seq[:, :, 15] = torch.rand(t_len, n, generator=g) * 3.0
    active = torch.rand(t_len, n, generator=g) < 0.7
    active[:, 0] = True
    active[40:50, 2] = False
    active[:, 2] = active[:, 2] | (torch.arange(t_len) >= 50)
    rand_applied = torch.randn(t_len, n, 16, generator=g)
    use_own = torch.rand(t_len, n, generator=g) < 0.5
    br = BatchedRoll(FINAL_PT, num_envs=n, device=device)
    refs = [RefRoll(torch.jit.load(FINAL_PT, map_location="cpu").eval().roll_net) for _ in range(n)]
    max_diff, mag = 0.0, 0.0
    with torch.no_grad():
        for t in range(t_len):
            obs, act = obs_seq[t], active[t]
            out_b = br.act(obs.to(device), act.to(device)).cpu()
            out_r = torch.stack([refs[e].act(obs[e], bool(act[e])) for e in range(n)])
            max_diff = max(max_diff, (out_b - out_r).abs().max().item())
            mag = max(mag, out_r.abs().max().item())
            applied = rand_applied[t].clone()
            sel = act & use_own[t]
            applied[sel] = out_r[sel]
            br.observe_applied(applied.to(device), act.to(device))
            for e in range(n):
                refs[e].observe(applied[e], bool(act[e]))
    _record(f"[{device}] 4. ROLL sequence parity (4 envs x 80 ticks, env2 leaves@40 re-enters@50)", max_diff)
    print(
        f"      (info: max |ROLL output| over sequence = {mag:.3f}; state shapes after prime: "
        f"mode {tuple(br.roll_net.base.mode.shape)}, phase {tuple(br.roll_net.base.base.phase.shape)}, "
        f"vx_hist {tuple(br.roll_net.base.base.vx_hist.shape)})",
        flush=True,
    )


def main():
    ref_m = torch.jit.load(FINAL_PT, map_location="cpu").eval()
    devices = ["cpu"]
    if torch.cuda.is_available():
        devices.append("cuda")
    else:
        print("[SKIP] 4. CUDA not available locally; module is device-agnostic and will run on cuda later.", flush=True)
    for dev in devices:
        test_forward_parity(ref_m, dev)
        test_sequence_parity(ref_m, dev)
        test_mid(ref_m, dev)
        test_roll(dev)
    failed = [r for r in RESULTS if not r[2]]
    print(f"\n{len(RESULTS) - len(failed)}/{len(RESULTS)} checks passed", flush=True)
    if failed:
        sys.exit(1)


if __name__ == "__main__":
    main()
