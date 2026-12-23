import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from fast_aux.model import StudentPolicy


def build_stateful_streams(
    trajs: list[dict],
    probs: np.ndarray,
    batch_size: int,
    stream_len: int,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Build `batch_size` continuous streams of length `stream_len`, EVERY stream starting at t=0 of an episode!

    When an episode ends before `stream_len`, a new episode is concatenated immediately at t=0
    within the same stream. Because every episode in the stream begins at its true t=0,
    path-integrated states (yaw heading psi, lateral drift yh, phase ph, load filter lp)
    are 100% observable from the stream history, AND the GRU learns to auto-flush hx at every
    episode boundary where last_action == 0!
    """
    obs_s = np.zeros((batch_size, stream_len, 600), dtype=np.float32)
    act_s = np.zeros((batch_size, stream_len, 16), dtype=np.float32)
    lat_s = np.zeros((batch_size, stream_len, 24), dtype=np.float32)
    w_s = np.zeros((batch_size, stream_len), dtype=np.float32)

    for i in range(batch_size):
        cursor = 0
        ep_count = 0
        while cursor < stream_len:
            idx = int(rng.choice(len(trajs), p=probs))
            tr = trajs[idx]
            T = tr["T"]
            rem = stream_len - cursor
            take = min(T, rem)

            obs_s[i, cursor : cursor + take] = tr["obs"][:take]
            act_s[i, cursor : cursor + take] = tr["act"][:take]
            lat_s[i, cursor : cursor + take] = tr["lat"][:take]
            w_seg = tr["step_w"][:take].copy()
            if ep_count > 0:
                # Extra weight on the first 15 steps after an episode boundary transition
                w_seg[: min(15, take)] *= 2.5
            w_s[i, cursor : cursor + take] = w_seg

            cursor += take
            ep_count += 1

    return obs_s, act_s, lat_s, w_s


class GpuStreamBank:
    """All trajectories concatenated on the GPU (obs in float16) so streams are built with one gather.

    Builds the same streams as build_stateful_streams (every episode starts at its own t=0, back to back,
    extra weight right after a boundary) without the per-stream numpy copies that starve the GPU.
    """

    def __init__(self, trajs: list[dict], device: torch.device):
        lens = np.array([tr["T"] for tr in trajs], dtype=np.int64)
        self.lens = lens
        self.starts = np.concatenate([[0], np.cumsum(lens)[:-1]]).astype(np.int64)
        self.obs = torch.from_numpy(np.concatenate([tr["obs"] for tr in trajs])).to(device=device, dtype=torch.float16)
        self.act = torch.from_numpy(np.concatenate([tr["act"] for tr in trajs]).astype(np.float32)).to(device)
        self.lat = torch.from_numpy(np.concatenate([tr["lat"] for tr in trajs]).astype(np.float32)).to(device)
        self.w = torch.from_numpy(np.concatenate([tr["step_w"] for tr in trajs]).astype(np.float32)).to(device)
        self.device = device

    def sample(self, probs: np.ndarray, batch_size: int, stream_len: int, rng: np.random.Generator):
        idx = np.empty((batch_size, stream_len), dtype=np.int64)
        boost = np.ones((batch_size, stream_len), dtype=np.float32)
        n_draw = max(8, int(np.ceil(stream_len / max(1.0, float(self.lens.min())))) + 2)
        for i in range(batch_size):
            cursor, ep = 0, 0
            picks = rng.choice(len(self.lens), size=n_draw, p=probs)
            k = 0
            while cursor < stream_len:
                if k >= len(picks):
                    picks = rng.choice(len(self.lens), size=n_draw, p=probs)
                    k = 0
                j = picks[k]
                k += 1
                take = min(int(self.lens[j]), stream_len - cursor)
                idx[i, cursor:cursor + take] = self.starts[j] + np.arange(take)
                if ep > 0:
                    boost[i, cursor:cursor + min(15, take)] = 2.5
                cursor += take
                ep += 1
        ti = torch.from_numpy(idx).to(self.device, non_blocking=True)
        tb = torch.from_numpy(boost).to(self.device, non_blocking=True)
        return self.obs[ti].float(), self.act[ti], self.lat[ti], self.w[ti] * tb


def train_epoch_stateful_tbptt(
    model: StudentPolicy,
    optimizer: torch.optim.Optimizer,
    trajs: list[dict],
    probs: np.ndarray,
    device: torch.device,
    streams_per_epoch: int = 24,
    batch_size: int = 48,
    stream_len: int = 1200,
    chunk_len: int = 300,
    last_act_noise: float = 0.02,
    rng: np.random.Generator | None = None,
    bank: "GpuStreamBank | None" = None,
    amp: bool = False,
    mirror: "torch.nn.Module | None" = None,
    torque_w: float = 0.0,
    torque_cap: float = 0.7,
) -> dict[str, float]:
    """Train with Stateful TBPTT where every stream starts at t=0 and carries hx across chunks."""
    if rng is None:
        rng = np.random.default_rng()

    total_act_loss = 0.0
    total_lat_loss = 0.0
    n_updates = 0

    # Emphasize hips (steering/lateral), thighs/calves (gait/clearance), and wheels (speed/braking)
    joint_w = torch.tensor([1.3, 1.2, 1.2, 1.0] * 4, device=device, dtype=torch.float32).view(1, 1, 16)
    # Emphasize heading psi (idx 4), lateral yh (idx 5), phases (0..3), vc/al/fm/cm (6..9), lp/ldf (11..12)
    lat_w = torch.ones((1, 1, 24), device=device, dtype=torch.float32)
    lat_w[:, :, 0:4] = 2.0   # Oscillator phases sin/cos
    lat_w[:, :, 4:6] = 6.0   # Heading psi and lateral drift yh (critical for 100m lane keeping!)
    lat_w[:, :, 6:10] = 2.5  # vc, al, fm, cm
    lat_w[:, :, 11:14] = 2.5 # lp, ldf, stall
    lat_w[:, :, 18] = 4.0    # cpsi (stair heading)

    model.train()
    prev_stream_hx = None

    for _ in range(streams_per_epoch):
        if bank is not None:
            obs_full, act_full, lat_full, w_full = bank.sample(probs, batch_size, stream_len, rng)
            w_full = w_full.unsqueeze(-1)
        else:
            obs_np, act_np, lat_np, w_np = build_stateful_streams(
                trajs, probs, batch_size, stream_len, rng
            )
            obs_full = torch.from_numpy(obs_np).to(device, non_blocking=True)
            act_full = torch.from_numpy(act_np).to(device, non_blocking=True)
            lat_full = torch.from_numpy(lat_np).to(device, non_blocking=True)
            w_full = torch.from_numpy(w_np).to(device, non_blocking=True).unsqueeze(-1)

        if last_act_noise > 0.0:
            la = obs_full[:, :, 410:570]
            non_zero_mask = (la.abs().sum(dim=-1, keepdim=True) > 1e-6).float()
            obs_full[:, :, 410:570] = la + torch.randn_like(la) * last_act_noise * non_zero_mask

        H = model.hidden_dim
        hx = torch.zeros(batch_size, 2 * H if mirror is not None else H, device=device)
        if prev_stream_hx is not None:
            # 60% of streams start with leftover hx from previous stream so t=0 flushes arbitrary hx
            rand_mask = torch.rand(batch_size, 1, device=device) < 0.60
            hx = torch.where(rand_mask, prev_stream_hx.detach(), hx)

        for c0 in range(0, stream_len, chunk_len):
            c1 = min(stream_len, c0 + chunk_len)
            obs_c = obs_full[:, c0:c1]
            act_c = act_full[:, c0:c1]
            lat_c = lat_full[:, c0:c1]
            w_c = w_full[:, c0:c1]

            if mirror is None:
                with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=amp):
                    act_pred, lat_pred, _, hx_next = model.forward_sequence(obs_c, hx_init=hx)
                act_pred, lat_pred = act_pred.float(), lat_pred.float()
                hx = hx_next.detach().float()
            else:
                # Train exactly what is deployed: the network on the observation and, with its own memory, on the
                # mirrored observation; the loss is on the average of the action and the mirrored second action.
                bb, tt, _ = obs_c.shape
                obs_m = mirror.mirror_obs(obs_c.reshape(bb * tt, 600)).reshape(bb, tt, 600)
                a1, lat_pred, _, h1 = model.forward_sequence(obs_c, hx_init=hx[:, :H])
                a2, _, _, h2 = model.forward_sequence(obs_m, hx_init=hx[:, H:])
                act_pred = 0.5 * (a1 + a2[..., mirror.perm_16] * mirror.sign_16)
                hx = torch.cat([h1, h2], dim=-1).detach()

            w_sum = w_c.sum().clamp(min=1.0)
            diff_act = (act_pred - act_c) * joint_w
            loss_huber = F.smooth_l1_loss(diff_act, torch.zeros_like(diff_act), beta=0.15, reduction="none")
            loss_mse = diff_act.pow(2)
            act_loss = ((0.65 * loss_huber + 0.35 * loss_mse) * w_c).sum() / (w_sum * 16.0)

            diff_lat = (lat_pred - lat_c) * lat_w
            lat_loss = (F.smooth_l1_loss(diff_lat, torch.zeros_like(diff_lat), beta=0.08, reduction="none") * w_c).sum() / (w_sum * 24.0)

            loss = act_loss + 0.50 * lat_loss
            if torque_w > 0.0:  # differentiable torque barrier: ratio of each joint from the action and the frame
                import os as _os
                from fast_aux.distill_ff import torque_ratio
                bb, tt, _ = obs_c.shape
                tr = torque_ratio(act_pred.reshape(bb * tt, 16), obs_c.reshape(bb * tt, 600).float()).reshape(bb, tt, 16)
                if _os.environ.get("TORQUE_MODE", "tick") == "run":
                    # The rule: no joint above 0.8 of available torque for more than 0.1 s (5 ticks). Penalise only
                    # runs: a soft count of ticks above 0.78 over the last 5 ticks, beyond 4 of them.
                    over = torch.sigmoid((tr - 0.78) / 0.02)
                    cs = torch.cumsum(over, dim=1)
                    win = cs - torch.cat([torch.zeros_like(cs[:, :5]), cs[:, :-5]], dim=1)
                    pen = torch.relu(win - 4.0).pow(2).sum(-1, keepdim=True)
                else:
                    pen = torch.relu(tr - torque_cap).pow(2).sum(-1, keepdim=True)
                loss = loss + torque_w * ((pen * w_c).sum() / w_sum)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

            total_act_loss += float(act_loss.item())
            total_lat_loss += float(lat_loss.item())
            n_updates += 1

        prev_stream_hx = hx.detach()

    return {
        "act_loss": total_act_loss / max(1, n_updates),
        "lat_loss": total_lat_loss / max(1, n_updates),
    }
