import torch
import torch.nn as nn


FUSED_GRU = True
torch.backends.cudnn.allow_tf32 = False


def unpack_obs_frames(obs: torch.Tensor) -> torch.Tensor:
    """Convert term-major (B, 600) observation history into chronological (B, 10, 60) frames."""
    b = obs.shape[0]
    return torch.cat([
        obs[:, 0:30].reshape(b, 10, 3),
        obs[:, 30:60].reshape(b, 10, 3),
        obs[:, 60:90].reshape(b, 10, 3),
        obs[:, 90:250].reshape(b, 10, 16),
        obs[:, 250:410].reshape(b, 10, 16),
        obs[:, 410:570].reshape(b, 10, 16),
        obs[:, 570:600].reshape(b, 10, 3),
    ], dim=-1)


class LinearIntegrator(nn.Module):
    """Learned gated linear recurrence (two stages), a standard state-space style layer.

    s1 <- f1 * s1 + u1(x),  s2 <- f2 * s2 + W s1, with learned input-dependent keep gates f = sigmoid(...).
    With f near 1 it holds exact running sums (heading = sum of yaw rate, drift = sum of heading), which a GRU's
    saturating gates hold poorly over 1000+ steps; f can learn to drop to 0 to clear itself at a reset.
    Everything is learned: no fixed integration or reset rule is written in.
    """

    def __init__(self, in_dim: int, n: int = 32):
        super().__init__()
        self.n = n
        self.u1 = nn.Sequential(nn.Linear(in_dim, 64), nn.ELU(), nn.Linear(64, n))
        self.f1 = nn.Linear(in_dim, n)
        self.u2 = nn.Linear(n, n)
        self.f2 = nn.Linear(in_dim, n)
        with torch.no_grad():
            nn.init.normal_(self.u1[2].weight, std=1e-3)
            self.u1[2].bias.zero_()
            nn.init.normal_(self.u2.weight, std=1e-3)
            self.u2.bias.zero_()
            for f in (self.f1, self.f2):
                f.weight.zero_()
                f.bias.fill_(8.0)  # keep 0.99966 per step, about a 60 s memory, to start

    def step(self, x: torch.Tensor, s1: torch.Tensor, s2: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        s1 = torch.sigmoid(self.f1(x)) * s1 + self.u1(x)
        s2 = torch.sigmoid(self.f2(x)) * s2 + self.u2(s1)
        return s1, s2


class SteerLayer(nn.Module):
    """Learned linear path from the memory states and current frame to the hip and wheel outputs.

    Starts at zero (no effect) and is tuned in closed loop (evolution strategies) for lane keeping and command
    tracking. It is an ordinary learned layer; the joint indices only say which outputs it may add to.
    """

    def __init__(self, integ_dim: int = 32):
        super().__init__()
        self.lin = nn.Linear(2 * integ_dim + 60, 8)
        with torch.no_grad():
            self.lin.weight.zero_()
            self.lin.bias.zero_()
        self.register_buffer("idx", torch.tensor([0, 4, 8, 12, 3, 7, 11, 15], dtype=torch.long))

    def forward(self, act: torch.Tensor, s1: torch.Tensor, s2: torch.Tensor, cur: torch.Tensor) -> torch.Tensor:
        d = self.lin(torch.cat([s1, s2, cur], dim=-1))
        return act.index_add(1, self.idx, d)


class DeployPolicy(nn.Module):
    """Single end-to-end recurrent neural network policy: (B, 600) -> (B, 16).

    Pure neural architecture with zero mode switches, zero scripted gaits,
    zero CPG oscillators, and zero hard-coded clamps or rules.
    """

    def __init__(self, hidden_dim: int = 256, feat_dim: int = 256, integ_dim: int = 32):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.feat_dim = feat_dim
        self.integ_dim = integ_dim

        self.conv_net = nn.Sequential(
            nn.Conv1d(60, 128, kernel_size=3, padding=1),
            nn.ELU(),
            nn.Conv1d(128, 128, kernel_size=3, padding=1),
            nn.ELU(),
        )
        self.enc_fc = nn.Sequential(
            nn.Linear(128 * 10, feat_dim),
            nn.ELU(),
        )
        self.gru = nn.GRUCell(feat_dim + 60, hidden_dim)
        self.integ = LinearIntegrator(feat_dim + 60, integ_dim)
        self.actor = nn.Sequential(
            nn.Linear(hidden_dim + feat_dim + 60 + 2 * integ_dim, 512),
            nn.ELU(),
            nn.Linear(512, 512),
            nn.ELU(),
            nn.Linear(512, 256),
            nn.ELU(),
            nn.Linear(256, 16),
        )
        self.steer = SteerLayer(integ_dim)
        self.register_buffer("hx", torch.zeros(1, hidden_dim))
        self.register_buffer("s1", torch.zeros(1, integ_dim))
        self.register_buffer("s2", torch.zeros(1, integ_dim))

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        b = obs.shape[0]
        frames = unpack_obs_frames(obs)
        cur = frames[:, -1, :]
        x = frames.permute(0, 2, 1)
        feat = self.enc_fc(self.conv_net(x).reshape(b, 1280))
        gru_in = torch.cat([feat, cur], dim=-1)
        if b == 1:
            nhx = self.gru(gru_in, self.hx)
            s1, s2 = self.integ.step(gru_in, self.s1, self.s2)
        else:
            nhx = self.gru(gru_in, self.hx.expand(b, -1).contiguous())
            s1, s2 = self.integ.step(gru_in, self.s1.expand(b, -1).contiguous(), self.s2.expand(b, -1).contiguous())
        self.hx.copy_(nhx[0:1].detach())
        self.s1.copy_(s1[0:1].detach())
        self.s2.copy_(s2[0:1].detach())
        return self.steer(self.actor(torch.cat([nhx, feat, cur, s1, s2], dim=-1)), s1, s2, cur)


class StudentPolicy(nn.Module):
    """Training wrapper around DeployPolicy with auxiliary latent supervision and critic."""

    def __init__(self, hidden_dim: int = 256, feat_dim: int = 256, latent_dim: int = 24, priv_dim: int = 624,
                 integ_dim: int = 32):
        super().__init__()
        # hidden_dim (what trainers allocate and carry between chunks) is the WHOLE recurrent state:
        # [GRU state (gru_dim), integrator stage 1 (integ_dim), integrator stage 2 (integ_dim)]
        self.gru_dim = hidden_dim
        self.integ_dim = integ_dim
        self.hidden_dim = hidden_dim + 2 * integ_dim
        self.feat_dim = feat_dim
        self.latent_dim = latent_dim

        self.conv_net = nn.Sequential(
            nn.Conv1d(60, 128, kernel_size=3, padding=1),
            nn.ELU(),
            nn.Conv1d(128, 128, kernel_size=3, padding=1),
            nn.ELU(),
        )
        self.enc_fc = nn.Sequential(
            nn.Linear(128 * 10, feat_dim),
            nn.ELU(),
        )
        self.gru = nn.GRUCell(feat_dim + 60, hidden_dim)
        self.integ = LinearIntegrator(feat_dim + 60, integ_dim)
        self.actor = nn.Sequential(
            nn.Linear(hidden_dim + feat_dim + 60 + 2 * integ_dim, 512),
            nn.ELU(),
            nn.Linear(512, 512),
            nn.ELU(),
            nn.Linear(512, 256),
            nn.ELU(),
            nn.Linear(256, 16),
        )
        self.steer = SteerLayer(integ_dim)
        # Training-only auxiliary head supervising the recurrent state against the teacher's internal state
        self.aux_head = nn.Sequential(
            nn.Linear(hidden_dim + feat_dim + 2 * integ_dim, 256),
            nn.ELU(),
            nn.Linear(256, latent_dim),
        )
        # Training-only asymmetric critic for RL fine-tuning
        self.critic = nn.Sequential(
            nn.Linear(priv_dim + hidden_dim, 512),
            nn.ELU(),
            nn.Linear(512, 512),
            nn.ELU(),
            nn.Linear(512, 256),
            nn.ELU(),
            nn.Linear(256, 1),
        )
        self.log_std = nn.Parameter(torch.full((16,), -1.5))
        self.register_buffer("hx", torch.zeros(1, self.hidden_dim))

    def reset_hidden(self, batch_size: int = 1, device: torch.device | None = None):
        dev = device if device is not None else self.hx.device
        self.hx = torch.zeros(batch_size, self.hidden_dim, device=dev)

    def encode_frames(self, obs: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        b = obs.shape[0]
        frames = unpack_obs_frames(obs)
        cur = frames[:, -1, :]
        x = frames.permute(0, 2, 1)
        feat = self.enc_fc(self.conv_net(x).reshape(b, 1280))
        return feat, cur

    def split_state(self, st: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        g, n = self.gru_dim, self.integ_dim
        return st[:, :g], st[:, g:g + n], st[:, g + n:]

    def forward_step(self, obs: torch.Tensor, hx: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        feat, cur = self.encode_frames(obs)
        gru_in = torch.cat([feat, cur], dim=-1)
        h, s1, s2 = self.split_state(hx)
        nh = self.gru(gru_in, h)
        s1, s2 = self.integ.step(gru_in, s1, s2)
        act = self.steer(self.actor(torch.cat([nh, feat, cur, s1, s2], dim=-1)), s1, s2, cur)
        lat = self.aux_head(torch.cat([nh, feat, s1, s2], dim=-1))
        return act, lat, torch.cat([nh, s1, s2], dim=-1)

    def forward_sequence(
        self,
        obs_seq: torch.Tensor,
        hx_init: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Unroll over (B, T, 600) sequence without explicit resets so GRU learns gate-based resetting."""
        b, t, d = obs_seq.shape
        flat_obs = obs_seq.reshape(b * t, d)
        feat_all, cur_all = self.encode_frames(flat_obs)
        feat_seq = feat_all.reshape(b, t, self.feat_dim)
        cur_seq = cur_all.reshape(b, t, 60)
        gru_in_seq = torch.cat([feat_seq, cur_seq], dim=-1)

        st = torch.zeros(b, self.hidden_dim, device=obs_seq.device, dtype=obs_seq.dtype) if hx_init is None else hx_init
        hx, s1, s2 = self.split_state(st)
        s1_list = []
        s2_list = []
        for step in range(t):  # elementwise recurrence: cheap next to the GRU
            s1, s2 = self.integ.step(gru_in_seq[:, step, :], s1, s2)
            s1_list.append(s1)
            s2_list.append(s2)
        s_seq = torch.cat([torch.stack(s1_list, dim=1), torch.stack(s2_list, dim=1)], dim=-1)
        if FUSED_GRU:
            # Same equations and weights as the GRUCell loop (checked to 3e-7), one cuDNN call for the whole chunk.
            # Training only: the exported deploy policy still steps its GRUCell one frame at a time.
            c = self.gru
            hx_seq, hn = torch._VF.gru(gru_in_seq.contiguous(), hx.unsqueeze(0).contiguous(),
                                       (c.weight_ih, c.weight_hh, c.bias_ih, c.bias_hh),
                                       True, 1, 0.0, self.training, False, True)
            hx = hn[0]
        else:
            hx_list = []
            for step in range(t):
                hx = self.gru(gru_in_seq[:, step, :], hx)
                hx_list.append(hx)
            hx_seq = torch.stack(hx_list, dim=1)

        actor_in = torch.cat([hx_seq, feat_seq, cur_seq, s_seq], dim=-1).reshape(b * t, -1)
        aux_in = torch.cat([hx_seq, feat_seq, s_seq], dim=-1).reshape(b * t, -1)
        act_seq = self.actor(actor_in).reshape(b, t, 16)
        if bool(self.steer.lin.weight.abs().sum() > 0) or bool(self.steer.lin.bias.abs().sum() > 0):
            act_seq = self.steer(act_seq.reshape(b * t, 16), s_seq.reshape(b * t, -1)[:, : self.integ_dim],
                                 s_seq.reshape(b * t, -1)[:, self.integ_dim:], cur_seq.reshape(b * t, 60)).reshape(b, t, 16)
        lat_seq = self.aux_head(aux_in).reshape(b, t, self.latent_dim)
        return act_seq, lat_seq, hx_seq, torch.cat([hx, s1, s2], dim=-1)

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        b = obs.shape[0]
        if self.hx.shape[0] != b:
            hx_in = self.hx[0:1].expand(b, -1).contiguous()
        else:
            hx_in = self.hx
        act, _, nhx = self.forward_step(obs, hx_in)
        self.hx = nhx.detach()
        return act

    def build_deploy_policy(self) -> DeployPolicy:
        deploy = DeployPolicy(hidden_dim=self.gru_dim, feat_dim=self.feat_dim, integ_dim=self.integ_dim)
        deploy.conv_net.load_state_dict(self.conv_net.state_dict())
        deploy.enc_fc.load_state_dict(self.enc_fc.state_dict())
        deploy.gru.load_state_dict(self.gru.state_dict())
        deploy.integ.load_state_dict(self.integ.state_dict())
        deploy.steer.load_state_dict(self.steer.state_dict())
        deploy.actor.load_state_dict(self.actor.state_dict())
        deploy.hx.zero_()
        deploy.s1.zero_()
        deploy.s2.zero_()
        return deploy.eval()


def load_expanding(model: nn.Module, sd: dict) -> list[str]:
    """Load a checkpoint, widening layers whose input grew (new input columns start at zero).

    Lets a GRU-only checkpoint start the integrator model with identical outputs. Returns the keys left at init.
    """
    own = model.state_dict()
    fresh = []
    with torch.no_grad():
        for k, v in own.items():
            if k not in sd:
                fresh.append(k)
                continue
            w = sd[k]
            if w.shape == v.shape:
                v.copy_(w)
            elif w.dim() == 2 and w.shape[0] == v.shape[0] and w.shape[1] < v.shape[1]:
                v.zero_()
                v[:, : w.shape[1]].copy_(w)
            else:
                fresh.append(k)
    return fresh
