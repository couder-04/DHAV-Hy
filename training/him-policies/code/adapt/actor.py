"""Actor with a history encoder: one class, one mode per method.

Every deployable mode has the same inference graph::

    history (H x frame, term-major) --> feature() --> f
    history --> newest frame -------------------------+--> mlp --> actions

so deployment needs only the actor obs group, exactly like the stock MLP. What
differs per method is what ``feature`` learns (the auxiliary loss, see
``aux_loss``) and, for teacher modes, what the policy sees during training.

Modes (paper sizes and targets; see claude_reports for the audit):
    estimator   explicit regression of base velocity (3), wheel clearance (4)
                and wheel contact probability (4) (Ji et al. 2022, Sec. II-B)
    him         velocity regression + SwAV-contrastive latent against the next
                step's privileged proprioception and true velocity, as in the
                official HIMLoco code (target encoder 128-64, temperature 3.0)
    dreamwaq    beta-VAE: velocity + latent, decoder reconstructs the next
                frame from the latent; AdaBoot feeds the true velocity with
                probability 1 - p_boot (Nahrendra et al. 2023, Eq. 8)
    rma         phase "teacher": latent from the environment parameters
                (``env_factors`` group), trained by PPO; phase "adapt": a
                temporal-convolution encoder over the history regresses the
                frozen teacher latent (Kumar et al. 2021, Sec. IV-B)
    cts         concurrent teacher/student groups sharing one policy head
    expert      privileged terrain specialist for DAgger (not deployable): the
                policy reads the newest frame, an encoding of the critic and
                ``mpc_state`` groups and, with ``prior="mpc"``, the plan of the
                reduced-order controller (``adapt.mpc``), whose wheel targets
                are added to the action mean, so PPO learns a residual on the
                controller (Johannink et al. 2019; Jenelten et al. 2024)

PPO never trains ``feature`` (its output enters the policy detached); only the
auxiliary optimizer in ``adapt.algorithm.AdaptPPO`` does.
"""

from __future__ import annotations

import copy

import torch
import torch.nn as nn
import torch.nn.functional as F
from tensordict import TensorDict

from rsl_rl.models import MLPModel
from rsl_rl.modules import MLP
from rsl_rl.utils import resolve_nn_activation, unpad_trajectories

from .layout import newest_frame_index, time_major_index
from .mpc import MPC_PLAN_DIM, MPC_STATE_DIM, MPC_STATE_KEY, WheelMPC
from .privileged import AUX_CLEARANCE_DIM, AUX_CONTACT_DIM, ENV_FACTORS_DIM

BOOT_MASK_KEY = "boot_mask"
AUX_TARGETS_KEY = "aux_targets"
ENV_FACTORS_KEY = "env_factors"

# --- METHOD DEFAULTS ---
DEFAULTS: dict[str, dict] = {
    "estimator": {"enc_hidden": (256, 128), "aux_heads": True, "clearance_coef": 1.0,
                  "contact_coef": 1.0},
    "him": {"enc_hidden": (512, 256, 128), "target_hidden": (128, 64), "latent_dim": 16,
            "num_prototypes": 32, "temperature": 3.0, "contrastive_coef": 1.0,
            "target": "privileged"},
    "dreamwaq": {"enc_hidden": (128, 64), "dec_hidden": (64, 128), "latent_dim": 16,
                 "beta": 1.0, "adaboot": True, "decoder_input": "latent"},
    "rma": {"enc_hidden": (256, 128), "priv_hidden": (256, 128), "latent_dim": 8,
            "phase": "teacher", "encoder": "tcn", "tcn_channels": 32,
            "teacher_input": ENV_FACTORS_KEY},
    "cts": {"enc_hidden": (512, 256), "priv_hidden": (512, 256), "latent_dim": 32,
            "teacher_frac": 0.75},
    "expert": {"priv_hidden": (256, 128), "latent_dim": 32, "prior": "mpc", "residual_init": 0.1,
               "mpc": {}},
}

VEL_TERM = "base_lin_vel"
# HIM's successor target: next-step proprioception without the commands, plus
# the true base velocity (HIMLoco him_estimator.py, next critic obs [3:48]).
HIM_TARGET_TERMS = ("base_ang_vel", "projected_gravity", "joint_pos", "joint_vel", "actions",
                    VEL_TERM)
# RMA adaptation module: 1-D convolutions (channels, kernel, stride), Sec. IV-B.
TCN_LAYERS = ((8, 4), (5, 1), (5, 1))


class Feature(nn.Module):
    """History -> [explicit | latent] feature. The deployable part of every mode.

    The last ``n_prob`` explicit outputs are logits; the policy sees their
    sigmoid (a probability), the auxiliary loss the raw logits.
    """

    def __init__(
        self,
        in_dim: int,
        n_explicit: int,
        n_latent: int,
        hidden: tuple[int, ...],
        activation: str,
        normalize_latent: bool = False,
        variational: bool = False,
        n_prob: int = 0,
    ) -> None:
        super().__init__()
        self.n_explicit = n_explicit
        self.n_latent = n_latent
        self.n_prob = n_prob
        self.normalize_latent = normalize_latent
        self.variational = variational
        out_dim = n_explicit + n_latent * (2 if variational else 1)
        self.net = MLP(in_dim, out_dim, hidden, activation)

    def heads(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Raw (explicit, latent mean, latent log-variance)."""
        y = self.net(x)
        e = y[..., : self.n_explicit]
        z = y[..., self.n_explicit : self.n_explicit + self.n_latent]
        if self.variational:
            logvar = y[..., self.n_explicit + self.n_latent :]
        else:
            logvar = torch.zeros_like(z)
        return e, z, logvar

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        e, z, _ = self.heads(x)
        if self.n_prob > 0:
            split = self.n_explicit - self.n_prob
            e = torch.cat([e[..., :split], torch.sigmoid(e[..., split:])], dim=-1)
        if self.normalize_latent and self.n_latent > 0:
            z = F.normalize(z, dim=-1)
        return torch.cat([e, z], dim=-1)


class TemporalFeature(nn.Module):
    """History -> latent through a per-frame embedding and 1-D convolutions.

    RMA's adaptation module: frames are embedded to ``channels``, convolved
    over time, flattened and projected to the latent. Kernels shrink to the
    remaining sequence length, so short histories still build.
    """

    def __init__(
        self,
        term_dims: list[int],
        history: int,
        n_latent: int,
        channels: int,
        activation: str,
    ) -> None:
        super().__init__()
        self.n_explicit = 0
        self.n_latent = n_latent
        self.history = history
        self.frame_dim = sum(term_dims)
        self.register_buffer(
            "seq_idx", torch.tensor(time_major_index(term_dims, history), dtype=torch.long),
            persistent=False,
        )
        self.embed = nn.Sequential(nn.Linear(self.frame_dim, channels), resolve_nn_activation(activation))
        convs: list[nn.Module] = []
        length = history
        for kernel, stride in TCN_LAYERS:
            k = min(kernel, length)
            convs += [nn.Conv1d(channels, channels, k, stride), resolve_nn_activation(activation)]
            length = (length - k) // stride + 1
        self.convs = nn.Sequential(*convs)
        self.out = nn.Linear(channels * length, n_latent)

    def heads(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        z = self.forward(x)
        return z[..., :0], z, torch.zeros_like(z)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        lead = x.shape[:-1]
        seq = x.index_select(-1, self.seq_idx).reshape(-1, self.history, self.frame_dim)
        h = self.embed(seq).transpose(1, 2)  # [B, channels, time]
        z = self.out(self.convs(h).flatten(1))
        return z.reshape(list(lead) + [self.n_latent])


def _sinkhorn(scores: torch.Tensor, eps: float = 0.05, iters: int = 3) -> torch.Tensor:
    """Equal-partition soft cluster assignments (SwAV)."""
    q = torch.exp((scores - scores.max()) / eps).t()
    q = q / q.sum()
    k, b = q.shape
    for _ in range(iters):
        q = q / q.sum(dim=1, keepdim=True) / k
        q = q / q.sum(dim=0, keepdim=True) / b
    return (q * b).t()


def _slice_index(slices: dict, names: tuple[str, ...]) -> list[int]:
    missing = [n for n in names if n not in slices]
    if missing:
        raise ValueError(f"critic obs lacks terms {missing}; have {list(slices)}")
    return [i for n in names for i in range(slices[n][0], slices[n][1])]


class AdaptActor(MLPModel):
    """rsl_rl actor: newest frame + learned history feature -> MLP head."""

    def __init__(
        self,
        obs: TensorDict,
        obs_groups: dict[str, list[str]],
        obs_set: str,
        output_dim: int,
        hidden_dims: tuple[int, ...] | list[int] = (512, 256, 128),
        activation: str = "elu",
        obs_normalization: bool = False,
        distribution_cfg: dict | None = None,
        method: str = "estimator",
        method_cfg: dict | None = None,
        layout: dict | None = None,
        mpc_params: dict | None = None,
    ) -> None:
        if method not in DEFAULTS:
            raise ValueError(f"unknown method {method!r}; expected one of {sorted(DEFAULTS)}")
        if layout is None:
            raise ValueError("AdaptActor needs the env layout (injected by the adapt runner)")
        mc = {**DEFAULTS[method], **(method_cfg or {})}
        use_prior = method == "expert" and mc["prior"] == "mpc"
        if use_prior and mpc_params is None:
            raise ValueError("the mpc prior needs the robot parameters (injected by the adapt runner)")
        frame_dim = int(layout["frame_dim"])
        n_explicit = {
            "estimator": 3 + (AUX_CLEARANCE_DIM + AUX_CONTACT_DIM if mc.get("aux_heads") else 0),
            "him": 3,
            "dreamwaq": 3,
            "expert": MPC_PLAN_DIM if use_prior else 0,
        }.get(method, 0)
        feat_dim = n_explicit + mc.get("latent_dim", 0)
        # The head's input width must be known inside MLPModel.__init__.
        object.__setattr__(self, "_head_in_dim", frame_dim + feat_dim)
        super().__init__(
            obs, obs_groups, obs_set, output_dim, hidden_dims, activation, obs_normalization,
            distribution_cfg,
        )

        self.method = method
        self.mc = mc
        self.phase = mc.get("phase", "")
        self.register_buffer(
            "frame_idx",
            torch.tensor(newest_frame_index(layout["term_dims"], layout["history"]), dtype=torch.long),
            persistent=False,
        )
        slices = layout["critic_slices"]
        vel = slices.get(VEL_TERM)
        self.vel_slice = tuple(vel) if vel else None
        if method in ("estimator", "him", "dreamwaq") and self.vel_slice is None:
            raise ValueError(f"{method} needs a {VEL_TERM!r} critic term for its velocity target")

        hist_dim = self.obs_dim
        critic_dim = obs["critic"].shape[-1]
        act = activation
        if method == "estimator":
            self.feature = Feature(hist_dim, n_explicit, 0, mc["enc_hidden"], act,
                                   n_prob=AUX_CONTACT_DIM if mc["aux_heads"] else 0)
        elif method == "him":
            d = mc["latent_dim"]
            if mc["target"] == "privileged":
                target_idx = _slice_index(slices, HIM_TARGET_TERMS)
            else:  # "next_frame": the newest actor frame at t+1 (round-1 variant)
                target_idx = []
            self.register_buffer("him_target_idx", torch.tensor(target_idx, dtype=torch.long),
                                 persistent=False)
            self.feature = Feature(hist_dim, 3, d, mc["enc_hidden"], act, normalize_latent=True)
            self.target = MLP(len(target_idx) or frame_dim, d, mc["target_hidden"], act)
            self.prototypes = nn.Linear(d, mc["num_prototypes"], bias=False)
        elif method == "dreamwaq":
            d = mc["latent_dim"]
            self.feature = Feature(hist_dim, 3, d, mc["enc_hidden"], act, variational=True)
            dec_in = d if mc["decoder_input"] == "latent" else 3 + d
            self.decoder = MLP(dec_in, frame_dim, mc["dec_hidden"], act)
        elif method == "rma":
            d = mc["latent_dim"]
            if mc["encoder"] == "tcn":
                self.feature = TemporalFeature(layout["term_dims"], layout["history"], d,
                                               mc["tcn_channels"], act)
            else:
                self.feature = Feature(hist_dim, 0, d, mc["enc_hidden"], act)
            priv_dim = ENV_FACTORS_DIM if mc["teacher_input"] == ENV_FACTORS_KEY else critic_dim
            self.priv_enc = MLP(priv_dim, d, mc["priv_hidden"], act)
        elif method == "cts":
            d = mc["latent_dim"]
            self.feature = Feature(hist_dim, 0, d, mc["enc_hidden"], act, normalize_latent=True)
            self.priv_enc = MLP(critic_dim, d, mc["priv_hidden"], act)
        elif method == "expert":
            self.priv_enc = MLP(critic_dim + MPC_STATE_DIM, mc["latent_dim"], mc["priv_hidden"], act)
            self.mpc = WheelMPC(mpc_params, **mc["mpc"]) if use_prior else None
            if use_prior:
                if self.distribution is not None and self.distribution.input_dim != output_dim:
                    raise ValueError("the mpc prior is added to the action mean; use a Gaussian "
                                     "distribution whose network output is the mean")
                # Start near the controller: a small residual on top of its plan.
                last = [m for m in self.mlp.modules() if isinstance(m, nn.Linear)][-1]
                with torch.no_grad():
                    last.weight.mul_(mc["residual_init"])
                    last.bias.zero_()

    # --- POLICY INPUT ---
    def _get_latent_dim(self) -> int:
        return self._head_in_dim

    def _history(self, obs: TensorDict) -> torch.Tensor:
        return self.obs_normalizer(torch.cat([obs[g] for g in self.obs_groups], dim=-1))

    def get_latent(self, obs: TensorDict, masks=None, hidden_state=None) -> torch.Tensor:
        hist = self._history(obs)
        frame = hist.index_select(-1, self.frame_idx)
        return torch.cat([frame, self._policy_feature(obs, hist)], dim=-1)

    def forward(self, obs: TensorDict, masks=None, hidden_state=None,
                stochastic_output: bool = False) -> torch.Tensor:
        if self.method != "expert" or self.mpc is None:
            return super().forward(obs, masks, hidden_state, stochastic_output)
        # Residual on the controller: the prior shifts the Gaussian mean, so the
        # log-probabilities PPO recomputes from stored observations match.
        obs = unpad_trajectories(obs, masks) if masks is not None else obs
        frame = self._history(obs).index_select(-1, self.frame_idx)
        prior, plan = self.mpc(obs[MPC_STATE_KEY])
        out = self.mlp(torch.cat([frame, self._privileged_latent(obs), plan], dim=-1)) + prior
        if self.distribution is not None:
            if stochastic_output:
                self.distribution.update(out)
                return self.distribution.sample()
            return self.distribution.deterministic_output(out)
        return out

    def _privileged_latent(self, obs: TensorDict) -> torch.Tensor:
        return self.priv_enc(torch.cat([obs["critic"], obs[MPC_STATE_KEY]], dim=-1))

    def _policy_feature(self, obs: TensorDict, hist: torch.Tensor) -> torch.Tensor:
        if self.method == "expert":
            z = self._privileged_latent(obs)
            if self.mpc is None:
                return z
            return torch.cat([z, self.mpc(obs[MPC_STATE_KEY])[1]], dim=-1)
        if self.method == "rma" and self.phase == "teacher":
            return self.priv_enc(obs[self.mc["teacher_input"]])
        if self.method == "cts":
            student = self.feature(hist).detach()
            if "teacher_mask" not in obs.keys():
                return student
            teacher = F.normalize(self.priv_enc(obs["critic"]), dim=-1)
            m = obs["teacher_mask"]
            return m * teacher + (1.0 - m) * student
        f = self.feature(hist).detach()
        if self.method == "dreamwaq" and BOOT_MASK_KEY in obs.keys():
            # AdaBoot: 1 = the policy consumes the estimate, 0 = the true velocity.
            m = obs[BOOT_MASK_KEY]
            v_true = obs["critic"][..., self.vel_slice[0] : self.vel_slice[1]]
            f = torch.cat([m * f[..., :3] + (1.0 - m) * v_true, f[..., 3:]], dim=-1)
        return f

    # --- AUXILIARY LEARNING ---
    @property
    def deployable(self) -> bool:
        return not ((self.method == "rma" and self.phase == "teacher") or self.method == "expert")

    def aux_parameters(self) -> list[nn.Parameter]:
        """Parameters trained by the auxiliary loss, never by PPO."""
        if (self.method == "rma" and self.phase == "teacher") or self.method == "expert":
            return []
        mods = {
            "estimator": [self.feature],
            "him": [self.feature, getattr(self, "target", None), getattr(self, "prototypes", None)],
            "dreamwaq": [self.feature, getattr(self, "decoder", None)],
            "rma": [self.feature],
            "cts": [self.feature],
        }[self.method]
        return [p for m in mods if m is not None for p in m.parameters()]

    def explicit_loss(self, hist: torch.Tensor, v_true: torch.Tensor, aux: torch.Tensor | None):
        """Velocity regression, plus the estimator's clearance and contact heads.

        Shared by the estimator family and the DAgger student. Returns the loss,
        its logs and the feature heads (explicit, latent, log-variance).
        """
        e, z, logvar = self.feature.heads(hist)
        loss = F.mse_loss(e[..., :3], v_true)
        logs = {"vel_mse": loss.item()}
        if self.method == "estimator" and self.mc["aux_heads"] and aux is not None:
            contact = aux[..., :AUX_CONTACT_DIM]
            clearance = aux[..., AUX_CONTACT_DIM : AUX_CONTACT_DIM + AUX_CLEARANCE_DIM]
            clear_mse = F.mse_loss(e[..., 3 : 3 + AUX_CLEARANCE_DIM], clearance)
            contact_bce = F.binary_cross_entropy_with_logits(e[..., 3 + AUX_CLEARANCE_DIM :], contact)
            loss = loss + self.mc["clearance_coef"] * clear_mse + self.mc["contact_coef"] * contact_bce
            logs["clearance_mse"] = clear_mse.item()
            logs["contact_bce"] = contact_bce.item()
        return loss, logs, (e, z, logvar)

    def aux_loss(
        self, obs: TensorDict, next_obs: TensorDict, valid: torch.Tensor
    ) -> tuple[torch.Tensor, dict[str, float]]:
        """Auxiliary loss on a flat batch of transitions.

        Args:
            obs: observations at t.
            next_obs: observations at t+1 (successor-state targets).
            valid: rows whose t+1 observation belongs to the same episode.
        """
        hist = self._history(obs)
        crit = obs["critic"]
        logs: dict[str, float] = {}

        if self.method in ("estimator", "him", "dreamwaq"):
            v_true = crit[..., self.vel_slice[0] : self.vel_slice[1]]
            aux = obs[AUX_TARGETS_KEY] if AUX_TARGETS_KEY in obs.keys() else None
            loss, logs, (e, z, logvar) = self.explicit_loss(hist, v_true, aux)
            v_hat = e[..., :3]

            if self.method == "him" and valid.any():
                if self.mc["target"] == "privileged":
                    succ = next_obs["critic"][valid].index_select(-1, self.him_target_idx)
                else:
                    succ = next_obs["actor"][valid].index_select(-1, self.frame_idx)
                zs = F.normalize(z[valid], dim=-1)
                zt = F.normalize(self.target(succ), dim=-1)
                protos = F.normalize(self.prototypes.weight, dim=-1)
                s_src, s_tgt = zs @ protos.t(), zt @ protos.t()
                with torch.no_grad():
                    q_src, q_tgt = _sinkhorn(s_src), _sinkhorn(s_tgt)
                tau = self.mc["temperature"]
                swav = -0.5 * (
                    (q_src * F.log_softmax(s_tgt / tau, dim=-1)).sum(-1)
                    + (q_tgt * F.log_softmax(s_src / tau, dim=-1)).sum(-1)
                ).mean()
                loss = loss + self.mc["contrastive_coef"] * swav
                logs["swav"] = swav.item()

            if self.method == "dreamwaq":
                zs = z + torch.exp(0.5 * logvar) * torch.randn_like(z)
                kl = -0.5 * (1.0 + logvar - z.pow(2) - logvar.exp()).sum(-1).mean()
                loss = loss + self.mc["beta"] * kl
                logs["kl"] = kl.item()
                if valid.any():
                    next_frame = next_obs["actor"].index_select(-1, self.frame_idx)
                    dec_in = zs if self.mc["decoder_input"] == "latent" else torch.cat([v_hat, zs], -1)
                    recon = self.decoder(dec_in[valid])
                    rec = F.mse_loss(recon, next_frame[valid])
                    loss = loss + rec
                    logs["recon_mse"] = rec.item()
            return loss, logs

        # rma (adapt phase) / cts: regress the privileged latent.
        with torch.no_grad():
            if self.method == "rma":
                target = self.priv_enc(obs[self.mc["teacher_input"]])
            else:
                target = F.normalize(self.priv_enc(crit), dim=-1)
        pred = self.feature(hist)
        rows = torch.ones(pred.shape[0], dtype=torch.bool, device=pred.device)
        if self.method == "cts" and "teacher_mask" in obs.keys():
            rows = obs["teacher_mask"].squeeze(-1) < 0.5
            if not rows.any():
                return pred.sum() * 0.0, logs
        loss = F.mse_loss(pred[rows], target[rows])
        logs["latent_mse"] = loss.item()
        return loss, logs

    # --- INTROSPECTION (evaluation telemetry) ---
    @torch.no_grad()
    def estimate(self, obs: TensorDict) -> dict[str, torch.Tensor]:
        """What the deployable feature believes: velocity and latent, if any."""
        if self.method == "expert":
            if self.mpc is None:
                return {}
            _, plan = self.mpc(obs[MPC_STATE_KEY])
            return {"mpc_accel": plan[..., 0:1], "mpc_speed_next": plan[..., 1:2]}
        f = self.feature(self._history(obs))
        n = self.feature.n_explicit
        out: dict[str, torch.Tensor] = {}
        if n >= 3:
            out["v_b_est"] = f[..., :3]
        if self.method == "estimator" and self.mc["aux_heads"]:
            out["wheel_clearance_est"] = f[..., 3 : 3 + AUX_CLEARANCE_DIM]
            out["wheel_contact_est"] = f[..., 3 + AUX_CLEARANCE_DIM : n]
        if self.feature.n_latent > 0:
            out["z_latent"] = f[..., n:]
        return out

    # --- EXPORT ---
    def as_jit(self) -> nn.Module:
        return _DeployModel(self)

    def as_onnx(self, verbose: bool) -> nn.Module:
        return _OnnxDeployModel(self)


class _DeployModel(nn.Module):
    """history -> actions, using only the deployable (student) path."""

    def __init__(self, model: AdaptActor) -> None:
        super().__init__()
        self.obs_normalizer = copy.deepcopy(model.obs_normalizer)
        self.feature = copy.deepcopy(model.feature)
        self.mlp = copy.deepcopy(model.mlp)
        if model.distribution is not None:
            self.deterministic_output = model.distribution.as_deterministic_output_module()
        else:
            self.deterministic_output = nn.Identity()
        self.register_buffer("frame_idx", model.frame_idx.clone())
        self.input_size = model.obs_dim

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.obs_normalizer(x)
        frame = x.index_select(-1, self.frame_idx)
        out = self.mlp(torch.cat([frame, self.feature(x)], dim=-1))
        return self.deterministic_output(out)

    @torch.jit.export
    def reset(self) -> None:
        pass


class _OnnxDeployModel(_DeployModel):
    is_recurrent: bool = False

    def get_dummy_inputs(self) -> tuple[torch.Tensor]:
        return (torch.zeros(1, self.input_size),)

    @property
    def input_names(self) -> list[str]:
        return ["obs"]

    @property
    def output_names(self) -> list[str]:
        return ["actions"]
