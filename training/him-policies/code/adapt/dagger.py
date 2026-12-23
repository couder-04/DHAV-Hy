"""DAgger from terrain-specialist experts into one blind, deployable student.

The experts are privileged PPO policies (``AdaptActor`` mode ``expert``), one
per terrain family, each optionally a residual on the reduced-order controller
(``adapt.mpc``). The student is an ordinary deployable actor (the estimator
architecture: 6-frame history -> velocity, clearance, contact -> policy head),
so it exports to the same TorchScript policy as every other method.

Every iteration (Ross et al. 2011, with expert routing as in Zhuang et al. 2023):

1. Rollout. Each env is labelled by the expert of its terrain column
   (``terrain_type`` group). With probability beta the env executes the expert
   action, otherwise the student's; the label is always the expert's, so the
   states come increasingly from the student's own mistakes.
2. The student's error on this fresh on-policy batch is logged before fitting
   (the number DAgger drives down).
3. The batch is added to a replay buffer of the last ``buffer_size`` labelled
   states (aggregation), and the student's policy head is fitted by regression
   on samples from the whole buffer. The history encoder is fitted on the same
   samples with the estimator's own loss (true velocity, clearance, contact).
4. beta <- max(beta_min, beta * beta_decay).

The PPO critic is built (the runner expects one) but never trained. Experts are
loaded on the first rollout step, so evaluating a finished student never needs
the expert checkpoints.
"""

from __future__ import annotations

import copy

import torch
import torch.nn.functional as F
from tensordict import TensorDict

from .algorithm import AdaptPPO
from .privileged import AUX_CLEARANCE_DIM, AUX_CONTACT_DIM

DEFAULTS = {
    "experts": [],            # [{"ckpt", "method", "terrains": [sub-terrain names]}]
    "terrain_columns": [],    # sub-terrain name of each terrain column, in order
    "fallback": 0,            # expert for columns no expert claims (and plain planes)
    "beta0": 1.0,
    "beta_decay": 0.95,
    "beta_min": 0.0,
    "buffer_size": 1_000_000,
    "batch": 8192,
    "updates": 100,           # gradient steps per iteration
    "learning_rate": 1.0e-3,
    "max_grad_norm": 1.0,
}
AUX_DIM = AUX_CONTACT_DIM + AUX_CLEARANCE_DIM


class DaggerPPO(AdaptPPO):
    def __init__(self, actor, critic, storage, dagger: dict | None = None, **kwargs) -> None:
        super().__init__(actor, critic, storage, **kwargs)
        self.dcfg = {**DEFAULTS, **(dagger or {})}
        self.beta = float(self.dcfg["beta0"])
        self.experts: list | None = None
        self.bc_optimizer = torch.optim.Adam(self.actor.mlp.parameters(), lr=self.dcfg["learning_rate"])
        self._roll: dict[str, torch.Tensor] = {}
        self._t = 0
        self._ring: dict[str, torch.Tensor] = {}
        self._ptr = 0
        self._size = 0
        self._stats = {"teacher_frac": 0.0, "gap": 0.0, "steps": 0}

    # --- EXPERTS ---
    def _build_experts(self, obs: TensorDict) -> None:
        from .actor import AdaptActor
        from .methods import METHODS

        d = self.dcfg
        if not d["experts"]:
            raise ValueError("DAgger needs expert checkpoints (adapt_train.py --experts)")
        with torch.inference_mode(False):
            models = []
            for spec in d["experts"]:
                _, method_cfg, _ = METHODS[spec["method"]]
                kw = copy.deepcopy(d["expert_actor"])
                model = AdaptActor(obs, {"actor": ["actor"]}, "actor", d["num_actions"], **kw,
                                   method="expert", method_cfg=dict(method_cfg),
                                   layout=d["layout"], mpc_params=d["mpc_params"])
                state = torch.load(spec["ckpt"], map_location="cpu", weights_only=False)
                model.load_state_dict(state["actor_state_dict"], strict=True)
                model.to(self.device).eval()
                for p in model.parameters():
                    p.requires_grad_(False)
                models.append(model)
                print(f"[dagger] expert {spec['method']} for {spec['terrains']} <- {spec['ckpt']}")
            route = torch.full((max(len(d["terrain_columns"]), 1),), int(d["fallback"]), dtype=torch.long)
            for i, spec in enumerate(d["experts"]):
                for col, name in enumerate(d["terrain_columns"]):
                    if name in spec["terrains"]:
                        route[col] = i
        self.experts = models
        self.route = route.to(self.device)

    def _teacher(self, obs: TensorDict) -> torch.Tensor:
        n = obs["actor"].shape[0]
        if "terrain_type" in obs.keys():
            col = obs["terrain_type"].view(-1).long()
            ok = (col >= 0) & (col < len(self.route))
            which = torch.where(ok, self.route[col.clamp(0, len(self.route) - 1)],
                                torch.full_like(col, int(self.dcfg["fallback"])))
        else:
            which = torch.full((n,), int(self.dcfg["fallback"]), dtype=torch.long, device=self.device)
        label = None
        for i, model in enumerate(self.experts):
            rows = which == i
            if not rows.any():
                continue
            a = model(obs[rows])
            if label is None:
                label = a.new_zeros(n, a.shape[-1])
            label[rows] = a
        return label

    # --- ROLLOUT ---
    def _store(self, key: str, value: torch.Tensor) -> None:
        if key not in self._roll:
            t = self.storage.num_transitions_per_env
            with torch.inference_mode(False):  # trained on later, outside inference mode
                self._roll[key] = torch.zeros(t, *value.shape, device=self.device)
        self._roll[key][self._t].copy_(value)

    def act(self, obs: TensorDict) -> torch.Tensor:
        if self.experts is None:
            self._build_experts(obs)
        self.actor(obs, stochastic_output=True)  # keeps the logged action std current
        student = self.actor.output_mean
        teacher = self._teacher(obs)
        use_teacher = torch.rand(student.shape[0], 1, device=self.device) < self.beta
        crit = obs["critic"]
        vs = self.actor.vel_slice
        self._store("x", obs["actor"])
        self._store("y", teacher)
        self._store("v", crit[..., vs[0] : vs[1]])
        if "aux_targets" in obs.keys():
            self._store("aux", obs["aux_targets"])
        self._t += 1
        s = self._stats
        s["teacher_frac"] += use_teacher.float().mean().item()
        s["gap"] += (student - teacher).pow(2).mean().item()
        s["steps"] += 1
        return torch.where(use_teacher, teacher, student)

    def process_env_step(self, obs, rewards, dones, extras) -> None:
        self.actor.update_normalization(obs)

    def compute_returns(self, obs) -> None:
        pass

    # --- UPDATE ---
    def _append(self, batch: dict[str, torch.Tensor]) -> None:
        cap = int(self.dcfg["buffer_size"])
        m = next(iter(batch.values())).shape[0]
        if not self._ring:
            self._ring = {k: torch.zeros(cap, v.shape[-1], device=self.device) for k, v in batch.items()}
        idx = (self._ptr + torch.arange(m, device=self.device)) % cap
        for k, v in batch.items():
            self._ring[k][idx] = v
        self._ptr = int((self._ptr + m) % cap)
        self._size = min(cap, self._size + m)

    def _student(self, x: torch.Tensor) -> torch.Tensor:
        return self.actor(TensorDict({"actor": x}, batch_size=[x.shape[0]]))

    def update(self) -> dict[str, float]:
        d, actor = self.dcfg, self.actor
        t = self._t
        batch = {k: v[:t].flatten(0, 1) for k, v in self._roll.items()}
        self._t = 0
        with torch.no_grad():
            onpolicy = F.mse_loss(self._student(batch["x"]), batch["y"]).item()
        self._append(batch)

        sums = {"bc_mse": 0.0}
        for _ in range(int(d["updates"])):
            idx = torch.randint(0, self._size, (int(d["batch"]),), device=self.device)
            x, y = self._ring["x"][idx], self._ring["y"][idx]
            bc = F.mse_loss(self._student(x), y)
            self.bc_optimizer.zero_grad()
            bc.backward()
            torch.nn.utils.clip_grad_norm_(actor.mlp.parameters(), d["max_grad_norm"])
            self.bc_optimizer.step()
            sums["bc_mse"] += bc.item()
            if self.aux_optimizer is not None:
                hist = actor._history(TensorDict({"actor": x}, batch_size=[x.shape[0]]))
                aux = self._ring["aux"][idx] if "aux" in self._ring else None
                loss, logs, _ = actor.explicit_loss(hist, self._ring["v"][idx], aux)
                self.aux_optimizer.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.aux_params, self.aux_max_grad_norm)
                self.aux_optimizer.step()
                for k, v in logs.items():
                    sums[f"aux_{k}"] = sums.get(f"aux_{k}", 0.0) + v

        n_up = max(int(d["updates"]), 1)
        s = self._stats
        steps = max(s["steps"], 1)
        out = {f"dagger/{k}": v / n_up for k, v in sums.items()}
        out.update({
            "dagger/onpolicy_mse": onpolicy,
            "dagger/beta": self.beta,
            "dagger/teacher_frac": s["teacher_frac"] / steps,
            "dagger/action_gap": s["gap"] / steps,
            "dagger/buffer_rows": float(self._size),
        })
        self._stats = {"teacher_frac": 0.0, "gap": 0.0, "steps": 0}
        self.beta = max(float(d["beta_min"]), self.beta * float(d["beta_decay"]))
        return out

    # --- CHECKPOINT ---
    def save(self) -> dict:
        saved = super().save()
        saved["bc_optimizer_state_dict"] = self.bc_optimizer.state_dict()
        saved["dagger_beta"] = self.beta
        return saved

    def load(self, loaded_dict: dict, load_cfg: dict | None, strict: bool) -> bool:
        it = super().load(loaded_dict, load_cfg, strict)
        if load_cfg is None or load_cfg.get("optimizer"):
            if "bc_optimizer_state_dict" in loaded_dict:
                self.bc_optimizer.load_state_dict(loaded_dict["bc_optimizer_state_dict"])
            self.beta = float(loaded_dict.get("dagger_beta", self.beta))
        return it
