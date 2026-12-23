"""Stock PPO actor-critic runner for the rlp mjlab velocity tasks.

Replaces the former HIM / H-Infinity runners. PPO, the actor, the critic and
the rollout loop are all inherited unchanged from
``mjlab.rl.MjlabOnPolicyRunner`` -> ``rsl_rl.runners.OnPolicyRunner``. The
actor is rsl-rl's ``MLPModel`` and it consumes the env's ``actor`` obs group
verbatim: mjlab flattens each obs term's history buffer oldest->newest and
concatenates per term, so the 360-d input is TERM-MAJOR (6 frames of a 60-d
one-step obs, each term holding its own 6 frames contiguously). There is no
history permutation and no estimator.

Only three things are added on top of the stock runner:

1. ``params/deploy.yaml`` at construction, so the sim2sim driver and the eval
   suite read this run's true action, obs and gain contract instead of
   guessing it.
2. The speed curriculum state (the env's ``_xt_speed*`` attributes) is
   carried through save/load, or a ``--resume`` silently restarts the speed
   ramp at its floor while keeping a large ``common_step_counter``.
3. The organized console log block (``logging.OrganizedLogger``), a
   presentation-only class swap that leaves every TB/W&B tag untouched.
"""

from __future__ import annotations

import os

import torch
from rsl_rl.env import VecEnv

from mjlab.rl import MjlabOnPolicyRunner

from rlpkg.deploy.mjlab_writer import dump_deploy_descriptor

# ``scripts/mjlab/train.py --warm_start <ckpt.pt>`` passes the path through this
# env var. mjlab builds runners as ``runner_cls(env, train_cfg, log_dir,
# device)`` with no route for extra arguments, so an env var is the only
# channel available.
_WARM_START_ENV = "rlp_WARM_START"

# Weights only: a fresh optimizer, iteration 0, and no curriculum state. This
# is what separates a warm start from a resume.
_WARM_START_LOAD_CFG = {
    "actor": True,
    "critic": True,
    "optimizer": False,
    "iteration": False,
    "rnd": False,
}

# Env attributes that hold curriculum state. ``curriculums.py`` names
# everything it persists with this prefix precisely so a checkpoint can
# round-trip it without enumeration.
_CURRICULUM_PREFIXES = ("_xt_speed",)


class rlpOnPolicyRunner(MjlabOnPolicyRunner):
    """Stock actor-critic runner + deploy descriptor + curriculum persistence."""

    def __init__(
        self,
        env: VecEnv,
        train_cfg: dict,
        log_dir: str | None = None,
        device: str = "cpu",
        **kwargs,
    ) -> None:
        # D-sym (15 Nov): left-right mirror loss on the actor (rl/symmetry.py). Unset = no symmetry term.
        if os.environ.get("RLX_SYM_LOSS") and isinstance(train_cfg, dict):
            from rlpkg.mjlab.rl.symmetry import mirror_obs_actions

            train_cfg["algorithm"]["symmetry_cfg"] = dict(
                data_augmentation_func=mirror_obs_actions,
                use_data_augmentation=False,
                use_mirror_loss=True,
                mirror_loss_coeff=float(os.environ["RLX_SYM_LOSS"]),
            )
            print(f"[symmetry] mirror loss on, coeff {os.environ['RLX_SYM_LOSS']}")
        super().__init__(env, train_cfg, log_dir, device, **kwargs)

        # State-preserving class swap: construction stays upstream's and every
        # TensorBoard / W&B tag is unchanged (see logging.py).
        from rlpkg.mjlab.rl.logging import OrganizedLogger

        self.logger.__class__ = OrganizedLogger

        # Deploy descriptor (shared deploy.yaml schema). Non-fatal: without it
        # the run simply has no deploy.yaml, and the eval suite says so.
        if log_dir is not None:
            try:
                _tc = train_cfg if isinstance(train_cfg, dict) else vars(train_cfg)
                dump_deploy_descriptor(
                    self.env.unwrapped,
                    log_dir,
                    num_one_step_obs=self._num_one_step_obs(),
                    raw_action_clip=_tc.get("clip_actions"),
                )
            except Exception as e:  # noqa: BLE001
                print(f"[WARN] deploy.yaml not written: {e}")

        # Warm start AFTER deploy.yaml: the descriptor must describe THIS run's
        # env, not the one the donor checkpoint came from.
        warm = os.environ.get(_WARM_START_ENV)
        if warm:
            self.warm_start(warm)
        self._sym_schedule()

    def _sym_schedule(self) -> None:
        """Gentler mirror loss (all off by default). RLX_SYM_DELAY=n: no mirror term for the first n updates;
        RLX_SYM_RAMP=m: then rise linearly to RLX_SYM_LOSS over m updates; RLX_SYM_STRAIGHT=1: only samples with a
        straight forward command (vx > RLX_SYM_VMIN, |vy| and |wz| < 0.05) enter the loss."""
        sym = getattr(getattr(self, "alg", None), "symmetry", None)
        if sym is None:
            return
        if os.environ.get("RLX_SYM_STRAIGHT", "0") == "1":
            import torch

            om = self.env.unwrapped.observation_manager
            off, sl = 0, None
            for name, dim in zip(om.active_terms["actor"], om.group_obs_term_dim["actor"]):
                total = int(dim[0])
                if name == "command":
                    sl = slice(off + total - 3, off + total)  # newest frame (history is oldest first)
                off += total
            if sl is None:
                raise KeyError("symmetry: no 'command' term in the actor observation")
            vmin = float(os.environ.get("RLX_SYM_VMIN", "0.3"))

            def compute_loss_straight(actor, batch, original_batch_size):
                cmd = batch.observations["actor"][:original_batch_size, sl]
                mask = ((cmd[:, 0] > vmin) & (cmd[:, 1].abs() < 0.05) & (cmd[:, 2].abs() < 0.05)).float()
                if not sym.use_data_augmentation:
                    batch.observations, _ = sym.data_augmentation_func(
                        env=sym.env, obs=batch.observations, actions=None
                    )
                mean_actions = actor(batch.observations.detach().clone())
                _, mean_symm = sym.data_augmentation_func(
                    env=sym.env, obs=None, actions=mean_actions[:original_batch_size]
                )
                sq = (mean_actions[original_batch_size:] - mean_symm.detach()[original_batch_size:]).pow(2).mean(dim=-1)
                loss = (sq * mask).sum() / mask.sum().clamp(min=1.0)
                return loss if sym.use_mirror_loss else loss.detach()

            sym.compute_loss = compute_loss_straight
            print(f"[symmetry] straight-command mask on (vx > {vmin})")
        delay = int(os.environ.get("RLX_SYM_DELAY", "0") or 0)
        ramp = int(os.environ.get("RLX_SYM_RAMP", "0") or 0)
        if (delay > 0 or ramp > 0) and sym.use_mirror_loss:
            target = float(sym.mirror_loss_coeff)
            orig_update = self.alg.update
            state = {"n": 0}

            def update_with_sym_ramp(*a, **k):
                n = state["n"]
                sym.mirror_loss_coeff = (
                    0.0 if n < delay else (target if ramp <= 0 else target * min(1.0, (n - delay + 1) / ramp))
                )
                state["n"] += 1
                return orig_update(*a, **k)

            self.alg.update = update_with_sym_ramp
            print(f"[symmetry] coefficient schedule: delay {delay}, ramp {ramp}, target {target}")

    # ----------------------------------------------------------- warm start
    def warm_start(self, path: str) -> None:
        """Transfer actor + critic weights from another run, then train fresh.

        A warm start is NOT a resume. Only the two networks cross over; the
        optimizer, the iteration counter, ``common_step_counter`` and the
        curriculum all begin at zero, so every schedule in the new task runs
        its full length against the donated policy.

        The point is staged training: converge something easy, then raise one
        difficulty at a time, each stage starting from a policy that already
        knows how to stand and roll. Each stage spends its gradient on the new
        difficulty instead of rediscovering locomotion.

        The donor must have the SAME observation and action widths. Loading is
        strict, so a mismatch raises here rather than silently half-loading a
        network -- a partially transferred policy is worse than a fresh one.
        """
        if not os.path.isfile(path):
            raise SystemExit(f"[ERROR] --warm_start: no such checkpoint: {path}")

        print(f"[INFO] warm start from {path}")
        load_cfg = dict(_WARM_START_LOAD_CFG)
        actor_only = os.environ.get("RLX_WARM_ACTOR_ONLY", "0") == "1"
        if actor_only:  # the critic's input changed (RLX_CRITIC_LANE): fresh critic
            load_cfg["critic"] = False
        try:
            self.load(path, load_cfg=load_cfg, strict=True, map_location=self.device)
        except (RuntimeError, KeyError) as e:
            raise SystemExit(
                f"[ERROR] --warm_start: {path} does not fit this task's "
                f"networks.\n        {e}\n"
                "        Warm start requires identical observation and action "
                "widths. Check that the donor run used the same obs terms, "
                "history length and action space."
            ) from e

        # `MjlabOnPolicyRunner.load` restores `common_step_counter` from the
        # checkpoint's infos regardless of load_cfg, which is right for a
        # resume and wrong here: it would start every iteration-keyed schedule
        # mid-way through. Reset both counters so this run starts at zero.
        self.current_learning_iteration = 0
        uenv = getattr(self.env, "unwrapped", self.env)
        if hasattr(uenv, "common_step_counter"):
            uenv.common_step_counter = 0

        warm = int(os.environ.get("RLX_CRITIC_WARMUP", "0"))
        if warm > 0:
            # critic warm-up (plan file 03, F0): the actor and its noise are frozen for the first `warm` updates,
            # so a fresh critic learns values before its advantages move the donated policy
            alg = self.alg
            actor_params = [p for p in alg.actor.parameters()]
            orig_update = alg.update
            state = {"n": 0}

            def update_with_warmup():
                frozen = state["n"] < warm
                lr0 = alg.learning_rate
                if frozen:
                    for p_ in actor_params:
                        p_.requires_grad_(False)
                try:
                    out = orig_update()
                finally:
                    if frozen:
                        for p_ in actor_params:
                            p_.requires_grad_(True)
                        # the adaptive schedule sees a near-zero KL while the actor is frozen and would raise
                        # the learning rate every update; keep it where the warm-up started
                        alg.learning_rate = lr0
                        for g_ in alg.optimizer.param_groups:
                            g_["lr"] = lr0
                state["n"] += 1
                if state["n"] == warm:
                    print(f"[INFO] critic warm-up done after {warm} updates: actor unfrozen")
                return out

            alg.update = update_with_warmup
            print(f"[INFO] critic warm-up: actor frozen for {warm} updates")
        print(
            "[INFO] warm start: actor " + ("only (fresh critic)" if actor_only else "+ critic") + " transferred; "
            "optimizer, iteration counter and curriculum start fresh"
        )

    # ------------------------------------------------------------------ obs
    def _num_one_step_obs(self) -> int:
        """Width of ONE frame of the actor group (360 / 6 = 60 for robot).

        Derived from the env rather than pinned, so an obs-term edit cannot
        leave deploy.yaml describing a stale frame width.
        """
        uenv = getattr(self.env, "unwrapped", self.env)
        group_cfg = uenv.cfg.observations["actor"]
        history = int(getattr(group_cfg, "history_length", None) or 1)
        total = 0
        for dims in uenv.observation_manager.group_obs_term_dim["actor"]:
            n = 1
            for d in dims if isinstance(dims, (tuple, list)) else (dims,):
                n *= int(d)
            total += n
        if total % history:
            raise RuntimeError(
                f"actor obs group dim {total} is not divisible by "
                f"history_length={history} — non-uniform history is unsupported."
            )
        return total // history

    # ----------------------------------------------------------- curriculum
    def _curriculum_state(self) -> dict:
        """The env's curriculum attributes, CPU-side and JSON/torch-saveable.

        Tensors with ndim > 1 are skipped: nothing the curriculum owns is wider
        than per-env, so a 2-D attribute is someone else's buffer.
        """
        uenv = getattr(self.env, "unwrapped", self.env)
        return {
            k: (v.detach().cpu() if torch.is_tensor(v) else v)
            for k, v in vars(uenv).items()
            if k.startswith(_CURRICULUM_PREFIXES) and (not torch.is_tensor(v) or v.ndim <= 1)
        }

    def _restore_curriculum(self, xt: dict) -> None:
        uenv = getattr(self.env, "unwrapped", self.env)
        skipped = []
        for k, v in xt.items():
            if torch.is_tensor(v) and v.ndim == 1:
                # Per-env buffer (e.g. ``_xt_speed_cap_vec_x``): only valid at
                # the same fleet size, so drop it when --num_envs changed.
                if v.shape[0] != uenv.num_envs:
                    skipped.append(k)
                    continue
                v = v.to(self.device)
            elif torch.is_tensor(v):
                v = v.to(self.device)
            setattr(uenv, k, v)
        shown = {
            k: (
                float(v)
                if torch.is_tensor(v) and v.ndim == 0
                else f"<tensor{tuple(v.shape)}>"
                if torch.is_tensor(v)
                else v
            )
            for k, v in xt.items()
            if k not in skipped
        }
        print(f"[INFO] restored speed-curriculum state: {shown}")
        if skipped:
            print(f"[WARN] curriculum per-env buffers dropped (num_envs changed): {skipped}")

    # ----------------------------------------------------------- checkpoint
    def save(self, path: str, infos=None) -> None:
        super().save(path, infos)
        xt = self._curriculum_state()
        if not xt:
            return
        ckpt = torch.load(path, map_location="cpu", weights_only=False)
        ckpt["xt_curriculum"] = xt
        torch.save(ckpt, path)

    def load(
        self,
        path: str,
        load_cfg: dict | None = None,
        strict: bool = True,
        map_location: str | None = None,
    ) -> dict:
        infos = super().load(path, load_cfg, strict, map_location)
        # Only a true resume restores the curriculum; a policy-only warm start
        # (``iteration`` off) must start the ramp from the cfg floor.
        if load_cfg is not None and not load_cfg.get("iteration", True):
            return infos
        loaded = torch.load(path, map_location="cpu", weights_only=False)
        xt = loaded.get("xt_curriculum") or {}
        if xt:
            self._restore_curriculum(xt)
        return infos
