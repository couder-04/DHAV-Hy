#!/usr/bin/env python3
"""train_sf + zero-init 25-frame history encoder graft.

Extra flags (everything else passes through to train_sf / train_rt10 / train_smooth9):
  --tcn                  enable the graft (without it this script is exactly train_sf)
  --tcn_residual R       bounded action-residual mode (implies --tcn): out = base_mlp(obs6) + R*tanh(head([z, obs6 newest]));
                         base frozen for the whole run (zero grads + exact restore after every update), head last layer
                         zero-init (step 0 bit-identical), Wz graft off, std clamped to <= --tcn_res_std_max (0.15)
  --tcn_freeze_trunk N   for the first N PPO iterations only the encoder, Wz (and the critic) learn; the
                         actor trunk and std are frozen by zeroing their gradients (also against the symmetry loss)
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ap = argparse.ArgumentParser(add_help=False)
ap.add_argument("--tcn", action="store_true")
ap.add_argument("--tcn_freeze_trunk", type=int, default=0)
ap.add_argument("--tcn_residual", type=float, default=0.0)
ap.add_argument("--tcn_res_std_max", type=float, default=0.15)
TC, REST = ap.parse_known_args()
sys.argv = [sys.argv[0]] + REST

sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "train"))
import train_sf as SF  # noqa: E402


def patched_run_train(orig):
    def run(task_id, cfg, log_dir):
        import tcn_graft as G
        import train_unified as TU

        G.RESIDUAL = float(TC.tcn_residual)
        G.RES_STD_MAX = float(TC.tcn_res_std_max)
        G.install_env_history()
        G.add_hist_group(cfg.env)
        cfg.agent.obs_groups["actor"] = ("actor", G.HIST_GROUP)
        cfg.agent.actor.class_name = "tcn_graft:TCNMLPModel"
        print(
            f"[tcn] graft on: actor groups {cfg.agent.obs_groups['actor']}, freeze_trunk={TC.tcn_freeze_trunk}",
            flush=True,
        )

        Runner = TU._resolve_teacher_symbols()["runner_cls"]
        prev_init = Runner.__init__

        def init_with_freeze(self, *a, **k):
            prev_init(self, *a, **k)
            import torch

            alg = self.alg
            frozen = {"on": TC.tcn_freeze_trunk > 0, "it": 0}
            res = float(TC.tcn_residual) > 0.0
            if res:  # base MLP frozen for the whole run; std stays trainable
                frozen["on"] = True
                trunk = [p for n, p in alg.actor.named_parameters() if n.startswith("mlp.")]
                base0 = [p.detach().clone() for p in trunk]
            else:
                trunk = [p for n, p in alg.actor.named_parameters() if not n.startswith(("enc.", "wz."))]
            for p in trunk:
                p.register_hook(lambda g: torch.zeros_like(g) if frozen["on"] else g)
            inner = alg.update

            def upd():
                frozen["on"] = True if res else frozen["it"] < TC.tcn_freeze_trunk
                if not res and frozen["it"] == TC.tcn_freeze_trunk and TC.tcn_freeze_trunk > 0:
                    print(f"[tcn] trunk unfrozen at iteration {frozen['it']}", flush=True)
                out = inner()
                frozen["it"] += 1
                if res:  # exact restore: no aux optimizer (sym / kl_anchor / caps) may leave a trace on the base
                    with torch.no_grad():
                        drift = max(float((p - b).abs().max()) for p, b in zip(trunk, base0))
                        for p, b in zip(trunk, base0):
                            p.copy_(b)
                    if drift > 0.0:
                        print(f"[tcn] base drift {drift:.3e} undone", flush=True)
                if isinstance(out, dict):
                    out["tcn_trunk_frozen"] = float(frozen["on"])
                    if res:
                        out["tcn_head_abs"] = float(alg.actor.head[4].weight.detach().abs().mean())
                    else:
                        out["tcn_wz_abs"] = float(alg.actor.wz.weight.detach().abs().mean())
                return out

            alg.update = upd
            n_t = sum(p.numel() for p in trunk)
            n_e = sum(p.numel() for n, p in alg.actor.named_parameters() if n.startswith(("enc.", "wz.")))
            print(f"[tcn] actor params: trunk {n_t}, graft {n_e}", flush=True)

        Runner.__init__ = init_with_freeze
        return orig(task_id, cfg, log_dir)

    return run


def main() -> None:
    if TC.tcn or TC.tcn_residual > 0.0:
        import mjlab.scripts.train as MT

        MT.run_train = patched_run_train(MT.run_train)
    SF.main()


if __name__ == "__main__":
    main()
