"""Per-iteration action-noise schedule for rsl_rl PPO (opt-in via env SF_STD_SCHED).

SF_STD_SCHED="cap0,cap1,frac0,iters": after every PPO update the actor std_param is clamped to
  cap(it) = cap0                                    for it < frac0*iters
          = cap0 + (cap1-cap0)*(it-frac0*iters)/((1-frac0)*iters)   afterwards (linear), floor at cap1.
SF_ENT_END=x (optional): entropy_coef decays linearly from its configured value to x over the same window.
Prints "[std] it=.. cap=.. mean=.. max=.. ent=.." every 10 updates so the final sigma is auditable.
The clamp only lowers std (never raises it), so a policy that already converged below the cap is untouched.
"""

from __future__ import annotations

import os

import torch


def install() -> None:
    spec = os.environ.get("SF_STD_SCHED", "").strip()
    if not spec:
        return
    cap0, cap1, frac0, iters = (float(x) for x in spec.split(","))
    ent_end = os.environ.get("SF_ENT_END", "").strip()
    ent_end = float(ent_end) if ent_end else None
    import rsl_rl.algorithms.ppo as ppo_mod

    orig_update = ppo_mod.PPO.update

    def scheduled_update(self, *a, **k):
        out = orig_update(self, *a, **k)
        it = getattr(self, "_sf_std_it", 0)
        self._sf_std_it = it + 1
        t0 = frac0 * iters
        w = 0.0 if it < t0 else min(1.0, (it - t0) / max(1.0, (1.0 - frac0) * iters))
        cap = cap0 + (cap1 - cap0) * w
        if ent_end is not None:
            if not hasattr(self, "_sf_ent0"):
                self._sf_ent0 = float(self.entropy_coef)
            self.entropy_coef = self._sf_ent0 + (ent_end - self._sf_ent0) * w
        dist = getattr(self.actor, "distribution", None)
        sp = getattr(dist, "std_param", None) if dist is not None else None
        if sp is not None:
            with torch.no_grad():
                sp.data.clamp_(max=cap)
            if it % 10 == 0:
                print(
                    f"[std] it={it} cap={cap:.3f} mean={float(sp.mean()):.3f} max={float(sp.max()):.3f} "
                    f"ent={float(self.entropy_coef):.4f}",
                    flush=True,
                )
        return out

    ppo_mod.PPO.update = scheduled_update
    print(
        f"[std] schedule installed: cap {cap0}->{cap1} from {frac0:.2f} of {iters:.0f} it, ent_end={ent_end}",
        flush=True,
    )
