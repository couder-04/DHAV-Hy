"""Loads the stateful TorchScript policy and exposes reset() / act(obs)."""

from __future__ import annotations

import numpy as np


class TorchPolicy:
    def __init__(self, path: str, device: str = "cpu"):
        import torch
        self.torch = torch
        self.device = device
        self.path = str(path)
        self.m = torch.jit.load(self.path, map_location=device).eval()

    def debug(self) -> dict:
        out = router_debug(self.m)
        if getattr(self, "debug_all", False):                 # every small internal buffer (set by run_policy.py --debug-policy-state)
            if not hasattr(self, "_small"):
                self._small = [(n, b) for n, b in self.m.named_buffers() if b.numel() <= 4]
            for n, b in self._small:
                out["buf_" + n.replace(".", "_")] = float(b.flatten()[0])
        return out

    def reset(self):
        """Start of an episode: a freshly loaded copy, so no state (calibration buffers, switch timers, action histories) can carry
        over. Some policies have no reset() and do not fully clear their state on the all-zero last-action signal."""
        self.m = self.torch.jit.load(self.path, map_location=self.device).eval()
        if hasattr(self, "_small"):
            del self._small                                   # the cached buffer list belongs to the old module

    def act(self, obs360: np.ndarray) -> np.ndarray:      # the name is historical: the length is history_size * 60 (360 or 600)
        assert obs360.ndim == 1 and obs360.shape[0] % 60 == 0, obs360.shape
        with self.torch.no_grad():
            x = self.torch.from_numpy(obs360.astype(np.float32)).to(self.device).unsqueeze(0)
            return self.m(x)[0].cpu().numpy().astype(np.float64)


def router_debug(model) -> dict:
    """Internal router state of a router-style combined policy (payload estimate, mode, arming counter, measured speed), or {} for a policy without them."""
    out = {}
    for nm, get in (("pl_avg", lambda: model.base.pl_avg), ("mode", lambda: model.mode), ("cnt", lambda: model.cnt),
                    ("cool", lambda: model.cool), ("v_meas", lambda: model.v_meas)):
        try:
            out[nm] = float(get().flatten()[0])
        except Exception:                      # noqa: BLE001  (policy has no such state)
            pass
    return out
