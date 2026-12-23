#!/usr/bin/env python3
"""Fallback warm start when a run's training checkpoint (model_*.pt) is not reachable: take the exported policy
(TorchScript: estimator, both actors, gait) and put it into a sprint checkpoint of the same lineage, whose critic and
action std are kept. The critic is then stale, so start training with a critic warm-up (CRITIC_WARMUP).
Usage: make_warm.py <policy.pt> <reference model_*.pt> <out.pt>"""
import sys
import torch

pol, ref_path, out = sys.argv[1:4]
ref = torch.load(ref_path, map_location="cpu", weights_only=False)
sd = dict(ref["model"])
tsd = torch.jit.load(pol, map_location="cpu").state_dict()
want = [k for k in sd if k.startswith(("estimator.", "actor.", "actor_stride."))]
done = []
for k in want:
    if k not in tsd or tuple(tsd[k].shape) != tuple(sd[k].shape):
        raise SystemExit(f"make_warm: {k} missing or shaped differently in {pol}")
    sd[k] = tsd[k].detach().clone()
    done.append(k)
ck = {"model": sd, "gait": ref["gait"], "iteration": 0, "level": ref.get("level", 1.0),
      "note": f"actor and estimator from {pol}; critic and std from {ref_path}"}
torch.save(ck, out)
print(f"make_warm: copied {len(done)} actor/estimator tensors from the policy; critic and std from the reference; wrote {out}")
