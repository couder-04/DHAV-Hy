"""Diagnostic wrapper (scratch only, live tree untouched): run copykit.probes with the exported policy's
internal state reset before every rollout.  RESET=0 runs the unpatched harness as the control."""
import os, sys
from copykit import orgsim
import copykit.probes as P

if os.environ.get("RESET", "1") == "1":
    _orig = orgsim.rollout
    def rollout(model, data, rt, *a, **k):
        pol = rt.policy
        if hasattr(pol, "reset"):
            pol.reset()
        else:
            sys.stderr.write("NO_RESET_METHOD\n")
        return _orig(model, data, rt, *a, **k)
    orgsim.rollout = rollout

if __name__ == "__main__":
    P.main()
