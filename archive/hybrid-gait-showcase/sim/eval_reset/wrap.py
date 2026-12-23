"""Scratch diagnostic: run an evaluation script with the exported policy's internal state reset before every rollout.
    python wrap.py <script.py> [args...]      (live tree untouched; the script is executed in this __main__)"""
import sys
from copykit import orgsim
_orig = orgsim.rollout
def _rollout(model, data, rt, *a, **k):
    if hasattr(rt.policy, "reset"):
        rt.policy.reset()
    return _orig(model, data, rt, *a, **k)
orgsim.rollout = _rollout
_script = sys.argv[1]
sys.argv = sys.argv[1:]
exec(compile(open(_script).read(), _script, "exec"), globals())
