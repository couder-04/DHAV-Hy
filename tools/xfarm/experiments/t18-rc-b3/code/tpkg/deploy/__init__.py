"""Shared deploy.yaml contract.

The descriptor (``<run>/params/deploy.yaml``) records a training run's full
action / observation / gain contract so sim2sim and hardware bridges execute
the policy exactly as trained. Written by
:mod:`tpkg.deploy.mjlab_writer`, called from the mjlab HIM runner.
Consumed by ``scripts/sim2sim_mujoco_rbw1.py`` and
``scripts/eval_policy_rbw1.py``.
"""
