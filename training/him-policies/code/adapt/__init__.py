"""Proprioceptive adaptation methods as rsl_rl plug-ins.

Each method is an actor (``adapt.actor:AdaptActor``) plus an auxiliary-loss
PPO (``adapt.algorithm:AdaptPPO``), selected by name in ``adapt.methods``.
Terrain experts add a reduced-order model-predictive prior (``adapt.mpc``);
DAgger students learn from those experts (``adapt.dagger:DaggerPPO``). The
training stack itself is untouched: methods are wired in through the
``class_name`` strings rsl_rl resolves at construction.
"""
