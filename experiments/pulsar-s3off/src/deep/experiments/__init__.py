"""The planned Stage 2 experiments in one registry (deep.experiments.registry).

`python -m deep.experiments list [--stage s2] [--source rules.json|screen|round1]` prints one
line per experiment. Import `deep.experiments.registry` for `REGISTRY` and the lookups; the
family modules (e1_arms, controls, switches_l6, stress_l7, legacy_round1) each read one source.
"""
