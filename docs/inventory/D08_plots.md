# D08 plots — deploy contracts

Figures for `D08_deploy_contracts_writeup.md`. Source: `figures_src/d06_d10.py`.

## 1. What 767 deploy files actually contain

![Field distributions](figures/d08_field_distributions.png)

The distribution of the key `deploy.yaml` fields across all 767 files, with the non-conforming
populations in red. Two clusters not to copy: the 28 files at (10, 10) break the schema-v2 alias
H−1, and the 194 files at n₁ = 70 carry a `gait` term barred by the 21 Nov rule. None of the 194
shipped.

**Counted** from the files. 89 of the 767 are distinct by content.

## 2. The shipped policy's input contract

![Observation layout](figures/d08_obs_layout.png)

The input layout of the package that actually ships: `dark` `origin/main` `f4859af` (5 Dec), not the
local `dark/submission/`. Legs get `q = q_default + [0.125, 0.25, 0.25]·a`; wheels get
`w = clip(5.0a, ±60)` rad/s.

Carry this next to the D03 figure: envsuite's `contract.py` uses 6 frames (360 values) and this one
does not, so the two layouts do not interchange.

## 3. Parameter counts and undeclared hidden state

![Parameter counts](figures/d08_param_counts.png)

Parameter count per shipped package, flagging which ones declare hidden state. The contract is input
`(B, obs_dim)` → output `(B, 16)` with no hidden state unless `deploy.yaml` says so, and two packages
never declare theirs.

The shipped file carries one state value, `wob_ema`, worth up to 0.063 of output change. It clears
only when `last_action` is 0 or vₓ < 2.5, and there is no `reset()`. The MLP tensors in `271feb8d`,
`43eb9758` and candidate A are identical (maximum difference 0.0).
