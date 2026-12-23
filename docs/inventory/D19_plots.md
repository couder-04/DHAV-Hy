# D19 plots — excluded training material

Figures for `D19_excluded_training_writeup.md`. Source: `figures_src/d16_d20.py`. D19 is a record of
exclusions, not content, and nothing in it was run.

## 1. The patterns miss two thirds of the weights

![Coverage](figures/d19_coverage.png)

Left: of the 1,938 weight files (8,737 MB) in the workspace, 1,286 files and 5,669.5 MB match no D19
pattern at all. Right: where those unmatched weights live — `GPU_Runner` alone holds 4.9 GB of them.

Workspace totals exclude `.git`, `__pycache__` and `.DS_Store`; the mix is 1,924 `.pt`, 6 `.pth` and
8 `.onnx`. Note the opposite error too: `*/submission/*.pt` matches the shipped policy, which must
still ship — only its description is excluded.

## 2. How much the globs sweep up

![Growth](figures/d19_growth.png)

The same exclusion list under three readings: explicit entries only, plus one-level globs, plus
any-depth globs. The answer changes by more than 10x, from 427.5 MB to 4,804.0 MB.

That spread is the reason D19 is a record of exclusions rather than a description of content. One
caveat on the largest figure: the baseline run's `train/` and `out/train/` are byte-identical at
538 MB each, so the any-depth total double-counts that pair.
