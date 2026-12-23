# D10 plots — patch packs

Figures for `D10_patch_packs_writeup.md`. Source: `figures_src/d06_d10.py`.

## 1. The patches, and the fact that they are all applied

![Patch diffstat](figures/d10_patch_diffstat.png)

Diffstat per patch file across the 19 patches and 20 commits. Every one is already in the repos —
**do not re-apply any of them**.

Verified with `git patch-id` against the local `environments`, `xfarm` and `benchmarks` repos. Only
two rows differ from the diffstat printed on the box: the v1.1 `environments` patch counts 6 binary
PNGs, and v12 `xfarm/0001` dropped `uv.lock` and was relocked as `9e6e91d`.

## 2. The six archives

![Archives](figures/d10_archives.png)

Size and entry count for the six packs, all verified by hash and size, each matching its directory
under `diff -rq`.

`xterra_v11/SHA256SUMS` lists 3 patches OK and 2 bundles that were never shipped; `xterra_v12` is
3/3 OK; `xterra_v121` has no checksum file at all. Note that `git apply --stat` reports "0 files"
inside ROOT because ROOT sits inside a parent repo — run it from `/tmp`.

## 3. Twenty-five hours

![Timeline](figures/d10_timeline.png)

Every handover event in D10, in order. The whole division spans about 25 hours on 3–4 November.

From conversation-log pages 58–166. Two naming hazards visible here: tag `v1.2.1` was force-moved
from `dcc234d` to `bd8a903`, so the name refers to two different commits, and xfarm `v0.3.1` and
`2.0.0` were never tagged at all.
