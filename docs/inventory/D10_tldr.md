# D10 TLDR — patch packs & archives

Source: `D10_patch_packs_writeup.md`. Nothing here is current: all 20 commits are already in the
local `environments`, `xfarm` and `benchmarks` repos (checked by `git patch-id`), so do not re-apply
them. Tag `v1.2.1` was force-moved, and xfarm `v0.3.1` / `2.0.0` were never tagged.

## Archives

Every pack directory matches its tgz under `diff -rq`.

| Archive | Bytes | SHA-256 | Entries (files) | Unpacked | mtime | On disk |
|---|---|---|---|---|---|---|
| `xterra_v11.tgz` | 759,521 | `0a1aacd13f6a` | 9 (5) | 1,095,722 | 3 Nov 22:25 | `xterra_v11/`, identical |
| `xterra_v12.tgz` | 111,324 | `a7649e371c13` | 12 (8) | 361,173 | 3 Nov 23:49 | `xterra_v12/`, identical |
| `xterra_v121.tgz` | 86,806 | `7767e42feecc` | 10 (7) | 288,829 | 4 Nov 03:02 | `xterra_v121/`, identical + `.DS_Store` |
| `xfarm-v0.2.1-patches.tgz` | 27,167 | `6fec4a21486c` | 3 (2) | 92,779 | 3 Nov 23:25 | `xfarm-v0.2.1/`, identical |
| `lb_patches.tgz` | 18,675 | `475612e62baa` | 2 (2) | 55,712 | 4 Nov 03:45 | publish-sync patch at ROOT, byte-identical |
| `bench.tgz` | 61,593 | `abd7384774da` | 9 (5) | 523,933 | 4 Nov 03:36 | exact snapshot of `benchmarks@42c05e8` |

Checksums: `xterra_v11/SHA256SUMS` has 3 patches OK and 2 bundles missing (never shipped);
`xterra_v12` is 3/3 OK; `xterra_v121` has none. Inside ROOT, `git apply --stat` reports "0 files"
because ROOT sits in a parent repo, so run it from `/tmp`.

## Patches → repo commits

There are 19 patch files holding 20 commits. "Box" is the sha in the patch header.

| Patch | Repo | Box → repo | Date | Diffstat | Match |
|---|---|---|---|---|---|
| v11 `xfarm-prereq/0001` | xfarm | `5536e2d` → `bd168a5` | 3 Nov 10:33 | 4 files +6/−6 | same |
| v11 `environments/0001` Suite v1.1 | environments | `162c39f` → `6518bfe` | 3 Nov 22:05 | 30 files +1469/−151 (6 PNGs) | same, counting binary diffs |
| v11 `xfarm/0001` 0.2.0 | xfarm | `c2874b9` → `913e192` | 3 Nov 22:23 | 24 files +2025/−61 | same counts, hunk offsets differ |
| v0.2.1 `0001` code as wheels | xfarm | `54830bb` → `bbf52a2` | 3 Nov 22:47 | 16 files +1046/−140 | same |
| v0.2.1 `0002` release | xfarm | `908138a` → `f43486d` | 3 Nov 22:47 | 3 files +3/−3 | same |
| v12 `environments/0001` Suite v1.2 | environments | `5d197b0` → `c55f6b8` | 3 Nov 23:16 | 24 files +2566/−73 | same |
| v12 `xfarm/0001` 0.3.0 | xfarm | `82ab8c7` → `20dce1e` | 3 Nov 23:44 | 24 files +1261/−93 | `uv.lock` dropped, relocked `9e6e91d` |
| v12 `xfarm/0002` starter dataset | xfarm | `8d2c3f2` → `29597a9` | 3 Nov 23:47 | 11 files +310/−12 | same |
| `pool-check-fix.patch` | xfarm | `940d8e4` → `a44b70f` | 4 Nov 00:11 | 2 files +12/−7 | same |
| v121 `environments/0001` 1.2.1 | environments | `33af338` → `dcc234d` | 4 Nov 00:54 | 20 files +511/−90 | same |
| v121 `environments/0002` stress | environments | `eea09e9` → `bd8a903` | 4 Nov 02:05 | 12 files +362/−27 | same |
| v121 `xfarm/0001` 0.3.1 | xfarm | `a6af361` → `05d4a40` | 4 Nov 00:58 | 20 files +386/−65 | same |
| v121 `xfarm/0002` subprocess eval | xfarm | `5484a56` → `05cd404` | 4 Nov 01:20 | 11 files +807/−39 | same |
| v121 `xfarm/0003` orgcheck, `train()` | xfarm | `9437d86` → `f6ea98c` | 4 Nov 02:19 | 17 files +1131/−12 | same |
| v121 `xfarm/0004` TEAM.md | xfarm | `c769ddb` → `d39145e` | 4 Nov 02:59 | 2 files +84 | same |
| `benchmarks-0001-site` (in `lb_patches.tgz`) | benchmarks | `7f6b23a` → `04a0978` | 4 Nov 03:43 | 17 files +654 | same |
| `xfarm-0001-publish-sync` (2 commits) | xfarm | `783487f`/`342c099` → `15d6937`/`70ad807` | 4 Nov 03:43 | 3 files +243/−19 | same |
| `benchmarks-0002-network` | benchmarks | `37130b1` → `412e7ae` | 4 Nov 03:52 | 5 files +78/−8 | same |
| `benchmarks-0003-logs-panel` | benchmarks | `c4853bd` → `9d4c458` | 4 Nov 04:01 | 6 files +80/−1 | same |

## What each pack changes

Same procedure for every pack: environments first, then tag and push; then xfarm with `git am`; on a
`uv.lock` conflict, `git checkout --ours uv.lock`, then `uv lock` and commit.

| Pack | Repo versions | Content | Box tests (claimed) | Mac tags |
|---|---|---|---|---|
| v1.1 | envsuite 1.1.0, xfarm 0.2.0 | 16 scenarios (v1's 10 + `dash_100m`/grass/marble, `stand_push_250n`, `slopes_25deg`, `lateral_shuffle`); torque/velocity limits; 50 Hz; leg-collision penalty; `xfarm check`/`export`/`teleop` | 84; 39 + 1 deselected | `v1.1.0`=`6518bfe`, `v0.2.0`=`1d3d7b5` |
| v0.2.1 | xfarm 0.2.1 | `codepack.py` ships envsuite + xfarm wheels (Kaggle dataset, Colab Drive, PARAM `file://`), because API kernels never see `GITHUB_TOKEN`; skip accounts at `max_running_kernels: 2` | — | `v0.2.1`=`f43486d` |
| v1.2 | envsuite 1.2.0, xfarm 0.3.0 | scenarios, stress axes, 50 Hz step logs, selection, subscores; 70° fall; 10 kg payload ±7/+14 cm COM; 250 N/0.1 s push as a 1.1 m/s step; friction sweep; `final.pt`; starter-dataset check (exit 3) | 157; 69 + 1 deselected | `v1.2.0`=`c55f6b8`, `v0.3.0`=`9e6e91d` |
| pool-check | xfarm | `kaggle datasets status` is owner-only (403 for Viewers), replaced by `datasets files <slug> --page-size 1` | — | — |
| v1.2.1 | envsuite 1.2.1, xfarm 0.3.1 | `vx_max` 3.0→5.0 (provisional); dash ref 3.5→5.0; `history_init: standing`; `suite_digest` `ddaaa4901db1b53c`; 21 scored + 2 unscored = 23; subprocess eval (EGL→OSMesa→none, 120 min); `xfarm orgcheck`; custom `train()`; `docs/TEAM.md` | 177 + 1 skipped; 110 + 1 deselected | `v1.2.1`=`dcc234d`, then force-moved to `bd8a903`; no xfarm tag |

```
dash speed term = min(1, avg_speed / ref)      ref: v1.2 = 3.5 m/s, v1.2.1 = 5.0 m/s  (x0.7 below 3.5)
CoT = E/(m*g*d) = P/(m*g*v)
def train(env, exp, log_dir, device) -> torch.nn.Module   # must include its own obs normalisation
```

| v1.2.1 unscored stress | Levels | Command |
|---|---|---|
| `stress_stairs` | rise 0, 0.05, 0.08, 0.10 m; 64 steps, 0.20 m treads | 1 s stand, 2 s ramp, 6 s at 2.0 m/s |
| `stress_drop` | drop 0, 0.05, 0.10, 0.20, 2.0 m; lip 3 m ahead | 1 s stand, 2 s ramp, 10 s at 2.0 m/s |

Extra inputs bundled in the v1.2 pack:

| File | Content |
|---|---|
| `spec.json` (39,648 B) | Google Docs export of "Policy Benchmark: Logging, Evaluation and Simulation-to-Hardware Factors" (26 elements) |
| `spec.txt` (374 lines) | its text, 8 sections |
| `eval_params.txt` (514 lines) | text of the organiser's "Mid Prep" PDF |

## Leaderboard site

| Item | Content |
|---|---|
| `bench.tgz` | `README.md`, `LEADERBOARD.{csv,md}`, a3ba `results.json`/`meta.json`. Byte-identical to `benchmarks@42c05e8` (4 Nov 02:59). Snapshot base for the site patch. One row: him-ppo a3ba, v1.2.1, gate False, 43.687. |
| `benchmarks-0001-site.patch` | Middleware gates every path except `/login`, `/api/login`, `/api/logout` and the favicon. `LEADERBOARD_PASSWORD` lives in Vercel only. 7/7 tests. |
| `xfarm-0001-publish-sync.patch` | Publish pulls first, retries up to 3 times, never forces; README lifecycle. 115 tests. |
| `benchmarks-0002-network.patch` | `ALLOWED_IPS` (IPv4/IPv6, IPv4 CIDR); fails closed when unset |
| `benchmarks-0003-logs-panel.patch` | = conv `lbp3/0001-…` (commit `c4853bd`); `site/src/logs.js`; 10 tests |

## Timeline (IST)

| When | Event |
|---|---|
| 3 Nov 10:18 / 10:22 | environments `v1.0.0`; xfarm `v0.1.0` |
| 3 Nov 22:24 / 23:24 / 23:49 | v1.1, v0.2.1 and v1.2 handed over (conv pp. 58, 66, 72) |
| 4 Nov 00:10 | pool-check fix (p. 82) |
| 4 Nov 01:22 → 03:05 | v1.2.1 handed over 3 times; tag force-moved (pp. 99–119) |
| 4 Nov 03:45 → 04:02 | site, publish-sync, network lock, logs panel (pp. 133–147) |
| 4 Nov 06:02 | `xterra_fixes.tgz` sent (6 patches; branches `fix/eval-speed`, `fix/pipeline`) (p. 156). In repos as env `ad24c3e`, xfarm `f86a2dd` `743c72a` `8c3f443` `cabf912` `c09e629` |
| 4 Nov 08:15 | xfarm 2.0.0 (`a6a60c2`): envsuite v1.2.2, Python 3.12 |
| 4 Nov 10:28 | `APPLY_OS.md`, OS-agnostic patches; benchmarks `fix/os-agnostic` (p. 159). In repos as `couder-04` commits, 10:13–10:37 |
| 4 Nov 10:50 / 11:09 | tags `v1.2.1-1`=`1d2963c`, `v1.2.2`=`6f6b09a` |
| 4 Nov 12:49 → 15:02 | `fix/nan-guard`, `feat/logs-live`, `feat/ship`, `feat/split-train-eval` merged |
| 6 Dec 08:27 | xfarm `speed-fixes`: 1 unpushed commit, dirty tree |

## Measured vs claimed

| Item | Status |
|---|---|
| Hashes, sizes, `diff -rq`, SHA256SUMS, diffstats, patch-ids, tags/branches | Verified |
| Test counts; 3 m/s drive scores 67 on `dash_100m`; orgcheck 42/42, 0 falls, 135 s; eval 1477 s → 180 s (wall clock) | Claimed, not re-run |
| `xfarm check` latency: laptop single-thread p99 vs 5 ms (warn only), as a stand-in for 20 ms on the Pi (Pi ≈ 4× slower) | Proxy for REAL compute only. No Pi I/O, no MODEL (CAN, motor frame), no RIG part; the 4× is assumed. No Pi data in D10; see D07. |
| `xterra_fixes.tgz` + `final/APPLY.md`, `APPLY_OS.md`, v1.1 bundles, loose `benchmarks-0001-site.patch` | Absent |

## Sensitive content (values not reproduced)

| File | Contains |
|---|---|
| `xterra_v121/xfarm/0004-docs-team-guide.patch` | Team Drive folder link + Kaggle dataset slug. Also in xfarm `d39145e`; removed from HEAD by `0c459b2`. |
| `benchmarks-0002-network.patch` | 4 public IPv4 addresses in the README example and tests. The campus IP is not in any patch. |
| `pool-check-fix.patch`, v12 xfarm `0002` | Dataset slug |
| Conv log pp. 133–147 | Campus IP, site password: redact when quoting |

## Consequences

| Claim | Detail |
|---|---|
| Do not apply | Every commit is already in the repos. Live: xfarm 2.0.0 `ec0ee1b` → envsuite `v1.2.2` (`6f6b09a`); environments `main` `5dab05d`. |
| `v1.2.1` = two commits | `dcc234d` (no stress scenarios; a3ba 43.687 published then) → `bd8a903`. 21 scored digests unchanged. |
| No `v0.3.1` / `2.0.0` tags | xfarm tags stop at `v0.3.0` |
| One suite per comparison | v1.2.1 dash term ×0.7 below 3.5 m/s; real wheel speed in D01 |
| Dual-use | `train.py`, `train_metrics.py`, `rewards_map.py`, `randomisation.py`, `history_init.py`, custom `train()` (v121 `0003`) |

## D10 membership corrections

| Entry | Problem | Moved to |
|---|---|---|
| `xfarm-v0.2.1/`, `xfarm-v0.2.1-patches.tgz` (D19) | Farm infra (wheels, busy skip, version bump), not training | D10 (content D09) |
| `xfarm-*.patch` (D19) = `xfarm-0001-publish-sync.patch` | Publish sync + README; no training code | D10 |
| `xterra_fixes.tgz`, `APPLY.md`, `APPLY_OS.md` | Absent; content landed as commits | D10, marked absent |
| `benchmarks-0001-site.patch` | Only inside `lb_patches.tgz` | D10 (in tgz) |
| `lbp3/0001-site-per-run-logs-files-panel.patch` | Same commit as `benchmarks-0003-logs-panel.patch` | duplicate |
| `patches/…` (v1.1), `environments/0001-…`, `xfarm/0001-…` (v1.2.1) | Live under `xterra_v11/` and `xterra_v121/` | fix paths |
| v1.1 `bundles/*.bundle` | Named in SHA256SUMS, never shipped | add, absent |
| tags `xfarm v0.3.1`, `2.0.0` / env `v1.2.2` | Not tags / missing from the note | correct / add |
| `fix/os-agnostic` | Only in `benchmarks`, merged | correct the note |
| `bench.tgz` | Results snapshot | keep; cross-ref D05 |
| `xterra_v12/spec.*`, `eval_params.txt` | Spec doc, organiser PDF text | keep; cross-ref D12/D13 |
| `xterra_v121/.DS_Store` | Junk | drop |
| `light-matter/FINAL_V3_*/diag/patches/`, Menagerie `aloha/*.patch` | Not version packs | no change (D04, D02) |
