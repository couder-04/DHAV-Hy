# D10 — Version patch packs & archives

Six `.tgz` archives, four loose `.patch` files and four extracted pack directories, all built on
3–4 Nov 2026. The chat bot's build machine ("the box") had no push access to GitHub, so it
shipped each release of `energy-dust/environments` (envsuite), `energy-dust/xfarm` and
`energy-dust/benchmarks` to the Mac as `git format-patch` files. No copy here is current:
every one of the 20 commits is already in the local repos (checked by `git patch-id`), and those
repos have since moved on to envsuite v1.2.2 and xfarm 2.0.0. Treat D10 as a historical record.
Do not re-apply it. Two things in it are misleading: the `v1.2.1` tag was later force-moved, and
xfarm 0.3.1 was never tagged.

Hashes are SHA-256 prefixes. Times are IST. "Box sha" is the `From <sha>` line in the patch
header. "Repo commit" is the matching commit in the local clone at ROOT.

## 1. Archives and which copy is current

| Archive | Bytes | SHA-256 | Entries (files) | Unpacked bytes | mtime | Extracted copy | `diff -rq` vs `/tmp` extract |
|---|---|---|---|---|---|---|---|
| `xterra_v11.tgz` | 759,521 | `0a1aacd13f6a` | 9 (5) | 1,095,722 | 3 Nov 22:25 | `xterra_v11/` | identical |
| `xterra_v12.tgz` | 111,324 | `a7649e371c13` | 12 (8) | 361,173 | 3 Nov 23:49 | `xterra_v12/` | identical |
| `xterra_v121.tgz` | 86,806 | `7767e42feecc` | 10 (7) | 288,829 | 4 Nov 03:02 | `xterra_v121/` | identical apart from an extra `.DS_Store` on disk |
| `xfarm-v0.2.1-patches.tgz` | 27,167 | `6fec4a21486c` | 3 (2) | 92,779 | 3 Nov 23:25 | `xfarm-v0.2.1/` | identical |
| `lb_patches.tgz` | 18,675 | `475612e62baa` | 2 (2) | 55,712 | 4 Nov 03:45 | none; `xfarm-0001-publish-sync.patch` at ROOT is byte-identical (`cmp`) | — |
| `bench.tgz` | 61,593 | `abd7384774da` | 9 (5) | 523,933 | 4 Nov 03:36 | none; snapshot of `benchmarks/` (§4) | — |

The pack archives are owned `box/box` (built on the box). `bench.tgz` is owned `par_04/staff`:
it was made on the Mac and sent to the box. `xterra_v11.tgz` has no top-level directory entry.

Checksums: in `xterra_v11/SHA256SUMS`, 3 patches are OK. Two listed files,
`bundles/environments-v1.1.0.bundle` and `bundles/xfarm-v0.2.0.bundle`, are missing because they
were never in the tgz. `xterra_v12/SHA256SUMS` is 3 of 3 OK. `xterra_v121/` has no checksum file.

Audit note: ROOT sits inside a parent git repo (`/Users/par_04/code_playground`). Run inside it,
`git apply --stat` filters paths to that subdirectory and reports "0 files changed" for every
patch. Every diffstat below was produced from `/tmp`. Nothing was applied.

## 2. Patch inventory

There are 19 unique patch files holding 20 commits (`xfarm-0001-publish-sync.patch` holds two).
Most are authored `energy-dust <noreply@energy-dust.dev>`. The site and publish patches are
authored `xfarm <xfarm@localhost>`, and the network and logs patches
`energy-dust <energy-dust@users.noreply.github.com>`.

| Patch | Repo | Box sha | Author date | Subject (short) | Diffstat | Repo commit | Match |
|---|---|---|---|---|---|---|---|
| `xterra_v11/patches/xfarm-prereq/0001-Use-xfarm_repo-…` | xfarm | `5536e2d` | 3 Nov 10:33 | config key `xfarm_repo` instead of `framework_repo` | 4 files +6/−6 | `bd168a5` | same patch-id |
| `xterra_v11/patches/environments/0001-Suite-v1.1-…` | environments | `162c39f` | 3 Nov 22:05 | Suite v1.1: dash_100m, 250 N push, 25° slopes, lateral shuffle | 30 files +1469/−151 | `6518bfe` | same once binary diffs are included |
| `xterra_v11/patches/xfarm/0001-xfarm-0.2.0-…` | xfarm | `c2874b9` | 3 Nov 22:23 | xfarm 0.2.0: envsuite v1.1.0, checks, export, teleop | 24 files +2025/−61 | `913e192` | same files and line counts; hunk offsets differ (different base) |
| `xfarm-v0.2.1/0001-remote-ship-code-as-wheels-…` | xfarm | `54830bb` | 3 Nov 22:47 | ship code as wheels; skip busy Kaggle accounts | 16 files +1046/−140 | `bbf52a2` | same |
| `xfarm-v0.2.1/0002-release-v0.2.1.patch` | xfarm | `908138a` | 3 Nov 22:47 | release v0.2.1 | 3 files +3/−3 | `f43486d` | same |
| `xterra_v12/patches/environments/0001-Suite-v1.2-…` | environments | `5d197b0` | 3 Nov 23:16 | Suite v1.2: scenarios, stress axes, 50 Hz step logs, selection, subscores | 24 files +2566/−73 | `c55f6b8` | same |
| `xterra_v12/patches/xfarm/0001-xfarm-0.3.0-…` | xfarm | `82ab8c7` | 3 Nov 23:44 | xfarm 0.3.0: training metrics, §6/7 defaults, ordered board, `final.pt` | 24 files +1261/−93 | `20dce1e` | `uv.lock` hunk dropped; re-locked in `9e6e91d` |
| `xterra_v12/patches/xfarm/0002-Kaggle-starter-dataset-…` | xfarm | `8d2c3f2` | 3 Nov 23:47 | starter dataset access: fail early, pool check, skip | 11 files +310/−12 | `29597a9` | same |
| `pool-check-fix.patch` | xfarm | `940d8e4` | 4 Nov 00:11 | pool check uses `datasets files` | 2 files +12/−7 | `a44b70f` | same |
| `xterra_v121/environments/0001-envsuite-1.2.1-…` | environments | `33af338` | 4 Nov 00:54 | suite v1.2.1: vx_max 5.0, dash ref 5.0, standing history | 20 files +511/−90 | `dcc234d` | same |
| `xterra_v121/environments/0002-v1.2.1-add-unscored-stress-…` | environments | `eea09e9` | 4 Nov 02:05 | unscored `stress_stairs`, `stress_drop` | 12 files +362/−27 | `bd8a903` | same |
| `xterra_v121/xfarm/0001-xfarm-0.3.1-…` | xfarm | `a6af361` | 4 Nov 00:58 | xfarm 0.3.1: pin envsuite v1.2.1 | 20 files +386/−65 | `05d4a40` | same |
| `xterra_v121/xfarm/0002-run-job-eval-video-in-a-subprocess-…` | xfarm | `5484a56` | 4 Nov 01:20 | eval/video in a subprocess; `job_result.json` always written | 11 files +807/−39 | `05cd404` | same |
| `xterra_v121/xfarm/0003-orgcheck-…` | xfarm | `9437d86` | 4 Nov 02:19 | `xfarm orgcheck`; custom `train()` hook; `requirements` | 17 files +1131/−12 | `f6ea98c` | same |
| `xterra_v121/xfarm/0004-docs-team-guide.patch` | xfarm | `c769ddb` | 4 Nov 02:59 | `docs/TEAM.md` with agent prompts | 2 files +84 | `d39145e` | same |
| `lb_patches.tgz:benchmarks-0001-site.patch` | benchmarks | `7f6b23a` | 4 Nov 03:43 | password-protected leaderboard site for Vercel | 17 files +654 | `04a0978` | same |
| `xfarm-0001-publish-sync.patch` (1/2) | xfarm | `783487f` | 4 Nov 03:43 | publish syncs with origin, retries, never forces | 3 files +243/−19 (both commits) | `15d6937` | same |
| `xfarm-0001-publish-sync.patch` (2/2) | xfarm | `342c099` | 4 Nov 03:43 | README "Policy lifecycle" | (above) | `70ad807` | same |
| `benchmarks-0002-network.patch` | benchmarks | `37130b1` | 4 Nov 03:52 | site: `ALLOWED_IPS` team-network lock | 5 files +78/−8 | `412e7ae` | same |
| `benchmarks-0003-logs-panel.patch` | benchmarks | `c4853bd` | 4 Nov 04:01 | site: per-run "Logs & files" panel | 6 files +80/−1 | `9d4c458` | same |

The v1.1 environments patch weighs 952,290 bytes because it carries six PNG renders as git binary
patches (`docs/images/{dash_100m,dash_100m_grass,dash_100m_marble,lateral_shuffle,slopes_25deg,stand_push_250n}.png`).

## 3. The version packs

Every APPLY.md follows one procedure. Apply the environments patches, tag, and push first: the
xfarm `uv.lock` pins envsuite by tag, so that tag has to exist on GitHub. Then apply the xfarm
patches with `git am` (`-3` in v1.1 and v1.2). On a `uv.lock` conflict, `git checkout --ours
uv.lock`, run `uv lock`, and commit. Finally test, push, and set `envsuite.tag` / `suite_version`
in the untracked `config/xfarm.yaml`. Patches never carry tags, so the APPLY files create them by
hand. None force-pushes a branch.

| Pack | Box base | What it changes | Box tests (APPLY.md, claimed) | Mac result |
|---|---|---|---|---|
| v1.1 `xterra_v11/` | env `v1.0.0`=`b134ea9`, xfarm `5536e2d` | Suite v1.1, 16 scenarios: v1's 10 + `dash_100m` (also grass, marble), `stand_push_250n`, `slopes_25deg`, `lateral_shuffle`. Hardware torque/velocity limits, 50 Hz required, obs history from current frame, leg-collision penalty; can still run v1. xfarm 0.2.0 adds `check` (one net, 16 outputs, 50 Hz, no recurrent state; warns on action std > 0.5), `export` (`policy.pt`, `deploy.yaml`, NumPy `runner.py`, `model.card`) and `teleop`. | 84; 39 passed + 1 deselected | `v1.1.0`=`6518bfe` 22:29; `v0.2.0`=`1d3d7b5` 22:33 (`uv.lock`-only relock on `913e192`) |
| v0.2.1 `xfarm-v0.2.1/` | xfarm v0.2.0 | Ships code as wheels instead of `pip install git+https`; skips busy Kaggle accounts; version bump. No APPLY.md; steps are in conv log pp. 66–67. | — | `v0.2.1`=`f43486d` 23:34 |
| v1.2 `xterra_v12/` | env `162c39f`, xfarm `908138a` (published `6518bfe`, `bbf52a2`/`f43486d`) | Suite v1.2: benchmark scenarios, stress axes, 50 Hz step logs and plots, ordered selection, domain subscores. xfarm 0.3.0: `train_metrics.py`, `rewards_map.py`, `randomisation.py`, `jobs.py`, `publish.py`, `final.pt`. `0002`: bootstrap exits with code 3 if the starter dataset is not mounted; `xfarm pool check`; workers skip accounts without access. | 157; 69 passed + 1 deselected | `v1.2.0`=`c55f6b8` 23:51; `v0.3.0`=`9e6e91d` 23:56 |
| `pool-check-fix.patch` | xfarm `8d2c3f2` | `kaggle datasets status` is owner-only and returns 403 for Viewers, so every Viewer account failed. Switched to `kaggle datasets files <slug> --page-size 1`. Interim workaround `kaggle.check_starter_access: false` (p. 82). | — | `a44b70f`; box `940d8e4` is the xfarm base of v1.2.1 |
| v1.2.1 `xterra_v121/` | env `5d197b0` (=`c55f6b8`), xfarm `940d8e4` (=`a44b70f`) | Suite v1.2.1 (env `0001`, `0002`) and xfarm 0.3.1 (`0001`–`0004`): see §3.4. | 177 passed + 1 skipped; 110 passed + 1 deselected | `v1.2.1`=`dcc234d`, then force-moved to `bd8a903`; no xfarm tag |

### 3.1 v1.1 notes

New config keys: `checks:`, `curriculum.speed_first`, `terrain.max_slope_deg`,
`domain_rand.com_offset_m/mass_alpha`, `pd_gains: unchanged`, `obs.history_init: current`. There is
an optional `teleop` extra (pygame 2.6.1). The prereq is needed only if `5536e2d` is missing. On the
Mac it was skipped, because `bd168a5` is the same change (conv log p. 61).

### 3.2 v0.2.1 notes

Kaggle job `20261103-165712-baseline-1187` died at `pip install git+https://github.com/...` with git
exit 128. Kaggle attaches secrets only to notebooks ticked in the UI, so API-pushed kernels never
see `GITHUB_TOKEN`.

The fix is `remote.code_source: archive`, the default. A new `xfarm/codepack.py` builds wheels of
envsuite (at the pinned tag, sha checked against `uv.lock`) and of xfarm at the job commit. The
wheels are cached per commit pair in `runs/_code/<key>/` with a sha256 manifest, and travel as a
private Kaggle dataset per account and commit pair, through the Colab Drive job folder, or as a
PARAM upload installed from `file://`. The worker skips accounts already at
`kaggle.max_running_kernels: 2`.

### 3.3 v1.2 notes

Additions taken from the organiser PDF (conv log p. 63):

- fall = pitch or roll ≥ 70°; obstacles up to about 10 cm
- 10 kg payload with COM ±7 cm in x/y and +14 cm in z
- 250 N side push for 0.1 s while moving, modelled as a 1.1 m/s sideways speed step (p. 73)
- `CoT = E/(m·g·d) = P/(m·g·v)`; a friction sweep; turning at top speed

The judging weights 25/60/5/10 appear only in the docs and the model card; the leaderboard is not
dash-weighted. As APPLY.md predicted, xfarm `0001` stopped on `uv.lock`: repo commit `20dce1e` has
no `uv.lock` hunk, and the relock `9e6e91d` carries the tag.

The pack also bundles three inputs. None has a byte-identical copy elsewhere in the workspace.

| File | Content |
|---|---|
| `spec.json` (39,648 B) | Google Docs API export (`documentId`, `revisionId`, 26 `elements`, `truncated: false`) of "Policy Benchmark: Logging, Evaluation and Simulation-to-Hardware Factors" |
| `spec.txt` (374 lines) | Its text in 8 sections: training quantities, 50 Hz eval quantities, scenarios, stress axes, selection, reward terms, sim-to-hardware gaps, measurements |
| `eval_params.txt` (514 lines) | Text of the organiser's "Mid Prep" challenge PDF (the 2.7 MB attachment at conv log p. 62) |

### 3.4 v1.2.1 contents and build history

Environments `0001` keeps the 21 scored environments and digests of v1.2 and sets a new
`suite_digest` `ddaaa4901db1b53c`. v1.2 stays frozen, so compare scores only within one suite.

```
vx_max default        3.0 -> 5.0 m/s      ("RC full stick; provisional")
dash speed term       min(1, avg_speed / ref),  ref 3.5 -> 5.0 m/s   (x0.7 below 3.5 m/s)
history_init          current -> standing  (H-1 standing frames, then the first real frame)
```

Environments `0002` adds an unscored group, `stress_unscored`, bringing the suite to 23 scenarios.
Results go to `results.json["selection"]["unscored_stress"]`.

| Scenario | Levels | Course | Command |
|---|---|---|---|
| `stress_stairs` | rise 0, 0.05, 0.08, 0.10 m | 64 steps, 0.20 m treads, 2 m wide | 1 s stand, 2 s ramp, 6 s at 2.0 m/s |
| `stress_drop` | drop 0, 0.05, 0.10, 0.20, 2.0 m | deck ends at a lip 3 m ahead | 1 s stand, 2 s ramp, 10 s at 2.0 m/s |

The xfarm patches:

- `0001` pins envsuite v1.2.1 and adds `history_init.py`.
- `0002` runs eval/video in a subprocess with GL fallback EGL → OSMesa → no video
  (`eval.timeout_min` 120). A trained policy is never marked failed because of eval.
- `0003` adds `xfarm orgcheck`, which runs the organiser starter kit's own sweep, unscored, and
  writes `org_*` fields. It also adds a custom trainer,
  `def train(env, exp, log_dir, device) -> torch.nn.Module` (the returned module must include its
  own obs normalisation), and an experiment `requirements:` list.
- `0004` adds `docs/TEAM.md`.

Build history (conv log pp. 99–120):

1. The first bundle (01:22) held env `0001` and xfarm `0001`–`0002`. It was applied and pushed
   (165 / 97 tests on the Mac, p. 113).
2. At 02:23 the bundle was rebuilt to add env `0002` and xfarm `0003`.
3. xfarm `0004` was added at 02:58, and the Drive link and dataset slug were written into it at
   03:02 (p. 118). The workspace tgz (mtime 03:02) is this final build.
4. APPLY.md still says `git tag v1.2.1`. The order actually used (pp. 114, 119) was
   `git tag -f v1.2.1 && git push -f origin v1.2.1`, which moved the tag from `dcc234d` to
   `bd8a903`. The local tag is a lightweight tag at `bd8a903`.
5. xfarm relocked twice: `251cdc2` (01:33) and `a7d8fd7` (02:54, "pin envsuite v1.2.1 to the
   stress-scenario commit"). APPLY.md has no xfarm tag step, so there is no `v0.3.1` tag.

## 4. Leaderboard-site archives

| Item | Content |
|---|---|
| `bench.tgz` | `README.md`, `LEADERBOARD.{csv,md}`, `runs/him-ppo/20261103-182909-him-ppo-a3ba/{results,meta}.json`. All 5 are byte-identical (`git hash-object`) to `benchmarks` commit `42c05e8` (4 Nov 02:59), with the same file set outside `site/`. It was the "snapshot base" for the site patch (p. 131). One board row: him-ppo a3ba, suite v1.2.1, gate False, score 43.687. The current `benchmarks/` tree has moved on (`dark-final/`, `eval-v122/`, `site/`). |
| `lb_patches.tgz` → `benchmarks-0001-site.patch` | The only copy in the workspace. `site/middleware.js` gates every path except `/login`, `/api/login`, `/api/logout` and the favicon; `LEADERBOARD_PASSWORD` lives only in Vercel. 7/7 site tests (p. 131). |
| `lb_patches.tgz` → `xfarm-0001-publish-sync.patch` | `xfarm publish` pulls before copying, retries rejected pushes up to 3 times, never force-pushes; README "Policy lifecycle". 115 xfarm tests (p. 133). |
| `benchmarks-0002-network.patch` | `ALLOWED_IPS` allowlist (exact IPv4/IPv6 or IPv4 CIDR). Fails closed when unset. The real address was to live only in Vercel (p. 139). |
| `benchmarks-0003-logs-panel.patch` | = conv `lbp3/0001-site-per-run-logs-files-panel.patch` (same commit `c4853bd`, p. 142). Adds `site/src/logs.js`; 10 site tests. |

## 5. Timeline

| When | Event | Source |
|---|---|---|
| 3 Nov 10:18 / 10:22 | environments `v1.0.0` (`b134ea9`); xfarm `v0.1.0` (`76a4a07`) | repo tags |
| 3 Nov 22:24 | `xterra_v11.tgz` handed over; tags `v1.1.0` 22:29, xfarm `v0.2.0` 22:33 | conv p. 58; tags |
| 3 Nov 23:24 | `xfarm-v0.2.1-patches.tgz` handed over; tag `v0.2.1` 23:34 | conv p. 66; tag |
| 3 Nov 23:49 | `xterra_v12.tgz` handed over; tags `v1.2.0` 23:51, xfarm `v0.3.0` 23:56 | conv p. 72; tags |
| 4 Nov 00:10 | pool-check bug found; fix `a44b70f` 00:11 | conv p. 82 |
| 4 Nov 01:22 → 03:05 | `xterra_v121.tgz` handed over 3 times; `v1.2.1` tagged `dcc234d`, then force-moved to `bd8a903` | conv pp. 99–119 |
| 4 Nov 03:45 → 04:02 | site + publish-sync, network lock, logs panel; site deployed on Vercel | conv pp. 133–147 |
| 4 Nov 06:02 | `xterra_fixes.tgz` sent as a chat attachment (Mac offline): 1 environments + 5 xfarm patches, to apply on branches `fix/eval-speed` and `fix/pipeline` | conv p. 156 |
| 4 Nov 08:15 | xfarm 2.0.0 (`a6a60c2`, teammate): pin envsuite v1.2.2, Python 3.12 | repo |
| 4 Nov 10:28 | `APPLY_OS.md` + OS-agnostic patches (xfarm 0008–0010, env 0002–0003, benchmarks branch `fix/os-agnostic`) | conv p. 159 |
| 4 Nov 10:50 / 11:09 | tags `v1.2.1-1` = `1d2963c` (merge `fix/eval-speed`); `v1.2.2` = `6f6b09a` (merge `fix/wheel-no-load-speed`) | conv pp. 163–164; tags |
| 4 Nov 12:49 → 15:02 | xfarm `fix/nan-guard`, `feat/logs-live`, `feat/ship`, `feat/split-train-eval` (all merged) | repo |
| 6 Dec 08:27 | xfarm `speed-fixes`: 1 commit not on `origin/main`, and the working tree is dirty | repo |

The `xterra_fixes` content is in the repos even though the archive is not. Environments `ad24c3e`
and xfarm `f86a2dd`, `743c72a`, `8c3f443`, `cabf912`, `c09e629` are all authored "xfarm dev",
4 Nov 04:58–05:25. The `APPLY_OS` content is there too, as `couder-04` commits from 10:13 to
10:37. Every conv-named branch is merged into `origin/main` except `speed-fixes`, and
`fix/os-agnostic` exists only in `benchmarks`.

## 6. Measured, claimed, missing

- **Verified here:** sizes, hashes, entry counts, `diff -rq`, checksums, diffstats, patch-id
  matches, tag and branch state.
- **Claimed, not re-run:** every test count above; the v1.1 sanity check (a scripted 3 m/s drive
  scores 67 on `dash_100m`, 100 m in 43 s, p. 58); the orgcheck smoke (42/42 runs, 0 falls, 135 s,
  APPLY.md); the `xterra_fixes` eval time, 1477 s → 180 s on 4 scenarios × 3 seeds (p. 156), which
  is job wall-clock time, not a control-loop latency.
- **Latency:** `xfarm check` (v0.2.0) times the policy forward pass on one laptop CPU thread (p99)
  against a 5 ms warn-only budget, standing in for 20 ms on the Pi on the assumption that the Pi is
  about 4× slower (pp. 58–59). That makes it a proxy for the REAL compute part only. There is no Pi
  wake-up/I/O, no MODEL part (CAN write, motor frame) and no RIG part, and the 4× is unverified.
  D10 holds no Pi measurement; see D07.
- **Absent from the workspace:** `xterra_fixes.tgz` and its `final/APPLY.md`; `APPLY_OS.md`; the
  v1.1 `bundles/*.bundle`; a loose `benchmarks-0001-site.patch`.

## 7. Sensitive content (values not reproduced)

- `xterra_v121/xfarm/0004-docs-team-guide.patch` contains the team Drive folder link and the Kaggle
  starter-dataset slug. The link is also in xfarm history at `d39145e`; `0c459b2` (03:20) removed
  it from `docs/TEAM.md`. The conv log (p. 118) notes the folder was editable by anyone with the
  link.
- `benchmarks-0002-network.patch`: its README example and tests use 4 publicly routable IPv4
  addresses (7 occurrences). The campus address named in the conv log is in no patch and not in
  `benchmarks` HEAD (count 0).
- `pool-check-fix.patch` and v1.2 xfarm `0002` name the dataset slug.
- No token or password literal was found in any patch. The conv log around these pages does contain
  the campus IP, a site password and pool-password context: redact it when quoting.

## 8. Consequences

- **Do not apply anything here.** Every commit is already in `environments`, `xfarm` and
  `benchmarks`; replaying would duplicate commits or stop on conflicts. The live stack is xfarm
  2.0.0 (`main` `ec0ee1b`), which pins envsuite tag `v1.2.2` (`6f6b09a`). Environments `main` has
  moved on to `5dab05d` (15 Nov), still version 1.2.2.
- **`v1.2.1` names two commits in history.** Before the tag move (instructed at 03:05 on 4 Nov) it
  pointed at `dcc234d`, which lacks the stress scenarios. The a3ba v1.2.1 score of 43.687 was
  published while the tag was still there (conv log p. 113). The 21 scored digests are the same in
  both commits, so the scores still compare.
- **No `v0.3.1` and no `2.0.0` tag exists.** They are `pyproject` versions only; xfarm tags stop at
  `v0.3.0`.
- **Compare only within one suite.** v1.2 → v1.2.1 rescales the dash speed term by ×0.7 below
  3.5 m/s. The 5.0 m/s `vx_max` was provisional; for real wheel speed see D01.
- **The packs are dual-use.** Training code is touched by v1.1 xfarm (`train.py`, curriculum
  keys), v1.2 xfarm `0001` (`train_metrics.py`, `rewards_map.py`, `randomisation.py`) and v1.2.1
  xfarm `0001`/`0003` (`history_init.py`, the custom `train()` hook). D19's "custom train() hook
  added in v1.2.1" is `0003`.
- **Treat `0004` and the network patch as sensitive** if the workspace is shared.

## 9. Corrections to D10 membership

| Entry | Problem | Moved to |
|---|---|---|
| `xfarm-v0.2.1/`, `xfarm-v0.2.1-patches.tgz` (D19) | Not training-only: code shipping as wheels, busy-account skip, version bump. No training file touched. | D10 (patch pack); content is farm infra, D09 |
| `xfarm-*.patch` (D19) = `xfarm-0001-publish-sync.patch` | Publish sync and README lifecycle; no training code. A byte-identical copy is in `lb_patches.tgz`. | D10 |
| `xterra_fixes.tgz`, `APPLY.md`, `APPLY_OS.md` (conv) | Absent; sent as a chat attachment or left on the box. Content landed as commits (§5). | stays D10, marked absent |
| `benchmarks-0001-site.patch` (conv) | No loose copy; only inside `lb_patches.tgz` | D10 (inside `lb_patches.tgz`) |
| `lbp3/0001-site-per-run-logs-files-panel.patch` (conv) | Same commit `c4853bd` as `benchmarks-0003-logs-panel.patch` | duplicate; keep the ROOT name |
| `patches/{environments,xfarm,xfarm-prereq}/0001-…` (conv) | Present under `xterra_v11/`, not at ROOT | D10, path `xterra_v11/patches/…` |
| `environments/0001-envsuite-1.2.1-…`, `xfarm/0001-xfarm-0.3.1-…` (conv) | Present under `xterra_v121/`, not at ROOT | D10, path `xterra_v121/…` |
| `bundles/environments-v1.1.0.bundle`, `bundles/xfarm-v0.2.0.bundle` | Named in `xterra_v11/SHA256SUMS` and APPLY.md; never shipped | add, marked absent |
| conv tags `xfarm v0.3.1`, `2.0.0` | Never git tags (pyproject versions) | correct the note |
| environments tag `v1.2.2` | Exists (`6f6b09a`), missing from the tag note | add |
| conv branch `fix/os-agnostic` | Exists only in `benchmarks`, merged | correct the note |
| `bench.tgz` | Content is results data, an exact snapshot of `benchmarks@42c05e8` | keep in D10; cross-ref D05 |
| `xterra_v12/spec.{json,txt}`, `xterra_v12/eval_params.txt` | Benchmark spec doc and organiser PDF text, bundled as pack inputs | keep in D10; cross-ref D12 / D13 |
| `xterra_v121/.DS_Store` | Finder junk; not in the tgz | drop |
| Other `.patch` files: `light-matter/FINAL_V3_*/diag/patches/` (7; the `_whatsapp_xterra_extract` copy differs in `0001`), `go1_velocity_rl/mujoco_menagerie/aloha/*.patch` | Diff-style diagnostic or upstream Menagerie patches, not version packs | no change (D04; Menagerie snapshot, D02) |
