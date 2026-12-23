# PARAM queue: user guide

For anyone on the team who wants to run a fine-tuning experiment on PARAM's A100s and read the result. You need this repo, Python 3.10+ and push access. You do **not** need a PARAM login.

Contents: [1 Words](#1-words) · [2 Set up once](#2-set-up-once) · [3 Write a card](#3-write-a-card) · [4 Settings you can change](#4-settings-you-can-change-release-r5-ft) · [5 Submit](#5-submit) · [6 Watch it](#6-watch-it) · [7 Read results](#7-read-results) · [8 Stop, retry, approve](#8-stop-retry-approve-reprioritise) · [9 From a Kaggle card](#9-from-a-kaggle-card-to-param) · [10 Your own code](#10-your-own-code-a-new-release) · [11 Troubleshooting](#11-troubleshooting) · [12 Rules](#12-house-rules)

## 1. Words

| Word | Meaning |
|---|---|
| Card | One experiment idea, a YAML file in `queue/`. Same idea as a Kaggle farm card. |
| Normal run | A benchmark or other one-off job, a YAML file in `normal/`. It runs before every fine-tuning job, with no smoke test and no approval step. See [normal/README.md](../normal/README.md). |
| Arm | One variant of a card (`arms:`), or one point of its `sweep:` grid. |
| Job | One run of one arm with one seed on PARAM: one SLURM job. Ids look like `p-ft-12-screen-lr3em04-s0`. |
| Smoke | 50 training steps of the first arm, then the full scoring. Proves the job runs end to end. Always first, needs no approval. |
| Screen | First seed of every arm, full length. Needs approval. |
| Confirm | The other seeds (`pass_rule.seeds`) of the arms whose screen passed. Queued automatically. |
| Pass rule | Written in the card before running: metric, threshold, eval set. The mean change against the baseline must reach the threshold. |
| Baseline | The run every result is compared with (`baseline.yaml`). |
| Scoring photos | The 808 Thermal-UAV photos of the farm's eval kit, in three sets: `test` (judges screens), `heldout` (confirms a win) and `judge` (two places no model trains on; shown only for confirm runs). |
| Release | A frozen copy of training code (`releases.yaml`). `r5-ft` is the fine-tuning code of `release-src/ft`. |
| A100-hours | How estimates and costs are counted on PARAM: one A100 for one hour. |

## 2. Set up once

```
git clone https://github.com/energy-dust/GPU_Runner.git && cd GPU_Runner
pip install -e .                      # gives you farm-param
farm-param scrub --install-hook       # blocks commits that name the event, the institute, an account or a personal email
mkdir -p ~/.paramfarm && printf 'alias: worker-NN\n' > ~/.paramfarm/config.yaml   # your farm alias
```

Use your farm alias (`worker-NN`) everywhere: in cards, in `approved_by`. Never a name.

## 3. Write a card

```
farm-param new-card FT-12
```

A complete example, testing LoRA rank and learning rate on the base recipe:

```yaml
id: FT-12
family: lora-capacity
parent_id: null
target: coarse_retrieval
goal: find out whether more LoRA capacity improves first-guess recall on the scoring photos
hypothesis: rank 16 on blocks 6-11 beats rank 8 on blocks 8-11, because thermal is far from the pretraining data
gain_pts: 0.03
gain_source: FT-1 Kaggle screen (lora_all arm)
pass_rule: {metric: R@1, threshold: 0.024, seeds: 3, eval_set: test}
config: {steps: 3000}
arms:
  r8_late: {}
  r16_wide: {train: {r: 16, alpha: 32, lora_blocks: "6-11"}}
sweep:
  lr: [1.0e-4, 3.0e-4]
seeds: [0, 1, 2]
est_gpu_h: 2.0
gpus: 1
code_release: r5-ft
datasets: [thermal_pack, v3_index, v3_frames, v3_maps, eval_images]
priority: 5
submitter: worker-03
approved_by: worker-03
status: approved
```

This card makes 4 arms (`r8_late_lr00001`, `r8_late_lr00003`, `r16_wide_lr00001`, `r16_wide_lr00003`). The plan is 1 smoke job, then 4 screen jobs (8 A100-hours), then 2 confirm seeds for each arm that passes. `farm-param check` prints this plan.

Every field:

| Field | What to put |
|---|---|
| `id` | Letters, digits, `-` and `_`; the file must be `queue/<id>.yaml`. Never reuse an id: a new idea needs a new id. |
| `family` | A short name for the kind of idea, so related results group together on the board. |
| `parent_id` | A card this one builds on: a card in `queue/`, or `kaggle:<id>` for a Kaggle farm card, or `null`. |
| `target` | `coarse_retrieval`; `sat2drone` (synthetic-frame realism, release `r12-s2d-screen`); `fine_matching` (a matcher on the organisers' development frames, release `r14-finematch`: metrics `dev_acc`, `dev_acc_lo`, `dev_acc_hi`, eval set `dev`, higher is better; the run sets its own accept threshold from its negatives). sat2drone and fine_matching runs score themselves (`metrics.json`) and are not on the retrieval leaderboard. |
| `goal`, `hypothesis` | One plain sentence each. |
| `gain_pts`, `gain_source` | Expected test R@1 gain, and why you expect it. |
| `pass_rule` | `metric` R@1/R@5/R@10/R@20, `threshold` (gain needed), `seeds` (how many seeds confirm; 1 = no confirm), `eval_set` test/heldout/judge. Optional `dev: {metric: R@1, threshold: 0.0}`: the arm must also reach this change on the organisers' development frames (see below). Decide it before you run. |
| `config` | Settings for every arm (section 4). Only what you change; the release fills in the rest. |
| `arms` | Optional named variants: `name: {settings that change}`. |
| `sweep` | Optional grid: `setting: [values]`. Dotted names reach nested settings (`train.r: [8, 16]`). At most 32 arms per card. |
| `seeds` | At least `pass_rule.seeds` seeds, no repeats. The first is used for the screen. |
| `est_gpu_h` | A100-hours per job, at most 24. There is no per-job time limit: a job may run until its allocation ends (`job_time_limit: true` brings back a limit of 3 × this + 15 min). The estimate decides whether a job fits in the time the allocation has left, and the release trains for (estimate − 25 min) then scores. |
| `est_vram_gib` | Optional. GPU memory per job in GiB on an A100 80GB, at most 80. If you leave it blank the farm predicts it from the card's earlier runs. The farm uses it to pack jobs on a GPU. |
| `gpus` | 1 (the fine-tuning release uses one GPU). 2 only for code that starts its own multi-GPU run. |
| `code_release` | A name from `releases.yaml`, normally `r5-ft`. |
| `datasets` | Names from `datasets.yaml`. The fine-tuning release needs the five in the example. |
| `priority` | Higher runs first. Use 0-10; reserve high numbers for blockers. |
| `submitter` | Your alias. |
| `approved_by`, `status` | `status: proposed` runs only the smoke test. `status: approved` with `approved_by: <alias>` lets full runs start. `status: killed` stops the card. |
| `skip_smoke` | `true` only when the exact release already passed a smoke test with similar settings. |
| `stop_after` | `smoke`, `screen` or `confirm` (default). |
| `auto_confirm` | `false` to stop after the screen even when an arm passes. |
| `notes` | Anything else. |

After PARAM has accepted a card, you may change only `priority`, `approved_by` and `status`; push the edit and it is applied. Any other change is ignored, and the board says so. A result always belongs to exactly the settings that made it.

### Not a fine-tuning experiment? Write a normal run

Benchmarks, timing runs and other one-off jobs go in `normal/` instead:

```
farm-param new-normal NB-1          # normal/NB-1.yaml: id, goal, config, est_gpu_h, code_release, submitter
farm-param check normal/NB-1.yaml
farm-param submit normal/NB-1.yaml
```

Every normal job is launched before any fine-tuning job, and every arm x seed runs once. Anything it needs from the internet (torch.hub models, Hugging Face models, pip packages, files) goes in `downloads:`. The dispatcher fetches it on the login node before the job starts. Details: [normal/README.md](../normal/README.md).

### Gate on the development frames too (`pass_rule.dev`)

The scoring photos are Thermal-UAV over Changsha; the contest's own frames look different. With `pass_rule.dev` a
coarse-retrieval card is also scored on the organisers' 500 week-1 development frames (Navi Mumbai, `week1_d1`) against
their Pleiades Neo scene (`devcomp_map`), with the same rules (256 m tiles, 300 m hit, 5 km prior, top 20). An arm
passes only if its mean change reaches `threshold` on `eval_set` **and** `dev.threshold` on the dev frames:

```yaml
pass_rule: {metric: R@1, threshold: 0.024, seeds: 3, eval_set: test, dev: {metric: R@1, threshold: 0.0}}
datasets: [thermal_pack, v3_index, v3_frames, v3_maps, eval_images, week1_d1, devcomp_map]
code_release: r18-ft-dev        # a release that writes dev_topk.json (ft-heading from r18 on)
```

- `dev.threshold: 0.0` means "no worse than the baseline on dev"; a small negative number tolerates noise.
- The run never sees the true positions: the farm sends the frames' camera fields, a prior per frame and the tile grid,
  and scores `dev_topk.json` itself. Truth never leaves PARAM.
- The dev baseline is `dev_job` in `baseline.yaml` (a zero-shot run of a dev-scoring release, BENCH-DEV), because the
  main baseline predates the dev scoring.
- Verdicts: `no-dev-result` (the runs wrote no dev scores: old release, or the dev datasets missing), `no-dev-baseline`
  (no `dev_job` yet). Both count as not passed. The board shows `arm pass (+0.031, dev +0.012)`.

## 4. Settings you can change (release `r5-ft`)

These are the base recipe R0 from `release-src/ft/recipe.py`. A typo in a name stops the run at once (`unknown recipe setting`), so a mistake can never score as if it were the default.

| Setting | R0 | What it does |
|---|---|---|
| `init` | `boq` | Starting weights: `boq` (DINOv2-B + BoQ, trained for place recognition), `salad`, `megaloc`, or plain `dinov2_vitb14` / `dinov2_vitl14` with a fresh head. All are on PARAM. |
| `head` | `boq` | For plain DINOv2 inits only: `gem`, `salad`, `boq` or `cls`. |
| `train.lora_blocks` | `"8-11"` | Which transformer blocks get LoRA adapters (`"0-11"` = all). |
| `train.lora_targets` | `"qkv,proj,fc1,fc2"` | Which layers inside those blocks. |
| `train.r`, `train.alpha` | 8, 16 | LoRA rank and scale. |
| `train.full_blocks` | `""` | Blocks trained fully (no LoRA), e.g. `"11"`. |
| `train.patch_embed`, `train.head` | false, true | Train the patch embedding / the aggregation head. |
| `tower` | `shared` | `shared` (one encoder for thermal and map), `separate` (two), `tile_frozen` (map side frozen). |
| `map_bands` | `rgb` | `rgb`, or `six` (all six reference bands through a learnt 1×1 mixing layer that starts as the RGB pick). |
| `grad_ckpt` | true | Recompute activations to save memory. Same maths. |
| `variants` | `all` | Training variants: `all` or a list, e.g. `[boson_real, thermalgen_map_sim]` (names in datainfo.md). |
| `max_h_m` | null | Drop training frames above this camera height. |
| `north_up` | true | Turn every frame north-up with its heading before the encoder. |
| `heading_err_deg` | 10 | Heading noise in training. |
| `chip` | `footprint` | Map chip side = the frame's ground footprint, or a number of metres. |
| `sampler`, `group` | `gps`, 4 | `gps`: each batch holds look-alike neighbours 300-1000 m apart (hard negatives); `random`: plain batches. |
| `aug`, `px` | true, 322 | Augmentation on/off; input size in pixels (a multiple of 14). |
| `loss`, `tau` | `infonce`, 0.07 | `infonce` (symmetric, learnt temperature) or `ms` (multi-similarity). |
| `steps`, `batch` | 3000, 128 | Training steps; pairs per step. |
| `lr`, `wd`, `warmup` | 1e-4, 0.01, 150 | AdamW, linear warm-up then cosine. |

On PARAM, `r5-ft` trains on the full final v2 data with the kit-safe split (datainfo.md, section 3), uses 20 data workers per GPU, saves a resume checkpoint every 20 minutes, and resumes from it after a time-out.

## 5. Submit

```
farm-param check queue/FT-12.yaml      # "ready", plus the plan and its GPU-hours
farm-param submit queue/FT-12.yaml     # commits only that file and pushes it
```

Within a few minutes (one bridge pass plus one dispatcher pass) the card shows up on `MASTER.md` under **Cards**, or under **Needs attention** with the reason it was rejected. Fix it and submit again. A rejected card may be fixed under the same id.

If you can log in to PARAM, `farm-param submit --direct ...` also drops the card straight into PARAM's inbox.

## 6. Watch it

```
farm-param status          # cluster, needs attention, running, waiting, best so far
farm-param status --all    # the whole board
farm-param logs p-ft-12-smoke-r8_late_lr00001-s0 -f   # the live training log (needs a PARAM login)
```

`MASTER.md` sections:

| Section | Says |
|---|---|
| Cluster | farm GPUs in use, free GPUs per node, when the reservation ends, disk |
| Needs attention | jobs that crashed, ran out of memory, timed out or came back incomplete, rejected cards, and warnings (disk, reservation) |
| Running now | each job's node, how long it has run, current step and loss, its time limit |
| Waiting | the queue in order, with the reason each job waits (no free GPU, budget full, release not shipped yet, ...) |
| Cards | every card: stage, status, best test R@1, the verdict of each arm |
| Leaderboard | every scored run, best test R@1 first, with the change against the baseline and its 95% range |
| Best so far | the best run and how the best score moved over time |
| GPU-hours | by person and by family |
| History | every job that ended, including failures |

## 7. Read results

Each job gets `results/<job>/`:

| File | What |
|---|---|
| `card.yaml` | the card exactly as it ran |
| `job.json` | what the job was given: settings, seed, dataset paths (as `$R` / `$FARM`), the scoring photo list (no true positions) |
| `result.json` | the run record: status, GPU, GPU-hours, seconds per photo, peak memory, the full resolved recipe (`config_full`), in-domain val recall per variant, throughput |
| `summary.json` | the common scorer's verdict: R@1/5/10/20 per scoring set, change against the baseline with its 95% range |
| `per_query.json` | the rank of the right tile for every scoring photo, and for every development frame (`dev_*`) when the run scored them (for your own breakdowns) |
| `topk.json` | the run's 20 best tiles per photo (if under 5 MB) |
| `train_log.jsonl` | loss, in-batch top-1, collapse check, temperature, learning rate, every ~1/200 of the run |
| `plots/train.png` | loss and in-batch top-1 against step |
| `train.log.tail.txt` | the last 400 lines of the job's output |
| `env.txt`, `state.json` | where and how it ran; every state change with its time |

How to read the numbers:

- **R@1 on `test`** is the headline: the share of the 200 test photos whose first guess is the right 256 m tile (centre within 300 m), among tiles within 5 km of the photo's prior.
- **Change vs baseline** comes with a 95% range from a paired bootstrap over scene × 256 m cells. If the range crosses zero, the change may be luck.
- **Dev R@1** is the same measure on the organisers' 500 development frames (set `dev`), for releases that score them; the closest thing to the contest. `result.json` `dev_eval` says how many tiles were on the map and how long it took.
- **Val R@1** is in-domain recall on v2's val rows (kit-safe), a sanity check, not the score.
- Speed and memory compare only between A100 runs. Recall compares with the Kaggle farm too: same scorer, same photos.

Compare two runs, also a PARAM run with a Kaggle run:

```
farm-param compare p-ft-12-screen-r16_wide_lr00001-s0 p-ft-12-screen-r8_late_lr00001-s0
farm-param compare p-ft-12-screen-r16_wide_lr00001-s0 farm-test-2-screen-prior-s0
```

Checkpoints stay on PARAM (`$FARM/ckpt/<job>/ckpt.pt`: trained weights; `resume.pt`). Ask someone with a PARAM login to copy one, or to run a big evaluation from it.

## 8. Stop, retry, approve, reprioritise

```
farm-param cancel  p-ft-12-screen-r8_late_lr00001-s0     # stop one job (running or waiting)
farm-param retry   p-ft-12-screen-r8_late_lr00001-s0     # run a failed / timed-out / incomplete job again
farm-param dismiss p-bench-zs-screen-salad-s0           # take a failure off Needs attention once a later run replaced it
farm-param kill    FT-12                                  # stop the whole card
farm-param approve FT-12                                  # let full runs start (approved_by = your alias)
farm-param priority FT-12 8
farm-param gpus 1                                         # use at most 1 GPU from now on (0 = no new launches)
```

Each command writes a small request into `control/` and pushes it. The bridge carries it to PARAM, and the dispatcher acts on it within a minute or two. People with a PARAM login get it there at once (`--via param`, the default when the socket is up).

**GPU limit.** `farm-param gpus N` replaces `max_gpus` live, with no restart. It is kept in `$FARM/state/limits.json` and shown on the board as "GPU limit". Running jobs are left alone. New jobs go only to the slots on GPUs `0` to `N-1` of the allocation, so the other GPUs stay free for data jobs. The allocation size is chosen when it starts, so raising the limit above what the current allocation holds takes effect from the next allocation. With `borrow_nodes` set (another team's node, used only while it is idle), the limit counts the GPUs of every allocation: raising it past the own node's GPUs lets the farm open a second allocation on the borrowed node when work waits.

**Putting cards on hold.** `farm-param hold CARD [CARD ...] --reason "why"` stops a card from starting any new job (what already runs finishes, and its stages do not advance); `farm-param unhold CARD` undoes it. Held cards leave the Waiting list and appear in the board's "On hold" section with the reason. The farm used this when the problem statement changed the reference imagery to a single panchromatic band: the cards that depend on the six measured bands, colour or the off-nadir warp are on hold. If you think a held card should still run, raise an issue on the repository with the card id and why it still applies.

**Who submitted, how long, how much memory.** The board's waiting list and `master.csv` show each job's submitter alias (`submitter`), the predicted time (`est_gpu_h`, A100-hours) and the predicted GPU memory on an A100 80GB (`pred_vram_gib`: your `est_vram_gib`, or the card's earlier peak).

**How many jobs share a GPU.** There is no fixed number per GPU. A GPU with a job takes another while its memory is less than half used, with at most 5 farm jobs at once on each GPU (`pack_mem_frac`, `max_parallel` in `$FARM/config.yaml`). The board's "Packing" row shows the rule. Once a card has a finished run, the farm predicts its memory (the largest `peak_vram_gib` of its earlier runs x `pack_headroom` 1.3 + `pack_overhead_gib` 1.5) and keeps adding its jobs to a GPU, with no waiting, until the predictions add up to `pack_fit_frac` (90%) of the GPU or the limit of 5 is reached. A card with no finished run yet uses the half-full rule. Turn it off with `predict_mem: false`.

**Auto-approve when idle.** When nothing is queued or running, the dispatcher approves the best card that is waiting for approval: highest `priority` first, then the longest wait. It approves one card per pass, so the next card waits until the farm is idle again, and the card shows `approved_by: auto-idle`. It never approves while `PAUSE` is set or the GPU limit is 0. It also skips any card whose next stage needs more than `auto_approve_max_gpu_h` A100-hours (default 12). To opt a card out, write `auto_approve: false` in it. To turn the feature off, set `auto_approve_idle: false` in `$FARM/config.yaml`.

## 9. From a Kaggle card to PARAM

A Kaggle screen that looked good deserves a run on the full data:

```
farm-param promote FT-1                     # writes queue/FT-1-P.yaml with the same settings, release r5-ft
farm-param promote FT-1 --id FT-1-full --est 3
```

The promoted card keeps the Kaggle card's `submitter` as written (left empty if it was empty); it is not replaced with your alias. Check the estimate (A100-hours per job), set `status: approved` and `approved_by`, then submit.

## 10. Your own code: a new release

Any code can run if it follows the run contract (the same as the Kaggle farm):

```
python run.py --config job.json --out <dir>
```

`job.json` holds `job_id`, `card_id`, `target`, `stage`, `arm`, `seed`, `config` (the card's settings, plus `max_steps: 50` for a smoke test), `config_hash`, `est_gpu_h`, `code_release`, `datasets`, `dataset_paths` (`{name: real path on PARAM}`), `eval_queries` (`{photo id: {set, prior, region, scene}}`, never the true position), `kernel_slug`, `kernel_version`, and a `machine` block: `workers` (data loader processes to use), `ckpt_min` (minutes between checkpoints), `resume` (true: continue from your own checkpoint if one exists), `work_dir` (a big folder for checkpoints that is kept), `attempt`.

`<dir>` must receive:

- `topk.json`: `{photo id: [20 tile ids, best first]}` for every photo in `eval_queries`, tile ids from `thermal_pack`;
- `result.json` with the fields of `paramfarm/kit/record.py` (`RESULT_FIELDS`; `release-src/ft/run.py` writes a complete one): set `gpu_name` from `torch.cuda.get_device_name(0)`, and copy `job_id`, `card_id`, `config_hash`, `code_release`, `seed`, `datasets` from job.json;
- optionally `train_log.jsonl` (one JSON line per log point with `step` and `loss`, for the board and the plot).

What a job can count on, and what it cannot:

- **No internet on the compute nodes.** Proxies point at a closed port, so a download fails at once instead of hanging. torch.hub models (BoQ, SALAD, MegaLoc, DINOv2 B/L) load from `$FARM/torch_home` and Hugging Face models from `$R/hf_cache`, both offline. Ask an operator to stage anything new (OPERATIONS.md, "Staging something new").
- **The Python env is fixed:** torch 2.4.1+cu121, torchvision 0.19.1, numpy 1.26.4, pandas 2.3.0, pyarrow 20, rasterio 1.4.4, h5py, opencv-headless 4.11, scipy, scikit-image, scikit-learn, timm 1.0.20, kornia 0.7.3, einops, diffusers 0.31, accelerate, pytorch-lightning 2.1.2, segmentation_models_pytorch, albumentations, plus `pytorch-metric-learning`. Never `pip install` from a job. Never anything that pulls a newer torch: its CUDA-13 wheels break cuDNN on PARAM's driver.
- One A100 80 GB per GPU asked for and 22 CPU cores per GPU. The node's 187 GB of memory is shared with at most one other farm job: PARAM gives each SLURM allocation a whole node, so the farm packs two 1-GPU jobs into one.
- `$R` (the data checkout, including `geoloc/`) and `rgb2nir` are on `PYTHONPATH`, so `from geoloc.data.final.v2.dataset_v2 import FinalPairsV2` works.

Register and ship it:

```
git add release-src/my-idea && git commit -m "my-idea release"
farm-param release release-src/my-idea r6-my-idea --about "what it trains, in one line"
git add releases.yaml && git commit -m "release r6-my-idea" && git push
```

A release is that folder at that commit, frozen. The bridge ships it to PARAM and the dispatcher checks its content hash. A name is never reused: new code gets a new name. Test it first with a `stop_after: smoke` card.

## 10b. Target sat2drone (synthetic drone thermal frames)

Cards with `target: sat2drone` run `r13-s2d-ipd` (`release-src/sat2drone-r13`): one arm = one sat2drone recipe, optionally with `gen` overrides, on a pinned `s2d_commit`. The run writes `metrics.json`; there is no `topk.json` and no baseline. Datasets: `s2d_home`, `s2d_dev`, and `s2d_ipd` for the utility metric. Relative file paths in `gen` (`bank`, `real_stats`) are taken relative to `s2d_dev`.

| `pass_rule.metric` | Meaning | Passes when |
|---|---|---|
| `realfake_cnn`, `realfake_cnn_matched`, `realfake_features` | share of fakes a detector tells from the real dev frames (0.5 = indistinguishable) | mean **at most** the threshold |
| `ipd_gap` | localisation success with the synthetic night map minus with the real thermal map, 1 sigma, mean over three real Boson night flights (0 = as useful as real, negative = worse, positive = synthetic beat real) | mean **at least** the threshold, e.g. `-0.10` = at most 10 points worse than real |

`metrics.json` also holds `ipd_success_synth`, `ipd_success_real`, `ipd_control_gap` (noise floor), `ipd_n`, `gpu_util_mean_pct`, `gpu_peak_gib`, `map_s_per_km2`, `frames_per_s`, `realfake_samples_per_s`. Extra config keys: `ipd: false` skips the utility stage, `ipd_n` (default 200, smoke 30). A recipe with no night style records `ipd_status: not applicable`.

## 11. Troubleshooting

| You see | Means | Do |
|---|---|---|
| Card under Needs attention: rejected | a field is wrong; the reason is listed | fix the card, submit again (same id is fine while rejected) |
| `already tried by card X` | an arm has exactly the settings of a finished PARAM run | change something, or read X's result |
| Waiting: `waiting for approval` | the smoke test passed; full runs need `status: approved` + `approved_by` | `farm-param approve <card>` |
| Waiting: `code release ... is not on PARAM yet` | the bridge has not shipped it | wait a pass; if it stays, tell the operator |
| Waiting: `farm GPU budget full` / `waiting for a free GPU` | everything is busy | nothing: it starts when a GPU frees |
| Waiting: `needs X h but the reservation ends in Y h` | the job cannot finish before the reservation ends | lower `est_gpu_h` (and `steps`) in a new card |
| Waiting: `disk: under 80 GB free` | the PARAM quota is nearly full | tell the operator |
| `oom` | out of GPU memory | new card with `grad_ckpt: true` (default) or a smaller `batch` / `px` |
| (not shown) out of memory because another job on the same GPU grew | the farm queues it again by itself, on a GPU no other job shares | nothing |
| `broken` with an error line | the code crashed; the line names it | read `train.log.tail.txt`; fix it in a new card or release |
| `incomplete` | it ran, but `topk.json` / `result.json` miss something; the problems are listed | fix the code that writes them |
| `timeout` | hit the time limit on every attempt | raise `est_gpu_h` in a new card |
| `stopped: smoke test failed` | full runs never started | fix the cause, new card |
| Nothing changes for > 10 min | the bridge Mac may be asleep, or the SSH socket dropped | ask the operator; PARAM keeps running meanwhile |

## 12. House rules

- Smoke-test new code with `stop_after: smoke` before asking for many GPU-hours.
- Keep `priority` honest; ask before using 8+.
- One idea per card; a changed idea is a new card.
- Never write a person's name, the event or the institute in a card or a release; aliases only. The scrub hook blocks most of it.
- The reservation ends **2026-11-15 18:00**. Jobs that cannot finish by then are held. Copy anything you need off before that.
