# PARAM queue: how it works

The Kaggle farm (the Experiment-Farm repo) runs small screens on many free T4 accounts. This repo, the PARAM queue, runs the same kind of cards, code releases and a copy of the same common scorer on the reserved A100s, on the full data, so results sit on the same scale. This page is the design; [OPERATIONS.md](OPERATIONS.md) says how to run it.

## Constraints that shape it

| Fact | Consequence |
|---|---|
| PARAM cannot reach GitHub: the org blocks deploy keys and there is no token on the cluster | a **bridge** on a Mac carries cards in and results out |
| login takes a person (bot check, password, 2FA); the Mac's SSH socket dies when it sleeps | nothing on PARAM depends on the Mac: the bridge only syncs |
| login nodes have internet; compute nodes have none | the **dispatcher** runs on a login node in a `screen`; every model, package and dataset is staged on PARAM first; jobs run with proxies pointing at a closed port, so a stray download fails at once instead of hanging |
| SLURM counts memory as consumable (`CR_CORE_MEMORY`), the default request is all of it, and the GPU nodes report 1 MB | every SLURM job gets a whole node (tested: a second job waits for Resources with or without `--mem`). The farm launches only on idle nodes and **packs up to one farm job per GPU into one allocation**, each with its own process, log, exit code and pid |
| a reservation of a few nodes until a fixed date, shared with other work | a farm GPU budget, node list, and a reservation clock that holds jobs which cannot finish in time |
| the code checkout on PARAM is updated by `git push` | each job runs a frozen **release** (content-hashed), never live code |
| a quota that corrupts files when full | launches stop below a free-space floor |
| privacy rule: no names, no institute, no event | the account, host and reservation are redacted on PARAM and checked again by the bridge |

## Parts and who writes what

```
         people                         bridge (Mac)                    dispatcher (PARAM login node)
GitHub   queue/*.yaml        ─────────►  inbox/cards/        ─────────►  state/cards, state/jobs
         control/*.yaml      ─────────►  inbox/control/      ─────────►  cancel / retry / kill / approve
         releases.yaml       ─────────►  inbox/releases/<name>.tar ───►  releases/<name>/ (hash checked)
         paramfarm/ eval/    ─────────►  app/<version>/  (the dispatcher restarts onto it)
                                                                         SLURM ──► results/<job>/
         MASTER.md, results/ ◄─────────  public/ (redacted mirror) ◄───  MASTER.md, public/
```

| File | Only writer |
|---|---|
| `queue/`, `control/`, `datasets.yaml`, `baseline.yaml` | people |
| `releases.yaml` | `farm-param release` (people) |
| `$FARM/state/`, `results/`, `MASTER.md`, `public/`, `registry.jsonl` | the dispatcher |
| `MASTER.md`, `master.csv`, `status.json`, `registry.jsonl`, `results/` in git | the bridge (copied from `public/`) |

## A card's life

```
card pushed ─► bridge ─► dispatcher checks it ─► rejected (reason on the board; fix and push again)
                                   │
                                   ▼
                           smoke: first arm, 50 steps, full scoring       (no approval needed)
                                   │ every smoke job done?  no ─► card stopped
                                   ▼
                     waiting for approval (status: approved + approved_by)
                                   ▼
                           screen: first seed of every arm
                                   │ verdict per arm: mean change vs baseline on pass_rule.eval_set >= threshold
                                   ▼
                           confirm: the other seeds, passing arms only   (auto_confirm, pass_rule.seeds > 1)
                                   ▼
                           done: verdict over screen + confirm seeds
```

A job's life: `queued -> submitted (SLURM pending) -> running -> done | incomplete | broken | oom | timeout | failed | killed`.

| SLURM says | The dispatcher does |
|---|---|
| COMPLETED | checks the files (`paramfarm/kit/record.py`), scores `topk.json` (`paramfarm/kit/score.py`), writes `summary.json` and the plot: `done`, or `incomplete` with the problems listed |
| FAILED, OUT_OF_MEMORY | `oom` if the log shows a CUDA out-of-memory error, else `broken` with the last error line. Not retried: it is the code's fault |
| TIMEOUT | queued again (the release resumes from its checkpoint), up to `max_attempts`; then `timeout` |
| NODE_FAIL, PREEMPTED, BOOT_FAIL | queued again, up to `max_attempts`; then `failed` |
| CANCELLED | `killed` if the farm asked for it, else `failed` (someone ran scancel, or the reservation ended) |
| nothing, and no accounting record | reads the log's own end markers (`== exit <rc>`, `DUE TO TIME LIMIT`); after 15 min with nothing, `failed` |

## Scheduling

**Pilot mode (`pilot: true`, the default on PARAM).** PARAM gives every SLURM job its whole node, and an allocation lasts as long as its longest job. So the dispatcher holds **one pilot allocation per node**, sized at `max_gpus` GPUs. With `pack_by_memory` (the default) each GPU gets `max_parallel` runner slots, but the dispatcher fills them by memory, not by a fixed count. An empty GPU is used first. A GPU that already has a job takes one more only while nvidia-smi shows its memory is under `pack_mem_frac` used (0.5), and only if no job started on it in the last `pack_settle_min` minutes (5), because a new job's memory is still growing. Each GPU takes at most one new job per pass, and no GPU runs more than `max_parallel` (5) jobs at once (so 10 on a node with 2 GPUs). If the memory can't be read, each GPU runs one job. A GPU's data-loader CPUs are split over its `max_parallel` slots. With `pack_by_memory: false`, each GPU gets a fixed `jobs_per_gpu` slots. A small runner (`paramfarm/pilot.py`) sits on every slot. Whenever a slot is free, the dispatcher writes the best waiting job into it (`$FARM/pilots/<allocation>/slot<k>/assign.json`). The runner starts it at once with its GPU, writes the job's usual log lines (`== paramfarm ... attempt`, `== exit <rc>`), and enforces the job's own time limit (exit 124). Cancelling a job writes `cancel` into its slot, so only that job stops. After `pilot_idle_min` minutes with nothing runnable, the dispatcher writes `STOP`: the runners exit and the node is released for other work. A pilot's time limit is `pilot_max_h`, capped at the reservation end, and a job is only given to a slot with enough time left. Multi-GPU jobs need `pilot: false`. **Borrowed nodes (`borrow_nodes`).** Nodes listed there belong to another team. The farm opens a second pilot on one only when work still waits after every free slot of its own pilots is filled, the node is idle (no job of anyone on it), and the GPUs held stay within `max_gpus`, which counts every pilot. Own nodes are always taken first and their GPUs count first against the limit, so `farm-param gpus 2` keeps the farm on its own node and `gpus 4` lets it borrow. A borrowed pilot is released like any other, after `pilot_idle_min` with nothing waiting.

**Per-batch mode (`pilot: false`).** The rules below apply.


Each pass the queue is sorted with normal runs (`normal/`) first, then by priority (highest first), then smoke tests before full runs, then waiting time. The same order feeds pilot slots. A job launches when all of these hold:

- its release is unpacked on PARAM and every dataset path exists;
- the farm's GPUs in use plus its own stay within `max_gpus`;
- a node from `nodes` (or the reservation's nodes) is healthy and idle (`scontrol show node`; with `exclusive_nodes: false`, any node with free GPUs and CPUs);
- its time limit (estimate × 1.5 + 15 min) ends at least 10 min before the reservation ends (read from `scontrol show reservation`);
- the quota has more than `min_free_gb` free (`lfs quota`), and no `PAUSE` file exists.

The jobs chosen for one idle node, best first, share one allocation: `--gres=gpu:<sum>`, `cpus_per_gpu` cores per GPU, `--mem=0`, `--nodelist=<node>`, the reservation, and the longest of their time limits. Each job runs as its own process on its own GPU (`CUDA_VISIBLE_DEVICES` from the allocation), writes its own `train.log` ending in `== exit <rc>`, and is judged on that alone. A job that finishes early is collected at once, even while its neighbour still runs. Cancelling one job kills only its pid (`srun --overlap kill`). Smaller jobs may pass a big one that does not fit (backfill). Every 10 minutes the dispatcher samples GPU use with `srun --overlap nvidia-smi`. A job under 30% for half an hour is flagged as data-loading bound.

## Normal runs and downloads

`normal/` holds normal runs: benchmarks and other one-off jobs. The bridge sends them to `inbox/normal/`, and the dispatcher stores them with `lane: normal`. They need fewer fields (`cards.NORMAL_DEFAULTS` fills the rest), start at the screen stage with every seed and need no approval. Their jobs sort ahead of every fine-tuning job, but no running job is ever stopped for them. Target `benchmark` means the run writes its own `metrics.json`. A `pass_rule` with `metric: none` (the default for normal runs) records the result and never judges it.

Compute nodes have no internet, so a card's `downloads:` are fetched on the login node. When the dispatcher sees a card with downloads, it writes `$FARM/downloads/<card>/plan.json` and starts `python -m paramfarm.fetch` in the background (its log is `logs/fetch-<card>.log`). The card's jobs wait with "downloading ..." until `status.json` says ok. Each kind lands where the offline job environment already looks: `torch_home`, the HF cache, `pylib`, or `downloads/<card>/files/`. The job gets `{name: path}` in `job.json` `download_paths`. A failed download makes the card's waiting jobs `broken`, and `retry JOB` fetches again.

## Scoring: the same scale as the Kaggle farm

Runs never score themselves. A run writes `topk.json` (20 tile ids per scoring photo), and the dispatcher scores it with `paramfarm/kit/score.py`, a copy of the Kaggle farm's versioned scorer (`coarse-1`; the eval kit `eval/coarse_retrieval_v1.json` is copied too). The rules are: candidate tiles within 5 km of the prior, a hit within 300 m, recall at 1/5/10/20 per set, and a paired bootstrap over scene × 256 m cells against the baseline. A PARAM result and a Kaggle result of the same model therefore have the same R@K, while speed and cost compare only within A100 runs (`comparable: true`).

The `judge` set is shown only for confirm runs, so nobody tunes against it.

## The kit-safe split

v2's own roles keep val, calib and test ground apart from train. They do not know about the 808 scoring photos, which come from Thermal-UAV (Changsha), where v2 also has train rows (`thermal_uav`, `changsha_map_sim`). Training on those would score the model on ground it learnt. `setup_param kitsafe` writes `$FARM/data/v2_kitsafe/manifest.parquet` with `role_v3`. It is v2's role (`test_real` -> `test`, `test_stress` -> `stress`), except for train, val and calib rows that:

- lie closer to a `test` or `heldout` photo than the two footprints' radii plus 300 m: `drop:overlaps_eval_ground`;
- lie within 2 km (plus the row's footprint) of a `judge` photo, the two places no model may train on: `drop:judge_place`.

The fine-tuning release reads only `role_v3 == "train"` and `"val"`, so dropped rows never reach it. Counts per variant are in [datainfo.md](datainfo.md).

## Releases

A release is a folder of the farm repo at one commit (`releases.yaml`: `source`, `commit`, `content_hash`, `entrypoint: run.py`). The bridge sends `git archive <commit>:<source>`. The dispatcher unpacks it into `releases/<name>/` once, only if the unpacked files hash to `content_hash`, and never overwrites it. So what ran is exactly what is in git at that commit, and a name always means the same code.

`r5-ft` is `release-src/ft`, the Kaggle farm's fine-tuning code (its release r4-ft) copied into this repo. On PARAM it is given a `machine` block in `job.json` (data workers, checkpoint interval, resume, a work folder outside the results), which Kaggle never sends, so Kaggle behaviour is unchanged.

## Privacy

The account, host, port and reservation exist only in the private config files. The dispatcher's `public/` mirror is redacted: absolute paths become `$FARM`, `$R` and `$SCRATCH`, the account `<user>`, the reservation `<reservation>`. The bridge scans every text file it is about to push with the farm's scrub rules (event and institute names, personal email) plus those terms, and keeps any file with a hit off GitHub. Its commits use the alias `param-bridge` and a no-reply email.

## What is not here (yet)

- Multi-GPU training inside one job: `r5-ft` runs one process. A release that starts `torchrun` itself can ask for `gpus: 2`.
- An interpreter agent that writes plain-language findings: `MASTER.md` is generated, and pass/fail comes only from the scorer and the card's rule.
- Copying checkpoints off PARAM: they stay in `$FARM/ckpt/`; an operator copies what is needed.
