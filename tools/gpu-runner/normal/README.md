# Normal runs

Cards in this folder are **normal runs**: benchmarks and other one-off jobs that are not fine-tuning experiments.
Fine-tuning cards stay in `queue/`.

| | `normal/` (normal run) | `queue/` (fine-tuning) |
|---|---|---|
| Order | **before every fine-tuning job** | after all normal runs |
| Stages | one: every arm x seed runs once | smoke -> screen -> confirm |
| Approval | none (the card is the request; `status: proposed` holds it) | `approved_by` before full runs |
| Fields | id, goal, config, est_gpu_h, code_release, submitter | every field of `templates/card.yaml` |
| Result | `metrics.json` (target `benchmark`) or R@K (target `coarse_retrieval`) | R@K vs the baseline |
| Same settings again | allowed | refused as already tried |

A normal job never stops a fine-tuning job that is already running. It takes the next GPU slot that frees up.

## Add one

```
farm-param new-normal NB-1          # writes normal/NB-1.yaml from templates/normal.yaml
# fill in goal, config, est_gpu_h, code_release, submitter (and downloads, datasets if needed)
farm-param check normal/NB-1.yaml   # until it prints "ready"
farm-param submit normal/NB-1.yaml  # commits and pushes; the bridge carries it to PARAM
```

Card ids are shared with `queue/`, so pick one that is not used there.

## Downloads

Compute nodes have no internet. Anything the job needs from outside goes in `downloads:`. The dispatcher fetches
it on the login node before the job may start, and the board says `downloading ...` meanwhile:

```yaml
downloads:
  - {hub: amaralibey/bag-of-queries, fn: get_trained_boq, kwargs: {backbone_name: dinov2, output_dim: 12288}}
  - {hf: facebook/dinov2-base}                  # type: dataset for a Hugging Face dataset; revision: to pin it
  - {pip: "timm==1.0.9"}                        # pure Python only: installed --no-deps
  - {url: "https://example.org/weights.pth", name: weights.pth, sha256: "<64 hex>"}
  - {url: "https://example.org/bench.zip", name: bench.zip, unpack: true}
```

| Kind | Lands in | The job loads it with |
|---|---|---|
| `hub` | `$FARM/torch_home` (`TORCH_HOME`) | `torch.hub.load(repo, fn, ...)` as usual: it is cached |
| `hf` | the shared Hugging Face cache (`HF_HOME`) | `from_pretrained(...)` as usual (jobs run with `HF_HUB_OFFLINE=1`) |
| `pip` | `$FARM/pylib` (on every job's `PYTHONPATH`) | `import` |
| `url` | `$FARM/downloads/<card>/files/<name>` (a folder if `unpack: true`) | `job["download_paths"][name]` |

Every entry also appears in `job.json` `download_paths` as `{name: local path}`. If a download fails, the card's
waiting jobs show `broken` with the error. Fix the card under a new id, or run `farm-param retry JOB` to fetch it
again. Packages that build C code or pull in a new `torch` do not belong here. Ask an operator to install them.

## What the run hands in

The usual run contract applies (`python run.py --config job.json --out DIR`, see `docs/USER_GUIDE.md`).
With `target: benchmark`, the run writes into `DIR`:

- `metrics.json`: `{name: number}`, everything it measured. The board shows the first four.
- `result.json`: `job_id`, `card_id`, `target`, `stage`, `seed`, `config_hash`, `code_release`, `datasets`
  (copied from `job.json`), `status: ok`, `gpu_name`, `gpu_hours`, `wall_s`, `peak_vram_gib`.

Results appear under **Normal runs** in `MASTER.md`. They stay off the fine-tuning leaderboard.
