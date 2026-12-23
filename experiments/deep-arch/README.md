# Deep

Designs and documentation live in `pulsar-design-wt/design`.

- `deep/s0` defines and samples worlds.
- `deep/s1` builds sensor histories and fading memory.
- `deep/s2` defines prediction targets, features, models, baselines, and evaluation.
- `deep/data` collects, validates, cleans, splits, and packs episode data.
- `deep/training` trains models and runs experiment plans.
- `deep/training/job` schedules training and screening, manages GPU workers, and writes reports.
- `param` contains Slurm jobs and staging scripts for PARAM.
- `garuda` contains PBS jobs and container scripts for Garuda.
- `kaggle` contains the collection kernel and a parallel-session generator.
- `tests` contains synthetic checks and the end-to-end dry run.

## S0 world standard

`WorldSampler` takes a seed and an optional `WorldSamplerConfig`. It uses
a scrambled Sobol sequence for parameter coverage and rejects candidates
that fail the grip, wheel torque, or knee support checks.

```python
from deep.s0.sampler import WorldSampler

world = WorldSampler().draw(seed=7)
matrix, column_names = world.to_matrix()
```

`draw_many(world_count, seed=...)` draws a batch from one seeded stream
and returns its rejection report alongside the worlds. Use
`worlds_to_matrix(worlds)` for the batch matrix and its ordered column
names, and `world.to_dict()` for the sampled values and episode seed.
The base column order comes from `deep.s0.parameters.WORLD_PARAMETER_NAMES`.

`CommandSchedule.build(world, duration_s, rng)` draws segments using
the supplied NumPy generator. Each segment contains its start time,
raw command, and driver command with forward speed clamped. The
soil, cap geometry, battery sag, and speed helpers live in
`deep.s0.physics`.

## S1 sensor history

`deep.s1` takes 60-channel evaluator frames sampled every 20 ms.
`frame_channels` can drop command columns and append 14 physics
channels using `PhysicsCalibration`. The history output contains recent
raw rows (F1), thinned older rows (F2), and faded averages (F3), with
optional count and real-row mask columns.

```python
from deep.s1 import CopyFill, HistoryConfig, frame_channels, history_features
channels = frame_channels(episode_frames)
features = history_features(channels, HistoryConfig(include_mask=True), CopyFill())
```

For streaming, construct `LayeredHistory(config, channel_count, fill)`,
call `reset(first_frame)`, then `push(frame)` for each subsequent tick.
`features()` returns the same row as the batch builder. Available fills
are `CopyFill`, `ZeroFill`, `RandomFill` with its own seeded generator,
and `MeanFill` with training channel means.

## S2 targets

`deep.s2.targets` maps recorded truth columns and derived label names
to frozen `Head` records. Each record gives the prediction kind and
the stages that read it. `RECORDED_HEAD_NAMES` follows the truth column
order used by collection and packs. The package also exports guess
groups, label modes, fall horizons, and Gaussian sigma floors.

```python
from deep.s2.targets import HEAD_BY_NAME, RECORDED_HEAD_NAMES
first_head = HEAD_BY_NAME[RECORDED_HEAD_NAMES[0]]
reader_stages = first_head.read_by
```

## S2 features

`deep.s2.features` takes 60-channel evaluator frames and optional
saved driver calibration. `FeatureConfig` reads run options and
describes channel order. `FeatureBuilder` and `FeatureStream` return
feature values and Boolean fill masks for batches or individual ticks.
`FeatureNormaliser` fits training statistics and zeros filled entries
after scaling.

```python
from deep.s2.features import FeatureBuilder, FeatureConfig
builder = FeatureBuilder(FeatureConfig.from_dict({"phys_plus": True, "age": True}))
values, fill = builder.batch(episode_frames)
```

Use `builder.batch_torch(frames, dtype=..., device=...)` for tensor
output. For streaming, call `FeatureStream.reset()` at the start of
each episode and `step(frame)` per tick. `deep.s1.history_fill` marks
the raw and thinned history columns that precede an episode.

## S2 networks and losses

`deep.s2.networks` takes evaluator channel histories shaped
`(episode, tick, channel)` or prebuilt H1 feature rows shaped
`(sample, feature)`. The episode arms in `ARCHS` share the `Base` class
and accept individual ticks through `reset` and `step`. `Guesser`
handles H1 features with an MLP or cross-attention. Both model paths
return standardised head tensors from `forward` and predictions in
physical units from `predict`.

```python
from deep.s2.networks import GuesserConfig, build
config = GuesserConfig.from_dict(checkpoint["cfg"])
model = build(config, feature_width=0)
```

Use `Guesser(config)` for an H1 feature checkpoint. `H1Sequence`
implements the trainer's H1 episode reference. Load each model's
weights with `load_state_dict(checkpoint["state_dict"])`.
`deep.s2.losses` computes masked Gaussian and Bernoulli losses,
per-head losses, and the optional H5 next-frame loss.

## S2 evaluation, rivals, importance and plots

`deep.s2.evaluation` takes prediction arrays aligned with a bundle of labels (one row per
episode tick) and returns the run report: per-guess scores (R2, NLL, coverage, AUC), slices,
mixing with the true world values, layer tests, and paired comparisons between two runs
(`compare_predictions`, episode bootstrap). `deep.s2.rivals` fits the classical rivals (`Ridge`,
`Trees`, `LogisticRegression`) on the same feature rows. `deep.s2.importance` scores what each
feature group tells each guess with episode cross-fitting. `deep.s2.plots` draws the figures
from those JSON files (one module per figure family; `style.py` sets the Agg backend first).

```python
from deep.s2.evaluation import build_report, save_report
report = build_report(predictions, bundle, data, priors)
save_report(report, "report.json")
```

### Episode collection

`deep.data.collection` records MuJoCo episodes from sampled worlds and organiser
driver policies. `CollectionConfig` holds worker settings, `EpisodeRunner` wraps
the evaluator, and `EpisodeParts` writes paired JSON metadata and NPZ arrays for
observations, actions, truth, time and episode indices. `Sensors`, `Delays` and
`PolicyHistoryLayout` implement the policy input and action path.

```sh
python -m deep.data.collect --scripts scripts --drivers driver \
  --out collect --episodes 8 \
  --workers 1
```

### Episode data and packs

`deep.data` reads collect metadata and recorded arrays. `episodes.Data` holds
the ordered arrays, `labels` derives per-tick targets and events, and
`bundles.Bundle` holds sampled features and aligned targets. Use
`bundles.FeatureConfig.from_dict` to read the feature settings from a Phase 1
run config. `sequence_bundles.sequences` prepares whole-episode inputs.

`split.make_split` groups episodes into training, validation and sealed test
sets. `pack.PackWriter` writes the arrays and manifests. `pack.PackedView`
selects train and validation rows through memory maps. `cleaning` produces
quality reports and row and head masks. `analysis.summary` computes label
distributions, coverage and dependence statistics from a packed view.

```python
from deep.data import pack
manifest = pack.PackWriter(collect_directories, split_path, pack_path).write()
view = pack.open_packed(pack_path, sets="train")
```

## Install and test

Run these commands from the repo root.

```sh
uv venv --python 3.12 .venv && uv pip install -e ".[collect]"
.venv/bin/python -m tests.run_all /tmp/deep-tests
.venv/bin/python -m tests.e2e_dry /tmp/deep-e2e
```

Use fresh scratch directories for each test run.

## Submit a PARAM screen

Stage this repository and the raw collect folders on `param_iuac`. Set `SRC` to the repo
path and submit from a scratch directory so Slurm logs land there. `GAIT_FAMILY` points
to the JSON map from driver basenames to gait families used by the held-out driver rule.
Use the cluster's default account `nsmext`.

```sh
export SRC=/absolute/path/to/deep
cd /absolute/path/to/scratch
DATA=/absolute/path/to/collect1,/absolute/path/to/collect2 \
  GAIT_FAMILY=/absolute/path/to/gait_family.json OUT=/absolute/path/to/pack-job \
  sbatch "$SRC/param/s2_pack.sbatch"
```

The pack job writes `split.json`, `checks.json`, and `pack/` under `OUT`. D1 checks
use a temporary pack under the same directory. Use a fresh `OUT` for each pack job.
After it succeeds, pass the `PACK` and `SPLIT` paths printed in its log to the screen job.

```sh
PACK=/absolute/path/to/pack-job/pack SPLIT=/absolute/path/to/pack-job/split.json \
  OUT=/absolute/path/to/screen-output sbatch "$SRC/param/s2_screen.sbatch"
```

Add `-A iitp` for the screen on the project's own PARAM allocation. Submit the screen
again with the same `OUT` to resume. For the full scheduler, use `param/s2_node.sbatch`
with its documented inputs and an editable install for the isolated Python check.

## Archive layout

This repo is an archive of the `deep` code base (working tree of 6 Dec 2026, including uncommitted work) plus the exported policies in `policies/`.
Cluster paths and job names were renamed to neutral words for the archive, so cluster scripts need their paths set before use.
