## Launch review

**NO-GO for the 16,000-episode launch as written. GO for four 400-episode canaries after the launcher and validator changes below.** The canaries use the final settings and count toward the 16,000 if they pass.

| Severity | Finding and failure scenario | Minimal fix |
|---|---|---|
| Critical | **CERTAIN** [collect.py:679](${PULSAR_LOCAL}/pulsar-design-wt/design/pipeline/collect.py:679), [collect.py:704](${PULSAR_LOCAL}/pulsar-design-wt/design/pipeline/collect.py:704), [collect.py:753](${PULSAR_LOCAL}/pulsar-design-wt/design/pipeline/collect.py:753). Each worker buffers its full assignment and writes its NPZ and JSON directly at the end. A node failure or OOM can lose every unfinished worker’s recordings and leave a truncated NPZ or an unpaired NPZ/JSON. The parent has no worker recovery. **GUESS** A killed worker may also strand `imap_unordered` until PBS kills the job. | Run each allocation in separate 400-episode blocks. Use a fresh directory per attempt. Validate and retain completed blocks or intact worker pairs. |
| Critical | **CERTAIN** [collect.py:741](${PULSAR_LOCAL}/pulsar-design-wt/design/pipeline/collect.py:741), [collect.py:753](${PULSAR_LOCAL}/pulsar-design-wt/design/pipeline/collect.py:753), [udocker_collect.pbs:20](${PULSAR_LOCAL}/pulsar-design-wt/design/pipeline/mech/udocker_collect.pbs:20). Separate submissions can reuse the default draw seed, and episode IDs restart at zero. Different PBS output paths do not prevent duplicate data. **GUESS** The reviewed code does not establish how `W.draw` assigns individual world RNG seeds or whether those seeds are exported losslessly. | Reserve disjoint seed ranges, log `block_seed + local_episode_id` as the collection identity, and audit the actual world seeds separately. |
| High | **CERTAIN** [udocker_smoke.pbs:22](${PULSAR_LOCAL}/pulsar-design-wt/design/pipeline/mech/udocker_smoke.pbs:22), [udocker_smoke.pbs:48](${PULSAR_LOCAL}/pulsar-design-wt/design/pipeline/mech/udocker_smoke.pbs:48). The Python symlink can exist before pip finishes. A concurrent or interrupted build can leave a venv that subsequent jobs skip rebuilding. The final host `echo` can also mask a failing container exit. **CERTAIN** [udocker_collect.pbs:15](${PULSAR_LOCAL}/pulsar-design-wt/design/pipeline/mech/udocker_collect.pbs:15) points every job at the same store and container. **GUESS** Concurrent writes by udocker to that store could interfere. | Build one versioned venv under a lock and publish a readiness marker after checks. Provision four independent udocker stores serially and give each running allocation its own store. |
| High | **CERTAIN** [collect.py:704](${PULSAR_LOCAL}/pulsar-design-wt/design/pipeline/collect.py:704), [collect.py:760](${PULSAR_LOCAL}/pulsar-design-wt/design/pipeline/collect.py:760), [falls_summary.py:16](${PULSAR_LOCAL}/pulsar-design-wt/design/pipeline/mech/falls_summary.py:16). A 4,000-episode job asks its busiest worker to buffer about 85,800 frames at 600 ticks per episode. Array conversion adds memory at write time, then the plotter and fall summary each load the block in separate phases. A plotting failure can leave valid data under a failed PBS job. **GUESS** Peak RSS and four-hour fit need full-setting measurements. | At 400 episodes, the busiest worker has about 9,000 ticks. Measure the whole path, including saves and summaries, on all four nodes. Use the validator to determine which outputs are usable after a failed job. |
| High | **CERTAIN** [fetch_drivers_tar.sh:24](${PULSAR_LOCAL}/pulsar-design-wt/design/pipeline/mech/fetch_drivers_tar.sh:24), [fetch_drivers_tar.sh:39](${PULSAR_LOCAL}/pulsar-design-wt/design/pipeline/mech/fetch_drivers_tar.sh:39), [collect.py:666](${PULSAR_LOCAL}/pulsar-design-wt/design/pipeline/collect.py:666). A stale driver directory bypasses the pinned fetch, and the fetch accepts any `*.pt` while the worker opens only `final.pt` or `policy.pt`. **CERTAIN** [falls_summary.py:26](${PULSAR_LOCAL}/pulsar-design-wt/design/pipeline/mech/falls_summary.py:26) reports a short count without failing the job. | Fetch from [drivers.json](${PULSAR_LOCAL}/pulsar-design-wt/design/pipeline/drivers.json:3) into a fresh, versioned directory. Require the exact input filenames and validate the accepted data before it reaches training. |

## Launcher changes

On the login node, provision the four stores serially. In `udocker_setup.sh`, let the caller select the store with `export UDOCKER_DIR="${S2_UDOCKER_DIR:-$ROOT/.udocker}"`. Use `$ROOT/.udocker-stage2-{0,1,2,3}`, with an `s2py` container in each. Download wheels once. Freeze the repo, evaluator stack, image version, and the eight staged drivers for the campaign. In `fetch_drivers_tar.sh`, stage into a fresh `drivers-stage2-v1` directory and replace the final glob check with:

```bash
[[ -s "$dest/deploy.yaml" &&
   ( -s "$dest/final.pt" || -s "$dest/policy.pt" ) ]] || exit 1
```

Run one PBS build inside `s2py`. Hold `mkdir "$ROOT/.venv312-stage2-v1.lock" || exit 1` on the host until the container exits, and release it with an exit trap. In the container, build at the final path with `set -euo pipefail`:

```bash
V=/work/venv312-stage2-v1
test ! -e "$V"
python -m venv "$V"
"$V/bin/python" -m pip install --no-index --find-links /work/wheels \
  -r /work/pulsar_design/design/pipeline/mech/requirements_collect.txt \
  -c /work/pulsar_design/design/pipeline/mech/constraints_collect.txt
"$V/bin/python" -m pip check
"$V/bin/python" -c 'import sys, torch, mujoco, numpy, scipy, yaml
assert sys.version_info[:2] == (3, 12)
assert mujoco.__version__.split(".")[:2] == ["3", "10"]
print(sys.version, torch.__version__, mujoco.__version__, numpy.__version__, scipy.__version__)'
touch "$V/.ready"
```

Propagate the container’s exit status. If the build stops before `.ready`, use a fresh versioned path for the retry. All collectors require `.ready` and repeat the imports on their assigned node. Use `udocker_smoke.pbs` for the offline build. [envtest.pbs:18](${PULSAR_LOCAL}/pulsar-design-wt/design/pipeline/mech/envtest.pbs:18) can try to fetch `uv` from a compute node.

In `udocker_collect.pbs`, select `UDO﻿CKER_DIR` using `SLOT`, take a per-slot `mkdir` lock for the allocation, pass the full `PBS_JOBID` to the container as `JOB`, and pass `EPISODES`, `SEED`, and `WORKERS`. Use an exit trap for the lock. If a node dies, reuse the slot only after PBS confirms the old attempt is gone, or provision a fresh store. Replace the container body with:

```bash
set -euo pipefail
PY=/work/venv312-stage2-v1/bin/python
test -f /work/venv312-stage2-v1/.ready
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export PYTHONUNBUFFERED=1 MUJOCO_GL=glfw XFARM_GL=glfw
cd /work/pulsar_design/design/pipeline
"$PY" -c 'import torch, mujoco, numpy, scipy, yaml'
DRIVERS=$("$PY" -c 'import json
print(",".join("/work/drivers-stage2-v1/" + d["name"]
               for d in json.load(open("drivers.json"))["drivers"]))')
mkdir -p /work/runs
attempt=$(mktemp -d "/work/runs/stage2.${JOB}.XXXXXX")
echo "host=$(hostname) output=$attempt seed=$SEED episodes=$EPISODES"

for ((offset=0; offset<EPISODES; offset+=400)); do
    n=$((EPISODES - offset < 400 ? EPISODES - offset : 400))
    w=$((n < WORKERS ? n : WORKERS))
    seed=$((SEED + offset))
    out="$attempt/s$seed"
    mkdir "$out"
    start=$(date +%s)
    "$PY" collect.py --scripts /work/stack/scripts --drivers "$DRIVERS" \
        --out "$out" --episodes "$n" --workers "$w" --seed "$seed" \
        --duration 12 --cmd-mode driver --budget 16 --delays-always \
        --actuator measured --episode-timeout 900 >"$out/collect.log" 2>&1 \
        || { rc=$?; tail -30 "$out/collect.log"; exit "$rc"; }
    secs=$(( $(date +%s) - start ))
    "$PY" mech/falls_summary.py "$out" "$secs" "$w" | tee "$out/falls.log"
done
```

## Validation before merge

Save this as `design/pipeline/mech/validate.py`. The reference is a verified full-setting canary block. The validator reads one worker archive at a time and checks the draw settings, driver order, schema, complete NPZ/JSON pairs, worker assignment, frame alignment and cadence, counts, and duplicate seeds. Short episodes can pass when their recorded frames are internally consistent.

For actual world seeds, pass `--seed-column` with the verified column name if it is stored losslessly. If there is no such column, add a `rng_seeds` integer array to the `worlds.npz` write at `collect.py:745`, using each world’s actual RNG seed before matrix conversion. The seed field’s source needs confirmation in `W.draw` or the rollout adapter, outside the reviewed slice. The validator fails closed when neither representation is available.

```python
import argparse
import json
from pathlib import Path

import numpy as np

KEYS = {"seen", "clean", "sent", "truth", "t", "epi"}
SETTINGS = dict(duration=12, cmd_mode="driver", budget=16, delays_always=True,
                actuator="measured", fixed_cmd=False, raw=False)


def need(ok, message):
    if not ok:
        raise SystemExit(str(message))


def read(path):
    return json.loads(path.read_text())


def metadata(out):
    return read(out / "collect.json")


def layout(arrays):
    return {k: (a.shape[1:], a.dtype) for k, a in arrays.items()}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--reference", type=Path, required=True)
    p.add_argument("--count", type=int, required=True)
    p.add_argument("--seed-column")
    p.add_argument("--partial", action="store_true")
    p.add_argument("blocks", type=Path, nargs="+")
    a = p.parse_args()

    ref = metadata(a.reference)
    drivers = read(Path(__file__).resolve().parents[1] / "drivers.json")
    pinned = [d["name"] for d in drivers["drivers"]]
    with np.load(a.reference / "part_000.npz", allow_pickle=False) as z:
        schema = layout({k: z[k] for k in z.files})
    need(set(schema) == KEYS, "invalid reference shard keys")
    need(schema["truth"][0] == (len(ref["truth_names"]),), "invalid truth schema")
    with np.load(a.reference / "worlds.npz", allow_pickle=False) as z:
        world_names = z["names"].tolist()

    identities, world_seeds = set(), set()
    for out in a.blocks:
        m = metadata(out)
        cfg = m["args"]
        n, w, base = (cfg[k] for k in ("episodes", "workers", "seed"))
        stable_args = set(cfg) - {"episodes", "workers", "seed", "out"}
        need(0 < w <= n and all(cfg.get(k) == v for k, v in SETTINGS.items())
             and all(cfg[k] == ref["args"].get(k) for k in stable_args)
             and m["truth_names"] == ref["truth_names"]
             and [Path(d).name for d in m["drivers"]] == pinned, (out, "settings/schema"))

        with np.load(out / "worlds.npz", allow_pickle=False) as z:
            worlds = z["worlds"]
            need(z["names"].tolist() == world_names
                 and worlds.shape == (n, len(world_names)), (out, "worlds schema"))
            if "rng_seeds" in z.files:
                seeds = z["rng_seeds"]
                need(seeds.dtype.kind in "iu", (out, "rng_seeds must be integers"))
            else:
                need(a.seed_column in world_names, (out, "actual world seed unavailable"))
                seeds = worlds[:, world_names.index(a.seed_column)]
                if seeds.dtype.kind == "f":
                    limit = 2 ** (np.finfo(seeds.dtype).nmant + 1)
                    need(np.all((seeds < limit) & (seeds == np.floor(seeds))),
                         (out, "export lossless integer RNG seeds"))
            need(seeds.shape == (n,) and np.all(seeds >= 0), (out, "invalid RNG seeds"))

        expected = {f"part_{i:03d}" for i in range(w)}
        parts = {f.stem for f in out.glob("part_*.npz")}
        sidecars = {f.stem for f in out.glob("part_*.json")}
        need(parts == sidecars and parts <= expected and (a.partial or parts == expected),
             (out, "missing, unexpected or unpaired shards"))
        before = len(identities)
        for part in sorted(parts):
            assigned = range(int(part.rsplit("_", 1)[1]), n, w)
            episodes = read(out / f"{part}.json")["episodes"]
            need(len(episodes) == len(assigned), (out, part, "metadata count"))
            saved = []
            for eid, episode in zip(assigned, episodes):
                need(episode.get("episode", eid) == eid, (out, part, "episode assignment"))
                if not episode.get("error"):
                    saved.append(eid)
            need(a.partial or len(saved) == len(assigned), (out, part, "dropped episodes"))
            with np.load(out / f"{part}.npz", allow_pickle=False) as z:
                data = {k: z[k] for k in z.files}  # Reads every member and checks its CRC.
            need(set(data) == KEYS, (out, part, "shard keys"))
            t, epi = data["t"], data["epi"]
            need(all(v.ndim and len(v) == len(t) for v in data.values()),
                 (out, part, "unaligned frames"))
            if not saved:
                need(not len(t), (out, part, "frames for failed episodes"))
                continue
            need(layout(data) == schema and t.ndim == epi.ndim == 1 and len(t),
                 (out, part, "frame schema"))
            starts = np.r_[0, np.flatnonzero(epi[1:] != epi[:-1]) + 1]
            need(epi[starts].tolist() == saved, (out, part, "missing or repeated episode"))
            for eid, lo, hi in zip(saved, starts, np.r_[starts[1:], len(t)]):
                ticks = t[lo:hi]
                need(np.isfinite(ticks).all() and ticks[-1] - ticks[0] <= 12.001
                     and np.allclose(np.diff(ticks), .02, atol=1e-4, rtol=0),
                     (out, eid, "invalid tick times"))
                identity, seed = base + eid, int(seeds[eid])
                need(identity not in identities and seed not in world_seeds,
                     (out, eid, "duplicate collection identity or world seed"))
                identities.add(identity)
                world_seeds.add(seed)
        print(f"{out}: {len(identities) - before}/{n} episodes accepted")

    need(len(identities) == a.count, f"accepted {len(identities)}, expected {a.count}")


if __name__ == "__main__":
    main()
```

## Submission and recovery

Use **eight collection jobs** plus the one-time venv build. Submit four canaries first, then four continuations only after the canaries pass. The rows below reserve disjoint identities from `1000000` through `1015999`. Block seed is the submitted `SEED` plus the block offset. Those ranges cover this campaign. Include any older blocks selected for training in the final duplicate audit.

| Slot | Canary `EPISODES` / `SEED` | Continuation `EPISODES` / `SEED` |
|---|---:|---:|
| 0 | 400 / 1000000 | 3600 / 1000400 |
| 1 | 400 / 1004000 | 3600 / 1004400 |
| 2 | 400 / 1008000 | 3600 / 1008400 |
| 3 | 400 / 1012000 | 3600 / 1012400 |

```bash
cd "$HOME/pulsar_interIIT"
pbs=pulsar_design/design/pipeline/mech/udocker_collect.pbs
episodes=400; offset=0       # After the gate, repeat with episodes=3600 and offset=400.
for slot in 0 1 2 3; do
    seed=$((1000000 + 4000 * slot + offset))
    qsub -N "s2_${slot}_${offset}" -r n \
        -l select=1:ncpus=28:mem=100gb -l walltime=04:00:00 \
        -v "SLOT=$slot,EPISODES=$episodes,SEED=$seed" "$pbs"
done
```

**Time and capacity.** Use the slowest canary’s end-to-end walltime, `T400`. Expect about `9 × T400` for the continuation wave and `10 × T400` total compute elapsed with four concurrent nodes, plus queue and review time. For example, 14 minutes per block gives about 2h06 for the continuation and 2h20 total compute. I would gate the four-hour request at **20 minutes per canary** and **80 GB peak job memory**. Above either threshold, keep the same seed ranges and use shorter PBS allocations or fewer workers, then remeasure. The compressed data estimate is **5.28 GB**. Check shared free space and quota after provisioning. Budget **20 GB** for data, sidecars, plots, retries, and a staging copy, in addition to the image stores, wheels, and venv.

**After each job:**

1. Run `qstat -xf "$jobid"` and record `Exit_status`, `exec_vnode`, `resources_used.walltime`, and `resources_used.mem`. Confirm the canary wave covered four distinct nodes. Read the PBS log for the exact output path.
2. For each block, inspect `collect.log` for `dropped`, `Traceback`, or `Error`, and read `falls.log` for count, rate, and usable steps. Run the following inside the offline container. For the first canary, use its own block as the reference, then validate all four together against it with `--count 1600`. Set `seed_args=(--seed-column "$WORLD_SEED_COLUMN")` when using a verified column, or `seed_args=()` when `rng_seeds` is exported.
   ```bash
   "$PY" mech/validate.py --reference "$REF" "${seed_args[@]}" \
       --count "$EXPECTED" "${blocks[@]}"
   ```
3. After a node or worker failure, validate prior completed blocks. For an incomplete block, stage `collect.json`, `worlds.npz`, and only readable, paired worker shards with their original filenames. Use `--partial` and an explicit accepted count. Never put two attempts for the same episodes in the handoff. Replace missing or deterministically dropped episodes with fresh draws from a reserved range starting at `2000000`, and validate the full accepted set with `--count 16000`. A failed plot or summary alone does not invalidate a block that passes the data checks.

**Training handoff.** Write the ordered accepted block paths relative to the transfer root into `stage2.inputs`. Generate SHA-256 checksums for the manifest and each block’s `collect.json`, `worlds.npz`, and paired `part_*` files. Transfer that file list with `rsync -a --files-from=stage2.files ./ "$TRAIN_HOST:$TRAIN_DIR/"` and run `sha256sum -c stage2.sha256` at the destination. The observed loader call is `DS.load([out])` in [falls_summary.py:16](${PULSAR_LOCAL}/pulsar-design-wt/design/pipeline/mech/falls_summary.py:16). Verify the training entry point accepts the directory list and remaps the local episode IDs across blocks. Before training, check for 16,000 distinct episode slices and verify that next-frame targets stay within the same episode and its valid prefix. The training entry point and merge behavior were outside the review scope.

## GO / NO-GO

- **GO for canaries** when the offline venv, per-slot stores, pinned driver files, and fresh output paths are ready.
- **GO for continuation** when the four canaries cover four nodes, the validator accepts all 1,600 episodes with unique actual world seeds, the slowest block is at most 20 minutes, peak job memory is at most 80 GB, and the shared quota has the planned headroom.
- **NO-GO for training** until the transferred manifest passes checksums, aggregate validation accepts exactly 16,000 episodes, and the training loader passes the episode-ID and next-frame checks.