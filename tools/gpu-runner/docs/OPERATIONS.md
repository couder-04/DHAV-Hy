# PARAM queue: operations

For whoever runs the bridge Mac and looks after the dispatcher. Only someone who can log in to PARAM can do these steps. Users read [USER_GUIDE.md](USER_GUIDE.md).

## The pieces and where they live

| Piece | Where | Started by | Stops when |
|---|---|---|---|
| SSH socket | your Mac, `~/.ssh/cm-<name>` | you, by hand: password + 2FA (an agent never logs in) | the Mac sleeps, the lid closes, the network drops, or 24 h pass |
| Bridge | your Mac, a terminal running `farm-param bridge` | you | you stop it; it only waits while the socket is down |
| Dispatcher | PARAM login05, `screen -S paramfarm` running `$FARM/bin/dispatcher.sh` | `farm-param install`, or the bridge's watchdog | `touch $FARM/STOP` |
| Jobs | SLURM on the reserved GPU nodes | the dispatcher | done, or the time limit |

PARAM never needs the Mac: when the socket drops, jobs and the dispatcher keep going, and results reach GitHub on the next bridge pass after you log in again.

## 1. One-time setup

1. **Private config.** `cp templates/paramfarm-config.yaml ~/.paramfarm/config.yaml` and fill in every `<...>`: your alias, the SSH host, port, account and control path, and the `param:` block. Use `farm: /scratch/<account>/paramfarm`, `R:` the data checkout, `python:` its `env/bin/python`, `nodes:` the nodes the farm may use, and `max_gpus`. Never commit this file. The real values are in the team's private access notes.
2. **Log in** in a terminal you leave open. It must use the same `ControlPath` as the config. The command is in the private access notes: `ssh -p <port> -o GSSAPIAuthentication=no ... -o ControlMaster=auto -o ControlPath=~/.ssh/cm-<name> -o ControlPersist=24h ...`. In another terminal run `caffeinate -dimsu` so the Mac does not sleep.
3. **Install** on PARAM: `farm-param install`. It creates `$FARM`, writes `$FARM/config.yaml`, ships the farm code to `$FARM/app/<version>`, and starts the dispatcher's screen on login05.
4. **Stage data and weights** (once, about 20-40 min, on the login node, which has internet): `farm-param setup-data`. Steps, each skipped when already done:
   - `pylib`: pyyaml and pytorch-metric-learning with `--no-deps` into `$FARM/pylib` (never into the shared env);
   - `eval_images`: the 808 scoring photos, from the Thermal-UAV copy already on PARAM;
   - `thermal_pack`: the tile list;
   - `kitsafe`: the v2 index with scoring-photo ground removed;
   - `weights`: torch.hub BoQ, SALAD, MegaLoc, DINOv2 B/L into `$FARM/torch_home`;
   - `check`: every dataset path exists, and the weights load with the network shut off.
5. **Register the fine-tuning release** (already done for `r5-ft`; repeat for new code): `farm-param release release-src/ft r5-ft --about "..."`, then commit and push `releases.yaml`.
6. **Run the bridge**: `farm-param bridge` in a terminal you leave open. Each pass prints one line.
7. **Check**: `farm-param doctor` should print OK on every line.
8. **First jobs**: a baseline card (`init: boq`, R0, 3 seeds), so the noise floor and the PARAM baseline exist. Set `baseline.yaml` to its screen job when it is done.

## 2. Day to day

| To | Do |
|---|---|
| see everything | `farm-param status --live --all`, or `cat $FARM/MASTER.md` on PARAM |
| see the dispatcher's own log | `tail -f $FARM/logs/dispatcher.out $FARM/logs/dispatcher.log` |
| see what happened, in order | `tail $FARM/events.jsonl` (every card accepted, job state change, control request) |
| look inside a running job | `srun --jobid=<id> --overlap nvidia-smi` |
| pause launches (running jobs go on) | `touch $FARM/PAUSE`; `rm $FARM/PAUSE` to resume |
| stop the dispatcher | `touch $FARM/STOP` (it exits after its pass, and the screen loop ends) |
| start it again | `rm -f $FARM/STOP; screen -dmS paramfarm $FARM/bin/dispatcher.sh` on login05, or `farm-param install` |
| change the GPU budget or nodes | edit the `param:` block of `~/.paramfarm/config.yaml`, then `farm-param install` (rewrites `$FARM/config.yaml`; the dispatcher reads it on its next start: `touch $FARM/STOP`, wait a minute, start it again) |
| ship new farm code | merge it to main; the bridge ships it, and the dispatcher restarts onto it by itself |
| rebuild `datainfo.md` | `farm-param datainfo`, review, commit `docs/datainfo.md` and `docs/datainfo/` |

PARAM gives every SLURM job its whole node, whatever it asks for. So the farm launches only on idle nodes and packs up to 2 jobs (one per A100) into one allocation. While a farm allocation runs, nobody else on the account can use that node: keep `PAUSE` on, or the node list short, while other GPU work needs it.

Defaults (`param:` block): `pilot: true` (one long allocation per node, with a runner per GPU slot that takes the next job the moment its slot is free; `pilot_max_h: 12`, `pilot_idle_min: 10`), `jobs_per_gpu: 2` here (2 jobs per A100), `exclusive_nodes: true`, `max_gpus: 2`, `nodes: [the farm's node]`, `cpus_per_gpu: 22`, `mem_per_gpu_gb: 0` (that is `--mem=0`: PARAM's GPU nodes report 1 MB of memory to SLURM, so any real number is refused, and without `--mem=0` GDAL shrinks its buffers to nothing), `min_free_gb: 80`, `est_margin: 1.5`, `ckpt_min: 20`, `max_attempts: 3`, `after_reservation: hold`.

## 3. When something goes wrong

| Symptom | Cause | Fix |
|---|---|---|
| bridge prints `SSH socket to PARAM is down` | the Mac slept or the network dropped | log in again (step 2); the next pass catches up |
| `Connection timed out during banner exchange` | PARAM's login service is down for a while (it happens for an hour or so) | wait, then log in again |
| MASTER.md on GitHub is old, but `--live` is fresh | the bridge is not running, or its push fails | look at the bridge terminal; `farm-param bridge --once` shows the error |
| `dispatcher heartbeat N s old` | the dispatcher crashed or login05 rebooted | the bridge restarts its screen; otherwise see `logs/dispatcher.out` and start it by hand |
| `not pushed (holds a private word): <file>` | a result file still names the account / host / reservation after redaction | the file stays on PARAM only; add the term to `param.extra_private_terms` if it is new |
| jobs wait with `no node information from SLURM` | `scontrol` failed (SLURM busy or down) | wait; check `sinfo` |
| jobs wait with `disk: under 80 GB free` | the quota is nearly full | `lfs quota -hu <account> /scratch`; delete old `$FARM/ckpt/<job>` folders you no longer need (results stay) |
| a job is `failed: SLURM no longer knows this job` | accounting lost it | `farm-param retry <job>` |
| `release X: content hash ... does not match` in `dispatcher.log` | the tar the bridge shipped differs from `releases.yaml` | the registered commit or source path is wrong: register the release again under a new name |
| the reservation ended | launches stop (`after_reservation: hold`) | set `after_reservation: partition` and `reservation: null` to queue on the plain `gpu` partition instead |

## 4. Staging something new (a model, a package, data)

Compute nodes have no internet, so jobs only ever read what is already on PARAM.

- **torch.hub model**: add it to `HUB_MODELS` in `paramfarm/setup_param.py`, merge, then `farm-param setup-data weights check`.
- **Hugging Face model**: on a login node, `HF_HOME=$R/hf_cache $R/env/bin/hf download <repo>`; jobs run with `HF_HUB_OFFLINE=1`.
- **Python package**: only pure-Python packages, with `--no-deps`, into `$FARM/pylib` (add it to `PYLIB` in `setup_param.py`). Never upgrade torch or numpy in the shared env.
- **Dataset**: put it under `$R/data` or `$R/datasets` on PARAM, add a name to `datasets.yaml` (path with `$R` / `$FARM`, and an `about`), describe it in `datainfo.md` (`farm-param datainfo`), and merge.

## 5. Layout on PARAM (`$FARM`)

```
config.yaml           the param: block of the operator's private config
bin/                  dispatcher.sh (the screen loop), tool.sh (setup_param, datainfo with the job env)
app/<version>/        farm code shipped by the bridge; app/current -> the newest
inbox/cards|control|releases/   what the bridge drops; the dispatcher empties it
state/cards/<id>.json state/jobs/<id>.json   the dispatcher's memory (one file per card and job)
releases/<name>/      unpacked code releases, never overwritten; <name>.json holds the content hash
jobs/<job>/           job.json (what run.py gets) and job.sbatch (the exact batch script)
results/<job>/        train.log, result.json, summary.json, topk.json, per_query.json, plots/, work -> ckpt/<job>
ckpt/<job>/           ckpt.pt (trained weights), resume.pt, train_log.jsonl while running
data/                 eval_images/, thermal_pack/, v2_kitsafe/ (built by setup-data)
torch_home/           torch.hub code and weights
pylib/                extra pure-Python packages
public/               redacted mirror the bridge copies to GitHub
MASTER.md master.csv registry.jsonl events.jsonl heartbeat.json logs/
PAUSE / STOP          present = pause launches / stop the dispatcher
```

## 6. Security and privacy

- The account, host, port and reservation name live only in `~/.paramfarm/config.yaml` and `$FARM/config.yaml`, never in git.
- The dispatcher replaces them in everything it publishes: paths become `$FARM`, `$R` and `$SCRATCH`, the account `<user>`, the reservation `<reservation>`. The bridge scans again with the farm's scrub rules plus those terms, and refuses to push any file that still holds one.
- Agents may use the socket you opened, never log in. To cut an agent off, close the socket: `ssh -O exit -o ControlPath=~/.ssh/cm-<name> <account>@<host>`.
- Never put a token on a command line on PARAM: other users can read the process list.
