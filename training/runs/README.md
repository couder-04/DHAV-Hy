# training-runs

Finished training runs, one branch per run. Private repository.

| Branch | Job | Run name | Started from | Steps | Ended |
|---|---|---|---|---|---|
| `1151` | job 1151 | `speedv7b` | `speedv6`, step 2,600 | 2,600 to 4,600 | 16 Nov 2026 02:31 |
| `1154` | job 1154 | `speedv8` | `speedv7`, step 3,650 | 3,650 to 5,650 | 16 Nov 2026 12:02 |

Both ran on 1 GPU with 16,384 robots, about 6 h 33 min each, and exited cleanly.
The policy is recurrent (task family `Mjlab-Velocity-RecurrentFull`).

## What is on each branch

| Path | What |
|---|---|
| `out/keep/model_<step>.pt` | Training checkpoints, saved every 500 steps. The first is the warm start, the last is the final model |
| `out/keep/shaper_grid_<run>.pt` | State of the command shaper at the end of the run |
| `out/keep/params/` | `agent.yaml`, `deploy.yaml`, `env.yaml` of the run |
| `out/keep/events.out.tfevents.*` | TensorBoard log |
| `init/shaper_grid.pt` | Shaper state the run started from |
| `run_job.sh`, `run.sh`, `job.sbatch` | How the job was started |
| `train.log`, `job_<n>.slurm.log`, `result.json`, `peak_vram_mib` | What happened |

The `.pt` files are training checkpoints, not exported TorchScript policies, and are unchanged
from the cluster. They need the training package to load; it is not in this repository.

In the text files (logs, scripts, the two yaml files) the project, package and path names were
replaced by neutral words (`proj`, `job_<n>`, `JOB_`, `loco`, `Robot`). Map them back to the
package's real names before resuming training from these configs.
