# Important repos and works

Team 5709, xTerra / Inter IIT high-speed DHAV-Hy wheeled quadruped.
Almost every repo is under https://github.com/energy-dust.
52 git checkouts in this workspace, about 2,200 weight files.

```mermaid
flowchart TB
  subgraph submit["Submitted and flagship"]
    dark["dark<br/>BT2_20_R6_CBF_WIN35_WTX"]
    xsub["xterra-dhavhy-submission"]
    q1106["quadruped-1106-submission"]
    starters["dark-horse · himloco-train"]
  end

  subgraph policies["Specialized policies"]
    aux["Aux-PPO · fast_aux"]
    gait["hybrid_gait · part_train · RMA"]
    him["him-policies · deepak_HIM-PPO"]
    draco["draco · draco-multi-teacher"]
    thou["climb · drift · fall · lateral"]
    other["dark-alt · Extreme-S2-S3 · saipipeline1<br/>stage2-policy · stable_mk7 · swarming_bots<br/>train_fast · emin_job- · light-matter<br/>sim2real-policy · sim2real-or-real2sim"]
  end

  subgraph pulsar["Pulsar line"]
    design["pulsar-design<br/>S0–S4"]
    stage1f["pulsar-s3off-stage1f<br/>U13A_DAGGER"]
    works["pulsar_works<br/>97 checkpoints"]
    deep["deep · deep_arch"]
  end

  subgraph farm["Training farm"]
    xfarm["xfarm"]
    cli["xfarm-cli"]
    gpu["GPU_Runner"]
    env["environments"]
    runs["training-runs"]
  end

  subgraph bench["Bench, sim-to-real, Pi"]
    benchmarks["benchmarks"]
    s2r["sim2real-bench · sim2real_bench · sim2real_env"]
    isaac["isaac-policy-bench"]
    hil["hil · rpi3 · ops_kit"]
  end

  subgraph write["Writeups"]
    paper["overleaf_paper"]
    lorep["locomotion-report"]
    finrep["final_report"]
  end

  cli --> dark
  cli --> env
  cli --> xfarm
  cli --> gpu
  xfarm --> env
  gpu --> policies
  design --> stage1f --> works
  deep --> design
  dark --> xsub
  policies --> benchmarks
  policies --> s2r
  policies --> isaac
  policies --> hil
```

## Submitted and flagship policies

| Repo | What it is |
| --- | --- |
| [dark](https://github.com/energy-dust/dark) | End-term submission. Policy `BT2_20_R6_CBF_WIN35_WTX`, a supervised four-expert composite. `final.pt` at the repo root. Leaderboard line for team 5709: 3 falls, 3 self-contacts, 6.19 m/s. |
| [xterra-dhavhy-submission](https://github.com/energy-dust/xterra-dhavhy-submission) | Same end-term package in the required layout (`final.pt`, `runners/`, `train/`, `logs/`, report). |
| [quadruped-1106-submission](https://github.com/energy-dust/quadruped-1106-submission) | Job 1106: one TorchScript net, 600→16 at 50 Hz. |
| [dark-horse](https://github.com/energy-dust/dark-horse), [himloco-train](https://github.com/energy-dust/himloco-train) | Organizer starter forks of the same challenge repo. |

Inside `dark/`, the team’s own policy families (indexed in `dark/our_policies/README.md`) are `hybrid_gait`, `sf28_full`, `gear_composite`, `combined_v2`, `aux_ppo`, `sprint_router`, `distill`, and `submission`.

## Specialized policies

| Repo | What it is |
| --- | --- |
| [Aux-PPO](https://github.com/energy-dust/Aux-PPO) | Auxiliary-supervised PPO. Suite v1.2.2 rank 1, score 60.341, mean robust speed 3.2 m/s. |
| [fast_aux](https://github.com/energy-dust/fast_aux) | Feed-forward policies plus a two-teacher DAgger pipeline. |
| [hybrid_gait](https://github.com/energy-dust/hybrid_gait) | Learned sprint residual plus a hand-written safety layer. Branch `speed-fixes`. |
| [hybrid_gait_broken_lego_bricks](https://github.com/energy-dust/hybrid_gait) | Same remote, branch `broken_lego_bricks`. Full release claimed at 9.80 m/s ideal sprint. |
| [part_train](https://github.com/energy-dust/part_train) | Hybrid CPG–RL sprint. Headline candidate `C_field_s0` / Round-C. |
| [RMA](https://github.com/energy-dust/RMA) | RMA4: two-phase wheel-leg policy with a diagonal phase clock and a CPG action prior. |
| [sim2real-policy](https://github.com/energy-dust/sim2real-policy) | Six RMA locomotion policies, with retrain and re-eval. |
| [sim2real-or-real2sim](https://github.com/energy-dust/sim2real-or-real2sim) | Flagship `beta6`. Base network is `part_train` `C_full_s2`. |
| [him-policies](https://github.com/energy-dust/him-policies) | Best HIM policy: seed 3 and its mirror-symmetric twin. |
| [deepak_HIM-PPO](https://github.com/energy-dust/deepak_HIM-PPO) | HIM-PPO submission weights. |
| [draco](https://github.com/energy-dust/draco) | DRACO-X / VELOX. Diamond-skating gait, about 4.8 m/s. |
| [draco-multi-teacher](https://github.com/energy-dust/draco-multi-teacher) | Production Draco policies, benchmarks, and GPU distillation. |
| [dark-alt](https://github.com/energy-dust/dark-alt) | Second policy: strafes and turns, same 600→16 GRU contract. |
| [thou-shall-climb](https://github.com/energy-dust/thou-shall-climb) | Stair crawl (6 cm and 10 cm risers), CPG, rear wheels locked. |
| [thou-shall-not-drift](https://github.com/energy-dust/thou-shall-not-drift) | Fast, low-drift policy (`r8-load k100`). |
| [thou-shall-not-fall](https://github.com/energy-dust/thou-shall-not-fall) | Payload policy (`r7-sweep k2000`), best with 10 kg. |
| [thou_shall_move_laterally](https://github.com/energy-dust/thou_shall_move_laterally) | Lateral RMA, checkpoint `auto8` iteration 1200. |
| [Extreme-S2-S3](https://github.com/energy-dust/Extreme-S2-S3) | Frozen Aux-PPO plus command bounds and recurrent terrain diagnostics. |
| [saipipeline1](https://github.com/energy-dust/saipipeline1) | Five plain feed-forward nets for a straight 100 m dash. |
| [stage2-policy](https://github.com/energy-dust/stage2-policy) | Privileged-state guesser: 60 sensor numbers → 18 physical variables, with uncertainty. |
| [stable_mk7](https://github.com/energy-dust/stable_mk7) | Combined v1, combined v2, and merged-generalized submissions. |
| [swarming_bots](https://github.com/energy-dust/swarming_bots) | Single network, 6-frame history, 50 Hz. |
| [train_fast](https://github.com/energy-dust/train_fast) | Round-6 `s-f12` speed policy, CPG flight-phase gait. |
| [emin_job-](https://github.com/energy-dust/emin_job-) | Six ready-to-queue round-6 training jobs, including the round-6 brake. |
| [light-matter](https://github.com/energy-dust/light-matter) | V4 B1 stair-fix diagnostics and a patched supervisor. |

## Pulsar line

| Repo | What it is |
| --- | --- |
| [pulsar-design](https://github.com/energy-dust/pulsar-design) | Design record: S0 data, S1 sense, S2 world guesser, S3 safe limits, S4 move. Ledger, experiments, policy reviews. |
| [pulsar-s3off-stage1f](https://github.com/energy-dust/pulsar-s3off-stage1f) | Release of `U13A_DAGGER`, a blind 50 Hz stateless MLP (`FastStatelessMLP`, 806k params). |
| [pulsar_works](https://github.com/energy-dust/pulsar_works) | Archive of the Pulsar run: 97 exported checkpoints, ranked benchmark, and the kept policies `U13A_DAGGER`, `U11A_DAGGER` (GRU), `U4B` (8.61 m/s), `R4A_v2` (8.69 m/s). |
| [deep](https://github.com/energy-dust/deep), [deep_arch](https://github.com/energy-dust/deep_arch) | World sampling (`s0`) and the 6 Dec code-and-policy archive. `deep` also holds `primary_BT2_20_R6_WTX` and the CBF variant. |

## Training farm

| Repo | What it is |
| --- | --- |
| [xfarm](https://github.com/energy-dust/xfarm) | Team farm for PPO train and eval. Branch `speed-fixes`. |
| [xfarm-cli](https://github.com/energy-dust/xfarm-cli) | One command over `dark`, `environments`, `xfarm`, and `GPU_Runner`. |
| [GPU_Runner](https://github.com/energy-dust/GPU_Runner) | Turns train/test into named GPU jobs (`xterra_####`). Holds most of the weight files (1,296 of 2,200). |
| [environments](https://github.com/energy-dust/environments) | Frozen seeded eval suite (`envsuite`) for the blind robot. |
| [training-runs](https://github.com/energy-dust/training-runs) | Finished runs, one branch per run. |

## Benchmarks, sim-to-real, and the Pi bench

| Repo | What it is |
| --- | --- |
| [benchmarks](https://github.com/energy-dust/benchmarks) | Password-protected leaderboard site. Best logged score in the last commit: 73.514. |
| [sim2real-bench](https://github.com/energy-dust/sim2real-bench) | How much real-world imperfection a policy can take before it goes on the robot. |
| [sim2real_bench](https://github.com/energy-dust/sim2real_bench), [sim2real_env](https://github.com/energy-dust/sim2real_env) | Drive-world bench: gate plus the standard scenarios, with measured motor limits. |
| [isaac-policy-bench](https://github.com/energy-dust/isaac-policy-bench) | Isaac Sim 5.1 dash on real ground, weather, and hardware faults. |
| [hil](https://github.com/energy-dust/hil) | Hardware-in-the-loop scorer for a `final.pt`. |
| [rpi3](https://github.com/energy-dust/rpi3) | One HIL bench across three Raspberry Pis. |
| [ops_kit](https://github.com/energy-dust/ops_kit) | Pi 4 sims, robust benchmark, Isaac on vast.ai, reward fixes. Kept outside `dark/` on purpose. |

## Writeups

| Repo | What it is |
| --- | --- |
| [overleaf_paper](https://git.overleaf.com/6b14674029f1a4a312853633) | Paper. Latest pages cover DAgger+ and smooth PPO. |
| [locomotion-report](https://github.com/energy-dust/locomotion-report) | Overleaf report checkout. |
| [final_report](https://github.com/energy-dust/final_report) | Division writeups, TLDRs, and plot notes. |

## Curated packages that are not their own remotes

Top-level `policies/`:

- `V4_B1`
- `dhav_hy_rarl` MODEL_A and MODEL_B
- `primary_KEXT5_M200_H5_100_WTX`
- `primary_KXB_R6_WTX`
- `pulsar_s3off_stage1f`
- `xterra_dhavhy_submission`

S3 drivers named in the job file (the policies the Pulsar S2/S3 bench loads): `dark_submission`, `parttrain_C_full_s2`, `shall_not_fall`, `auxppo_v2_hard_speed`, `lateral_auto8`, `deepak_him_ppo`, `dark_stair`, `superspeed`, plus two earlier `dark` commits.

Other local folders with real artifacts, and no `.git` of their own: `policies/`, `final_opt/`, `h100_results/`, `official_bench_package/`, `HIM-PPO/`, `go1_velocity_rl/`, `xterra_v11/`, `xterra_v12/`, `xterra_v121/`.

`claude-supervisor-router` is team tooling (a free-tier model router), not a locomotion policy. `train_bench` is an empty git checkout.

Full weight-file dump: `diagrams/_ALL_POLICIES_INVENTORY.txt` (copy of the workspace inventory).
