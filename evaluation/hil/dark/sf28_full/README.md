# sf28_full: how the submitted policy was built

Everything needed to rebuild `../submission/final.pt` from its parts, to recreate those parts from training
checkpoints, to re-run the last training stages, and to re-run the tests behind the model card.

What the policy is and how it behaves: `../submission/MODEL_CARD.md`. Every layer and equation inside the file:
`ARCHITECTURE_AND_TRAINING.md`. Sim2real assumptions and measurements: `SIM2REAL_ASSUMPTIONS.md`.

## Layout

| Folder | Contents |
|---|---|
| `components/` | the five networks inside the submitted file, each as TorchScript `final.pt` + `deploy.yaml`: `roll_R7` (0-3.2 m/s, mirror-averaged), `mid_L23` (trot, 3-8 m/s, mirror-averaged), `sprint_H15b` (above 8 m/s, 25-frame conv encoder), `lateral_lowb8` (strafe and turn in place), `stair_s8` (stairs and obstacles); plus `base_deploy.yaml` (the submitted deploy.yaml) and `sprint_agent.yaml` |
| `compose/` | the wrapper layers (gear switches, roughness guard, heading hold, payload cap, pitch levelling, push step, stair router), `build_final.sh`, `export_submission.py`, `check_parity.py` |
| `training/` | trainer (`sf/train_sf.py` on top of `unified_p50/`), exact arguments of the last stages, warm-start and final checkpoints, overlay for the starter kit's training package, export script |
| `bench/` | sim2real drive world, 21-row gate (`gate_s2r.py`), stair battery (`battery.py`), drive GUI |
| `sim/` | simulator kit (reads the organisers' starter-kit simulator through a read-only shadow copy) and `local.env.example` |
| `results/` | raw test logs quoted in the model card |

## Setup

1. Environment of the starter kit (repo root): `pip install -e .` and `pip install -r requirements.txt`.
2. `cp sim/local.env.example sim/local.env` and fill it in (python, starter kit path, robot module name,
   package import name). `local.env` is git-ignored; no path or name is stored anywhere else.

## 1. Rebuild the submitted file (exact, CPU only)

```bash
compose/build_final.sh            # -> rebuild/submission/{final.pt, final_weights.pt, deploy.yaml, agent.yaml}
```

The script composes the gear chain (`compose/build_chain.sh`), adds the stair router
(`build_stairs.py --low-max 2.4 --fast-recent 3.5`), strips the TorchScript debug records, writes the weights file
and finally runs `check_parity.py` against `../submission/final.pt`: 4 episodes x 1500 steps with the commands
stepped and swept through every gear. Measured result: **max action difference 0.000e+00**, and all 255 weight
tensors equal those in `../submission/final_weights.pt`.

The file hash differs from the submitted one only because TorchScript writes a random serialization id into every
archive, and because `guard2.py` later gained a `cap_acc` parameter whose default equals the constant 0.5 that was
hard-coded when the submission was built (same computation, one more attribute in the code listing).

## 2. Recreate the trained components from checkpoints (exact)

```bash
training/export_gear.sh training/checkpoints/L23_299.pt /tmp/mid_L23    # same outputs as components/mid_L23
training/export_gear.sh training/checkpoints/R7_299.pt  /tmp/roll_R7    # same outputs as components/roll_R7
compose/check_parity.py /tmp/mid_L23/final.pt components/mid_L23/final.pt
```

Export = TorchScript export of the actor (`unified_p50/sweep9.py --export`) and left-right mirror averaging
(`compose/mirror_avg.py`). Both checks were run: max difference 0.

## 3. Re-run the last training stages (GPU)

```bash
python3 training/make_teacher_src.py      # once: starter-kit training package + overlay -> training/teacher_src/
training/train_final_stages.sh R7         # roll gear, 300 iterations from checkpoints/R6b_499.pt
training/train_final_stages.sh L22        # mid gear, 300 iterations from checkpoints/L13b_kg_499.pt
training/train_final_stages.sh L23        # mid gear, 300 iterations from checkpoints/L22_299.pt
```

Checkpoints land in `training/unified_p50/runs/<run>/model_<it>.pt`; export them with `export_gear.sh` and put them
into `compose/build_final.sh` (or call `compose/build_chain.sh` directly with your folders). The command-line
arguments are the exact ones of the runs (`training/args/args_sf*.txt`; the trainer's own records of them are the
`*_sf_args.json` / `*_rt10_args.json` files). Environment flags: the roll stage's values are the exact launch
values; for the two mid stages the yaw-rate, payload, yield, push-while-strafing and wheel-delay flags are confirmed
by the saved run configuration, while the stop, lane-driver and gyro-walk flags are taken from the run notes because
the trainer does not record them. GPU PPO is not bit-reproducible, so a re-run gives a similar network, not the
same weights; the exact networks are the shipped checkpoints.

The trainers import a modified copy of the starter kit's training package. Only the 24 changed or added files are
shipped (`training/teacher_overlay/`), with package and robot names replaced by tokens; `make_teacher_src.py`
fills them in from `sim/local.env`. Checked: the result is identical to the package used for training except for
reworded docstrings and comments.

Not included as training code: the earlier stages of the roll and mid gears (their final checkpoints
`R6b_499` and `L13b_kg_499` are the warm starts above), and the sprint, lateral and stair networks, which were
trained in earlier work and are used here as frozen components.

## 4. Re-run the tests

```bash
./drive.sh                                                   # live viewer + gamepad/keyboard, s2r off
./drive.sh --track 5 --s2r realistic                         # temple stairs, realistic sim2real profile
./drive_gui.sh                                               # GUI with profile selector (off / realistic / nominal / hard)
$PY bench/gate_s2r.py ../submission/final.pt gate_s0.txt --profiles nominal --seeds 0 --workers 1
$PY bench/battery.py ../submission/final.pt stairs.txt --only obst_1.5,temple_1,temple_2,temple_2.4
```

`results/`: `gate_core_s0.txt` and `stairs_check.txt` were run on the submitted file; `full_nom_s0..2.txt` were run on
the same gear chain before the stair layer was added (`compose/build_chain.sh` output), so rows between 0.15 and
2.4 m/s may differ on the submitted file, where the stair net drives that band.
