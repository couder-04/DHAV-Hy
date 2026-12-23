# Checkpoints

These files are included so a new GPU machine can continue training or run a
viewer without first reproducing the local logs.

| File | Purpose | Notes |
|---|---|---|
| `rma4_2000/final.pt` | RMA4-2000 Phase-2 policy | deployable policy (actor + phi) |
| `rma4_2000/deploy.yaml` | deployment contract | includes `cpg_prior` and 36 rad/s wheel clip |
| `rma3_phase1_model_4999.pt` | Phase-1 warm start for RMA4 | actor + critic; used by `train_rma4.sh` by default |
| `rma4_phase1_model_1998.pt` | RMA4 Phase-1 continuation | actor + critic; useful for a resumed warm start |

`train_rma4.sh` warm-starts from `rma3_phase1_model_4999.pt` by default; this is
the recommended clean start for the new stability-aware RMA4 run. The
`rma4_2000` checkpoint is from the earlier speed-only run and is included for
playback/comparison, not as the default warm start. Set `WARM_START=none` to
train from scratch.

To warm-start from the RMA4 Phase-1 continuation instead:

```bash
WARM_START=checkpoints/rma4_phase1_model_1998.pt ./train_rma4.sh
```
