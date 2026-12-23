# Candidate policies

Exported DHAV-Hy policies kept alongside the submitted policy. The submitted policy is [`../submission/final.pt`](../submission/final.pt). Each folder holds a TorchScript `final.pt` and its `deploy.yaml`.

| Folder | What it is |
|---|---|
| [`xterra_dhavhy_submission/`](xterra_dhavhy_submission/) | Earlier end-term export `BT2_20_R6_CBF_WTX`, before the WIN35 barrier tuning |
| [`primary_KXB_R6_WTX/`](primary_KXB_R6_WTX/) | `KXB_R6`: the same experts as the final policy with earlier supervisor settings; the policy used for the [Pi 4 HIL stage-1 report](../submission/logs/eval/hil_pi4/HIL_stage1_KXB_R6.md) |
| [`primary_KEXT5_M200_H5_100_WTX/`](primary_KEXT5_M200_H5_100_WTX/) | Earlier five-expert composite |
| [`V4_B1/`](V4_B1/) | V4_B1 composite |
| [`dhav_hy_rarl/`](dhav_hy_rarl/) | Robust adversarial RL (RA-RL) models A and B |
| [`pulsar_s3off_stage1f/`](pulsar_s3off_stage1f/) | Pulsar stage-1f single-network policy |

Run any of them with the same commands as the submitted policy:

```bash
cd ../evaluation/ops-kit/bench
python suite.py --policy ../../../policies/V4_B1/final.pt --dark ../../../organizer/dark-starter --cases quick
```
