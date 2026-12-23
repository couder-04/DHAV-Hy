Implemented CPU re-prediction, slice scoring, push/drop event scoring, and paired three-seed comparisons. The `h1_s0` one-folder smoke test took **34.7 seconds**, peaked at about **1 GiB RAM**, and produced 2,030 slice rows.

The full-screen `h1_s0` correctness check matched all split counts. The largest differences were **7.53 × 10⁻⁸** for `c_k`, **2.06 × 10⁻⁶** across calibration diagnostics, and **4.94 × 10⁻⁶ nats per tick** for the trainer’s logged fit gain.

The 30-run sweep is estimated at **6.4 hours** on four CPU threads and remains unrun. PR-AUC point estimates are exact, and their bootstrap intervals use score bins for slices with many distinct positive scores.

Run from the experiment directory.

```bash
${PULSAR_LOCAL}/deep/.venv/bin/python -B repredict.py
```

[README and output conventions](${PULSAR_LOCAL}/pulsar-design-wt/design/experiments/s2_reference_2026-11-26/README.md) · [Full-screen validation report](${PULSAR_LOCAL}/pulsar-design-wt/design/experiments/s2_reference_2026-11-26/out/step4/check/h1_s0_repredict_summary.json)