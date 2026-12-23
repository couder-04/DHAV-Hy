# H100 policy, final checkpoint (stage 2 iteration 250)

- File: `policy.pt` (TorchScript, 600 observations in, 16 joint commands out, 50 Hz, no memory)
- SHA-256: `3f88700693939f54cdfbf3726e2a7523aed3bd405164af35d968cb9eb4bf5d68`
- Origin: The same run, the last checkpoint saved before the job's time limit: 285 + 1,142 + 250 = 1,677 of the 2,000 planned iterations.
- Deploy contract used in the tests: `comparisons/deploy/deploy_stick6.5.yaml` (and `deploy.yaml`)
- Results (repo-like physics, one run per cell): Completes 5 of 6 course runs; stops in 3.0 m with no fall. Dash 18.7 s (slower than the stage-1 checkpoint), peak 5.79 m/s, ends 5.2 m off-centre.
- Caveats: The dash leaves the lane (5.2 m against a 2.5 m limit); no steering at speed; top speed dropped in stage 2.

Full tables: `comparisons/RESULTS.md`. Everything is simulation only.
