# H100 policy, iteration 1,142 (end of stage 1)

- File: `policy.pt` (TorchScript, 600 observations in, 16 joint commands out, 50 Hz, no memory)
- SHA-256: `5ae132b8e934987093cc7e9aa1cddcbfc097b3ca17d359321b851e0b5f41ac60`
- Origin: The three-stage recipe on a 20 GB H100 slice, 8,192 robots, the final checkpoint of stage 1 (285 + 1,142 = 1,427 iterations).
- Deploy contract used in the tests: `comparisons/deploy/deploy_stick6.5.yaml` (and `deploy.yaml`)
- Results (repo-like physics, one run per cell): Dash 18.0 s, stops in 3.0 m with no fall. Completes 0 of 6 course runs (falls on stairs, a 6 cm hurdle, the curb). Suite: standing dash ends in a lane exit at 37 m; turn at speed 35.5; composite run completes.
- Caveats: Weak on obstacles; no steering at speed.

Full tables: `comparisons/RESULTS.md`. Everything is simulation only.
