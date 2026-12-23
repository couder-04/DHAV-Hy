# d2 (1,500 iterations)

- File: `policy.pt` (TorchScript, 600 observations in, 16 joint commands out, 50 Hz, no memory)
- SHA-256: `ead4ab1c8271d03a02d707a3cb947d5e584cbb0b7b9f24dcad3a1fd17177d983`
- Origin: The earlier stride network: gait snapA, warm-started from the submission, 1,500 PPO iterations.
- Deploy contract used in the tests: `comparisons/deploy/deploy_stick6.5.yaml` (and `deploy.yaml`)
- Results (repo-like physics, one run per cell): Dash 18.7 s at full stick, stops in 2.4 m with no fall. Completes 3 of 6 everything-course runs. Falls or sticks on the stairs at stick 4 and above.
- Caveats: Slowest of the fast group; no steering; stair crossings at speed depend on stride timing.

Full tables: `comparisons/RESULTS.md`. Everything is simulation only.
