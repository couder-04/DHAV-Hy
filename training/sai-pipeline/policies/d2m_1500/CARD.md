# d2m (3,000 iterations)

- File: `policy.pt` (TorchScript, 600 observations in, 16 joint commands out, 50 Hz, no memory)
- SHA-256: `33a0f4f33dec8849c17e4af274f46b7e6af017fcfd185cb91c6f9fd5de77011d`
- Origin: `d2` continued for 1,500 more PPO iterations (3,000 in total). It is the base the long training runs start from.
- Deploy contract used in the tests: `comparisons/deploy/deploy_stick6.5.yaml` (and `deploy.yaml`)
- Results (repo-like physics, one run per cell): Fastest dash (17.7 s to the line), but it falls while braking at the line and drifted 4.5 m sideways. Completes 2 of 6 course runs.
- Caveats: Do not use without a stop fix.

Full tables: `comparisons/RESULTS.md`. Everything is simulation only.
