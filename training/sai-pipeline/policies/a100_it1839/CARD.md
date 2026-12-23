# A100-run policy, iteration 1,839

- File: `policy.pt` (TorchScript, 600 observations in, 16 joint commands out, 50 Hz, no memory)
- SHA-256: `bf15a903463525fc11bc9d3dfe5e18c91924aec0f1c5a2f005afde6e6f48305c`
- Origin: The same recipe on a 80 GB A100 with 16,384 robots. The run trained 2,090 iterations (stage 0: 714, stage 1: 1,376) before its 7-hour budget stopped it; this is the checkpoint the judge picked, stage 1 iteration 1,125 (714 + 1,125 = 1,839).
- Deploy contract used in the tests: `comparisons/deploy/deploy_stick6.5.yaml` (and `deploy.yaml`)
- Results (repo-like physics, one run per cell): Dash 17.9 s, stops in 2.8 m with no fall, ends 1.0 m off-centre. Completes 5 of 6 course runs. Repo evaluator passes at 3, 4, 5 and 6.5 m/s. In the 12-dash suite test it crossed 1 of 8 and fell in 7 (torque run 0.18 s).
- Caveats: Fails the suite dash test; the run got worse late in stage 1 (9% sprint falls at iteration 1,376); no steering at speed.

Full tables: `comparisons/RESULTS.md`. Everything is simulation only.
