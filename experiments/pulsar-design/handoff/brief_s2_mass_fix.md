# Brief: S2 mass bug, fix A + C on the S2 and round 3 data (decision D53, 28 Nov 2026)

From the design session. Background: your report (REPORTS.md, 28 Nov 21:00) and the design check in
`design/stages/02-s2-final-design.md` ("Mass bug in the S2 data") and `design/experiments/s2_mass_bug_2026-11-28/`.
User's choice (28 Nov): **A + C** = relabel `resistance` with the right mass everywhere, and drop the wrong-mass
episodes that had a push. Code rules: `deep/STYLE.md`; code in `deep/data/` (cleaning / labels), tests in `tests/`.
Never modify or delete the raw collected files: write a relabel layer and a drop list that the pack / dataset reads.

## Facts (s2_32k, read-only check 28 Nov)
- 10,624 of 30,034 episodes (35.4 %) record a wrong `mass_kg` (43.5 kg to 3.2e18 kg; tied to the terrain body).
- 1,770 of them had a push; their push force was M / m times too strong (falls within 1 s of a push 24.6 % vs 9.7 %).
- The `resistance` label's drag term used the wrong mass and is ~0 there.

## A. Relabel `resistance` (every episode, both data sets)
1. Right mass per episode: m = robot mass + payload. First confirm on one scene per terrain family with the fixed code
   that `model.body_subtreemass[base_id]` = 22.91 + payload_kg (report the number); use that formula offline.
2. Speed exactly as the collector: `speed = norm(velocity_world)` (episode_truth.py:93), equal to
   sqrt(vx^2 + vy^2 + vz^2) of the truth columns (same norm in the body frame).
3. `resistance = rolling + 0.5 * 1.225 * air_drag * speed^2 / (m * 9.81)` per tick, from the truth columns `rolling`,
   `air_drag`, `vx`, `vy`, `vz` and the episode's payload.
4. Test: on right-mass episodes the recomputed label equals the stored one to 1e-6 (proves the formula and the speed
   match the collector); report the largest shift on wrong-mass episodes (expected up to ~0.044 at 8 m/s, CdA 0.25).
5. Store as a label override (episode id, tick range or full column) read by the dataset loader; record its hash in
   every training run's metadata.

## C. Drop wrong-mass pushed episodes
1. Wrong mass: |mass_kg - (22.91 + payload_kg)| > 0.1 kg (per episode, not a fixed threshold).
2. Pushed: the episode's world schedule has >= 1 push that starts before the episode ends (world `push_count` and push
   times, not only the `push_recent` label). Scripted pushes (round 3 exciting segments) count too.
3. Write the drop list (episode id, folder, reason `mass_bug_push`) as a cleaning rule, like the existing cleaning
   rules; the pack and split read it. Report the new counts per split (train / val_fit / val_score / val_heldout /
   sealed test) and the new split hash. The sealed test stays sealed: only its count changes, never open it.
4. Test: a fake set with right / wrong mass x pushed / not pushed drops exactly the wrong-mass pushed ones.

## Round 3 data (param, `pulsar_data/s2_round3_20261127_c`, 57,591 episodes)
- A CPU job (sbatch, never the login node) runs the same check as `design/experiments/s2_mass_bug_2026-11-28/mass_check.py`
  (adapted to its folder layout) and reports: wrong-mass share, pushed share, falls within 1 s of a push for wrong vs
  right mass. Then apply A and C the same way.
- New data from now on uses the fixed code; record the collector version in each episode.

## Not in scope
- No retraining now. Round 2 used the same data for every arm; its relative comparisons stand. Note in the round 2
  report that `push_recent` and `resistance` absolute numbers are affected. Round 3 trains on the fixed data.

## Report (REPORTS.md, facts only)
Counts dropped per data set and split, relabel shift (max, mean on wrong-mass episodes), the right-mass equality test,
the subtree-mass check, new split hash, job ids, code hash.
