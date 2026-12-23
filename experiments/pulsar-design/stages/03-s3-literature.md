# Stage 3: literature (26 Nov 2026)

Sources: `experiments/s3_literature_2026-11-26/` (prompt.md; codex_s3_lit.md = Codex gpt-6.2-sol with web search,
25 papers with links; agy_neon_s3_lit.md = agy gemini-4-neon-high from memory, 22 papers, IDs marked "verify").
Claude checked 10 arXiv IDs against the arXiv API: all 10 match (list at the end). Nothing decided.

## The name of the idea

Both models put the same term first: **reference governor** (also **command governor**). It is an add-on block
between the user's command and an existing closed-loop controller, which changes the command only as much as needed
to keep constraints satisfied. That is exactly S3 (stick c -> governed u -> S4).
With S2's uncertainty in the loop: **chance-constrained (stochastic) reference governor**.
Other names in the same family, candidates for the term Emin used (user to confirm): safety filter, safety envelope /
safe operating envelope, velocity governor, shielding, safety critic, control barrier function (CBF), viability
kernel, runtime assurance (Simplex), explicit reference governor (ERG), friction circle (Kamm's circle).

## The core equations

| Idea | Equation | Form |
|---|---|---|
| Reference governor step (Gilbert and Kolmanovsky 1999) | `u_t = u_{t-1} + kappa* (c_t - u_{t-1})`, kappa* = largest in [0, 1] that stays admissible | F-a |
| Chance constraint -> margin (Charnes and Cooper 1959; Blackmore et al. 2011) | `P(g <= 0) >= 1 - eps` -> `mu - Phi^-1(1 - eps) sigma`; non-Gaussian (Cantelli) `k = sqrt((1 - eps)/eps)` | F-a |
| Friction circle | `sqrt(a_x^2 + (v w_z)^2) <= mu_lo g` | F-a |
| Safety critic (Recovery RL) | `Q_risk(s, a) = E[sum gamma^k c_(t+k)]`; act only if `Q_risk <= eps`, else backup | F-b |
| CBF (Ames et al. 2017) | `L_f h + L_g h u >= -alpha(h)` | F-a / S5 |
| Conformal calibration (Lindemann et al. 2023) | `q` = the ceil((n+1)(1-delta))-th residual; bound `mu - q sigma` | calibrates F-a, F-b |
| Zero-failure bound (Hanley and Lippman-Hand 1983) | `p_upper = 1 - 0.05^(1/n)` ~ 3/n; < 1 % after 299 episodes | test |

## Findings that change our S3 draft

1. **The blind braking problem (Codex).** At mu 0.04 on flat ground, braking from 6 m/s takes v^2/(2 mu g) = 46 m,
   and from 9 m/s 103 m. A blind robot cannot know the ground 100 m ahead. So a high speed justified by today's grip
   needs an **operating assumption** about what ground can appear within the braking distance. This is a design
   question for the user, not a formula.
2. **The risk head must see the candidate command.** `p_fall(history)` only warns; `p_fall(history, u)` tells S3
   which u is safer. Score a fixed batch of 8-16 candidates in one forward pass, plus a backup (brake).
3. **Three known faults of learned risk:** overconfidence on unseen ground (fix: small ensemble or conservative
   training, CSC), risk not rising with speed (fix: monotone along the candidate grid), raw probabilities wrong at
   eps 0.01 (fix: conformal calibration on held-out episodes).
4. **Train S4 on governed commands (F-c with F-a/F-b).** If S4 never saw S3's slowed commands and ramps, a clamp can
   upset it. Both models recommend a hybrid: F-a as the hard envelope, F-b to tighten it, S4 trained behind S3.
5. A 0.5 s risk threshold is a decision rule; it does not by itself bound the fall rate over a whole episode.

## Papers to read first (checked IDs marked *)

| Group | Paper | ID |
|---|---|---|
| Governor | Gilbert, Kolmanovsky 1999, Fast reference governors | DOI 10.1002/(SICI)1099-1239(19991230)9:15<1117::AID-RNC447>3.0.CO;2-I |
| Governor | Garone, Di Cairano, Kolmanovsky 2017, survey, Automatica | DOI 10.1016/j.automatica.2016.08.013 (agy, not checked) |
| Governor | Kalabic et al. 2019, chance-constrained reference governors, Automatica | DOI 10.1016/j.automatica.2019.108500 |
| Friction + uncertainty | Vaskov et al. 2024, friction-adaptive stochastic NMPC | arXiv 2305.03798 * |
| Legged, uncertainty | Trivedi et al. 2025, chance-constrained convex MPC, quadruped | arXiv 2411.03481 * |
| Legged, CBF layer | Grandia, Taylor, Ames, Hutter 2021, multi-layered safety | arXiv 2011.00032 * |
| Fast legged + learned safety | He et al. 2024, Agile But Safe (ABS), RSS | arXiv 2401.17583 * |
| Safety critic | Thananjeyan et al. 2021, Recovery RL | arXiv 2010.15920 * |
| Safety critic, legged | Yang et al. 2022, Safe RL for legged locomotion | arXiv 2203.02638 * |
| Safety critic, horizon labels | Ju, Peters, Arenz 2026, receding-horizon safety critic | arXiv 2610.20255 * |
| Calibration | Lindemann et al. 2023, conformal prediction for safe planning | arXiv 2210.10254 * |
| F-c, blind fast | Margolis et al. 2022, Rapid Locomotion via RL | arXiv 2205.02824 * |
| Wheeled-legged | Lee, Bjelonic et al. 2024, Science Robotics | arXiv 2405.01792 * |
| Testing | O'Kelly et al. 2018, rare-event simulation | arXiv 1811.00145 (not checked) |
