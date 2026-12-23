### 1. Cross-File Consistency Table (18 Targets + Overall Means)

Abbreviations for `checkpoints/*_metrics.json`:
- **`ms50`**: `checkpoints/guesser_multiscale_50_metrics.json`
- **`ms50_ms`**: `checkpoints/guesser_multiscale_50_multiscale_metrics.json`
- **`ss6`**: `checkpoints/guesser_singlescale_6_singlescale_depth6_metrics.json`
- **`ss25`**: `checkpoints/guesser_singlescale_25_singlescale_depth25_metrics.json`
- **`ss50`**: `checkpoints/guesser_singlescale_50_singlescale_depth50_metrics.json`

| target | README (R2 / Cov / Layer) | evaluation_report.md main table (R2 / Cov / Best) | ablation table (6f / 25f / 50f R2 \| Best) | checkpoints/*_metrics.json (R2 / Cov) | evaluation_summary.json (main R2 / Cov \| abl 6/25/50 R2 \| best) |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `vx` | `0.979` / `67.9%` / `Raw recent (6f)` | `0.979` / `67.9%` / `6 frames` | `0.980` / `0.982` / `0.985` \| `6 frames` | **ms50:** `0.810413` / `71.7308%`<br>**ms50_ms:** `0.978589` / `67.9487%`<br>**ss6:** `0.980439` / `75.5769%`<br>**ss25:** `0.981651` / `72.9487%`<br>**ss50:** `0.985497` / `74.1026%` | `0.978589` / `67.9487%` \| `0.980439` / `0.981651` / `0.985497` \| `6 frames` |
| `vy` | `0.727` / `75.4%` / `Raw recent (6f)` | `0.727` / `75.4%` / `6 frames` | `0.707` / `0.564` / `0.524` \| `6 frames` | **ms50:** `0.261688` / `42.8846%`<br>**ms50_ms:** `0.727169` / `75.4487%`<br>**ss6:** `0.706776` / `82.4359%`<br>**ss25:** `0.564115` / `81.2179%`<br>**ss50:** `0.524170` / `79.2949%` | `0.727169` / `75.4487%` \| `0.706776` / `0.564115` / `0.524170` \| `6 frames` |
| `vz` | `0.631` / `71.3%` / `Running avg (50f)` | `0.631` / `71.3%` / `50 frames` | `0.528` / `0.597` / `0.632` \| `50 frames` | **ms50:** `0.593374` / `79.6795%`<br>**ms50_ms:** `0.631396` / `71.2821%`<br>**ss6:** `0.528379` / `71.3462%`<br>**ss25:** `0.597206` / `74.8077%`<br>**ss50:** `0.632436` / `71.7949%` | `0.631396` / `71.2821%` \| `0.528379` / `0.597206` / `0.632436` \| `50 frames` |
| `height` | `0.536` / `73.4%` / `Running avg (50f)` | `0.536` / `73.4%` / `50 frames` | `0.298` / `0.410` / `0.482` \| `50 frames` | **ms50:** `0.285360` / `70.8974%`<br>**ms50_ms:** `0.535556` / `73.3974%`<br>**ss6:** `0.297723` / `76.3462%`<br>**ss25:** `0.410198` / `76.6667%`<br>**ss50:** `0.482481` / `77.5641%` | `0.535556` / `73.3974%` \| `0.297723` / `0.410198` / `0.482481` \| `50 frames` |
| `contact_FL` | `0.22–0.36` / `75.5–80.4%` / `Raw recent (6–25f)` | `0.341` / `75.5%` / `6 frames` | `0.329` / `0.307` / `0.286` \| `6 frames` | **ms50:** `0.263283` / `77.5641%`<br>**ms50_ms:** `0.340614` / `75.5128%`<br>**ss6:** `0.328902` / `78.7179%`<br>**ss25:** `0.307309` / `79.2949%`<br>**ss50:** `0.285501` / `79.1667%` | `0.340614` / `75.5128%` \| `0.328902` / `0.307309` / `0.285501` \| `6 frames` |
| `contact_FR` | `0.22–0.36` / `75.5–80.4%` / `Raw recent (6–25f)` | `0.359` / `78.7%` / `25 frames` | `0.334` / `0.356` / `0.308` \| `25 frames` | **ms50:** `0.254684` / `84.8718%`<br>**ms50_ms:** `0.359022` / `78.7179%`<br>**ss6:** `0.333786` / `78.3333%`<br>**ss25:** `0.355715` / `78.7821%`<br>**ss50:** `0.308495` / `77.5000%` | `0.359022` / `78.7179%` \| `0.333786` / `0.355715` / `0.308495` \| `25 frames` |
| `contact_RL` | `0.22–0.36` / `75.5–80.4%` / `Raw recent (6–25f)` | `0.220` / `80.4%` / `6 frames` | `0.216` / `0.213` / `0.156` \| `6 frames` | **ms50:** `0.143517` / `79.2949%`<br>**ms50_ms:** `0.220163` / `80.3846%`<br>**ss6:** `0.215755` / `79.5513%`<br>**ss25:** `0.212999` / `79.2949%`<br>**ss50:** `0.155762` / `78.0769%` | `0.220163` / `80.3846%` \| `0.215755` / `0.212999` / `0.155762` \| `6 frames` |
| `contact_RR` | `0.22–0.36` / `75.5–80.4%` / `Raw recent (6–25f)` | `0.226` / `78.1%` / `6 frames` | `0.226` / `0.223` / `0.167` \| `6 frames` | **ms50:** `0.182231` / `83.3974%`<br>**ms50_ms:** `0.226219` / `78.0769%`<br>**ss6:** `0.225674` / `80.0641%`<br>**ss25:** `0.222567` / `77.2436%`<br>**ss50:** `0.167461` / `79.6154%` | `0.226219` / `78.0769%` \| `0.225674` / `0.222567` / `0.167461` \| `6 frames` |
| `slip_FL` | `0.77–0.85` / `70.0–73.6%` / `Raw recent (6f)` | `0.833` / `73.6%` / `6 frames` | `0.793` / `0.778` / `0.779` \| `6 frames` | **ms50:** `0.623513` / `64.2308%`<br>**ms50_ms:** `0.833025` / `73.5897%`<br>**ss6:** `0.792533` / `72.6282%`<br>**ss25:** `0.778306` / `70.0000%`<br>**ss50:** `0.779353` / `70.1282%` | `0.833025` / `73.5897%` \| `0.792533` / `0.778306` / `0.779353` \| `6 frames` |
| `slip_FR` | `0.77–0.85` / `70.0–73.6%` / `Raw recent (6f)` | `0.850` / `72.5%` / `6 frames` | `0.720` / `0.676` / `0.651` \| `6 frames` | **ms50:** `0.675492` / `82.4359%`<br>**ms50_ms:** `0.849805` / `72.5000%`<br>**ss6:** `0.719513` / `75.8974%`<br>**ss25:** `0.676178` / `71.9231%`<br>**ss50:** `0.651208` / `72.5000%` | `0.849805` / `72.5000%` \| `0.719513` / `0.676178` / `0.651208` \| `6 frames` |
| `slip_RL` | `0.77–0.85` / `70.0–73.6%` / `Raw recent (6f)` | `0.769` / `70.3%` / `6 frames` | `0.589` / `0.544` / `0.469` \| `6 frames` | **ms50:** `0.530254` / `74.1667%`<br>**ms50_ms:** `0.769444` / `70.3205%`<br>**ss6:** `0.588657` / `69.4872%`<br>**ss25:** `0.543890` / `67.8846%`<br>**ss50:** `0.468529` / `71.2821%` | `0.769444` / `70.3205%` \| `0.588657` / `0.543890` / `0.468529` \| `6 frames` |
| `slip_RR` | `0.77–0.85` / `70.0–73.6%` / `Raw recent (6f)` | `0.812` / `70.0%` / `6 frames` | `0.737` / `0.690` / `0.657` \| `6 frames` | **ms50:** `0.516023` / `71.0897%`<br>**ms50_ms:** `0.812078` / `70.0000%`<br>**ss6:** `0.737265` / `73.1410%`<br>**ss25:** `0.689699` / `70.0641%`<br>**ss50:** `0.657302` / `66.4744%` | `0.812078` / `70.0000%` \| `0.737265` / `0.689698` / `0.657302` \| `6 frames` |
| `grip` | `0.667` / `64.5%` / `Thinned (25f)` | `0.667` / `64.5%` / `25 frames` | `0.525` / `0.557` / `0.565` \| `25 frames` | **ms50:** `0.314997` / `69.2308%`<br>**ms50_ms:** `0.667232` / `64.4872%`<br>**ss6:** `0.524719` / `63.0128%`<br>**ss25:** `0.556788` / `61.5385%`<br>**ss50:** `0.564872` / `65.6410%` | `0.667232` / `64.4872%` \| `0.524719` / `0.556788` / `0.564872` \| `25 frames` |
| `payload` | `0.296` / `67.0%` / `Running avg (50f)` | `0.296` / `67.0%` / `50 frames` | `0.279` / `0.276` / `0.309` \| `50 frames` | **ms50:** `0.010810` / `73.1410%`<br>**ms50_ms:** `0.295928` / `66.9872%`<br>**ss6:** `0.278639` / `65.7692%`<br>**ss25:** `0.276396` / `65.7051%`<br>**ss50:** `0.308655` / `63.3974%` | `0.295928` / `66.9872%` \| `0.278639` / `0.276396` / `0.308655` \| `50 frames` |
| `slope` | `0.907` / `83.5%` / `Running avg (50f)` | `0.907` / `83.5%` / `50 frames` | `0.549` / `0.572` / `0.724` \| `50 frames` | **ms50:** `0.477735` / `89.3590%`<br>**ms50_ms:** `0.906687` / `83.4615%`<br>**ss6:** `0.548520` / `77.8205%`<br>**ss25:** `0.571716` / `81.1538%`<br>**ss50:** `0.723556` / `82.6923%` | `0.906687` / `83.4615%` \| `0.548520` / `0.571716` / `0.723556` \| `50 frames` |
| `motor_strength` | `0.721` / `66.2%` / `Running avg (50f)` | `0.721` / `66.2%` / `50 frames` | `0.568` / `0.603` / `0.646` \| `50 frames` | **ms50:** `0.294330` / `70.5769%`<br>**ms50_ms:** `0.721478` / `66.2179%`<br>**ss6:** `0.568281` / `61.6026%`<br>**ss25:** `0.602996` / `63.4615%`<br>**ss50:** `0.646358` / `68.9103%` | `0.721478` / `66.2179%` \| `0.568281` / `0.602996` / `0.646358` \| `50 frames` |
| `push_x` | `-0.001` / `81.1–88.8%` / `Raw recent (6f)` | `-0.000` / `88.8%` / `6 frames` | `0.002` / `0.000` / `-0.000` \| `6 frames` | **ms50:** `0.002365` / `97.7564%`<br>**ms50_ms:** `-0.000296` / `88.7821%`<br>**ss6:** `0.001685` / `92.1795%`<br>**ss25:** `0.000435` / `95.0641%`<br>**ss50:** `-0.000040` / `93.2692%` | `-0.000296` / `88.7821%` \| `0.001685` / `0.000435` / `-0.000040` \| `6 frames` |
| `push_y` | `-0.001` / `81.1–88.8%` / `Raw recent (6f)` | `-0.002` / `81.1%` / `6 frames` | `-0.000` / `-0.002` / `-0.003` \| `6 frames` | **ms50:** `0.000191` / `97.5000%`<br>**ms50_ms:** `-0.002015` / `81.0897%`<br>**ss6:** `-0.000478` / `95.6410%`<br>**ss25:** `-0.001944` / `91.4744%`<br>**ss50:** `-0.002633` / `89.0385%` | `-0.002015` / `81.0897%` \| `-0.000478` / `-0.001944` / `-0.002633` \| `6 frames` |
| **Overall Mean** | `0.5484` / `74.34%` | `0.5484` / `74.34%` | *(not listed)* | **ms50:** `0.346681` / `76.6560%`<br>**ms50_ms:** `0.548450` / `74.3447%`<br>**ss6:** `0.465376` / `76.0862%`<br>**ss25:** `0.463679` / `75.4736%`<br>**ss50:** `0.463276` / `75.5805%` | `0.548450` / `74.3447%` |

*(Note: `checkpoints/training_suite_summary.json` reports `multiscale`: `mean_r2 = 0.5484496242489912`, `mean_rmse = 0.6334820428035326`, `mean_coverage_68 = 74.34472934472934`; `singlescale_depth6`: `0.4653758587822868`; `singlescale_depth25`: `0.46367890098041137`; `singlescale_depth50`: `0.46327575600108895`.)*

---

### 2. Every Mismatch Found

1. **Two conflicting multiscale-50 checkpoint metric files:**
   - `checkpoints/guesser_multiscale_50_metrics.json` (`best_val_loss: -20.194298362731935`, `mean_r2: 0.3466811729353657`, `mean_rmse: 0.697398249577317`, `mean_coverage_68: 76.65598290598291`) completely disagrees on every target and summary metric with `checkpoints/guesser_multiscale_50_multiscale_metrics.json` (`best_val_loss: -41.930015563964844`, `mean_r2: 0.5484496242489914`, `mean_rmse: 0.6334820428035326`, `mean_coverage_68: 74.34472934472934`).
   - `README.md`, `evaluation_report.md`, `evaluation_summary.json`, and `checkpoints/training_suite_summary.json` all match `guesser_multiscale_50_multiscale_metrics.json`, not `guesser_multiscale_50_metrics.json`.

2. **Floating-point precision mismatches between `evaluation_summary.json` and `checkpoints/*_metrics.json` / `training_suite_summary.json`:**
   - **Overall `mean_r2` / `mean_rmse`:**
     - Multiscale: `evaluation_summary.json` (`0.5484496237902544` / `0.6334820444592171`) vs `guesser_multiscale_50_multiscale_metrics.json` (`0.5484496242489914` / `0.6334820428035326`) vs `training_suite_summary.json` (`0.5484496242489912` / `0.6334820428035326`).
     - Singlescale depth 25 `mean_r2`: `guesser_singlescale_25_singlescale_depth25_metrics.json` (`0.4636789009804115`) vs `training_suite_summary.json` (`0.46367890098041137`).
     - Singlescale depth 50 `mean_coverage_68`: `guesser_singlescale_50_singlescale_depth50_metrics.json` (`75.58048433048432`) vs `training_suite_summary.json` (`75.58048433048434`).
   - **Multiscale per-target `r2` / `rmse` / `mae` (`evaluation_summary.json` vs `guesser_multiscale_50_multiscale_metrics.json`):**
     - `vy` (r2 `0.7271689358788312` vs `0.7271689107339059`; rmse `0.04072203487157822` vs `0.040722038596868515`; mae `0.0207348745316267` vs `0.020734878256917`)
     - `contact_FL` (r2 `0.340614118997156` vs `0.3406141656316909`; rmse `0.3718893527984619` vs `0.3718893229961395`)
     - `slip_FL` (r2 `0.8330246994248365` vs `0.8330247138171658`; rmse `0.08421672135591507` vs `0.08421671390533447`)
     - `slip_FR` (r2 `0.8498047598658269` vs `0.8498047729711267`; rmse `0.08370325714349747` vs `0.08370324969291687`)
     - `slip_RL` (r2 `0.7694436820454486` vs `0.7694436958237436`)
     - `slip_RR` (mae `0.04323031008243561` vs `0.043230317533016205`)
     - `grip` (r2 `0.6672317872135756` vs `0.6672317405171166`; rmse `0.1320069134235382` vs `0.1320069283246994`; mae `0.08726546168327332` vs `0.08726547658443451`)
     - `payload` (r2 `0.2959284177045519` vs `0.29592837410020245`)
     - `slope` (r2 `0.9066867949862973` vs `0.906686787339728`)
     - `motor_strength` (r2 `0.7214777097444165` vs `0.7214777531835217`; rmse `0.04427028074860573` vs `0.04427027702331543`; mae `0.02822888456285` vs `0.028228886425495148`)
   - **Ablation per-target `r2` / `rmse` (`evaluation_summary.json` `ablation_r2`/`ablation_rmse` vs `guesser_singlescale_*_metrics.json`):**
     - Depth 6: `vz` (`r2`), `height` (`r2`, `rmse`), `contact_FR` (`r2`, `rmse`), `contact_RL` (`r2`), `contact_RR` (`r2`), `slope` (`r2`, `rmse`), `motor_strength` (`r2`, `rmse`).
     - Depth 25: `vx` (`r2`, `rmse`), `vz` (`r2`, `rmse`), `slip_RR` (`r2`, `rmse`), `motor_strength` (`r2`).
     - Depth 50: `vx` (`r2`, `rmse`), `vz` (`r2`), `height` (`r2`, `rmse`), `contact_RR` (`r2`), `slip_FL` (`r2`, `rmse`), `slip_FR` (`r2`), `slip_RR` (`r2`, `rmse`), `grip` (`r2`, `rmse`), `payload` (`r2`), `slope` (`r2`, `rmse`), `motor_strength` (`r2`).

3. **`README.md` vs `evaluation_report.md` / `evaluation_summary.json`:**
   - **Push forces ($F_x, F_y$) $R^2$:** `README.md` gives `-0.001` for the pair, whereas `evaluation_report.md` main table gives `push_x: -0.000` and `push_y: -0.002` (from `-0.000296` and `-0.002015` in `evaluation_summary.json`; `-0.001` is their approximate mean `-0.001155`, not a range like the other grouped rows).
   - **Thinned layer duration:** `README.md` Section 3 states `"every 5th frame out to 50 / 500 ms"`, whereas at `50 Hz / 20 ms` (Section 1), 50 frames is `1000 ms` (`500 ms` is `25 frames`, matching `"Thinned (25f)"` in Section 2).
   - **File paths:** `README.md` Section 5 lists `docs/evaluation_report.md`, whereas the file is `evaluation_report.md` (and `evaluation_summary.json` records `/home/USER/Desktop/RL/stage2/evaluation_report.md`).

4. **`evaluation_report.md` Section 2 prose vs its own tables and `evaluation_summary.json`:**
   - Prose groups `vz` and all `contact_*` under `"6 frames (0.12 s)"`, but the tables and `best_history_layer` list `vz` as `50 frames` and `contact_FR` as `25 frames`.
   - Prose groups `slip_*`, `height`, and `slope` under `"25 frames (0.50 s)"`, but none of them list `25 frames` (`slip_*` are all `6 frames`; `height` and `slope` are `50 frames`).
   - Prose groups `grip`, `payload`, and `motor_strength` under `"50 frames (1.0 s)"`, but `grip` lists `25 frames` in the tables and `best_history_layer`.

---

### 3. Rows Where "Best layer" Does Not Name the Column with the Highest $R^2$

- **`vx`**:
  - Ablation $R^2$: `6 frames = 0.980` (`0.980439`), `25 frames = 0.982` (`0.981651`), **`50 frames = 0.985` (`0.985497`, highest)** (also lowest RMSE at `50 frames`: `0.1362`).
  - Reported Best layer: **`6 frames`** (`evaluation_report.md` main & ablation tables, `evaluation_summary.json` `best_history_layer`, and `README.md` `Raw recent (6f)`).
- **`grip`**:
  - Ablation $R^2$: `6 frames = 0.525` (`0.524719`), `25 frames = 0.557` (`0.556788`), **`50 frames = 0.565` (`0.564872`, highest)** (also lowest RMSE at `50 frames`: `0.1510`).
  - Reported Best layer: **`25 frames`** (`evaluation_report.md` main & ablation tables, `evaluation_summary.json` `best_history_layer`, and `README.md` `Thinned (25f)`).

*(All other 16 targets name the ablation column with the highest $R^2$.)*

---

### 4. Arithmetic Check: Is `"overall mean R2 0.5484"` the Plain Mean of the 18 Per-Target $R^2$ in `guesser_multiscale_50_metrics.json`?

**No.**

Sum of the 18 per-target `r2` values in `checkpoints/guesser_multiscale_50_metrics.json`:

$$\begin{aligned}
\sum_{k=1}^{18} R^2_k &= 0.8104129974470311 \quad (\text{vx}) \\
&\quad + 0.2616880653333553 \quad (\text{vy}) \\
&\quad + 0.5933735881401241 \quad (\text{vz}) \\
&\quad + 0.28536019893772113 \quad (\text{height}) \\
&\quad + 0.26328338090677683 \quad (\text{contact\_FL}) \\
&\quad + 0.2546842392235419 \quad (\text{contact\_FR}) \\
&\quad + 0.1435168564939695 \quad (\text{contact\_RL}) \\
&\quad + 0.18223084752799124 \quad (\text{contact\_RR}) \\
&\quad + 0.6235125239747423 \quad (\text{slip\_FL}) \\
&\quad + 0.6754921511835763 \quad (\text{slip\_FR}) \\
&\quad + 0.5302539394901369 \quad (\text{slip\_RL}) \\
&\quad + 0.5160234968040809 \quad (\text{slip\_RR}) \\
&\quad + 0.31499698807839405 \quad (\text{grip}) \\
&\quad + 0.01080986707126852 \quad (\text{payload}) \\
&\quad + 0.47773539199373594 \quad (\text{slope}) \\
&\quad + 0.2943302150426841 \quad (\text{motor\_strength}) \\
&\quad + 0.0023650390352973893 \quad (\text{push\_x}) \\
&\quad + 0.00019132615215688986 \quad (\text{push\_y}) \\
&= 1.95083484985823163 + 0.84371532415227947 + 2.34528211145253640 + 1.10042882737353688916 \\
&= 6.24026111283658438916
\end{aligned}$$

$$\text{Mean} = \frac{6.24026111283658438916}{18} = 0.3466811729353658$$

(Matches `"mean_r2": 0.3466811729353657` in `checkpoints/guesser_multiscale_50_metrics.json`, i.e., `0.3467`, not `0.5484`.)

Instead, `0.5484` is the plain mean of the 18 per-target `r2` values in **`checkpoints/guesser_multiscale_50_multiscale_metrics.json`** (and `evaluation_summary.json`):

$$\begin{aligned}
\sum_{k=1}^{18} R^2_k &= 2.87271039456120190 \quad (\text{vx..height}) \\
&\quad + 1.14601807380890676 \quad (\text{contact\_FL..RR}) \\
&\quad + 3.26435125084188020 \quad (\text{slip\_FL..RR}) \\
&\quad + 2.5890135172698535091 \quad (\text{grip..push\_y}) \\
&= 9.8720932364818423691
\end{aligned}$$

$$\text{Mean} = \frac{9.8720932364818423691}{18} = 0.5484496242489912 \approx 0.5484$$
