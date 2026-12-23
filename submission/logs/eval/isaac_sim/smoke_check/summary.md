# Isaac Sim evaluation summary

One block per scenario, ideal physics and the policy's nominal noise/delay profile reported separately. Rolling resistance is shown in metres (MuJoCo convention, internal unit) and as the unitless coefficient (metres / 0.086 m).

## smoke_flat_10s

| profile | case | episodes | success | falls | peak vx | rmse vx | rmse vy | rmse wz | CoT |
|---|---|---|---|---|---|---|---|---|---|
| ideal | vx=1 | 1 | 100% | 0% | 1.12 | 0.10 | 0.00 | 0.00 | 0.047 |

Success = no fall (tilt > 60 deg or base lower than 0.15 m) before the scenario ends or the robot reaches the far end of the field. RMSE is over the time after the first second. CoT = positive mechanical work / (m g distance), an energy proxy, not a measured battery figure. Peak speed is body-frame vx.
