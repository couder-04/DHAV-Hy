# Isaac Sim evaluation summary

One block per scenario, ideal physics and the policy's nominal noise/delay profile reported separately. Rolling resistance is shown in metres (MuJoCo convention, internal unit) and as the unitless coefficient (metres / 0.086 m).

## dash_100m

| profile | case | episodes | success | falls | peak vx | rmse vx | rmse vy | rmse wz | CoT |
|---|---|---|---|---|---|---|---|---|---|
| rpi4+nominal | default | 1 | 100% | 0% | 5.74 | 5.98 | 0.29 | 0.46 | 0.520 |

Success = no fall (tilt > 60 deg or base lower than 0.15 m) before the scenario ends or the robot reaches the far end of the field. RMSE is over the time after the first second. CoT = positive mechanical work / (m g distance), an energy proxy, not a measured battery figure. Peak speed is body-frame vx.
