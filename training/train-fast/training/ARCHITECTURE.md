# DHAV-Hy round 6 s-f12: architecture

Round 6 's-f12': CPG frequency x1.2 (duty about 0.25, 3.7 Hz: the flight-phase gait the leg model needs for 6 m/s). Warm from r8 k1000.

MLP 512-256-128 ELU actor and critic, 16 actions, inside the CPG feed-forward wrapper (network outputs a residual on the CPG leg trajectory). Same spaces as r8, warm start r8 k1000.

## Hyperparameters

16000 envs, up to 4000 iterations, 12 h limit; checkpoint every 100, MuJoCo judge every 100, xfarm judge every 300 (dash_standing, top_speed_fine, cmd_sweep_flat), full suite on the best. Stop-loss: mean reward negative for 100 iterations, or mean episode length under 375 steps. Hardware limits untouched.

## Papers

- none
