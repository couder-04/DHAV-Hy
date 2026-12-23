# Velocity-aware policy routing

Model: `dark/submission/final.pt`, `BT2_20_R6_CBF_WIN35_WTX`. Supervisor constants below are the values written in `dark/submission/deploy.yaml` under `policy_state.supervisor`. The blend and the speed sources are the ones compiled into that file by `dark/runners/build_neon_v5_sup.py`.

The commanded velocity names the locomotion regime the driver is asking for. The estimated forward velocity says whether the robot is already moving in a way that can support that regime. A mode change waits for both, and for the terrain, the body attitude, and the time already spent in the current mode.

\[
m_{k+1} = G(m_k,\, v^{\mathrm{cmd}}_k,\, \hat v_x,\, z_k,\, d_k)
\]

| Symbol | Meaning in this model |
|---|---|
| \(m_k\) | Current locomotion mode: ROLL, CLIMB, MID, or HIGH |
| \(v^{\mathrm{cmd}}_k\) | Commanded forward velocity, after the supervisor slew |
| \(\hat v_x\) | Estimated forward velocity, stored as `v_hat` |
| \(z_k\) | Terrain and stability: filtered slope, front-rear wheel height, ripple, tilt, payload sag |
| \(d_k\) | Mode dwell counter, `dwell`, in ticks of 20 ms |

The four modes are separate experts inside the same TorchScript file. ROLL covers low speed and reverse. CLIMB covers steps and steep slopes. MID is the gallop. HIGH is the sprint. HIGH is reached only through ROLL, then MID, then HIGH.

## Estimated speed

The supervisor keeps two speed estimates and uses one of them as \(\hat v_x\).

In ROLL and CLIMB, \(\hat v_x\) is wheel odometry of the two lowest wheels. For each wheel the forward speed is the wheel-radius term minus the fore-aft motion of the wheel centre caused by the thigh and calf rates:

\[
v_i = r\,\omega_i - \dot x_i, \qquad r = 0.086\,\mathrm{m}
\]

\[
\hat v_x = v_w = \tfrac12 (v_{i_0} + v_{i_1})
\]

where \(i_0\) and \(i_1\) are the two wheels lowest in the gravity direction. The rolling relation \(v_x \approx r\omega\) is the first term. The leg term \(\dot x_i\) is the correction for a wheel whose centre is itself moving relative to the body. Wheel angular velocity is taken from the observation after the deploy scale is undone.

In MID and HIGH, \(\hat v_x\) is the learned speed estimate after a 70 ms filter:

\[
\hat v_x = v_{h,f}, \qquad v_{h,f} \leftarrow v_{h,f} + 0.25\,(v_h - v_{h,f})
\]

The learned input is 480 values: the 360-value observation history, plus two averages of the newest 60-value frame, blended by 0.074 and 0.020 each tick. The network is \(480 \rightarrow 256 \rightarrow 128 \rightarrow 1\), with LayerNorm and SiLU, after the input is normalized. During a fade out of MID or HIGH, the gallop estimate stays in use until the fade finishes.

## Command, readiness, and hysteresis

An up-shift needs the command to stay above the entry speed, and the estimated speed to show that the robot has reached the speed of the next regime. A down-shift uses a lower threshold, so the mode does not chatter around one speed.

\[
v_{\mathrm{up}} > v_{\mathrm{down}}, \qquad \Delta v = v_{\mathrm{up}} - v_{\mathrm{down}} > 0
\]

| Change | Command condition | Estimated-speed condition | Separation |
|---|---|---|---|
| ROLL to MID | command at least \(v_{\mathrm{up,mid}} = 2.8\) m/s for 3 ticks | wheel odometry at least \(v_{\mathrm{mid,entry}} = 1.8\) m/s | command release toward ROLL uses \(v_{\mathrm{dn,mid}} = 2.3\) m/s, so \(\Delta v = 0.5\) m/s |
| MID to ROLL | — | filtered speed below \(v_{\mathrm{hand,roll}} = 1.6\) m/s | entry uses 1.8 m/s of wheel speed; return uses 1.6 m/s of filtered speed |
| MID to HIGH | command at least \(v_{\mathrm{up,high}} = 7.5\) m/s for 3 ticks | raw learned speed at least \(v_{h,\mathrm{up,high}} = 4.6\) m/s | leave HIGH when the command falls below \(v_{\mathrm{dn,high}} = 6.5\) m/s, so \(\Delta v = 1.0\) m/s |
| HIGH to MID | command below 6.5 m/s, or filtered speed below \(v_{h,\mathrm{exit,high}} = 4.0\) m/s | filtered speed below \(v_{h,\mathrm{hand,mid}} = 6.3\) m/s on the command-drop path | a leave caused by filtered speed below 4.0 m/s locks HIGH out for 150 ticks |

An up-shift also waits until `dwell` has reached `dwell_min` = 25 ticks, which is 0.5 s in the current mode. The dwell counter resets to zero when a fade starts.

Terrain and stability can refuse a shift even when the speeds agree. A gallop is permitted on wheels only while the filtered slope is below 0.14 rad on the flat or uphill, and below 0.10 rad downhill. Once already galloping, the permit is revoked above 0.30 rad. MID to HIGH also needs the smoothed attitude to have stayed quiet, and \(|g_x|\) and \(|g_y|\) at most 0.22. A detected heavy payload may stay in MID and may not enter HIGH (`permit_heavy_high` = 0). CLIMB is entered from ROLL only while wheel odometry is below 1.0 m/s and a step, a blocked wheel, or a sustained slope is present. A ripple trip removes the sprint permit for 45 ticks.

The command itself is slewed, so a step in the driver command does not become a step in \(v^{\mathrm{cmd}}\). The rate is 0.12 m/s per tick away from zero. Toward zero it is 0.05 m/s per tick in ROLL and CLIMB, and 0.12 m/s per tick in MID and HIGH. MID never commands more than 2 m/s below the measured speed.

## Blended action

Each expert produces a 16-value action: 12 leg position targets and 4 wheel velocity targets. The action sent onward is a weighted sum of the expert actions.

\[
a_t = w_R a_R + w_M a_M + w_H a_H + w_C a_C
\]

\[
\sum_{i \in \{R,M,H,C\}} w_i = 1, \qquad w_i \ge 0
\]

Outside a fade, the current mode has weight 1 and the other three weights are 0. During a fade, only the mode being left and the mode being entered are nonzero. The incoming expert is driven with the slewed command. The expert being left keeps the command it had when the fade started.

The fade progress is the tick count divided by the fade length, clipped to the unit interval:

\[
s = \mathrm{clip}\!\left(\frac{k}{N},\, 0,\, 1\right)
\]

\(k\) is the number of ticks since the fade started, and \(N\) is the fade length. The submitted blend is the cubic smoothstep, `blend_mode` = 0:

\[
\alpha(s) = 3s^2 - 2s^3
\]

The weight on the mode being left falls, and the weight on the mode being entered rises:

\[
w_{\mathrm{old}} = 1 - \alpha(s), \qquad w_{\mathrm{new}} = \alpha(s)
\]

\(\alpha(0) = 0\) and \(\alpha(1) = 1\). The derivative \(6s - 6s^2\) is zero at both ends, so the blend starts and finishes without a jump in the rate of change.

| Transition | Fade length \(N\) | Blended action |
|---|---|---|
| ROLL \(\rightarrow\) MID | `xf_roll_mid` = 10 ticks, 0.2 s | \((1-\alpha)\,a_R + \alpha\,a_M\) |
| MID \(\rightarrow\) HIGH | `xf_mid_high` = 40 ticks, 0.8 s | \((1-\alpha)\,a_M + \alpha\,a_H\) |
| ROLL \(\rightarrow\) CLIMB | `xf_climb` = 10 ticks, 0.2 s | \((1-\alpha)\,a_R + \alpha\,a_C\) |

The reverse fades use the same lengths: MID back to ROLL takes 10 ticks, HIGH back to MID takes 40 ticks, and CLIMB back to ROLL takes 10 ticks. On the reverse fade, \(\alpha\) still rises on the mode being entered, so the mode being left keeps weight \(1-\alpha\).

After the blend, the supervisor can still hold the wheels for parking and can correct the thigh targets with the wheel-pair barrier. Those steps act on the blended action. The runner then scales the 16 outputs into joint targets.
