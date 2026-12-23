# Stair policy (climbing steps the fast policy cannot)

`final.pt`, `final_weights.pt`, `deploy.yaml`, `agent.yaml`: a blind stair-climbing specialist. In the combined submission
it only runs when the robot is blocked by a step, or going down stairs, at 1.2 m/s at most.

## How it works

- **Network.** Plain MLP actor (360 inputs, the standard 6-frame contract, 16 outputs), trained from scratch with PPO
  for 2300 iterations on 2048 simulated robots. During training the critic also saw a height scan and contacts; the
  deployed actor is blind.
- **Recipe**, adapted from an MIT-licensed open-source wheel-leg stair policy:
  - Terrain: mostly climbing stairs (risers 2-16 cm, treads 0.20 and 0.30 m), plus descending stairs, a random grid
    and rough ground, with a distance-based curriculum.
  - Rewards: lifting a leg when a wheel is pressed on a stair face, feet air time. Penalties for wheel stumbles into
    risers and for sideways drift on stairs. No wheel-air penalty.
  - Randomisation: friction 0.4-1.2, payload -1 to +10 kg. Speed commands 0.6-1.2 m/s.
  - A left-right mirror loss in the actor (from iteration 2000). This fixed a one-sided drift that walked the robot
    off the side of a 2 m wide staircase.
- **Gains in its own `deploy.yaml`**: kd 1.0 on the legs and 0.5 on the wheels, unlike the submission. Inside the combined
  file its outputs are corrected for the damping difference. The corrected version climbs 12 and 15 cm stairs as well as the
  original (see the main README).

## Measured alone (organisers' evaluator, 2 m wide stairs, 0.20 m treads, 12 s)

| Riser | Speeds | Payload | Falls |
|---|---|---|---|
| 8, 10, 12 cm | 0.3 / 0.5 / 0.8 / 1.0 m/s | 0 and 10 kg | 0 of 24 |
| 5 cm, 15 cm | 0.5 / 1.0 m/s | 0 kg | 1 of 2 each (fell at 1.0) |

Also no falls on flat and uneven ground. Top speed on flat is about 1.6 m/s. Known issue: it tucks the rear hips in while
rolling, narrowing the rear wheel track to about 0.2 m.
