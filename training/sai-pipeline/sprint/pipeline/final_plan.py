"""Training settings for the single-network recipe: the recovery plan, plus a lane-keeping driver in sprint episodes, distillation of the low-speed
network below 4.02 m/s, and no lane termination (the driver, or the human on the transmitter, keeps the lane)."""
from recovery_plan import config as _recovery_config


def config(checkpoint, stage):
    c = _recovery_config(checkpoint, stage)
    c.update(SPRINT_LANE_HALF_WIDTH=0.0,                 # a hard lane cut-off ended half the episodes and stopped learning
             FRICTION_RANGE=[0.45, 1.0],                 # grass 0.6 and marble 0.4 on the farm courses
             CRR_ZERO_PROB=0.8,                          # the suite has no rolling resistance: stops are practised at its speeds
             SPRINT_DRIVER_PROB=0.6, DRIVER_WANDER=1.5,  # turn commands at sprint speed, the way the farm driver sends them
             DISTILL_COEF=(1.0, 0.7, 0.5)[stage], DISTILL_V_MAX=4.02, DISTILL2_COEF=(1.0, 0.7, 0.5)[stage], DISTILL_FLOOR_FRAC=0.4,
             DISTILL_ACTUAL_MAX=4.5, DISTILL_ADV_THRESHOLD=0.25,   # copy the low gear only where the robot really is slow and RL has found nothing better
             WHEEL_BRAKE_LIMIT=0.2,                      # braking cannot ask for more than about 5.6 rad/s below the wheel speed: 5.7 m/s^2, under the 7.5 pitch-over limit
             PUSH_FORCE_Y=[0.0, 1.0])
    c["REWARD_WEIGHTS"].update(brake_pitch=-2.0, driver_track=6.0)
    c["_why"] = "single-network recipe: driver in sprint episodes, copy the low-speed network below 4.02 m/s, stops and turns, friction 0.45 to 1.0"
    return c
