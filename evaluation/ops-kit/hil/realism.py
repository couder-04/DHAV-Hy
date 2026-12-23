"""One switch for the whole eval-day realism stack, shared by body.py and s2r_hil.py.

`--realism off` (default) keeps the verified baseline: the Pi's real compute latency, the compulsory 20 ms from
command to motor (CAN write, the 200 Hz motor frame, the controller), the profile's sensor delays and noise -
everything the fairness pass established, and nothing more, so runs stay comparable with the bench's own numbers.

`--realism eval` additionally models the things the bench cannot know about, at values taken from imp.txt and from
ordinary hardware practice. None of it is measured on the real robot (teams get no remote access, imp.txt line 47),
so it is a deliberately pessimistic stand-in, not a calibration:

  surface        grass, the more likely of the two named surfaces (imp.txt line 16)
  settle_s       3 s of standing under the low-level PD first: the legs start at their real sag, and the policy's
                 own standstill calibration has time to latch (dark/sf28_full/SIM2REAL_ASSUMPTIONS.md 3.1)
  encoder_*      a per-joint homing offset, so the robot's idea of its own stance is a little off
  can_*          the 16 motors do not latch together, and a reply occasionally goes missing
  dq_from_*      joint velocity differenced from encoder counts and low-passed, not read from the simulator
  ahrs_*         attitude from a complementary filter fusing gyro and accelerometer (imp.txt line 37)
  *_vib          wheel impact shake into the IMU, scaled by speed
  rc_*           the pilot's 2.4 GHz link at up to 100 m: latency, 11-bit channels, dropout bursts
  load_sim       the 200 Hz motor/IMU/RC daemons sharing the Pi's cores and its single 1 MB L2 cache
  kp_derate      a joint on its end stop goes compliant, the organisers' own safety feature (hardware_limits.py)
  thermal_*      peak torque is not holdable; it decays toward the continuous rating (hardware_limits.py)

Any individual flag the caller passes explicitly wins over the preset.

On the actuation delay: the HIL round trip is this rig's transport, not the robot's command-to-torque path. On
hardware the command still has to wait for the motor controller's next cycle, and that wait is the dominant
sim2real fault - switching the delays off is worth +1.82 m/s on the bench, more than any other single factor
(dark/sf28_full/SIM2REAL_ASSUMPTIONS.md 4). The trained model of it splits in two:

  LAG_PROBS       0..3 whole policy steps (0-60 ms), mean 18 ms   -> `act_lag_ms`, which this rig cannot measure
  SUBLAG_PROBS    0..3 motor sub-steps (0-15 ms), mean 5 ms       -> already covered by bus_delay + the 200 Hz latch

Every preset and every world runs the same compulsory minimum: the command reaches the motor 20 ms after the Pi
sends it (physical_limits.COMMAND_TO_MOTOR_MS), so with CAN write 2 ms and the 2.5 ms motor-frame wait the controller
lag is at least 15.5 ms. `act_lag_ms` asks for more than that, never less. Both tables are copied from
dark/combined_v2/scripts/mk9/constants.py; the policy's own hardware descriptor normalises latency as
(latency_ms - 30) / 30, i.e. it expects 0-60 ms and centres on 30.
"""
from __future__ import annotations

import numpy as np

import envelope as _envelope
import hardware_limits
import organizer_parity
import physical_limits as _limits

# dark/combined_v2/scripts/mk9/constants.py: actuation delay in whole policy steps, and in extra motor sub-steps.
LAG_PROBS = (0.40, 0.35, 0.20, 0.05)
SUBLAG_PROBS = (0.40, 0.30, 0.20, 0.10)
POLICY_DT_MS = 20.0
MOTOR_DT_MS = 5.0
LAG_MEAN_MS = sum(i * p for i, p in enumerate(LAG_PROBS)) * POLICY_DT_MS          # 18.0
SUBLAG_MEAN_MS = sum(i * p for i, p in enumerate(SUBLAG_PROBS)) * MOTOR_DT_MS     # 5.0
LAG_MAX_MS = (len(LAG_PROBS) - 1) * POLICY_DT_MS + (len(SUBLAG_PROBS) - 1) * MOTOR_DT_MS   # 75.0, the trained ceiling

# The braking side of the leg curve was never measured: the copykit mirrors the P50 drive envelope (so braking
# capacity droops with speed), curves.yaml's org_p50 holds it flat at the plateau, and org_p50_brk60 at 60 % of it.
# `mirror` is the most pessimistic of the three and stays the default, so no run changes unless asked.
BRAKE_MODELS = ("mirror", "plateau", "brk60")

OFF = {
    "surface": "none",
    "settle_s": 0.0,
    "act_lag_ms": 0.0,
    "act_lag_mode": "fixed",
    "act_jitter_ms": 0.0,
    "brake_model": "mirror",
    "drive_model": "p50",
    "wheel_model": "official",
    "wheel_vnl": _envelope.WHEEL_NO_LOAD,   # rad/s, measured wheel no-load speed (33-35); absolute, not scaled
    "constants": "check",          # check deploy vs dhav1w; "dhav1w" forces the official endpoints into the report
    "crr": 0.0,
    "ramp_deg": 0.0,
    "kp_derate": False,
    "thermal_derate": False,
    "thermal_tau_s": hardware_limits.THERMAL_TAU_S,
    "encoder_zero_bias": 0.0,
    "can_skew_ms": 0.0,
    "can_drop_prob": 0.0,
    "dq_from_encoder": False,
    "dq_filter_hz": 40.0,
    "ahrs_kp": 0.0,
    "ahrs_ki": 0.0,
    "gyro_vib": 0.0,
    "accel_vib": 0.0,
    "imu_cutoff_hz": 0.0,
    "rc_link": False,
    "rc_latency_ms": 0.0,
    "rc_jitter_ms": 0.0,
    "rc_bits": 11,
    "rc_drop": 0.0,
    # on by default even in the baseline: the daemons do not change how the robot behaves, they only stop
    # compute_ms from being measured on an idle Pi the real robot never is
    "load_sim": "auto",
    "history_init": "auto",
}

EVAL = dict(OFF, **{
    "surface": "grass",               # brief: open ground / football field; imp.txt: grass or marble
    "settle_s": 3.0,                  # YawKit2 needs 2-3 s standstill, PayloadCap 1.5 s, before the robot launches
    "act_lag_ms": 0.0,                # the compulsory 20 ms command-to-motor minimum, as in every preset
    "act_jitter_ms": organizer_parity.ACT_JITTER_MS_NOMINAL,  # s2r.py nominal per-step delay wobble
    "crr": organizer_parity.CRR_EVAL, # mk9 evaluator rolling resistance on grass
    "kp_derate": True,                # the organisers' own joint-limit safety feature; their evaluator omits it
    "thermal_derate": True,           # "an actuator cannot hold peak torque for long"
    "encoder_zero_bias": 0.012,       # rad, per joint, fixed at power-up
    "can_skew_ms": 2.5,               # of a 5 ms frame, per bus group
    "can_drop_prob": 0.0005,          # per joint per frame
    "dq_from_encoder": True,
    "dq_filter_hz": 40.0,
    "ahrs_kp": 0.5,                   # gyro-dominant complementary filter
    "ahrs_ki": 0.05,
    "gyro_vib": 0.20,                 # rad/s at full speed
    "accel_vib": 1.50,                # m/s^2 at full speed
    "imu_cutoff_hz": 50.0,
    "rc_link": True,
    "rc_latency_ms": 18.0,
    "rc_jitter_ms": 6.0,
    "rc_drop": 0.004,                 # per frame at the start line, rising with distance downrange
})

PRESETS = {"off": OFF, "eval": EVAL}
HW_KEYS = ("encoder_zero_bias", "can_skew_ms", "can_drop_prob", "dq_from_encoder", "dq_filter_hz",
           "ahrs_kp", "ahrs_ki", "gyro_vib", "accel_vib")


def sample_pipeline_ms(seed: int, episode: int = 0) -> float:
    """One draw of the controller pipeline lag from the distribution the policy was trained on (LAG_PROBS)."""
    rng = np.random.default_rng([int(seed), int(episode), 907])
    return float(rng.choice(len(LAG_PROBS), p=LAG_PROBS) * POLICY_DT_MS)


def pipeline_ms(args, seed: int = 0, episode: int = 0) -> float:
    """The lag this run should actually use: the flag in `fixed` mode, a fresh draw in `sampled` mode, raised to
    the compulsory command-to-motor minimum for this run's CAN write (or fixed delay)."""
    mode = getattr(args, "act_lag_mode", "fixed") or "fixed"
    if mode == "sampled":
        asked = sample_pipeline_ms(seed, episode)
    elif mode == "fixed":
        asked = float(getattr(args, "act_lag_ms", 0.0) or 0.0)
    else:
        raise ValueError(f"act_lag_mode must be fixed or sampled; got {mode!r}")
    bus = getattr(args, "bus_delay_ms", None)
    fixed = getattr(args, "fixed_delay_ms", 0.0) if getattr(args, "delay_from", "pi") == "fixed" else 0.0
    return _limits.controller_lag_ms(asked, 2.0 if bus is None else bus, fixed or 0.0)


def resolve(args, preset: str | None = None) -> dict:
    """Fill every realism flag this program declares and the caller left unset (None) from the chosen preset.
    Flags the program does not declare are ignored, so each side picks up only what it can act on."""
    name = preset if preset is not None else getattr(args, "realism", "off")
    if name not in PRESETS:
        raise ValueError(f"realism preset must be one of {tuple(PRESETS)}; got {name!r}")
    P = PRESETS[name]
    applied = {"realism": name}
    for k, v in P.items():
        if not hasattr(args, k):
            continue
        if getattr(args, k) is None:
            setattr(args, k, v)
        applied[k] = getattr(args, k)
    return applied


def add_preset_argument(ap) -> None:
    ap.add_argument("--realism", choices=tuple(PRESETS), default="off",
                    help="off (default: the verified baseline) | eval (also model the eval-day hardware stack)")


def add_onboard_arguments(ap) -> None:
    """The realism flags that act on the Pi side (onboard.py)."""
    add_preset_argument(ap)
    ap.add_argument("--load-sim", choices=("auto", "hw", "off"), default=None,
                    help="run the robot's other 200 Hz onboard daemons next to the policy, so compute_ms includes "
                         "the L2 cache contention they cause (auto: on when running on the Pi itself)")
    ap.add_argument("--load-sim-kb", type=int, default=256, help="working set per onboard daemon (KiB of 1 MB L2)")
    ap.add_argument("--history-init", choices=("auto", "zeros", "current"), default=None,
                    help="how the observation history starts (imp.txt lines 6-7; auto follows deploy.yaml)")


def add_arguments(ap) -> None:
    """The realism flags that act on the world side (body.py, s2r_hil.py), all defaulting to None so `resolve`
    can tell "the caller left this alone" from "the caller asked for exactly the preset value"."""
    add_preset_argument(ap)
    ap.add_argument("--surface", default=None, help="eval-day ground: none | marble | wet_marble | grass | damp_grass")
    ap.add_argument("--imu-cutoff-hz", type=float, default=None,
                    help="1st-order IMU low-pass cutoff (Hz) at the 200 Hz sensor rate (0 = off)")
    ap.add_argument("--settle-s", type=float, default=None,
                    help="hold the repo stance under the low-level PD for this long before t = 0 (gravity sag, and "
                         "the standstill the policy's own gyro-bias / tilt calibration needs)")
    ap.add_argument("--act-lag-ms", type=float, default=None,
                    help=f"controller pipeline delay added on top of the measured round trip, ms: the wait for the "
                         f"motor controller's next cycle, which this rig cannot observe (trained range 0-{LAG_MAX_MS:g}, "
                         f"mean {LAG_MEAN_MS:g}). Raised so a command never reaches the motor sooner than "
                         f"{_limits.COMMAND_TO_MOTOR_MS:g} ms after it is sent")
    ap.add_argument("--act-lag-mode", choices=("fixed", "sampled"), default=None,
                    help="fixed: use --act-lag-ms; sampled: draw it per episode from the trained LAG_PROBS")
    ap.add_argument("--brake-model", choices=BRAKE_MODELS, default=None,
                    help="leg braking envelope, which was never measured: mirror (default, the P50 drive curve "
                         "mirrored, so braking droops with speed) | plateau (flat at the plateau) | brk60 (flat at 60 %%)")
    ap.add_argument("--drive-model", choices=_envelope.DRIVE_MODELS, default=None,
                    help="leg drive law: p50 (measured, default) | official (dhav1w_constants DC) | "
                         "derated (official x 0.60 torque / 0.85 speed)")
    ap.add_argument("--wheel-model", choices=_envelope.WHEEL_MODELS, default=None,
                    help="wheel envelope: official (measured motor: 14 Nm stall, --wheel-vnl no-load, default) | "
                         "derated (0.60 x stall, 0.85 x no-load) | legacy (deploy.yaml's 45 rad/s placeholder; "
                         "not the robot, never a readiness verdict)")
    ap.add_argument("--wheel-vnl", type=float, default=None,
                    help=f"wheel no-load speed, rad/s, absolute (measured {_envelope.WHEEL_NO_LOAD_RANGE[0]:g}-"
                         f"{_envelope.WHEEL_NO_LOAD_RANGE[1]:g}, default {_envelope.WHEEL_NO_LOAD:g}); not scaled by "
                         "voltage or motor strength")
    ap.add_argument("--constants", choices=("check", "dhav1w", "deploy"), default=None,
                    help="check deploy.yaml against dhav1w_constants (default) | report-only modes")
    ap.add_argument("--crr", type=float, default=None,
                    help=f"the run's TOTAL wheel rolling-resistance coefficient (evaluator default "
                         f"{organizer_parity.CRR_EVAL}; 0 = off). The wheels already carry MuJoCo rolling friction "
                         f"0.01 = {organizer_parity.CRR_EVAL} at r {organizer_parity.WHEEL_RADIUS}, so this tops "
                         f"that up and never stacks on it")
    ap.add_argument("--act-jitter-ms", type=float, default=None,
                    help="per-policy-step wobble on the actuation delay (±ms); s2r nominal is 2.0")
    ap.add_argument("--ramp-deg", type=float, default=None,
                    help="tilt gravity to emulate standing on a slope of this many degrees (25 = organiser fail mode)")
    ap.add_argument("--kp-derate", dest="kp_derate", action="store_true", default=None,
                    help="a joint pushed outside the soft limits goes compliant (kp falls to "
                         f"{hardware_limits.KP_FLOOR:g} at the hard stop): the organisers' own hardware safety "
                         "feature, which they confirm their evaluator does not simulate")
    ap.add_argument("--thermal-derate", dest="thermal_derate", action="store_true", default=None,
                    help="peak torque is not holdable: it decays toward the "
                         f"{hardware_limits.CONT_FRAC * 100:.0f} %% continuous rating under sustained overload")
    ap.add_argument("--thermal-tau-s", type=float, default=None,
                    help="seconds of hard overload before the torque-duration derate is fully in (ASSUMED: nobody "
                         "publishes a thermal time constant for these actuators)")
    ap.add_argument("--encoder-zero-bias", type=float, default=None, help="per-joint homing offset at power-up (rad)")
    ap.add_argument("--can-skew-ms", type=float, default=None, help="per-bus-group motor sampling skew (ms)")
    ap.add_argument("--can-drop-prob", type=float, default=None, help="per-joint chance a motor reply goes missing")
    ap.add_argument("--dq-from-encoder", dest="dq_from_encoder", action="store_true", default=None,
                    help="difference joint velocity from encoder counts instead of reading it from the simulator")
    ap.add_argument("--dq-filter-hz", type=float, default=None, help="low-pass on the differenced joint velocity (Hz)")
    ap.add_argument("--ahrs-kp", type=float, default=None,
                    help="complementary-filter gain fusing the accelerometer into attitude (0 = ground-truth quat)")
    ap.add_argument("--ahrs-ki", type=float, default=None, help="complementary-filter gyro-bias integral gain")
    ap.add_argument("--gyro-vib", type=float, default=None, help="impact vibration into the gyro at full speed (rad/s)")
    ap.add_argument("--accel-vib", type=float, default=None,
                    help="impact vibration into the accelerometer at full speed (m/s^2)")
    ap.add_argument("--rc-link", dest="rc_link", action="store_true", default=None,
                    help="send the command through the pilot's 2.4 GHz link instead of straight to the robot")
    ap.add_argument("--rc-latency-ms", type=float, default=None, help="RC frame + RF latency (ms)")
    ap.add_argument("--rc-jitter-ms", type=float, default=None, help="RC latency jitter (ms)")
    ap.add_argument("--rc-bits", type=int, default=None, help="RC channel resolution in bits (11 on common gear)")
    ap.add_argument("--rc-drop", type=float, default=None, help="per-frame RC loss chance at the start line")
