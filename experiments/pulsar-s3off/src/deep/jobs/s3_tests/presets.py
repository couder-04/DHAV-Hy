"""Named S3 run presets: one flag sets a whole agreed job (D109 answers Q12, Q19-Q21).

``job_c_2026_11_30`` is job C: official gains and the evaluator's own
actuator law (``sim``, which the collector builds with ``--actuator-model
auto``), every speed test also at 9, 10 and 11 m/s, T2 also at 2 m/s, the
organisers' extra scenarios (standstill and reverse -1 m/s on 15 and 25 deg,
10 kg payload with CoM offset (+5, +5, +10) cm at 4-9 and 11 m/s), and self
contact at physics rate over the whole run. ``job_c_2026_11_30_p1_measured``
repeats its P1 lines with the measured_mirrored law (Q19), in its own run
directory. Both run every cell (no first-fail stop, job C brief 30 Nov) and
record per-phase smoothness (job A, D80-D82).

``job_b_2026_11_30`` is job B (brief_s3_latest_policy.md): the v6 settings
(each policy's own deploy.yaml gains, the v6 actuator law) for c787840 alone
(manifest ``deep/s3/policies_c787840.json``), every speed line also at 9-11 m/s
(Q21) and T2 at 2 m/s, every cell run, without job C's organiser scenarios.
"""

from dataclasses import replace

from deep.s3.harness.grid import ExtraScenarios, GridSpeeds
from deep.s3.harness.run_options import EpisodeRecordingOptions, HarnessOptions

TOP_BAND_M_S = (9, 10, 11)  # D109 Q13 / Q21: the 9+ band is 9-11 m/s commanded.

JOB_C_SPEEDS = GridSpeeds(
    shared_m_s=(2, 4, 6, 8, *TOP_BAND_M_S),
    brake_m_s=(2, 4, 6, 8, *TOP_BAND_M_S),  # Q21: T2 also at 2 m/s.
    grip_drop_m_s=(4, 6, 8, *TOP_BAND_M_S),
    delay_gain_m_s=(4, 7, *TOP_BAND_M_S),  # T5
    speed_up_start_m_s=(0, 2),  # T8c starts as v6; the 9-11 targets come from scenarios.
    rollover_m_s=(3, 5, *TOP_BAND_M_S),  # T8d
    scenarios=ExtraScenarios(
        standstill_slopes_deg=(15, 25),  # Q12
        reverse_slopes_deg=(15, 25),  # Q12, reverse to -1 m/s
        reverse_target_m_s=-1.0,
        payload_speeds_m_s=(4, 5, 6, 7, 8, 9, 11),  # Q12: 4-9 m/s and 11 m/s
        payload_kg=10.0,
        payload_offset_m=(0.05, 0.05, 0.10),
        speed_up_targets_m_s=TOP_BAND_M_S,
    ),
)

JOB_RECORDING = EpisodeRecordingOptions(
    is_self_contact_recorded=True,
    is_smoothness_recorded=True,  # per-phase smoothness for job A / D80-D82
    is_self_contact_physics_rate=True,  # Q20
)

JOB_C = HarnessOptions(
    gains="official",
    actuator_model="sim",
    is_all_cells=True,  # job C brief: run every cell, no first-fail stop
    speeds=JOB_C_SPEEDS,
    recording=JOB_RECORDING,
)

JOB_B = HarnessOptions(
    is_all_cells=True,  # job B brief: every speed cell, no first-fail stop
    speeds=replace(JOB_C_SPEEDS, scenarios=ExtraScenarios()),
    recording=JOB_RECORDING,
)

PRESETS = {
    "job_c_2026_11_30": JOB_C,
    "job_c_2026_11_30_p1_measured": replace(JOB_C, actuator_model="measured_mirrored"),
    "job_b_2026_11_30": JOB_B,
}
# Highest priority a preset runs; None leaves --last-priority as given.
PRESET_LAST_PRIORITY = {
    "job_c_2026_11_30": None,
    "job_c_2026_11_30_p1_measured": 1,
    "job_b_2026_11_30": None,
}
