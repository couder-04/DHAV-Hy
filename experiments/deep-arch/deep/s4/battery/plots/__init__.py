"""Plot modules for the S4 wheel-cap battery."""

from deep.s4.battery.plots.wheel_cap_diagnostics import (
    SkateSharePlotOptions,
    TimeseriesPlotOptions,
    TorqueSlipPlotOptions,
    plot_skate_share_vs_speed,
    plot_torque_and_slip_vs_cap,
    plot_wheel_speed_timeseries,
)
from deep.s4.battery.plots.wheel_cap_speed import (
    SpeedLossPlotOptions,
    SpeedPlotOptions,
    plot_speed_loss_vs_ref45,
    plot_speed_vs_command_by_cap,
)
from deep.s4.battery.plots.wheel_cap_trends import (
    AnnealPlotOptions,
    CheckpointPoint,
    ComplianceHeatmapOptions,
    plot_cap_compliance_heatmap,
    plot_checkpoint_anneal_trends,
)

__all__ = [
    "AnnealPlotOptions",
    "CheckpointPoint",
    "ComplianceHeatmapOptions",
    "SkateSharePlotOptions",
    "SpeedLossPlotOptions",
    "SpeedPlotOptions",
    "TimeseriesPlotOptions",
    "TorqueSlipPlotOptions",
    "plot_cap_compliance_heatmap",
    "plot_checkpoint_anneal_trends",
    "plot_skate_share_vs_speed",
    "plot_speed_loss_vs_ref45",
    "plot_speed_vs_command_by_cap",
    "plot_torque_and_slip_vs_cap",
    "plot_wheel_speed_timeseries",
]
