"""Cluster entry `python -m deep.training.job.screen` (param/s2_screen.sbatch).

The screen lives in deep.jobs.screen.
"""

import sys

from deep.jobs.screen import cli

if __name__ == "__main__":
    sys.exit(cli())
