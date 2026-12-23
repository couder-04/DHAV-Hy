"""Cluster entry `python -m deep.training.job.run` (param/s2_node.sbatch).

The job lives in deep.jobs.run.
"""

import sys

from deep.jobs.run import main

if __name__ == "__main__":
    sys.exit(main())
