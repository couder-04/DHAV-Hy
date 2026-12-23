#!/usr/bin/env python3
"""Play (visualize) a trained Tloco locomotion policy.

Usage:
    python scripts/mjlab/play.py Tloco-Mjlab-Velocity-Rough-Rbv1 --checkpoint-file logs/rsl_rl/rbv1_velocity/.../model_5000.pt
    python scripts/mjlab/play.py Tloco-Mjlab-Velocity-Flat-Rbv1 --agent zero  # test with zero actions
    python scripts/mjlab/play.py Tloco-Mjlab-Velocity-Rough-Rbv1 --agent random --num-envs 4
"""

import mjlab.tasks  # noqa: F401
import tpkg.mjlab.tasks  # noqa: F401

from mjlab.scripts.play import main

if __name__ == "__main__":
    main()
