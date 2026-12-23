#!/usr/bin/env python3
import sys
from pathlib import Path
root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(root))
import rma6.task_rma7  # noqa: F401
from mjlab.scripts.play import main
if __name__ == "__main__":
    main()
