#!/usr/bin/env python3
import runpy, sys
from pathlib import Path
root=Path(__file__).resolve().parents[1]; sys.path.insert(0,str(root))
import rma6.task_action  # noqa
sys.argv=[str(root/'scripts/mjlab/train.py'),*sys.argv[1:]]
runpy.run_path(str(root/'scripts/mjlab/train.py'),run_name='__main__')
