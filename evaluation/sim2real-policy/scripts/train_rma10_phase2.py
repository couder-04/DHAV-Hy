#!/usr/bin/env python3
import runpy, sys
from pathlib import Path
root=Path(__file__).resolve().parents[1]; sys.path.insert(0,str(root))
import rma6.task_rma7, rma6.task_rma8, rma6.task_rma9, rma6.task_rma10  # noqa
sys.argv=[str(root/'scripts/train_rma2_phase2.py'),*sys.argv[1:]]
runpy.run_path(str(root/'scripts/train_rma2_phase2.py'),run_name='__main__')
