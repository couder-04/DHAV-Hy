"""A small job with no dependencies: shows which GPU it got, then writes a file to keep."""
import json
import os
import subprocess
import time
from pathlib import Path

listed = subprocess.run(["nvidia-smi", "-L"], capture_output=True, text=True).stdout.strip()
print("job:", os.environ.get("XTERRA_JOB"), flush=True)
print("CUDA_VISIBLE_DEVICES:", os.environ.get("CUDA_VISIBLE_DEVICES"), flush=True)
print(listed, flush=True)
for i in range(3):
    print("step", i, flush=True)
    time.sleep(5)
Path(os.environ["XTERRA_OUT"], "check.json").write_text(json.dumps({"gpus": listed.splitlines()}))
print("done", flush=True)
