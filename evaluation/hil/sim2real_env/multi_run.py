"""multi_run.py OUTDIR POLICY PROFILE 'track:seed:cmd:secs[:extra[:tag]]' ... : up to 3 parallel headless runs of
run_world.sh, logs OUTDIR/<tag>.npz. In cmd use '/' for ':' and '|' for ';'."""
import os, subprocess, sys
from concurrent.futures import ThreadPoolExecutor
out, pol, prof, jobs = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4:]
B = os.path.dirname(os.path.abspath(__file__))
def run(j):
    f = j.split(":"); tr, sd, cmd, secs = f[0], f[1], f[2], f[3]; extra = f[4].split() if len(f) > 4 and f[4] else []
    tag = f[5] if len(f) > 5 else f"{tr}_{sd}"
    a = [f"{B}/run_world.sh", "--policy", pol, "--vx-max", "11", "--track", tr, "--test-s", secs, "--test-cmd", cmd.replace("/", ":").replace("|", ";"),
         "--test-steer", "--test-log", f"{out}/{tag}.npz", "--test-vx", "0", "--test-jitter", sd, "--s2r", prof, "--s2r-seed", sd] + extra
    r = subprocess.run(a, capture_output=True, text=True)
    return tag, (r.stdout.strip().splitlines() or [r.stderr[-300:]])[-1][:160]
with ThreadPoolExecutor(3) as ex:
    for tag, line in ex.map(run, jobs): print(tag, "|", line)
