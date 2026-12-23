"""Parallel scan of gait overrides: export + hands-off 100 m (F, 0 kg only, reset on). usage: gscan.py <tag> 'name:k=v,k=v' ..."""
import sys, os, subprocess, json, concurrent.futures as cf
W = os.path.abspath(os.path.join(os.path.dirname(__file__), "../.."))
PY = os.environ["PY"]; tag = sys.argv[1]; cfgs = sys.argv[2:]
env = dict(os.environ, OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", CUDA_VISIBLE_DEVICES="", PYTHONPATH=f"{W}/teacher_src:{W}", RESET="1")
A = f"{W}/../experiments/T18_symmetry-yaw-stop/audit_16nov/eval_reset/probes_reset.py"
def one(c):
    name, kv = c.split(":", 1) if ":" in c else (c, "")
    D = f"{W}/runs/t19/gs/{tag}/{name}"; os.makedirs(D, exist_ok=True)
    args = [a for a in kv.split(",") if a]
    r = subprocess.run([PY, f"{W}/runs/t19/export_over.py", D + "/export", *args], env=env, capture_output=True, text=True)
    if r.returncode: return name, kv, "EXPORT FAIL " + r.stderr[-200:]
    subprocess.run([PY, A, "--policy", D + "/export/final.pt", "--tests", "F", "--seeds", "0", "--workers", "1", "--out", D + "/probes"],
                   env={**env, "PYTHONPATH": W}, capture_output=True, text=True)
    try:
        rows = [x for x in json.load(open(D + "/probes/rows.json")) if not x["payload"]]
        x = rows[0]; return name, kv, f"t100 {x.get('t_100')} vmean {x['vx_mean']:.2f} y100 {x['y_100']:.1f} fell {int(x['fell'])} pitch {x['peak_pitch_deg']:.0f}"
    except Exception as e: return name, kv, f"EVAL FAIL {e}"
with cf.ThreadPoolExecutor(8) as ex:
    for name, kv, res in ex.map(one, cfgs): print(f"{name:14s} {kv:40s} {res}", flush=True)
