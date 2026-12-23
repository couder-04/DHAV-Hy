"""Export BTs3 with gait-generator overrides (private tool; live tree untouched).
usage: export_over.py <out_dir> key=val [key=val ...]   (keys = GaitPolicy kwargs; base = the run's params + yaw_k 1.0, yaw_i 0.25)"""
import sys, importlib.util, shutil, yaml, torch
from pathlib import Path
W = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(W / "teacher_src"))
sp = importlib.util.spec_from_file_location("export_gait", W / "teacher_src/scripts/export_gait.py")
eg = importlib.util.module_from_spec(sp); sys.modules["export_gait"] = eg; sp.loader.exec_module(eg)
ck = W / "runs/t18/ck/t18_BTs3/model_499.pt"
out = Path(sys.argv[1]); out.mkdir(parents=True, exist_ok=True)
ov = {k: float(v) for k, v in (a.split("=") for a in sys.argv[2:])}
run_dir = ck.parent
ckpt = torch.load(ck, map_location="cpu", weights_only=False)
actor, _ = eg.ef.build_stock_actor(ckpt, eg.ef._activation(run_dir)); actor.eval()
d = yaml.safe_load(open(run_dir / "params" / "deploy.yaml"))
g = eg.gait_params(run_dir); g.update(yaw_k=1.0, yaw_i=0.25); g.update(ov)
model = eg.GaitPolicy(actor, int(d["history_size"]), **g).eval()
torch.jit.script(model).save(str(out / "final.pt"))
dep = yaml.safe_load(open(W / "runs/t19/H0_export/deploy.yaml")); dep["gait"] = g
yaml.safe_dump(dep, open(out / "deploy.yaml", "w"), sort_keys=False)
shutil.copy(W / "runs/t19/H0_export/agent.yaml", out / "agent.yaml")
