"""Check that both evaluators accept a longer history (note 3 section 5, check 3).

No simulation: for each frame count it saves a tiny random TorchScript network that takes
N x 60 inputs, writes a deploy.yaml with history_size N, loads both through the organisers'
sim2sim loader and through the environment suite's loader, and makes one call on zeros.
usage: python check_history_len.py <pulsar repo root> <scratch dir>"""
import sys, os, copy, yaml, torch
import numpy as np

root, out = sys.argv[1], sys.argv[2]
sys.path[:0] = [f"{root}/repos/himloco-train/scripts", f"{root}/repos/environments"]
import sim2sim_mujoco_dhav1w as drv
import envsuite

base = yaml.safe_load(open(f"{root}/design/policies/sia_1106/deploy.yaml"))
base.pop("history_length", None)

for n in (10, 25, 50):
    d = f"{out}/hist{n}"; os.makedirs(d, exist_ok=True)
    net = torch.jit.script(torch.nn.Sequential(torch.nn.Linear(60 * n, 64), torch.nn.ELU(), torch.nn.Linear(64, 16)))
    net.save(f"{d}/policy.pt")
    cfg = copy.deepcopy(base); cfg["history_size"] = n
    yaml.safe_dump(cfg, open(f"{d}/deploy.yaml", "w"), sort_keys=False)

    kind, actor, n1, hist = drv._build_torch_policy(f"{d}/policy.pt", deploy_cfg=cfg)
    y = actor(torch.zeros(1, n1 * hist)).detach().numpy().reshape(-1)
    print(f"{n:>3} frames | organisers' loader: {kind}, {n1} x {hist} = {n1 * hist} inputs, output {y.shape[0]}")

    pol = envsuite.load_policy(f"{d}/policy.pt", deploy=f"{d}/deploy.yaml")
    a = np.asarray(pol.act(np.zeros(pol.contract.num_obs, dtype=np.float32)))
    print(f"{'':>3}        | suite loader: history {pol.contract.history_size}, {pol.contract.num_obs} inputs, output {a.shape[0]}")
