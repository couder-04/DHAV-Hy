#!/usr/bin/env python3
"""export_submission.py IN_DIR OUT_DIR [--agent agent.yaml]

Turns a built policy folder (final.pt + deploy.yaml) into the submission files:
  final.pt          same TorchScript archive without *.debug_pkl entries (they hold build-machine source paths)
  final_weights.pt  the module's full state_dict (torch.save), which reloads into final.pt bit-identically
  deploy.yaml       copied
  agent.yaml        copied from --agent (the runner config of the mid net's last training run)
"""
import argparse, os, shutil, zipfile
import torch


def strip_debug(src, dst):
    with zipfile.ZipFile(src) as zi, zipfile.ZipFile(dst, "w", zipfile.ZIP_STORED) as zo:
        for it in zi.infolist():
            if not it.filename.endswith(".debug_pkl"):
                zo.writestr(it, zi.read(it.filename))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("inp"); ap.add_argument("out"); ap.add_argument("--agent", default=None)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    pt = os.path.join(a.out, "final.pt")
    strip_debug(os.path.join(a.inp, "final.pt"), pt)
    m = torch.jit.load(pt, map_location="cpu").eval()
    sd = m.state_dict()
    torch.save(sd, os.path.join(a.out, "final_weights.pt"))
    shutil.copyfile(os.path.join(a.inp, "deploy.yaml"), os.path.join(a.out, "deploy.yaml"))
    if a.agent:
        shutil.copyfile(a.agent, os.path.join(a.out, "agent.yaml"))
    # reload parity: weights file loaded back into the archive must give identical outputs
    m2 = torch.jit.load(pt, map_location="cpu").eval()
    m2.load_state_dict(torch.load(os.path.join(a.out, "final_weights.pt"), map_location="cpu"))
    torch.manual_seed(0); m.reset(); m2.reset(); md = 0.0
    with torch.no_grad():
        for s in range(200):
            o = torch.randn(1, 360) * 0.2
            o[0, 15] = 0.5 + 0.02 * s
            md = max(md, float((m(o) - m2(o)).abs().max()))
    print(f"[ok] {a.out}: {len(sd)} tensors, weights reload parity {md:.2e}")


if __name__ == "__main__":
    main()
