import argparse
import shutil
from pathlib import Path
import torch
from fast_aux.model import StudentPolicy, DeployPolicy, load_expanding


def export_student(
    ckpt_path: str | None,
    out_dir: str,
    hidden_dim: int = 256,
    feat_dim: int = 256,
    kd: float = 0.5,
    vmax: float = 8.0,
):
    out_p = Path(out_dir)
    out_p.mkdir(parents=True, exist_ok=True)

    sd = None
    integ_dim = 32
    if ckpt_path is not None and Path(ckpt_path).exists():
        state = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        sd = state["model"] if "model" in state else state
        integ_dim = int(sd["integ.f1.weight"].shape[0]) if "integ.f1.weight" in sd else 0
    model = StudentPolicy(hidden_dim=hidden_dim, feat_dim=feat_dim, integ_dim=integ_dim)
    if sd is not None:
        load_expanding(model, sd)

    deploy = model.build_deploy_policy()
    scripted = torch.jit.script(deploy)
    final_pt = out_p / "final.pt"
    with torch.no_grad():
        scripted.save(str(final_pt))

    tpl = Path(__file__).resolve().parent / "deploy_template.yaml"
    shutil.copy(tpl, out_p / "deploy.yaml")
    y = open(out_p / "deploy.yaml").read().replace("- 3.5\n", f"- {kd}\n")
    state_txt = ("# Policy state (declared as the export contract asks: \"no hidden state between calls unless your\n"
             "# deploy.yaml says so\"). The network keeps one GRU hidden state inside the TorchScript module and\n"
             "# carries it between calls. It needs no reset() call: it is trained to clear itself at the start of a run.\n"
             f"policy_state:\n  stateful: true\n  kind: recurrent\n  state_size: {int(deploy.hx.shape[1])}\n"
             "  reset_required: false\n")
    open(out_p / "deploy.yaml", "w").write(y + f"vx_max: {vmax}\n" + state_txt)
    return final_pt


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--ckpt", type=str, default=None)
    parser.add_argument("--out", type=str, default="runs/best")
    parser.add_argument("--hidden-dim", type=int, default=256)
    parser.add_argument("--feat-dim", type=int, default=256)
    parser.add_argument("--kd", type=float, default=0.5)
    parser.add_argument("--vmax", type=float, default=8.0)
    args = parser.parse_args()
    export_student(args.ckpt, args.out, args.hidden_dim, args.feat_dim, args.kd, args.vmax)
