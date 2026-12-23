"""Export trained ActorCritic checkpoints to deployable TorchScript policy."""

import argparse
from pathlib import Path
import yaml
import torch

import constants as C
from model import ActorCritic, DeployPolicy


def export(checkpoint_path: str | Path, output_dir: str | Path, wheel_clip: float = 38.0) -> None:
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    print(f"Loading checkpoint: {checkpoint_path}")
    ck = torch.load(checkpoint_path, map_location="cpu")
    ac = ActorCritic()
    ac.load_state_dict(ck["model"])
    ac.eval()

    # Script deploy policy with embedded bilateral symmetry and heading dead-reckoning
    pol = DeployPolicy(ac.cpu()).eval()
    scripted = torch.jit.script(pol)
    policy_out = output_dir / "policy.pt"
    scripted.save(str(policy_out))
    final_out = output_dir / "final.pt"
    scripted.save(str(final_out))
    print(f"Saved TorchScript policy to {policy_out} and {final_out}")

    # Build deployment manifest
    template_path = Path(__file__).parent / "deploy_template.yaml"
    with open(template_path) as f:
        deploy = yaml.safe_load(f)

    deploy["history_size"] = C.HISTORY_LEN
    deploy["history_length"] = C.HISTORY_LEN - 1  # past frames
    for k in ("Vel_FL", "Vel_FR", "Vel_RL", "Vel_RR"):
        jname = deploy["actions"][k]["joint_names"][0]
        deploy["actions"][k]["clip"][jname] = [-float(wheel_clip), float(wheel_clip)]

    deploy_out = output_dir / "deploy.yaml"
    with open(deploy_out, "w") as f:
        yaml.safe_dump(deploy, f, sort_keys=False)
    print(f"Saved deployment manifest to {deploy_out} with wheel clip [-{wheel_clip}, {wheel_clip}] rad/s")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Export trained checkpoint to deployable policy")
    parser.add_argument("--checkpoint", type=str, required=True, help="Path to model checkpoint (.pt)")
    parser.add_argument("--output-dir", type=str, default="release/v2_gate_pass", help="Directory to save policy.pt and deploy.yaml")
    parser.add_argument("--clip", type=float, default=38.0, help="Wheel velocity clip in rad/s")
    args = parser.parse_args()

    export(args.checkpoint, args.output_dir, wheel_clip=args.clip)
