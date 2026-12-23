#!/usr/bin/env python3
import argparse, shutil, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import torch, torch.nn.functional as F
import rma6.task  # noqa
import rma6.task_action  # noqa
from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import RslRlVecEnvWrapper
from mjlab.tasks.registry import load_env_cfg
from xterra_loco.mjlab.rl.rma5_model import RMA5PrivilegedMLPModel
from rma6.adaptation import RMA6AdaptationModule

def build_actor(path, obs, device):
    ck = torch.load(path, map_location="cpu", weights_only=False)
    actor = RMA5PrivilegedMLPModel(
        obs, {"actor": ["actor"], "critic": ["critic"]}, "actor", 16,
        hidden_dims=(512, 256, 128), activation="elu",
        distribution_cfg={"class_name": "GaussianDistribution", "init_std": 1.0,
                          "std_type": "scalar", "std_range": (1e-6, 4.0)}).to(device)
    actor.load_state_dict(ck["actor_state_dict"], strict=True)
    actor.eval()
    for p in actor.parameters(): p.requires_grad_(False)
    return ck, actor

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--phase1", required=True)
    ap.add_argument("--task", default="xTerra-Mjlab-Velocity-RMA6-Action-Dhav1w")
    ap.add_argument("--num-envs", type=int, default=512)
    ap.add_argument("--steps-per-iter", type=int, default=48)
    ap.add_argument("--iters", type=int, default=1000)
    ap.add_argument("--batch-size", type=int, default=4096)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--out", default="submission_rma6_phase2")
    ap.add_argument("--save-interval", type=int, default=100)
    args=ap.parse_args()
    torch.manual_seed(42)
    out=Path(args.out); out.mkdir(parents=True, exist_ok=True)
    cfg=load_env_cfg(args.task); cfg.scene.num_envs=args.num_envs; cfg.seed=42
    env=RslRlVecEnvWrapper(ManagerBasedRlEnv(cfg=cfg, device=args.device), clip_actions=100.0)
    obs=env.get_observations()
    ck,actor=build_actor(args.phase1, obs, args.device)
    hist=actor.history_len; latent=actor.latent_dim; edim=actor.e_dim
    phi=RMA6AdaptationModule(hist, latent).to(args.device)
    opt=torch.optim.Adam(phi.parameters(), lr=args.lr)
    print(f"[rma6-phase2] history={hist} latent={latent} e_dim={edim} envs={args.num_envs}", flush=True)
    actor_sd={k:v.detach().cpu() for k,v in ck["actor_state_dict"].items()}
    def save(it):
        torch.save({"actor_state_dict":actor_sd,
                    "phi_state_dict":{k:v.detach().cpu() for k,v in phi.state_dict().items()},
                    "iter":int(it),"rma6":True,"history_size":int(hist),
                    "num_one_step_obs":76,"latent_dim":int(latent),"env_dim":int(edim)},
                   out/"final.pt")
        for n in ("deploy.yaml","agent.yaml","env.yaml"):
            p=Path(args.phase1).parent/n
            if p.exists(): shutil.copy2(p,out/n)
        print(f"[rma6-phase2] saved {out/'final.pt'} iter {it}", flush=True)
    for it in range(args.iters):
        H=[]; Z=[]
        for _ in range(args.steps_per_iter):
            with torch.no_grad():
                h=obs["actor"]; e=obs["env_params"]
                zt=actor.mu_forward(e); zh=phi(h)
                a=actor.policy_with_z(h,zh,stochastic_output=False).detach()
                H.append(h.detach()); Z.append(zt.detach())
            obs,*_=env.step(a)
        HH=torch.stack(H).reshape(-1,hist*76); ZZ=torch.stack(Z).reshape(-1,latent)
        perm=torch.randperm(HH.shape[0],device=args.device); total=0.; nb=0
        for _ in range(4):
            for st in range(0,HH.shape[0],args.batch_size):
                idx=perm[st:st+args.batch_size]
                loss=F.mse_loss(phi(HH[idx]),ZZ[idx]); opt.zero_grad(set_to_none=True)
                loss.backward(); torch.nn.utils.clip_grad_norm_(phi.parameters(),1.0); opt.step()
                total+=float(loss.item()); nb+=1
        if (it+1)%10==0 or it==0:
            print(f"[rma6-phase2] iter {it+1}/{args.iters} mse={total/max(nb,1):.6f}",flush=True)
        if (it+1)%args.save_interval==0: save(it+1)
    save(args.iters); env.close()

if __name__=="__main__": main()
