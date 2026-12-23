"""Command-switched policy: the existing hybrid (sub) for forward driving and the dash, a lateral/yaw net (lat) for
strafing and turning in place. Everything lives inside one TorchScript file and uses only the hybrid's deploy.yaml.

- lat is wrapped (LatWrap): it rebuilds its own 25-frame history from the hybrid's 6-frame input, feeds itself its
  own previous action and zero pose command, and compensates the damping difference
  (legs: a' = a - (kd_lat - kd_sub)/(kp*scale) * dq; wheels: v' = dq + (kd_lat/kd_sub)(v* - dq)).
- Both nets run every step. The hybrid sees its own action in last-action slots that lat touched, otherwise the
  unchanged input, so with no lateral command its output is identical to the plain hybrid.
- Switch: lat when (|vy|>0.15 and |vx|<2) or (|wz|>0.15 and |vx|<0.5); entry only when a conservative speed bound
  (commanded |vx|, decaying at 3 m/s^2) and wheel rim speed are below 1.5 m/s; 0.3 s hold; 0.2 s linear crossfade.
"""
import sys, os, shutil, torch, yaml
from torch import nn
DIMS=[3,3,3,16,16,16,3]          # cmd, gyro, gravity, qrel, dq, last action, pose cmd
class LatWrap(nn.Module):
    def __init__(self, inner, kd_lat, kd_sub, kp, scale, comp: bool, sg: float = 1.0):
        super().__init__()
        self.sg=sg
        self.inner=inner; self.comp=comp
        self.register_buffer("hist", torch.zeros(25,60)); self.register_buffer("primed", torch.zeros(1))
        self.register_buffer("last", torch.zeros(16))
        leg=torch.tensor([i%4!=3 for i in range(16)])
        self.register_buffer("leg", leg)
        g=torch.zeros(16); g[leg]=(kd_lat[leg]-kd_sub[leg])/(kp[leg]*scale[leg]); self.register_buffer("g",g)
        r=torch.ones(16); r[~leg]=kd_lat[~leg]/kd_sub[~leg]; self.register_buffer("r",r)
    @torch.jit.export
    def reset(self):
        self.hist.zero_(); self.primed.zero_(); self.last.zero_()
    def forward(self, obs):
        x=obs.reshape(-1)
        parts=[]; o=0
        for d in [3,3,3,16,16,16,3]:
            blk=x[o:o+6*d].reshape(6,d); parts.append(blk[5]); o+=6*d
        if self.sg!=1.0:
            t=torch.clamp((parts[0][0].abs()-0.2)/0.2,0.0,1.0)
            parts[0]=torch.cat([parts[0][:2], torch.clamp(parts[0][2:3]*(self.sg+(1.0-self.sg)*t),-1.5,1.5)])
        parts[5]=self.last                                      # inner net sees its own previous output
        f=torch.cat(parts)
        if self.primed[0]<0.5:
            self.hist.copy_(f.unsqueeze(0).expand(25,60)); self.primed.fill_(1.0)
        else:
            self.hist.copy_(torch.cat([self.hist[1:], f.unsqueeze(0)],0))
        flat=[]; o=0
        for d in [3,3,3,16,16,16,3]:
            flat.append(self.hist[:,o:o+d].reshape(-1)); o+=d
        a=self.inner(torch.cat(flat).unsqueeze(0)).reshape(-1)
        self.last.copy_(a)
        if self.comp:
            dq=parts[4]/0.05
            vt=torch.clamp(5.0*a,-36.0,36.0)
            a_leg=a-self.g*dq
            a_wh=(dq+self.r*(vt-dq))/5.0
            a=torch.where(self.leg,a_leg,a_wh)
        return a.unsqueeze(0)
class Combo(nn.Module):
    """Command-switched pair: `sub` = existing hybrid, `lat` = lateral/yaw net (kd-compensated).
    Both run every step and each sees only its own previous actions; the output crossfades on a switch."""
    def __init__(self, sub, lat, vy_max: float, wz_max: float, turn_vx: float = 0.5, enter_v: float = 1.5):
        super().__init__()
        self.turn_vx=turn_vx; self.enter_v=enter_v
        self.sub=sub; self.lat=lat; self.vy_max=vy_max; self.wz_max=wz_max
        self.register_buffer("sub_last", torch.zeros(6,16)); self.register_buffer("primed", torch.zeros(1))
        self.register_buffer("mode", torch.zeros(1)); self.register_buffer("hold", torch.zeros(1))
        self.register_buffer("w", torch.zeros(1)); self.register_buffer("foreign", torch.zeros(6)); self.register_buffer("v_est", torch.zeros(1))
    @torch.jit.export
    def reset(self):
        self.sub.reset(); self.lat.reset()
        self.sub_last.zero_(); self.foreign.zero_(); self.v_est.zero_(); self.primed.zero_(); self.mode.zero_(); self.hold.zero_(); self.w.zero_()
    def forward(self, obs):
        # last-action slots that held a (partly) lateral action are replaced by the hybrid's own output;
        # all other slots pass through untouched, so with no lateral use the hybrid sees exactly the original input
        x=obs.clone()
        la=x[0,9*6+32*6:9*6+48*6].reshape(6,16)
        m=(self.foreign>0).unsqueeze(1)
        x[0,9*6+32*6:9*6+48*6]=torch.where(m,self.sub_last,la).reshape(-1)
        a_sub=self.sub(x)
        self.sub_last.copy_(torch.cat([self.sub_last[1:], a_sub.reshape(1,16)],0))
        # lat gets the command clamped to the declared box (deploy.yaml twist_command), like the hybrid's guards
        xl=obs.clone()
        c=xl[0,0:18].reshape(6,3)
        c[:,1]=torch.clamp(c[:,1],-self.vy_max,self.vy_max); c[:,2]=torch.clamp(c[:,2],-self.wz_max,self.wz_max)
        xl[0,0:18]=c.reshape(-1)
        a_lat=self.lat(xl)
        vx=obs[0,15]; vy=obs[0,16]; wz=obs[0,17]            # newest command frame
        want=((vy.abs()>0.15) & (vx.abs()<2.0)) | ((wz.abs()>0.15) & (vx.abs()<self.turn_vx))
        # newest wheel joint velocities (dq block, term 4, newest frame; obs scale 0.05; rim radius ~0.086 m)
        dq=obs[0,9*6+16*6:9*6+32*6].reshape(6,16)[5]/0.05
        v_wheel=(dq[3::4].abs().mean())*0.086
        # conservative body-speed bound: jumps up with the commanded speed, decays at 3 m/s^2 (hybrid brakes ~5)
        self.v_est.copy_(torch.maximum(vx.abs().reshape(1), self.v_est-0.06))
        can_enter=bool(self.mode[0]>0.5) or (bool(v_wheel<self.enter_v) and bool(self.v_est[0]<self.enter_v))
        if bool(want) and can_enter:
            self.mode.fill_(1.0); self.hold.fill_(15.0)
        elif self.hold[0]>0:
            self.hold.sub_(1.0)
        else:
            self.mode.fill_(0.0)
        tgt=self.mode[0]
        step=torch.tensor(0.1)
        self.w.copy_(torch.clamp(self.w+torch.clamp(tgt-self.w,-step,step),0.0,1.0))
        self.foreign.copy_(torch.cat([self.foreign[1:], (self.w>0).float()]))
        return (1-self.w)*a_sub+self.w*a_lat
def neutralize(src: str, dst: str):
    """Drop *.debug_pkl (build-machine source paths) and rename every non-library TorchScript module package to a
    neutral name of the SAME length (pickle string lengths stay valid). Outputs are checked unchanged by the caller."""
    import zipfile, re
    keep={"torch","rsl_rl"}
    with zipfile.ZipFile(src) as zi:
        names=zi.namelist()
        pk=sorted({n.split("/code/__torch__/")[1].split("/")[0].removesuffix(".py") for n in names
                   if "/code/__torch__/" in n} - keep, key=len, reverse=True)
        ren={p:("netpkg%d" % i).ljust(len(p),"_") for i,p in enumerate(pk)}
        assert all(len(k)==len(v) and len(k)>=7 for k,v in ren.items())
        with zipfile.ZipFile(dst,"w",zipfile.ZIP_STORED) as zo:
            for it in zi.infolist():
                if it.filename.endswith(".debug_pkl"): continue
                data=zi.read(it.filename); fn=it.filename
                for k,v in ren.items():
                    data=re.sub(rb"(?<![A-Za-z0-9_])"+re.escape(k.encode())+rb"(?![A-Za-z0-9_])",v.encode(),data)
                    fn=fn.replace("/"+k+"/","/"+v+"/").replace("/"+k+".py","/"+v+".py")
                it2=zipfile.ZipInfo(fn,it.date_time); zo.writestr(it2,data)
if __name__=="__main__":
    import argparse
    ap=argparse.ArgumentParser(description="Build the command-switched file: hybrid + lateral/yaw net")
    ap.add_argument("--sub",required=True,help="folder with the hybrid final.pt + deploy.yaml + agent.yaml")
    ap.add_argument("--lat",required=True,help="folder with the lateral net final.pt + deploy.yaml")
    ap.add_argument("--out",required=True); ap.add_argument("--turn_vx",type=float,default=0.5); ap.add_argument("--enter_v",type=float,default=1.5); ap.add_argument("--spin_gain",type=float,default=1.0); a=ap.parse_args(); out,LAT,SUB=a.out,a.lat,a.sub
    dl,ds=[yaml.safe_load(open(p+"/deploy.yaml")) for p in (LAT,SUB)]
    T=lambda v:torch.tensor(v,dtype=torch.float32)
    sc=[]
    for k in ("FL","FR","RL","RR"): sc+=dl["actions"]["Pos_"+k]["scale"]+[5.0]
    lat=LatWrap(torch.jit.load(LAT+"/final.pt"),T(dl["damping"]),T(ds["damping"]),T(dl["stiffness"]).clamp(min=1),T(sc),True,a.spin_gain)
    tw=ds["twist_command"]
    m=torch.jit.script(Combo(torch.jit.load(SUB+"/final.pt"), lat, float(max(map(abs,tw["lin_vel_y"]))),
                             float(max(map(abs,tw["ang_vel_z"]))), a.turn_vx, a.enter_v))
    os.makedirs(out,exist_ok=True); m.save(out+"/raw.pt")
    neutralize(out+"/raw.pt", out+"/final.pt"); os.remove(out+"/raw.pt")
    a,b=torch.jit.load(out+"/final.pt"),m; torch.manual_seed(0)
    for _ in range(200):
        o=torch.randn(1,360)*0.3; assert (a(o)-b(o)).abs().max().item()==0.0, "neutralized file differs"
    shutil.copy(SUB+"/deploy.yaml",out); shutil.copy(SUB+"/agent.yaml",out)
    print("ok")
