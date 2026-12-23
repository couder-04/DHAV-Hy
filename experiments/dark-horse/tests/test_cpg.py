"""Math checks for the CPG layer. Run: python tests/test_cpg.py"""
import math, os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import importlib.util
spec = importlib.util.spec_from_file_location("cpg", "xterra_loco/mjlab/gait/cpg.py")
cpg = importlib.util.module_from_spec(spec); sys.modules["cpg"] = cpg; spec.loader.exec_module(cpg)
import torch

def run(v, T=6.0, delta=0.08, w=10.0, seed=0):
    torch.manual_seed(seed)
    n = 256
    th = torch.rand(n, 4) * 2 * math.pi
    r, dr, vr = torch.zeros(n), torch.zeros(n), torch.full((n,), float(v))
    cmd = torch.full((n,), float(v))
    for _ in range(int(T / 0.02)):
        th, r, dr, vr, _l = cpg.advance(th, r, dr, vr, cmd, 0.02, delta, w, 2.5, 1.0, torch.zeros_like(vr), 0.0, 2.5)
    return th, r

def rel(th, i, j):
    d = (th[:, j] - th[:, i]) / (2 * math.pi)
    return (d + 0.5) % 1.0 - 0.5

th, r = run(2.0)      # trot
assert r.mean() > 0.99
lag = (th[:, 2] - th[:, 1]) / (2 * math.pi)
print("trot  FL-FR", rel(th,0,1).abs().mean().item(), "FL-RR", rel(th,0,3).mean().item(), "FR-RL", rel(th,1,2).mean().item())
assert abs(rel(th,0,1).abs().mean() - 0.5) < 0.01          # pairs in antiphase
assert abs(rel(th,0,3).mean() - cpg.schedule(torch.tensor([2.0]))[2].item()*0.32 - 0.08) < 0.01  # hind lags fore
assert abs(rel(th,1,2).mean() - 0.08) < 0.02

th, _ = run(5.0)      # gallop
print("gallop RR->RL", rel(th,3,2).mean().item(), "RR->FR", (rel(th,3,1).mean().item()), "RR->FL", rel(th,3,0).mean().item())
assert abs(rel(th,3,2).mean() - 0.1) < 0.02               # hind couplet 0.1
assert abs(abs(rel(th,3,1).mean()) - 0.5) < 0.02          # fore half a cycle later
assert abs(((th[:,0]-th[:,3])/(2*math.pi) % 1.0).mean() - 0.6) < 0.02

# Lyapunov rate: linear relaxation at 4w for trot, measured on a small kick.
n=1; th=torch.tensor([[0.,math.pi,math.pi,0.]])*1.0; r=dr=torch.zeros(1); vr=torch.full((1,),2.0); c=vr.clone()
b=cpg.phase_bias(cpg.schedule(vr)[2],0.0)*2*math.pi; th=b.clone(); th[0,1]+=0.1
d=[]
for k in range(10):
    th,r,dr,vr,_l=cpg.advance(th,r,dr,vr,c,0.02,0.0,10.0,2.5,1.0,torch.zeros_like(vr),0.0,2.5,0.0)
    b=cpg.phase_bias(cpg.schedule(vr)[2],0.0)*2*math.pi
    e=((th-th[:,:1])-(b-b[:,:1])); e=(e+math.pi)%(2*math.pi)-math.pi
    d.append(e[0,1].item())
print("relax", [round(x,5) for x in d[:4]], "fit rate", -math.log(abs(d[2]/d[1]))/0.02, "expect ~40")
assert 25 < -math.log(abs(d[2]/d[1]))/0.02 < 45

# FK/IK round trip, and default pose reproduces documented 0.355 m hub height.
t=torch.rand(2000)*1.6-0.1; c=-(torch.rand(2000)*1.7+0.95)
x,z=cpg.fk(t,c); t2,c2=cpg.ik(x,z)
assert (t-t2).abs().max()<1e-3 and (c-c2).abs().max()<1e-3
x,z=cpg.fk(torch.tensor(0.65),torch.tensor(-1.44)); print("default hub", x.item(), z.item())
assert abs(z.item()+0.355)<0.003
# Zero amplitude means zero feed-forward.
o=cpg.leg_offsets(torch.zeros(4,4),torch.zeros(4),torch.full((4,),2.0),0.06,0.01)
assert o.abs().max()<1e-5
# Stride continuity and joint speed feasibility across the full cycle.
for v in (2.0,3.0,4.0,4.75,5.0):
    f,beta,g,d,on=cpg.schedule(torch.tensor([v]))
    N=400; ph=torch.linspace(0,2*math.pi*0.9999,N).unsqueeze(1).repeat(1,4)
    o=cpg.leg_offsets(ph,torch.ones(N),torch.full((N,),v),0.06,0.01)
    dq=(o[1:]-o[:-1]).abs().max(dim=0).values.max(dim=0).values*(N-1)*f.item()
    vleg=2*d.item()*f.item()/beta.item()
    print(f"v={v}: f={f.item():.2f} beta={beta.item():.2f} g={g.item():.3f} d={d.item():.3f} v_leg={vleg:.2f} roll+leg={3.44+vleg:.2f} peak thigh/calf rad/s={dq[0]:.1f}/{dq[1]:.1f}")
    assert (dq[0]<19.0 and dq[1]<9.52) or v>4.75, "feed-forward exceeds no-load joint speed inside the feasible band"
# Series constraint: rim + executed leg sweep = v in the gait band, and no-slip touchdown.
for v in (1.0,2.0,3.0,4.0,4.5):
    vv=torch.tensor([v]); f,beta,g,d,on=cpg.schedule(vv)
    w=cpg.wheel_targets(torch.full((1,4),5.5),vv,0.5,3.0,1.0,torch.ones_like(vv))    # theta 5.5 rad: swing for these duties
    vleg=2*d*f/beta
    assert abs(w[0,0].item()*0.086+vleg.item()-v)<0.01, (v,w,vleg)
    print(f"v={v}: swing wheel {w[0,0].item():.1f} rad/s rim {w[0,0].item()*.086:.2f} + v_leg {vleg.item():.2f}")
# TorchScript compatibility
# Launch phase: latch on a big step from rest, wheels only, rear torque lead, then gait.
B=1
th=cpg.phase_bias(torch.zeros(B),0.14)*2*math.pi; r=torch.zeros(B); dr=torch.zeros(B); vr=torch.zeros(B); la=torch.zeros(B)
cmd=torch.full((B,),5.0)
hist=[]
for k in range(120):
    th,r,dr,vr,la=cpg.advance(th,r,dr,vr,cmd,0.02,0.14,10.0,2.5,1.0,la,7.0,2.5,0.0)
    hist.append((k*0.02+0.02,float(vr),float(la),float(r),float(cpg.launch_gate(la,vr,2.5))))
t25=next(h[0] for h in hist if h[1]>=2.5)
assert abs(t25-2.5/7.0)<0.03, t25                     # launch rate, not the gait rate
assert all(h[3]<1e-3 for h in hist if h[1]<2.5), "gait amplitude must stay zero through launch"
assert hist[-1][2]==0.0 and hist[-1][3]>0.95, "gait must take over after release"
ramp=[h for h in hist if h[1]>=3.0][:3]
assert ramp[1][1]-ramp[0][1]<0.06, "after release the reference ramps at the gait rate"
vv=torch.tensor([1.0]); gate=torch.zeros(1)
w=cpg.wheel_targets(torch.full((1,4),1.0),vv,0.5,3.0,1.0,gate,3.7,6.7)
assert torch.allclose(w[0,2:]-w[0,:2],torch.full((2,),6.0)), "rear lead must exceed front by (6.7-3.7)/kd"
assert torch.allclose(w[0,0],vv[0]/0.086+7.4), "front: rolling plus lead"
g=cpg.launch_gate(torch.zeros(1),vv,2.5)
assert float(g)==1.0, "no latch means free gait"
w0=cpg.wheel_targets(torch.full((1,4),1.0),vv,0.5,3.0,1.0,torch.ones(1),3.7,6.7,0.0)
assert float(w0.abs().max())==0.0, "wheel_law 0 and an open gate must add nothing"
# Small commands must not latch; dropping the command mid-launch must clear it.
la=torch.zeros(1); assert float(cpg.launch_update(la,torch.zeros(1),torch.tensor([1.0]),2.5))==0.0
la=torch.ones(1); assert float(cpg.launch_update(la,torch.tensor([1.0]),torch.tensor([0.2]),2.5))==0.0
# A command below the release speed must still hand over to the gait.
th=torch.zeros(1,4); r=torch.zeros(1); dr=torch.zeros(1); vr=torch.zeros(1); la=torch.zeros(1)
for k in range(60):
    th,r,dr,vr,la=cpg.advance(th,r,dr,vr,torch.tensor([2.0]),0.02,0.14,10.0,2.5,1.0,la,7.0,2.5,0.0)
assert float(la)==0.0 and float(r)>0.95, (float(la),float(r))
# Disabled launch reproduces the old ramp exactly.
vr=torch.zeros(1); la=torch.zeros(1); th=torch.zeros(1,4); r=torch.zeros(1); dr=torch.zeros(1)
th,r,dr,vr,la=cpg.advance(th,r,dr,vr,torch.tensor([5.0]),0.02,0.14,10.0,2.5,1.0,la,0.0,2.5,0.0)
assert abs(float(vr)-0.05)<1e-6 and float(la)==0.0
# Rotary: footfalls circle the body, FL then FR in the fore pair after the hinds, not before.
ro=cpg.phase_bias(torch.ones(1),0.14,1.0)[0]; tr=cpg.phase_bias(torch.ones(1),0.14,0.0)[0]
# In stride order from RR, transverse is RR RL FR FL and rotary is RR RL FL FR.
st=lambda b,i:float((b[i]-b[3])%1.0)
assert abs(st(tr,2)-0.1)<1e-6 and abs(st(tr,1)-0.5)<1e-6 and abs(st(tr,0)-0.6)<1e-6, tr
assert abs(st(ro,2)-0.1)<1e-6 and abs(st(ro,0)-0.5)<1e-6 and abs(st(ro,1)-0.6)<1e-6, ro
# Heading loop: proportional alone settles at bias/k; the integral takes the error to zero.
def run_yaw(k,ki,bias=0.1,n=3000):
    psi=torch.zeros(1); pi=torch.zeros(1); wz=torch.zeros(1)
    for _ in range(n):
        psi,pi,wz=cpg.yaw_hold(psi,pi,wz+bias,torch.zeros(1),torch.ones(1),0.02,k,ki)
    return float(psi),float(wz)
assert abs(run_yaw(1.0,0.0)[0]-0.1)<0.02
p_,w_=run_yaw(1.0,0.25); assert abs(p_)<1e-3 and abs(w_+0.1)<1e-3, (p_,w_)
# The integral stays inside the yaw limit against a bias the loop cannot cancel.
assert abs(run_yaw(1.0,0.25,bias=2.0)[1]+0.6)<1e-6
_,_,o=cpg.yaw_hold(torch.zeros(1),torch.zeros(1),torch.zeros(1),torch.tensor([0.4]),torch.ones(1),0.02,1.0,0.25); assert abs(float(o)-0.4)<1e-6
# Heading rate: Euler kinematics inverted from body rates and gravity, at large angles too.
torch.manual_seed(0)
f,t=(torch.rand(2000)-.5)*1.2,(torch.rand(2000)-.5)*1.2
fd,td,pd=(torch.randn(2000) for _ in range(3))
q=td*f.cos()+pd*t.cos()*f.sin(); r=-td*f.sin()+pd*t.cos()*f.cos()
gy,gz=-t.cos()*f.sin(),-t.cos()*f.cos()
assert (cpg.heading_rate(q,r,gy,gz)-pd).abs().max()<1e-5
torch.jit.script(cpg.heading_rate)
lo,hi=cpg.hip_limits(0.25,0.5,torch.device("cpu"))
assert lo.tolist()==[-0.25,-0.5,-0.25,-0.5] and hi.tolist()==[0.5,0.25,0.5,0.25]
torch.jit.script(cpg.yaw_hold); torch.jit.script(cpg.hip_limits)
torch.jit.script(cpg.advance); torch.jit.script(cpg.leg_offsets); torch.jit.script(cpg.gait_obs); torch.jit.script(cpg.wheel_targets); torch.jit.script(cpg.launch_gate)
print("ALL CPG CHECKS PASSED")
