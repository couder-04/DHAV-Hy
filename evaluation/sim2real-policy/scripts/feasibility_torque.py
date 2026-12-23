import numpy as np
l1,l2,r=0.25,0.220884,0.086
lo=np.array([-1.7169,-2.80]); hi=np.array([2.5758,-0.86])
tmax=np.array([40.,80.]); wnl=np.array([19.0315,9.51575]); K=0.8; wcap=36.0
def fk(q): return np.array([-l1*np.sin(q[0])-l2*np.sin(q.sum()), -l1*np.cos(q[0])-l2*np.cos(q.sum())])
def ik(x,z):
    c=(x*x+z*z-l1*l1-l2*l2)/(2*l1*l2)
    if abs(c)>1: return None
    q2=-np.arccos(c); q1=np.arctan2(-x,-z)-np.arctan2(l2*np.sin(q2),l1+l2*np.cos(q2))
    q=np.array([q1,q2]); return q if np.all(q>=lo) and np.all(q<=hi) else None
def jac(q):
    e=1e-6; J=np.zeros((2,2))
    for i in range(2):
        d=np.zeros(2);d[i]=e; J[:,i]=(fk(q+d)-fk(q-d))/(2*e)
    return J
def check(h,D,f,m,peak):
    v_hi=None
    return
def best(h,D,f,m,peak):
    # largest v such that stance sweep feasible: speed, torque. returns v or 0
    z=-(h-r); Fz=peak*m*9.81/(4*D)
    out=0
    for v in np.arange(3.1,9.0,0.1):
        S=D*(v-wcap*r)/f; vs=S*f/D  # foot sweep speed rel trunk
        ok=True
        xs=np.linspace(S/2,-S/2,25); qs=[ik(x,z) for x in xs]
        if any(q is None for q in qs): ok=False
        else:
            for i,q in enumerate(qs):
                J=jac(q); qd=np.linalg.solve(J,np.array([-vs,0.]))  # foot moves -x rel body
                if np.any(np.abs(qd)>K*wnl): ok=False;break
                tau=J.T@np.array([0.,Fz])
                # available torque at this speed (motoring side conservative)
                av=tmax*np.maximum(0,1-np.abs(qd)/wnl)
                if np.any(np.abs(tau)>K*av): ok=False;break
        if ok: out=v
        else: break
    return out
for m,lab in((22.9,'0kg'),(32.9,'10kg')):
  for peak in (1.0,1.57):
    res=[]
    for h in (0.36,0.40,0.44):
      for D in (0.3,0.35,0.45,0.55):
        for f in (2.5,3.5,4.5,5.5):
            res.append((best(h,D,f,m,peak),h,D,f))
    res.sort(reverse=True); print(lab,'peakfac',peak,'top3',[(round(a,1),h,D,f) for a,h,D,f in res[:3]])
