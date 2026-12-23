import numpy as np
dt=0.02; fs=50
print("== EMA bank")
for T in [0.1*2**i for i in range(7)]+[0.25,1,2.5,5]:
    a=np.exp(-dt/T); print(f"T={T:5.2f} a={a:.5f} Neff={(1+a)/(1-a):7.1f} stdfac={np.sqrt((1-a)/(1+a)):.3f} fc={1/(2*np.pi*T):.3f}Hz")
print("== OptionC var factor T=6.4")
a=np.exp(-dt/6.4)
for n in [1,10,50,100,300,600]:
    f=(1-a)/(1+a)*(1+a**n)/(1-a**n); print(n, f"var=sig2/{1/f:.1f}", f"x steady {f/((1-a)/(1+a)):.2f}")
print("== ESS T=5")
a=np.exp(-dt/5)
for n in [50,600]: print(n,(1+a)/(1-a)*(1-a**n)/(1+a**n))
print("== count feature saturation: min(n,50)/50 at n=50 ->",min(50,50)/50)
print("== retention", [round(np.exp(-t/T),4) for T in (2,5,20) for t in (6,12)])
print("== T* ", (0.2**2*dt/(4*0.1**2))**(1/3),(0.2**2*dt/(4*0.01**2))**(1/3))
# T* for binary target
lam=4; sig=0.4; r=np.sqrt(lam/dt); print("binary r",r,"T*",(sig**2*dt/(4*r**2))**(1/3))
# simulate binary r
rng=np.random.default_rng(0); y=np.zeros(200000); s=0
for i in range(len(y)):
    if rng.random()<lam*dt: s=1-s
    y[i]=s
print("sim r",np.sqrt(np.mean((np.diff(y)/dt)**2)))
print("== correlation of adjacent EMA (white noise)")
x=rng.standard_normal(400000)
from scipy.signal import lfilter
def ema(x,T):
    a=np.exp(-dt/T); return lfilter([1-a],[1,-a],x)
for T1,T2 in [(0.1,0.2),(3.2,6.4),(1,3),(0.25,1)]:
    e1,e2=ema(x,T1)[5000:],ema(x,T2)[5000:]
    print(T1,T2,np.corrcoef(e1,e2)[0,1], 2*np.sqrt(T1*T2)/(T1+T2))
print("== triangular [1,2,3,2,1]/9")
h=np.array([1,2,3,2,1])/9
f=np.linspace(0,25,2501); H=np.abs(np.exp(-2j*np.pi*np.outer(f,np.arange(5))/fs)@h)
db=20*np.log10(np.maximum(H,1e-12))
print("-3dB at",f[np.argmax(db<-3)])
for ff in [5,6,7,8,10,13,15,16.67,20]: print(ff,"Hz",round(db[int(ff*100)],1),"dB")
print("== 5-box")
h5=np.ones(5)/5; H5=np.abs(np.exp(-2j*np.pi*np.outer(f,np.arange(5))/fs)@h5); d5=20*np.log10(np.maximum(H5,1e-12))
print("-3dB",f[np.argmax(d5<-3)], [ (ff,round(d5[int(ff*100)],1)) for ff in (6,7,8,10,13,15)])
print("== alias at 10 Hz sampling", [(ff, abs(ff-10*round(ff/10))) for ff in (6,7,8,12,13)])
print("== Haar detail peak freq")
for s in range(6):
    L=2**s; hh=np.r_[np.ones(L),-np.ones(L)]/L
    Hh=np.abs(np.exp(-2j*np.pi*np.outer(f,np.arange(2*L))/fs)@hh); print(s,"peak",f[np.argmax(Hh)],"Hz; B said",1/(2*2**(s+1)*dt))
print("== Laguerre orthonormal a=0.9")
a=0.9; K=5; N=2000; imp=np.zeros(N); imp[0]=1
L=[lfilter([np.sqrt(1-a*a)],[1,-a],imp)]
for k in range(1,K): L.append(lfilter([-a,1],[1,-a],L[-1]))
L=np.array(L); print(np.round(L@L.T,4))
print("== Gamma mu=0.1 mean/std delay (ticks)")
mu=0.1; g=imp.copy(); j=np.arange(N)
for k in range(1,6):
    g=lfilter([0,mu],[1,-(1-mu)],g); m=(j*g).sum()/g.sum(); sd=np.sqrt(((j-m)**2*g).sum()/g.sum()); print(k,m,sd, m*dt, sd*dt)
print("pole T",-dt/np.log(0.9))
print("== LegS c0 bilinear vs mean")
xs=rng.standard_normal(600)+1; c=0; out=[]
for k in range(1,601):
    c=((2*k-1)*c+2*xs[k-1])/(2*k+1); out.append(c)
cm=np.cumsum(xs)/np.arange(1,601)
for k in (1,10,100,600): print(k,out[k-1],cm[k-1],out[k-1]/cm[k-1], 2*k/(2*k+1))
print("== power law mix c ~1/T", np.round((1/np.array([0.1*2**i for i in range(7)]))/sum(1/np.array([0.1*2**i for i in range(7)])),3))
print("power law weight 6s T0=0.2:",(1+6/0.2)**-1)
print("== distance fade L=1", [(v,round(np.exp(-v*dt/1),4), 1/v) for v in (0.5,2,3,6,8)])
print("== slip at 2s seen at 10s, T=6.4:",np.exp(-8/6.4))
print("== roll asin error th=20 ph=10:", np.degrees(np.arcsin(np.sin(np.radians(10))*np.cos(np.radians(20)))))
print("== learned a=sigmoid(theta): dlog tau/dtheta at T=", [ (T, (lambda a: (1-a)*a/(-np.log(a))/a*1)(np.exp(-dt/T))) for T in (0.1,1,6.4)])
