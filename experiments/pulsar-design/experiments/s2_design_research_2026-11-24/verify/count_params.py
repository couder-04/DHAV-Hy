import sys, math
sys.path.insert(0, "${PULSAR_LOCAL}/pulsar-design-wt/design/pipeline")
import torch, guesser as GS, nets
kinds = ["gauss"]*42 + ["bern"]*11
c = GS.Cfg(n_in=0, n_ch=60, kinds=kinds, slices={}, extra={})
for k in ["tcn", "mtgru", "lru", "tok"]:
    c.extra = {"arch": k}
    m = nets.build(c, 0)
    print(k, sum(p.numel() for p in m.parameters()))
# C gate range check
DT=0.02
for tau in (0.2, 2.0, 20.0):
    lam = math.exp(-DT/tau)**(2/8)
    for r in (0.0, 0.5, 1.0):
        a = lam**(8*r)
        print(f"tau={tau} r={r} a={a:.5f} tau_eff={(-DT/math.log(a)) if a<1 else float('inf'):.3f}s write={math.sqrt(1-a*a):.4f}")
# MTGRU slow z init
bz = math.log(99.0); print("z0", 1/(1+math.exp(-bz)))
# causality check of D and C on random input
torch.manual_seed(0)
for k in ["tcn","mtgru","lru","tok"]:
    c.extra={"arch":k}; m=nets.build(c,0).eval()
    x=torch.randn(1,80,60); y1=m(None,x)["mu"]; x2=x.clone(); x2[:,50:]+=5; y2=m(None,x2)["mu"]
    print(k, "causal max diff before t=50:", (y1[:,:50]-y2[:,:50]).abs().max().item())
