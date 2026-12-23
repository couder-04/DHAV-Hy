import sys, torch, numpy as np
a=torch.jit.load(sys.argv[1]); b=torch.jit.load(sys.argv[2])
torch.manual_seed(0); n=int(sys.argv[3]) if len(sys.argv)>3 else 360
mx=0
for ep in range(5):
    a.reset() if hasattr(a,"reset") else None; b.reset() if hasattr(b,"reset") else None
    for t in range(400):
        o=torch.randn(1,n)*0.3
        o[:,0:6]=torch.tensor([3.0,0,0,3.0,0,0])
        ya,yb=a(o),b(o); mx=max(mx,(ya-yb).abs().max().item())
print("max |diff| over 2000 steps:",mx)
