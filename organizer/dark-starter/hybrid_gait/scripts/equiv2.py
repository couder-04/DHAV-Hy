import sys, torch
a=torch.jit.load(sys.argv[1]); b=torch.jit.load(sys.argv[2]); torch.manual_seed(1); mx=0
for ep in range(4):
    a=torch.jit.load(sys.argv[1]); b=torch.jit.load(sys.argv[2])
    for t in range(500):
        o=torch.randn(1,360)*0.3
        v=min(6.0,0.02*t*3); o[:,0:3*10:3]=v; o[:,2:3*10:3]=0.0
        mx=max(mx,(a(o)-b(o)).abs().max().item())
print("max |diff| over 2000 steps:",mx)
