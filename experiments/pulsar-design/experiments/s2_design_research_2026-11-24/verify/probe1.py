import sys; sys.path.insert(0, "${PULSAR_LOCAL}/pulsar-design-wt/design/pipeline")
import numpy as np, torch, math
import targets as TG, metrics as M
# 1 comparator column order
gs = TG.DEFAULT_GUESSES
report_order = [g for g in gs if TG.KIND[g]=="gauss"] + [g for g in gs if TG.KIND[g]=="bern"]
wrong = [(g, gs[report_order.index(g)]) for g in report_order if TG.KIND[g]=="gauss" and gs[report_order.index(g)]!=g]
print("gauss heads scored against wrong Y column:", len(wrong), "of", sum(TG.KIND[g]=="gauss" for g in gs)); print(wrong[:6])
# 2 AP ties
print("AP y=[1,0] tied:", M.average_precision_score(np.array([1,0]), np.array([.5,.5])), " y=[0,1]:", M.average_precision_score(np.array([0,1]), np.array([.5,.5])))
# 3 mahalanobis K=1
try:
    print(M.mahalanobis(np.random.randn(100,1)))
except Exception as e: print("mahalanobis K=1 error:", type(e).__name__, e)
# 4 NaN*0
t=torch.tensor([float('nan')]); print("NaN*0 =", (t**2*0).item())
# 5 fp32 sigmoid(20)
a=torch.sigmoid(torch.tensor(20.0)); print("sigmoid(20) fp32 == 1:", bool(a==1.0), "1-a=", (1-a).item())
# 6 compare se=0
se = 0.0 or np.inf; print("se 0 -> ", se)
# 7 lfilter NaN
from scipy.signal import lfilter
x=np.array([1,np.nan,2,3.]); print("ema with NaN:", lfilter([0.1],[1,-0.9],x))
# 8 weighted BCE optimum shift: p=0.1 w=9
p=0.1; w=9; z=math.log(w*p/(1-p)); print("raw sigmoid of weighted optimum:", 1/(1+math.exp(-z)), "corrected:", 1/(1+math.exp(-(z-math.log(w)))))
# 9 row-weighted mean example
print("row mean payload", (90*600*0+10*200*10)/(90*600+10*200))
# 10 batch zero-off-nominal
print("P0 B=8", 0.8975**8, "B=64", 0.8975**64, "p_ep", 2976/29022)
# 11 slow_fades MACs and D token tensor
print("MACs", 8*60*4*600*600/1e6, "M; tok MB", 8*600*22*96*4/1e6)
# 12 Bernoulli entropy at 2%
q=0.02; print("H(0.02)=", -(q*math.log(q)+(1-q)*math.log(1-q)))
# 13 max gaussian gain bound in standardized units with LOG_SIG lower -7
print("prior NLL", 0.5+0.5*math.log(2*math.pi), "min NLL at sigma=e^-7, z=0:", -7+0.5*math.log(2*math.pi))
# 14 AdamW decay pull on theta: lr*wd per step, steps
print("theta factor after 1e5 steps:", (1-1e-3*1e-4)**1e5)
# 15 mean falling length
print("mean fall s", (74.3*3600-17849*12)/11173)
# 16 KL vs NLL gain example
print("KL N(3,1)||N(0,1) =", 0.5*9, " NLL gain prior-model on y=0:", (0.5*0+0) - (0.5*9))
# 17 sequence cap at 14 ms
print("ticks at 14ms:", 12/0.014, " 600 ticks =", 600*0.014, "s")
