import json,sys,os,re
import numpy as np,pandas as pd
from scipy.stats import trim_mean
from excalibur import load,ALPHA
try:
    from numba import njit
except ImportError:
    njit=lambda f:f
R="data/road/"
AMB=R+"ambient/ambient_dyno_drive_basic_long.log"
BUD=[0,0.1,0.3,0.5]
KS=[0.5,1,2]
SEEDS=int(sys.argv[1]) if len(sys.argv)>1 else 5
@njit
def fl_ewma(dt,mu,sd,z,alpha):
    m=mu;o=np.zeros(len(dt),np.bool_)
    for i in range(len(dt)):
        o[i]=abs(dt[i]-m)/sd>z;m+=alpha*(dt[i]-m)
    return o
@njit
def fl_cusum(dt,mu,sd,k,h):
    sp=0.0;sn=0.0;o=np.zeros(len(dt),np.bool_)
    for i in range(len(dt)):
        x=(dt[i]-mu)/sd
        sp=max(0.0,sp+x-k);sn=max(0.0,sn-x-k)
        if sp>h or sn>h:
            o[i]=True;sp=0.0;sn=0.0
    return o
def fits(p):
    q=np.sort(p);n=len(q);c=q[int(.05*n):n-int(.05*n)]
    med=np.median(p)
    return {"std":(p.mean(),p.std()),"trim":(c.mean(),c.std()),"iqr":(med,(np.percentile(p,75)-np.percentile(p,25))/1.349),"mad":(med,1.4826*np.median(np.abs(p-med)))}
def pois(cal,b,d,rng):
    o=cal.copy();k=int(round(b*len(cal)))
    if k:o[rng.choice(len(cal),k,replace=False)]+=d
    return o
def cal_dt(df,cid,cs=30):
    t=df.loc[df.id==cid,"t"].to_numpy();t=t-t[0]
    return np.diff(t)[:np.searchsorted(t[1:],cs)]
meta=json.load(open(R+"attacks/capture_metadata.json"))
amb=load(AMB)
rows=[]
for name,v in meta.items():
    if not v["injection_interval"] or v["injection_id"]=="XXX" or v["modified"]:continue
    cid=int(v["injection_id"],16)
    df=load(R+f"attacks/{name}.log");t0=df.t.iloc[0]
    t=df[df.id==cid].t.to_numpy()-t0;dt=np.diff(t)
    y=((t>=v["injection_interval"][0])&(t<=v["injection_interval"][1]))[1:]
    kind=re.sub(r"_?\d?$","",name)
    cal=cal_dt(amb,cid);s0=cal.std()
    for k in KS:
        for b in BUD:
            for seed in range(SEEDS if b else 1):
                p=pois(cal,b,k*s0,np.random.default_rng(seed))
                for fn,(mu,sd) in fits(p).items():
                    sd=max(sd,1e-9)
                    for det in ("ewma","cusum"):
                        f=fl_ewma(dt,mu,sd,3.0,ALPHA) if det=="ewma" else fl_cusum(dt,mu,sd,0.5,5.0)
                        tp=(f&y).sum();fp=(f&~y).sum();fn_=(~f&y).sum()
                        rows.append((name,kind,k,b,seed,det,fn,tp/max(y.sum(),1),fp/max((~y).sum(),1),2*tp/max(2*tp+fp+fn_,1),sd/s0))
r=pd.DataFrame(rows,columns=["file","kind","k","budget","seed","det","fit","tpr","fpr","f1","sd_ratio"])
os.makedirs("results",exist_ok=True);r.to_csv("results/step4_raw.csv",index=False)
m=r[r.kind!="max_engine_coolant_temp_attack"]
for c in ("tpr","fpr","f1"):
    print(c,"(excl coolant)")
    print(m.pivot_table(index=["det","fit"],columns=["k","budget"],values=c).round(3).to_string())
print("fitted sd / clean-std sd");print(m.pivot_table(index="fit",columns=["k","budget"],values="sd_ratio").round(2).to_string())
