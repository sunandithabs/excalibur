import json,sys,os,re
import numpy as np,pandas as pd
from excalibur import load,fit,ALPHA,Z,CAL_S,DRIFT
try:
    from numba import njit
except ImportError:
    njit=lambda f:f
R="data/road/"
AMB=R+"ambient/ambient_dyno_drive_basic_long.log"
BUD=[0,0.1,0.3,0.5]
SEEDS=int(sys.argv[1]) if len(sys.argv)>1 else 10
@njit
def flags(dt,mu,sd,z,alpha,robust,cap):
    m=mu
    out=np.zeros(len(dt),np.bool_)
    for i in range(len(dt)):
        x=dt[i]
        out[i]=abs(x-m)/sd>z
        s=alpha*(x-m)
        if robust:
            c=cap*sd*alpha
            s=min(max(s,-c),c)
        m+=s
    return out
def pois(cal,b,rng):
    out=cal.copy()
    k=int(round(b*len(cal)))
    if k:out[rng.choice(len(cal),k,replace=False)]+=DRIFT
    return out
def cal_dt(df,cid):
    t=df.loc[df.id==cid,"t"].to_numpy()
    t=t-t[0]
    return np.diff(t)[:np.searchsorted(t[1:],CAL_S)]
def metr(f,y):
    tp=(f&y).sum();fp=(f&~y).sum();fn=(~f&y).sum()
    return tp/max(y.sum(),1),fp/max((~y).sum(),1),2*tp/max(2*tp+fp+fn,1)
meta=json.load(open(R+"attacks/capture_metadata.json"))
amb=load(AMB)
rows=[]
for name,v in meta.items():
    if not v["injection_interval"] or v["injection_id"]=="XXX":continue
    cid=int(v["injection_id"],16)
    df=load(R+f"attacks/{name}.log")
    t0=df.t.iloc[0]
    s=df[df.id==cid]
    t=s.t.to_numpy()-t0
    dt=np.diff(t)
    y=((t>=v["injection_interval"][0])&(t<=v["injection_interval"][1]))[1:]
    cal=cal_dt(amb,cid)
    kind=re.sub(r"_?\d?(_masquerade)?$","",name)+("_masq" if v["modified"] else "")
    for b in BUD:
        for seed in range(SEEDS if b else 1):
            p=pois(cal,b,np.random.default_rng(seed))
            for rb in (0,1):
                mu,sd=fit(p,rb)
                f=flags(dt,mu,sd,5.0 if rb else Z,ALPHA,bool(rb),3.0)
                tpr,fpr,f1=metr(f,y)
                rows.append((name,kind,b,seed,["ewma","robust"][rb],tpr,fpr,f1))
r=pd.DataFrame(rows,columns=["file","kind","budget","seed","det","tpr","fpr","f1"])
os.makedirs("results",exist_ok=True)
r.to_csv("results/harm_raw.csv",index=False)
g=r.groupby(["det","kind","budget"])[["tpr","fpr","f1"]].mean().round(4)
g.to_csv("results/harm_summary.csv")
print(g.to_string())
