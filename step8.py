import json,sys,os
import numpy as np,pandas as pd
from excalibur import load,ALPHA
try:
    from numba import njit
except ImportError:
    njit=lambda f:f
R="data/road/"
AMB=R+"ambient/ambient_dyno_drive_basic_long.log"
SEEDS=int(sys.argv[1]) if len(sys.argv)>1 else 5
SEG=[(0,10),(0,30),(0,60),(30,30),(60,30),(90,30)]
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
def fit(p,tf):
    if tf==0:return p.mean(),p.std()
    q=np.sort(p);n=len(q);c=q[int(tf*n):n-int(tf*n)]
    return c.mean(),c.std()
def pois(cal,b,d,rng):
    o=cal.copy();k=int(round(b*len(cal)))
    if k:o[rng.choice(len(cal),k,replace=False)]+=d
    return o
def seg(df,cid,a,b):
    t=df.loc[df.id==cid,"t"].to_numpy();t=t-t[0]
    dt=np.diff(t);tt=t[1:]
    return dt[(tt>=a)&(tt<b)]
def f1(f,y):
    tp=(f&y).sum();fp=(f&~y).sum();fn=(~f&y).sum()
    return 2*tp/max(2*tp+fp+fn,1)
meta=json.load(open(R+"attacks/capture_metadata.json"))
amb=load(AMB)
rows=[]
for name,v in meta.items():
    if not v["injection_interval"] or v["injection_id"]=="XXX" or v["modified"] or name.startswith("max_engine"):continue
    cid=int(v["injection_id"],16)
    df=load(R+f"attacks/{name}.log");t0=df.t.iloc[0]
    t=df[df.id==cid].t.to_numpy()-t0;dt=np.diff(t)
    y=((t>=v["injection_interval"][0])&(t<=v["injection_interval"][1]))[1:]
    for a,l in SEG:
        cal=seg(amb,cid,a,a+l)
        if len(cal)<100:continue
        s0=cal.std()
        for k in (1,2):
            for b in (0,0.5):
                for seed in range(SEEDS if b else 1):
                    p=pois(cal,b,k*s0,np.random.default_rng(seed))
                    for fn,tf in (("std",0),("trim",0.05)):
                        mu,sd=fit(p,tf);sd=max(sd,1e-9)
                        rows.append((name,f"{a}-{a+l}s",k,b,"ewma-"+fn,f1(fl_ewma(dt,mu,sd,3.0,ALPHA),y)))
                        rows.append((name,f"{a}-{a+l}s",k,b,"cusum-"+fn,f1(fl_cusum(dt,mu,sd,0.5,5.0),y)))
r=pd.DataFrame(rows,columns=["file","seg","k","budget","cfg","f1"])
os.makedirs("results",exist_ok=True);r.to_csv("results/step8_raw.csv",index=False)
g=r.groupby(["file","seg","k","budget","cfg"]).f1.mean().reset_index()
c=g[g.budget==0].drop(columns="budget").rename(columns={"f1":"c"})
a=g[g.budget>0].merge(c,on=["file","seg","k","cfg"]);a["d"]=a.f1-a.c
rng=np.random.default_rng(0)
print("seg k cfg: clean F1, attacked F1, paired change [95% ci over files]")
for key,d in a.groupby(["seg","k","cfg"]):
    x=d.d.to_numpy();bs=np.percentile([rng.choice(x,len(x)).mean() for _ in range(2000)],[2.5,97.5])
    print(*key,f"{d.c.mean():.3f} {d.f1.mean():.3f} {x.mean():+.3f} [{bs[0]:+.3f},{bs[1]:+.3f}]")
