import json,sys,os,re
import numpy as np,pandas as pd
from excalibur import load,ALPHA
try:
    from numba import njit
except ImportError:
    njit=lambda f:f
R="data/road/"
AMBS=["ambient_dyno_drive_basic_long","ambient_highway_street_driving_long","ambient_dyno_drive_winter","ambient_dyno_reverse"]
BUD=[0,0.3,0.5]
KS=[1,2]
WIN=[200,1000,0]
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
    return {"std":(p.mean(),p.std()),"trim":(c.mean(),c.std())}
def pois(cal,b,d,rng):
    o=cal.copy();k=int(round(b*len(cal)))
    if k:o[rng.choice(len(cal),k,replace=False)]+=d
    return o
def cal_dt(df,cid,cs=30):
    t=df.loc[df.id==cid,"t"].to_numpy();t=t-t[0]
    return np.diff(t)[:np.searchsorted(t[1:],cs)]
def f1(f,y):
    tp=(f&y).sum();fp=(f&~y).sum();fn=(~f&y).sum()
    return 2*tp/max(2*tp+fp+fn,1)
meta=json.load(open(R+"attacks/capture_metadata.json"))
amb={a:load(R+f"ambient/{a}.log") for a in AMBS if os.path.exists(R+f"ambient/{a}.log")}
rows=[]
for name,v in meta.items():
    if not v["injection_interval"] or v["injection_id"]=="XXX" or v["modified"] or name.startswith("max_engine"):continue
    cid=int(v["injection_id"],16)
    df=load(R+f"attacks/{name}.log");t0=df.t.iloc[0]
    t=df[df.id==cid].t.to_numpy()-t0;dt=np.diff(t)
    y=((t>=v["injection_interval"][0])&(t<=v["injection_interval"][1]))[1:]
    i0=int(np.argmax(y)) if y.any() else 0
    for an,adf in amb.items():
        cal=cal_dt(adf,cid)
        if len(cal)<100:continue
        s0=cal.std()
        for k in KS:
            for b in BUD:
                for seed in range(SEEDS if b else 1):
                    p=pois(cal,b,k*s0,np.random.default_rng(seed))
                    for fn,(mu,sd) in fits(p).items():
                        sd=max(sd,1e-9)
                        for det in ("ewma","cusum"):
                            f=fl_ewma(dt,mu,sd,3.0,ALPHA) if det=="ewma" else fl_cusum(dt,mu,sd,0.5,5.0)
                            for w in WIN:
                                m=np.ones(len(dt),bool)
                                if w:
                                    m[:]=False;m[max(0,i0-w):i0+w]=True
                                rows.append((name,an,k,b,seed,det,fn,w,f1(f[m],y[m])))
r=pd.DataFrame(rows,columns=["file","amb","k","budget","seed","det","fit","win","f1"])
os.makedirs("results",exist_ok=True);r.to_csv("results/step6_raw.csv",index=False)
r["cfg"]=r.det+"-"+r.fit
f=r[r.win==0]
print("F1 by calibration ambient, k=1");print(f[f.k==1].pivot_table(index=["cfg","amb"],columns="budget",values="f1").round(3).to_string())
g=f.groupby(["file","cfg","k","budget"]).f1.mean().reset_index()
c=g[g.budget==0].drop(columns="budget").rename(columns={"f1":"c"})
g=g[g.budget>0].merge(c,on=["file","cfg","k"]);g["d"]=g.f1-g.c
rng=np.random.default_rng(0)
print("paired F1 change vs clean, mean [95% ci over files]")
for key,d in g.groupby(["cfg","k","budget"]):
    x=d.d.to_numpy();bs=np.percentile([rng.choice(x,len(x)).mean() for _ in range(2000)],[2.5,97.5])
    print(*key,f"{x.mean():+.3f} [{bs[0]:+.3f},{bs[1]:+.3f}]")
print("F1 by window (0=full), k=1, budget 0.5 vs 0")
w=r[(r.k==1)&(r.budget.isin([0,0.5]))]
print(w.pivot_table(index=["cfg","win"],columns="budget",values="f1").round(3).to_string())
