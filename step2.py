import json,sys,os,re
import numpy as np,pandas as pd
from excalibur import load,fit,ALPHA,CAL_S
try:
    from numba import njit
except ImportError:
    njit=lambda f:f
R="data/road/"
AMB=R+"ambient/ambient_dyno_drive_basic_long.log"
BUD=[0,0.1,0.3,0.5]
DRF=[0.0005,0.001,0.005]
SEEDS=int(sys.argv[1]) if len(sys.argv)>1 else 5
@njit
def ewma(dt,mu,sd,z,alpha,cap):
    m=mu
    out=np.zeros(len(dt),np.bool_)
    for i in range(len(dt)):
        x=dt[i]
        out[i]=abs(x-m)/sd>z
        s=alpha*(x-m)
        if cap>0:
            c=cap*sd*alpha
            s=min(max(s,-c),c)
        m+=s
    return out
@njit
def cusum(dt,mu,sd,k,h):
    sp=0.0;sn=0.0
    out=np.zeros(len(dt),np.bool_)
    for i in range(len(dt)):
        x=(dt[i]-mu)/sd
        sp=max(0.0,sp+x-k);sn=max(0.0,sn-x-k)
        if sp>h or sn>h:
            out[i]=True;sp=0.0;sn=0.0
    return out
def pois(cal,b,d,rng):
    o=cal.copy()
    k=int(round(b*len(cal)))
    if k:o[rng.choice(len(cal),k,replace=False)]+=d
    return o
def cal_dt(df,cid):
    t=df.loc[df.id==cid,"t"].to_numpy();t=t-t[0]
    return np.diff(t)[:np.searchsorted(t[1:],CAL_S)]
def metr(f,y):
    tp=(f&y).sum();fp=(f&~y).sum();fn=(~f&y).sum()
    return tp/max(y.sum(),1),fp/max((~y).sum(),1),2*tp/max(2*tp+fp+fn,1)
CFG={"base":(0,0,3.0),"est":(1,0,3.0),"cap":(0,1,3.0),"thr":(0,0,5.0),"est+cap":(1,1,3.0),"est+thr":(1,0,5.0),"cap+thr":(0,1,5.0),"all":(1,1,5.0)}
meta=json.load(open(R+"attacks/capture_metadata.json"))
amb=load(AMB)
rows=[];st=[]
for name,v in meta.items():
    if not v["injection_interval"] or v["injection_id"]=="XXX" or v["modified"]:continue
    cid=int(v["injection_id"],16)
    df=load(R+f"attacks/{name}.log");t0=df.t.iloc[0]
    t=df[df.id==cid].t.to_numpy()-t0
    dt=np.diff(t)
    y=((t>=v["injection_interval"][0])&(t<=v["injection_interval"][1]))[1:]
    cal=cal_dt(amb,cid)
    kind=re.sub(r"_?\d?$","",name)
    for d in DRF:
        for b in BUD:
            for seed in range(SEEDS if b else 1):
                p=pois(cal,b,d,np.random.default_rng(seed))
                for rb in (0,1):
                    mu,sd=fit(p,rb)
                    if rb==0:st.append((kind,d,b,seed,mu,sd))
                    for n,(e,c,z) in CFG.items():
                        if e!=rb:continue
                        f=ewma(dt,mu,sd,z,ALPHA,3.0 if c else 0.0)
                        rows.append((name,kind,d,b,seed,n,*metr(f,y)))
                    f=cusum(dt,mu,sd,0.5,5.0)
                    rows.append((name,kind,d,b,seed,"cusum_robust" if rb else "cusum",*metr(f,y)))
for rb in (1,):
    pass
r=pd.DataFrame(rows,columns=["file","kind","drift","budget","seed","det","tpr","fpr","f1"])
s=pd.DataFrame(st,columns=["kind","drift","budget","seed","mu","sd"])
os.makedirs("results",exist_ok=True)
r.to_csv("results/step2_raw.csv",index=False);s.to_csv("results/step2_cal.csv",index=False)
m=r[r.kind!="max_engine_coolant_temp_attack"]
print("TPR, excl coolant")
print(m.pivot_table(index="det",columns=["drift","budget"],values="tpr").round(3).to_string())
print("FPR, excl coolant")
print(m.pivot_table(index="det",columns=["drift","budget"],values="fpr").round(4).to_string())
print("calibration mu, sd by drift,budget (relative to clean)")
g=s.groupby(["kind","drift","budget"])[["mu","sd"]].mean()
c=g.xs(0.0,level="budget")
print((g.div(c.reindex(g.index.droplevel("budget")).values)).groupby(["drift","budget"]).mean().round(3).to_string())
