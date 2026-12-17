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
@njit
def sc_ewma(dt,mu,sd,alpha):
    m=mu;o=np.zeros(len(dt))
    for i in range(len(dt)):
        o[i]=abs(dt[i]-m)/sd;m+=alpha*(dt[i]-m)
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
def m3(f,y):
    tp=(f&y).sum();fp=(f&~y).sum();fn=(~f&y).sum()
    return tp/max(y.sum(),1),fp/max((~y).sum(),1),2*tp/max(2*tp+fp+fn,1)
meta=json.load(open(R+"attacks/capture_metadata.json"))
amb=load(AMB)
D=[];S=[]
for name,v in meta.items():
    if not v["injection_interval"] or v["injection_id"]=="XXX" or v["modified"] or name.startswith("max_engine"):continue
    cid=int(v["injection_id"],16)
    df=load(R+f"attacks/{name}.log");t0=df.t.iloc[0]
    t=df[df.id==cid].t.to_numpy()-t0;dt=np.diff(t)
    y=((t>=v["injection_interval"][0])&(t<=v["injection_interval"][1]))[1:]
    cal=seg(amb,cid,0,30);hold=seg(amb,cid,30,60);s0=cal.std()
    for k in (1,2):
        for b in (0,0.5):
            for seed in range(SEEDS if b else 1):
                p=pois(cal,b,k*s0,np.random.default_rng(seed))
                for fn,tf in (("std",0),("trim",0.05)):
                    mu,sd=fit(p,tf);sd=max(sd,1e-9)
                    s=sc_ewma(dt,mu,sd,ALPHA)
                    th=np.quantile(sc_ewma(hold,mu,sd,ALPHA),0.99) if len(hold)>100 else np.nan
                    for tn,z in (("fixed z=3",3.0),("holdout 99%",th)):
                        D.append((name,k,b,fn,tn,*m3(s>z,y)))
                if k==1:
                    for tf in (0.01,0.05,0.1,0.2):
                        mu,sd=fit(p,tf);sd=max(sd,1e-9)
                        S.append((name,b,"trim",f"{tf}",m3(sc_ewma(dt,mu,sd,ALPHA)>3,y)[2]))
                        S.append((name,b,"trim-cusum",f"{tf}",m3(fl_cusum(dt,mu,sd,0.5,5.0),y)[2]))
                    mu,sd=fit(p,0);sd=max(sd,1e-9)
                    for ck in (0.25,0.5,1.0):
                        for h in (3.0,5.0,8.0):
                            S.append((name,b,"cusum",f"k={ck},h={h}",m3(fl_cusum(dt,mu,sd,ck,h),y)[2]))
d=pd.DataFrame(D,columns=["file","k","budget","fit","thr","tpr","fpr","f1"])
s=pd.DataFrame(S,columns=["file","budget","kind","cfg","f1"])
os.makedirs("results",exist_ok=True)
d.to_csv("results/step7_defense.csv",index=False);s.to_csv("results/step7_sens.csv",index=False)
print("defense (EWMA): tpr fpr f1");print(d.groupby(["k","fit","thr","budget"])[["tpr","fpr","f1"]].mean().round(3).to_string())
print("sensitivity F1 (std fit, k=1)");print(s.pivot_table(index=["kind","cfg"],columns="budget",values="f1").round(3).to_string())
