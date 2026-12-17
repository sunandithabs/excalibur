import json,sys,os,re
import numpy as np,pandas as pd
from excalibur import load,fit,ALPHA
try:
    from numba import njit
except ImportError:
    njit=lambda f:f
R="data/road/"
AMB=R+"ambient/ambient_dyno_drive_basic_long.log"
BUD=[0,0.1,0.3,0.5]
KS=[0.5,1,2]
CALS=[10,30,60]
SEEDS=int(sys.argv[1]) if len(sys.argv)>1 else 5
@njit
def sc_ewma(dt,mu,sd,alpha):
    m=mu;o=np.zeros(len(dt))
    for i in range(len(dt)):
        o[i]=abs(dt[i]-m)/sd;m+=alpha*(dt[i]-m)
    return o
@njit
def sc_cusum(dt,mu,sd,k):
    sp=0.0;sn=0.0;o=np.zeros(len(dt))
    for i in range(len(dt)):
        x=(dt[i]-mu)/sd
        sp=max(0.0,sp+x-k);sn=max(0.0,sn-x-k);o[i]=max(sp,sn)
    return o
def auc(s,y):
    n1=y.sum();n0=len(y)-n1
    if n1==0 or n0==0:return np.nan
    r=pd.Series(s).rank().to_numpy()
    return (r[y].sum()-n1*(n1+1)/2)/(n1*n0)
def tpr_at(s,y,fpr=0.01):
    if y.sum()==0 or (~y).sum()==0:return np.nan
    return (s[y]>np.quantile(s[~y],1-fpr)).mean()
def pois(cal,b,d,rng):
    o=cal.copy();k=int(round(b*len(cal)))
    if k:o[rng.choice(len(cal),k,replace=False)]+=d
    return o
def cal_dt(df,cid,cs):
    t=df.loc[df.id==cid,"t"].to_numpy();t=t-t[0]
    return np.diff(t)[:np.searchsorted(t[1:],cs)]
meta=json.load(open(R+"attacks/capture_metadata.json"))
amb=load(AMB)
print("MAD check: id n uniq(1us) modefrac std mad*1.4826")
for h in ("0xd0","0x6e0","0x4e7"):
    c=cal_dt(amb,int(h,16),30);u,n=np.unique(np.round(c,6),return_counts=True)
    print(h,len(c),len(u),round(n.max()/len(c),3),round(c.std(),6),round(1.4826*np.median(np.abs(c-np.median(c))),6))
rows=[]
for name,v in meta.items():
    if not v["injection_interval"] or v["injection_id"]=="XXX" or v["modified"]:continue
    cid=int(v["injection_id"],16)
    df=load(R+f"attacks/{name}.log");t0=df.t.iloc[0]
    t=df[df.id==cid].t.to_numpy()-t0;dt=np.diff(t)
    y=((t>=v["injection_interval"][0])&(t<=v["injection_interval"][1]))[1:]
    kind=re.sub(r"_?\d?$","",name)
    for cs in CALS:
        cal=cal_dt(amb,cid,cs);s0=cal.std()
        for k in KS:
            if cs!=30 and k!=1:continue
            for b in BUD:
                for seed in range(SEEDS if b else 1):
                    p=pois(cal,b,k*s0,np.random.default_rng(seed))
                    for det in ("ewma","ewma_robust","cusum"):
                        mu,sd=fit(p,det=="ewma_robust");sd=max(sd,1e-9)
                        s=sc_cusum(dt,mu,sd,0.5) if det=="cusum" else sc_ewma(dt,mu,sd,ALPHA)
                        th=5.0 if det=="cusum" else 3.0
                        f=s>th
                        rows.append((name,kind,cs,k,b,seed,det,(f&y).sum()/max(y.sum(),1),(f&~y).sum()/max((~y).sum(),1),auc(s,y),tpr_at(s,y)))
r=pd.DataFrame(rows,columns=["file","kind","cal_s","k","budget","seed","det","tpr","fpr","auc","tpr_fpr1"])
os.makedirs("results",exist_ok=True);r.to_csv("results/step3_raw.csv",index=False)
m=r[r.kind!="max_engine_coolant_temp_attack"]
a=m[m.cal_s==30]
for c in ("tpr","fpr","auc","tpr_fpr1"):
    print(c,"(cal 30s, drift k*sigma_clean, excl coolant)")
    print(a.pivot_table(index="det",columns=["k","budget"],values=c).round(3).to_string())
b=m[(m.k==1)]
for c in ("tpr","fpr","auc"):
    print(c,"(drift 1 sigma, by calibration length)")
    print(b.pivot_table(index=["det","cal_s"],columns="budget",values=c).round(3).to_string())
