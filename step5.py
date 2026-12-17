import numpy as np,pandas as pd
import matplotlib;matplotlib.use("Agg")
import matplotlib.pyplot as plt
r=pd.read_csv("results/step4_raw.csv")
r=r[r.kind!="max_engine_coolant_temp_attack"]
rng=np.random.default_rng(0)
def ci(x):
    b=[rng.choice(x,len(x)).mean() for _ in range(2000)]
    return x.mean(),*np.percentile(b,[2.5,97.5])
g=r.groupby(["det","fit","k","budget","file"])[["tpr","fpr","f1"]].mean().reset_index()
rows=[]
for key,d in g.groupby(["det","fit","k","budget"]):
    for c in ("tpr","fpr","f1"):
        m,lo,hi=ci(d[c].to_numpy());rows.append((*key,c,m,lo,hi))
o=pd.DataFrame(rows,columns=["det","fit","k","budget","metric","mean","lo","hi"])
o.to_csv("results/ci.csv",index=False)
def tex(metric,k,cap):
    s=o[(o.metric==metric)&(o.k==k)]
    L=["\\begin{table}[t]\\centering\\caption{"+cap+"}\\small","\\begin{tabular}{llcccc}\\toprule","Detector & Fit & $b{=}0$ & $b{=}0.1$ & $b{=}0.3$ & $b{=}0.5$\\\\\\midrule"]
    for (de,f),d in s.groupby(["det","fit"]):
        c=[f"{x.mean:.3f} [{x.lo:.3f},{x.hi:.3f}]" for x in d.sort_values("budget").itertuples()]
        L.append(f"{de} & {f} & "+" & ".join(c)+"\\\\")
    L+=["\\bottomrule\\end{tabular}","\\end{table}"]
    return "\n".join(L)
open("results/tables.tex","w").write("\n\n".join(tex("f1",k,f"F1 under calibration poisoning, drift ${k}\\sigma$, mean and 95\\% bootstrap CI over attack files.") for k in (1,2)))
fig,ax=plt.subplots(1,3,figsize=(12,3.2),sharey=True)
for a,k in zip(ax,(0.5,1,2)):
    s=o[(o.metric=="f1")&(o.k==k)]
    for (de,f),d in s.groupby(["det","fit"]):
        d=d.sort_values("budget");a.plot(d.budget,d["mean"],marker="o",ms=3,ls="-" if de=="cusum" else "--",label=f"{de}-{f}")
    a.set_title(f"drift {k}$\\sigma$");a.set_xlabel("poison budget")
ax[0].set_ylabel("F1");ax[2].legend(fontsize=6,ncol=2)
plt.tight_layout();plt.savefig("results/f1.pdf")
c=rng.normal(0.01,0.002,3000);b,d=0.3,0.005
p=c.copy();p[rng.choice(3000,int(round(b*3000)),replace=False)]+=d
print("lemma err",abs((p.mean()-c.mean())-b*d))
print(o[(o.metric=="f1")&(o.k==1)&(o.budget.isin([0,0.5]))].round(3).to_string())
