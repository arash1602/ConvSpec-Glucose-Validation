import os as _os; _os.chdir(_os.path.join(_os.path.dirname(_os.path.abspath(__file__)), "results"))  # run from anywhere; inputs ../X.npy ../y.npy ../groups/
import json,os,numpy as np,matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
y=np.load("../y.npy").astype(np.float32); mg=18.02; lab=np.unique(np.round(y,3),return_inverse=True)[1]; L=lambda k: np.load(f"../groups/grp_{k}.npy")
D=[("Published SPXY","res2_published.json",lab),("Random groups\n(size-matched)","res3_random_size_matched.json",L("random_size_matched")),
   ("Same glucose\nvalue","res2_label.json",lab),("1-NN graph,\nEuclidean","res2_knn1.json",L("knn1")),("1-NN graph,\ncorrelation","res3_knn1_corr.json",L("knn1_corr")),
   ("1-NN graph,\nSNV+derivative","res3_knn1_snv_deriv.json",L("knn1_snv_deriv")),("1-NN graph,\n20 PCs","res3_knn1_pca20.json",L("knn1_pca20")),("Complete\nlinkage","res3_complete_thr95.json",L("complete_thr95"))]
fig,(a,b)=plt.subplots(1,2,figsize=(7.2,3.4)); rows=[]
for i,(name,f,G) in enumerate(D):
    for s,v in json.load(open(f)).items():
        if not s.startswith("seed"): continue
        te=np.array(v["te"]); yt=y[te]; P={k:np.array(p) for k,p in v["pred"].items()}; g=G[te]; ug=np.unique(g); ib={u:np.where(g==u)[0] for u in ug}
        es=np.abs(P["svr"]-yt)*mg; em=np.abs(P["train_mean"]-yt)*mg; rng=np.random.default_rng(1)
        d=[(es[k]-em[k]).mean() for k in (np.concatenate([ib[u] for u in rng.choice(ug,len(ug))]) for _ in range(2000))]
        lo,hi=np.percentile(d,[2.5,97.5]); rows.append((i,es.mean(),em.mean(),es.mean()-em.mean(),lo,hi))
rows=np.array(rows); np.savetxt("fig1_rows.csv",rows,delimiter=",",header="design,svr_mae,mean_mae,diff,lo,hi",fmt="%.3f"); yy=np.arange(len(D))[::-1]
for i in range(len(D)):
    r=rows[rows[:,0]==i]; j=np.linspace(-0.18,0.18,len(r))
    a.scatter(r[:,2],yy[i]+j,marker="|",color="0.55",s=40,label="Training mean" if i==0 else None)
    a.scatter(r[:,1],yy[i]+j,color="#1f5fa8",s=14,label="SVR" if i==0 else None)
    b.errorbar(r[:,3],yy[i]+j,xerr=[r[:,3]-r[:,4],r[:,5]-r[:,3]],fmt="o",ms=3,color="#1f5fa8" if i<2 else "#b03a2e",elinewidth=0.8,capsize=0)
for ax in (a,b):
    ax.set_yticks(yy); ax.set_ylim(-0.6,len(D)-0.4); ax.axhline(5.5,color="0.85",lw=0.8); ax.tick_params(labelsize=7); [ax.spines[s].set_visible(False) for s in ("top","right")]
a.set_yticklabels([d[0] for d in D],fontsize=7); b.set_yticklabels([])
a.set_xlabel("Test MAE (mg/dL)",fontsize=8); b.set_xlabel("SVR minus training-mean MAE (mg/dL)",fontsize=8); b.axvline(0,color="k",lw=1.2)
a.legend(fontsize=7,frameon=False,loc="upper right")
a.set_title("a",loc="left",fontsize=9,fontweight="bold"); b.set_title("b",loc="left",fontsize=9,fontweight="bold")
plt.tight_layout(); out=""
plt.savefig(out+"Fig1.png",dpi=300); plt.savefig(out+"Fig1.pdf")
w=rows[rows[:,5]-rows[:,4]>10]; print("wide CI rows",w)
