"""Distance from each test spectrum to its nearest training spectrum (raw Euclidean) vs SVR error, all designs."""
import os as _os; _os.chdir(_os.path.join(_os.path.dirname(_os.path.abspath(__file__)), "results"))  # run from anywhere; inputs ../X.npy ../y.npy ../groups/
import json, numpy as np
X=np.load("../X.npy"); y=np.load("../y.npy").astype(np.float32); mg=18.02; n=len(X)
sq=(X**2).sum(1); D=np.sqrt(np.maximum(sq[:,None]+sq[None]-2*X@X.T,0))
files={"published":"res2_published.json","random_size_matched":"res3_random_size_matched.json","label":"res2_label.json","knn1":"res2_knn1.json",
       "knn1_corr":"res3_knn1_corr.json","knn1_snv_deriv":"res3_knn1_snv_deriv.json","knn1_pca20":"res3_knn1_pca20.json","complete_thr95":"res3_complete_thr95.json"}
rows=[]
for m,f in files.items():
    for s,v in json.load(open(f)).items():
        if not s.startswith("seed"): continue
        te=np.array(v["te"]); tr=np.setdiff1d(np.arange(n),te); d=D[np.ix_(te,tr)].min(1)
        es=np.abs(np.array(v["pred"]["svr"])-y[te])*mg; em=np.abs(np.array(v["pred"]["train_mean"])-y[te])*mg
        for a,b,c in zip(d,es,em): rows.append((m,s,a,b,c))
import pandas as pd
R=pd.DataFrame(rows,columns=["design","run","nn_dist","svr_err","mean_err"])
R["family"]=np.where(R.design.isin(["published","random_size_matched"]),"shared","similarity-grouped")
R.loc[R.design=="label","family"]="same-value"
R.to_csv("nn_distance_points.csv",index=False)
print(R.groupby("design").agg(nn_med=("nn_dist","median"),nn_q90=("nn_dist",lambda x: x.quantile(.9)),svr=("svr_err","mean"),mean=("mean_err","mean")).round(3).to_string())
# Binned by global nn-distance quantiles; per family
bins=np.quantile(R.nn_dist,[0,.2,.4,.6,.8,1.0]); R["bin"]=pd.cut(R.nn_dist,bins,include_lowest=True)
T=R.groupby(["bin","family"],observed=True).agg(n=("svr_err","size"),svr=("svr_err","mean"),mean=("mean_err","mean")).round(1)
T["svr_minus_mean"]=(T.svr-T["mean"]).round(1); print(T.to_string())
# Matched-distance comparison: within the overlap range, regress svr_err on nn_dist + family
from numpy.linalg import lstsq
lo=R[R.family=="similarity-grouped"].nn_dist.quantile(.05); hi=R[R.family=="shared"].nn_dist.quantile(.95)
O=R[(R.nn_dist>=lo)&(R.nn_dist<=hi)&(R.family!="same-value")]
print("overlap range %.3f-%.3f, n shared %d, n grouped %d"%(lo,hi,(O.family=="shared").sum(),(O.family!="shared").sum()))
for fam in ["shared","similarity-grouped"]:
    S=O[O.family==fam]; print(fam,"in overlap: SVR %.1f mean %.1f diff %.1f"%(S.svr_err.mean(),S.mean_err.mean(),(S.svr_err-S.mean_err).mean()))
# spearman within design
from scipy.stats import spearmanr
for m,g in R.groupby("design"): print(m,"spearman(nn_dist, svr_err) %.2f"%spearmanr(g.nn_dist,g.svr_err)[0])
