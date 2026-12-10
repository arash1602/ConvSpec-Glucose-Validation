"""Dependence-aware intervals for the nearest-training-spectrum analyses.
(1) Per-split estimates, each with a group bootstrap within that split (primary).
(2) Pooled estimates with a cluster bootstrap whose clusters persist across splits and designs:
    (a) the spectrum itself (a spectrum appearing in several test sets is one cluster);
    (b) the reference value (a spectrum and all its same-value replicates form one cluster; conservative)."""
import os as _os; _os.chdir(_os.path.join(_os.path.dirname(_os.path.abspath(__file__)), "results"))  # run from anywhere; inputs ../X.npy ../y.npy ../groups/
import json, numpy as np
X=np.load("../X.npy"); y=np.load("../y.npy").astype(np.float32); yr=np.round(y,3); mg=18.02; n=len(X)
sq=(X**2).sum(1); D=np.sqrt(np.maximum(sq[:,None]+sq[None]-2*X@X.T,0))
lab=np.unique(yr,return_inverse=True)[1]; G=lambda k: np.load(f"../groups/grp_{k}.npy")
designs={"published":("res2_published.json",lab,"shared"),"random_size_matched":("res3_random_size_matched.json",G("random_size_matched"),"shared"),
 "knn1":("res2_knn1.json",G("knn1"),"grouped"),"knn1_corr":("res3_knn1_corr.json",G("knn1_corr"),"grouped"),"knn1_snv_deriv":("res3_knn1_snv_deriv.json",G("knn1_snv_deriv"),"grouped"),
 "knn1_pca20":("res3_knn1_pca20.json",G("knn1_pca20"),"grouped"),"complete_thr95":("res3_complete_thr95.json",G("complete_thr95"),"grouped")}
R=[]
for m,(f,g,fam) in designs.items():
    for s,v in json.load(open(f)).items():
        if not s.startswith("seed"): continue
        te=np.array(v["te"]); tr=np.setdiff1d(np.arange(n),te); Dt=D[np.ix_(te,tr)]; nn=tr[Dt.argmin(1)]; d=Dt.min(1)
        diff=(np.abs(np.array(v["pred"]["svr"])-y[te])-np.abs(np.array(v["pred"]["train_mean"])-y[te]))*mg
        for i in range(len(te)): R.append((fam,m,f"{m}|{s}",g[te[i]],te[i],lab[te[i]],d[i],yr[nn[i]]==yr[te[i]],diff[i]))
fam=np.array([r[0] for r in R]); des=np.array([r[1] for r in R]); run=np.array([r[2] for r in R]); grp=np.array([r[3] for r in R])
spec=np.array([r[4] for r in R]); labc=np.array([r[5] for r in R]); d=np.array([r[6] for r in R]); same=np.array([r[7] for r in R]); diff=np.array([r[8] for r in R])
lo=np.quantile(d[fam=="grouped"],.05); hi=np.quantile(d[fam=="shared"],.95); band=(d>=lo)&(d<=hi); rnd=des=="random_size_matched"
def cboot(mask,cl,B=2000,seed=0):
    u,inv=np.unique(cl[mask],return_inverse=True); s=np.bincount(inv,diff[mask]); c=np.bincount(inv); r=np.random.default_rng(seed)
    bs=[]; k=len(u)
    for _ in range(B): i=r.integers(0,k,k); bs.append(s[i].sum()/c[i].sum())
    return np.percentile(bs,[2.5,97.5]), k
def per_split(mask):
    out=[]
    for rr in np.unique(run[mask]):
        mm=mask&(run==rr)
        if mm.sum()<5: continue
        u,inv=np.unique(grp[mm],return_inverse=True); s=np.bincount(inv,diff[mm]); c=np.bincount(inv); g=np.random.default_rng(0)
        bs=[s[i].sum()/c[i].sum() for i in (g.integers(0,len(u),len(u)) for _ in range(2000))]
        a,b=np.percentile(bs,[2.5,97.5]); out.append((diff[mm].mean(),a,b,mm.sum()))
    return np.array(out)
analyses=[("matched band: shared designs",band&(fam=="shared")),("matched band: similarity-grouped",band&(fam=="grouped")),
          ("random: same-value neighbour",rnd&same),("random: different-value neighbour",rnd&~same),
          ("random, matched band: same-value",rnd&same&band),("random, matched band: different-value",rnd&~same&band)]
print(f"matched band {lo:.3f}-{hi:.3f}")
for name,mask in analyses:
    ps=per_split(mask); (a1,b1),k1=cboot(mask,spec); (a2,b2),k2=cboot(mask,labc)
    excl=((ps[:,2]<0)|(ps[:,1]>0)).sum()
    print(f"{name:40s} pooled {diff[mask].mean():+.1f} | spectrum-cluster CI [{a1:+.1f},{b1:+.1f}] (k={k1}) | value-cluster CI [{a2:+.1f},{b2:+.1f}] (k={k2}) | "
          f"per-split {len(ps)}: est {ps[:,0].min():+.1f}..{ps[:,0].max():+.1f}, CI excl 0 in {excl}/{len(ps)} (neg {int((ps[:,2]<0).sum())}, pos {int((ps[:,1]>0).sum())})")
# Contrasts with value-cluster bootstrap (paired over clusters)
def contrast(m1,m2,B=2000):
    r=np.random.default_rng(2); U=np.unique(labc[m1|m2]); idx={u:i for i,u in enumerate(U)}
    def agg(m):
        inv=np.array([idx[u] for u in labc[m]]); return np.bincount(inv,diff[m],len(U)),np.bincount(inv,minlength=len(U))
    s1,c1=agg(m1); s2,c2=agg(m2); out=[]
    for _ in range(B):
        i=r.integers(0,len(U),len(U)); out.append(s1[i].sum()/max(c1[i].sum(),1)-s2[i].sum()/max(c2[i].sum(),1))
    return np.percentile(out,[2.5,97.5])
print("contrast band shared-grouped (value clusters):",contrast(band&(fam=="shared"),band&(fam=="grouped")).round(1))
print("contrast random same-different, band (value clusters):",contrast(rnd&same&band,rnd&~same&band).round(1))
print("spectra appearing in >1 test set within an analysis, e.g. shared band:",np.mean(np.unique(spec[band&(fam=='shared')],return_counts=True)[1]>1).round(2))
