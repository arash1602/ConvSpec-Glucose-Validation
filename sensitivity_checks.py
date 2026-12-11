"""Sensitivity checks requested in review: (1) training-median baseline, (2) independent
nearest-neighbour lookup check, (3) nearest-training-distance balance in the matched band."""
import os as _os; _os.chdir(_os.path.join(_os.path.dirname(_os.path.abspath(__file__)), "results"))
import json, numpy as np, csv, sys
sys.path.insert(0, "../../ConvSpec/SVR&DFNN models for biomaker analysis")
X = np.load("../X.npy"); y = np.load("../y.npy"); mg = 18.02
lab = np.unique(np.round(y, 3), return_inverse=True)[1]; L = lambda k: np.load(f"../groups/grp_{k}.npy")
D = [("Released-code SPXY split", "res2_published.json", lab), ("Random groups", "res3_random_size_matched.json", L("random_size_matched")),
     ("Same glucose value", "res2_label.json", lab), ("NN graph, Euclidean", "res2_knn1.json", L("knn1")),
     ("NN graph, correlation", "res3_knn1_corr.json", L("knn1_corr")), ("NN graph, SNV+derivative", "res3_knn1_snv_deriv.json", L("knn1_snv_deriv")),
     ("NN graph, 20 PCs", "res3_knn1_pca20.json", L("knn1_pca20")), ("Complete linkage", "res3_complete_thr95.json", L("complete_thr95"))]
out = {"median_baseline": {}}
print("== 1. Training-median baseline (improvement = baseline MAE - SVR MAE, mg/dL; group bootstrap 2,000)")
for name, f, G in D:
    rows = []
    for s, v in json.load(open(f)).items():
        if not s.startswith("seed"): continue
        te = np.array(v["te"]); tr = np.setdiff1d(np.arange(len(y)), te); yt = y[te]
        es = np.abs(np.array(v["pred"]["svr"]) - yt) * mg
        emean = np.abs(y[tr].mean() - yt) * mg; emed = np.abs(np.median(y[tr]) - yt) * mg
        assert np.allclose(np.array(v["pred"]["train_mean"]), y[tr].mean(), atol=1e-4)
        g = G[te]; ug = np.unique(g); ib = {u: np.where(g == u)[0] for u in ug}; rng = np.random.default_rng(1)
        d = [(emed[k] - es[k]).mean() for k in (np.concatenate([ib[u] for u in rng.choice(ug, len(ug))]) for _ in range(2000))]
        lo, hi = np.percentile(d, [2.5, 97.5]); rows.append((es.mean(), emean.mean(), emed.mean(), emed.mean() - es.mean(), lo, hi))
    r = np.array(rows); out["median_baseline"][name] = r.tolist()
    print(f"{name:26s} SVR {r[:,0].min():.1f}-{r[:,0].max():.1f} | mean {r[:,1].min():.1f}-{r[:,1].max():.1f} | median {r[:,2].min():.1f}-{r[:,2].max():.1f} | "
          f"impr vs median {r[:,3].min():+.1f} to {r[:,3].max():+.1f} | CI>0 {int((r[:,4]>0).sum())}/{len(r)} | CI<0 {int((r[:,5]<0).sum())}")

print("\n== 2. Independent nearest-neighbour lookup check (released-code SPXY split)")
from sklearn.neighbors import NearestNeighbors
v = json.load(open("res2_published.json"))["seed0"]; te = np.array(v["te"]); tr = np.setdiff1d(np.arange(len(y)), te)
print("train/test disjoint:", len(np.intersect1d(tr, te)) == 0, "| n_train", len(tr), "n_test", len(te))
print("glucose column absent from features: max |corr(feature, y)| =", round(float(np.nanmax(np.abs([np.corrcoef(X[:, j], y)[0, 1] for j in range(X.shape[1])]))), 3),
      "| any feature identical to y:", bool(any(np.allclose(X[:, j], y) for j in range(X.shape[1]))))
chk = {}
for nm, A, B in [("raw features", X[tr], X[te]),
                 ("min-max (train stats)", (X[tr]-X[tr].min(0))/(np.ptp(X[tr],0)+1e-12), (X[te]-X[tr].min(0))/(np.ptp(X[tr],0)+1e-12))]:
    for metric in ("euclidean", "cosine"):
        idx = NearestNeighbors(n_neighbors=1, metric=metric).fit(A).kneighbors(B, return_distance=False)[:, 0]
        p = y[tr][idx]; mae = float(np.abs(p - y[te]).mean() * mg); same = float(np.mean(np.isclose(p, y[te])))
        chk[f"{nm}, {metric}"] = (mae, same); print(f"  {nm:22s} {metric:9s} MAE {mae:.2f} mg/dL | same value {100*same:.1f}%")
rng = np.random.default_rng(0); null = []
for _ in range(200):
    yp = rng.permutation(y[tr]); idx = NearestNeighbors(n_neighbors=1).fit(X[tr]).kneighbors(X[te], return_distance=False)[:, 0]
    null.append(np.abs(yp[idx] - y[te]).mean() * mg)
print(f"  label-permutation control (200 permutations of training values): MAE {np.mean(null):.1f} (range {np.min(null):.1f}-{np.max(null):.1f})")
out["nn_check"] = chk; out["nn_perm_null"] = [float(np.mean(null)), float(np.min(null)), float(np.max(null))]

print("\n== 3. Nearest-training-distance balance inside the matched band 0.062-0.164")
P = list(csv.DictReader(open("nn_distance_points.csv")))
fam = {}
for row in P:
    dd = float(row["nn_dist"])
    if 0.062 <= dd <= 0.164: fam.setdefault(row["family"], []).append(dd)
for k, vv in fam.items():
    vv = np.array(vv); print(f"  {k:10s} n={len(vv):5d} median {np.median(vv):.4f} IQR {np.percentile(vv,25):.4f}-{np.percentile(vv,75):.4f} mean {vv.mean():.4f}")
ks = list(fam)
if len(ks) == 2:
    a, b = np.array(fam[ks[0]]), np.array(fam[ks[1]]); sd = np.sqrt((a.var() + b.var()) / 2)
    print(f"  standardized mean difference ({ks[0]} - {ks[1]}): {(a.mean()-b.mean())/sd:+.2f}")
    # reweight: bin-matched (10 equal-width bins) improvement
json.dump(out, open("sensitivity_checks.json", "w"), indent=1)

print("\n== 4. Distance-balanced comparison (shared designs reweighted to the similarity-grouped distance distribution)")
yr = np.round(y, 3).astype(np.float32); y32 = y.astype(np.float32); sq = (X**2).sum(1); Dm = np.sqrt(np.maximum(sq[:, None] + sq[None] - 2 * X @ X.T, 0))
fams = {"published": ("res2_published.json", "shared"), "random_size_matched": ("res3_random_size_matched.json", "shared"),
        "knn1": ("res2_knn1.json", "grouped"), "knn1_corr": ("res3_knn1_corr.json", "grouped"), "knn1_snv_deriv": ("res3_knn1_snv_deriv.json", "grouped"),
        "knn1_pca20": ("res3_knn1_pca20.json", "grouped"), "complete_thr95": ("res3_complete_thr95.json", "grouped")}
F, Dd, Df, Lc = [], [], [], []
for m, (f, fm) in fams.items():
    for s, v in json.load(open(f)).items():
        if not s.startswith("seed"): continue
        te = np.array(v["te"]); tr = np.setdiff1d(np.arange(len(y)), te); d = Dm[np.ix_(te, tr)].min(1)
        df = (np.abs(np.array(v["pred"]["svr"]) - y32[te]) - np.abs(np.array(v["pred"]["train_mean"]) - y32[te])) * mg
        F += [fm] * len(te); Dd += list(d); Df += list(-df); Lc += list(lab[te])
F = np.array(F); Dd = np.array(Dd); Df = np.array(Df); Lc = np.array(Lc)
lo = np.quantile(Dd[F == "grouped"], .05); hi = np.quantile(Dd[F == "shared"], .95); band = (Dd >= lo) & (Dd <= hi)
S = band & (F == "shared"); Gm = band & (F == "grouped")
edges = np.quantile(Dd[Gm], np.linspace(0, 1, 11)); edges[0] -= 1e-9; edges[-1] += 1e-9
bs_, bg_ = np.digitize(Dd, edges) - 1, np.digitize(Dd, edges) - 1
w = np.zeros(len(Dd))
for b in range(10):
    ns = (S & (bs_ == b)).sum(); ng = (Gm & (bg_ == b)).sum()
    if ns: w[S & (bs_ == b)] = ng / ns
w[Gm] = 1.0
def wsmd(a, wa, b):
    ma = np.average(a, weights=wa); va = np.average((a - ma) ** 2, weights=wa); return (ma - b.mean()) / np.sqrt((va + b.var()) / 2), ma
smd0, _ = wsmd(Dd[S], np.ones(S.sum()), Dd[Gm]); smd1, mw = wsmd(Dd[S], w[S], Dd[Gm])
print(f"  band {lo:.3f}-{hi:.3f}; empty bins for shared: {[b for b in range(10) if not (S & (bs_ == b)).any()]}")
print(f"  distance SMD shared vs grouped: unweighted {smd0:+.2f}, reweighted {smd1:+.2f}; median grouped {np.median(Dd[Gm]):.4f}, weighted mean shared {mw:.4f} vs grouped {Dd[Gm].mean():.4f}")
def wboot(mask, B=2000, seed=0):
    u, inv = np.unique(Lc[mask], return_inverse=True); s = np.bincount(inv, w[mask] * Df[mask]); c = np.bincount(inv, w[mask]); r = np.random.default_rng(seed)
    est = s.sum() / c.sum(); bs = [s[i].sum() / c[i].sum() for i in (r.integers(0, len(u), len(u)) for _ in range(B))]
    return est, np.percentile(bs, [2.5, 97.5])
for nm, mk in [("shared, distance-reweighted", S), ("similarity-grouped", Gm)]:
    e, ci = wboot(mk); print(f"  {nm:28s} improvement {e:+.1f} mg/dL (95% CI {ci[0]:+.1f} to {ci[1]:+.1f}; clusters = reference values)")
    out.setdefault("balanced", {})[nm] = [float(e), float(ci[0]), float(ci[1])]
out["balanced"]["smd"] = [float(smd0), float(smd1)]
json.dump(out, open("sensitivity_checks.json", "w"), indent=1)

print("\n== 5. 100-trial tuning check (results/tuning100; same test sets as the 40-trial runs)")
import glob
def summ(v, g):
    te = np.array(v["te"]); yt = y[te]; es = np.abs(np.array(v["pred"]["svr"]) - yt) * mg; em = np.abs(np.array(v["pred"]["train_mean"]) - yt) * mg
    gg = g[te]; ug = np.unique(gg); ib = {u: np.where(gg == u)[0] for u in ug}; r = np.random.default_rng(1)
    dd = [(em[k] - es[k]).mean() for k in (np.concatenate([ib[u] for u in r.choice(ug, len(ug))]) for _ in range(2000))]
    return es.mean(), em.mean() - es.mean(), np.percentile(dd, 2.5)
t100 = {"Released-code SPXY split": ([json.load(open("tuning100/res2_published.json"))[f"seed{s}"] for s in range(3)], lab),
        "Size-matched random grouping": ([json.load(open(f"tuning100/res3_random_size_matched_s{s}.json"))[f"seed{s}"] for s in range(5)], L("random_size_matched")),
        "NN graph, Euclidean": ([json.load(open(f"tuning100/res3_knn1_s{s}.json"))[f"seed{s}"] for s in range(5)], L("knn1"))}
for nm, (runs, g) in t100.items():
    r = np.array([summ(v, g) for v in runs]); out.setdefault("tuning100", {})[nm] = r.tolist()
    print(f"  {nm:28s} SVR {r[:,0].min():.1f}-{r[:,0].max():.1f} | improvement {r[:,1].min():+.1f} to {r[:,1].max():+.1f} | CI>0 {(r[:,2]>0).sum()}/{len(r)}")
json.dump(out, open("sensitivity_checks.json", "w"), indent=1)

print("\n== 6. Direct bootstrap contrasts (reference-value clusters resampled jointly across the compared groups, 2,000 resamples)")
# rebuild random-group same/different flags with min-max-free raw-distance neighbours (as in nn_distance_ci2.py)
SAME = np.zeros(len(Dd), bool); k0 = 0
for m, (f, fm) in fams.items():
    for s, v in json.load(open(f)).items():
        if not s.startswith("seed"): continue
        te = np.array(v["te"]); tr = np.setdiff1d(np.arange(len(y)), te); nn = tr[Dm[np.ix_(te, tr)].argmin(1)]
        SAME[k0:k0 + len(te)] = yr[nn] == yr[te]; k0 += len(te)
RND = np.zeros(len(Dd), bool); k0 = 0
for m, (f, fm) in fams.items():
    for s, v in json.load(open(f)).items():
        if not s.startswith("seed"): continue
        n_ = len(v["te"]); RND[k0:k0 + n_] = (m == "random_size_matched"); k0 += n_
def contrast(maskA, wA, maskB, wB, B=2000, seed=0):
    u = np.unique(Lc[maskA | maskB]); idx = {c: i for i, c in enumerate(u)}
    ia = np.array([idx[c] for c in Lc[maskA]]); ib = np.array([idx[c] for c in Lc[maskB]])
    sa = np.bincount(ia, wA * Df[maskA], len(u)); ca = np.bincount(ia, wA, len(u)); sb = np.bincount(ib, wB * Df[maskB], len(u)); cb = np.bincount(ib, wB, len(u))
    est = sa.sum() / ca.sum() - sb.sum() / cb.sum(); r = np.random.default_rng(seed); bs = []
    for _ in range(B):
        k = r.integers(0, len(u), len(u)); bs.append(sa[k].sum() / ca[k].sum() - sb[k].sum() / cb[k].sum())
    return est, np.percentile(bs, [2.5, 97.5])
C = {}
C["band: random (unweighted) - similarity"] = contrast(S, np.ones(S.sum()), Gm, np.ones(Gm.sum()))
C["band: random (reweighted) - similarity"] = contrast(S, w[S], Gm, np.ones(Gm.sum()))
C["random: same - different value"] = contrast(RND & SAME, np.ones((RND & SAME).sum()), RND & ~SAME, np.ones((RND & ~SAME).sum()))
C["random, band: same - different value"] = contrast(RND & SAME & band, np.ones((RND & SAME & band).sum()), RND & ~SAME & band, np.ones((RND & ~SAME & band).sum()))
for k, (e, ci) in C.items(): print(f"  {k:42s} {e:+.1f} mg/dL (95% CI {ci[0]:+.1f} to {ci[1]:+.1f})")
out["contrasts"] = {k: [float(e), float(ci[0]), float(ci[1])] for k, (e, ci) in C.items()}
json.dump(out, open("sensitivity_checks.json", "w"), indent=1)
