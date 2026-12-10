"""Cambridge ConvSpec glucose SVR validation audit (G4 reproducibility study, 2026-12-07).
Pipeline and search space copied from ConvSpec SVR.py / AnalyticsFunctions.py (commit 706ac03).
All preprocessing, feature removal, scaling, PCA and Optuna tuning are fit on training data only;
for grouped designs the inner tuning split is also grouped."""
import os as _os; _os.chdir(_os.path.join(_os.path.dirname(_os.path.abspath(__file__)), "results"))  # run from anywhere; inputs ../X.npy ../y.npy ../groups/
import sys, json, numpy as np, optuna
from sklearn.svm import SVR
from sklearn.model_selection import GroupShuffleSplit
from scipy.cluster.hierarchy import linkage, fcluster
sys.path.insert(0, "../../ConvSpec/SVR&DFNN models for biomaker analysis")
import AnalyticsFunctions as AF
optuna.logging.set_verbosity(optuna.logging.WARNING)
X = np.load("../X.npy").astype(np.float32); y = np.load("../y.npy").astype(np.float32)
NT = int(sys.argv[2]) if len(sys.argv) > 2 else 40

def pipe(Xa, ya, Xb, p, final=False):
    A, B, _, _ = AF.move_avg(Xa.copy(), Xb.copy(), ya, ya, window_size=2 * p["window_size"] + 1)
    A, B, _, _ = AF.remove_high_variance_and_normalize(A, B, ya, ya, p["remove_feat_ratio"])
    A, B, _, _ = AF.pca(A, B, ya, ya, n_components=p["n_components"])
    kw = dict(kernel=p["SVR_kernel"], C=p["SVR_c"], epsilon=p["SVR_epsilon"], gamma=p["SVR_gamma"])
    # released SVR.py: max_iter=10000 during tuning, no limit for the final model
    return (SVR(**kw) if final else SVR(**kw, max_iter=10000)).fit(A, ya).predict(B)

def tune(Xtr, ytr, inner, seed):
    itr, iva = inner
    def obj(t):
        p = dict(window_size=t.suggest_int("window_size", 100, 200), remove_feat_ratio=t.suggest_float("remove_feat_ratio", .15, .2),
                 n_components=t.suggest_int("n_components", 5, 100), SVR_kernel=t.suggest_categorical("SVR_kernel", ["linear", "rbf"]),
                 SVR_c=t.suggest_float("SVR_c", 300, 400, log=True), SVR_epsilon=t.suggest_float("SVR_epsilon", .04, .05, log=True),
                 SVR_degree=t.suggest_int("SVR_degree", 1, 4), SVR_gamma=t.suggest_float("SVR_gamma", 5, 10, log=True))
        pr = pipe(Xtr[itr], ytr[itr], Xtr[iva], p); return float(np.sqrt(np.mean((pr - ytr[iva]) ** 2)))
    s = optuna.create_study(direction="minimize", sampler=optuna.samplers.TPESampler(seed=seed)); s.optimize(obj, n_trials=NT)
    return s.best_params

def nn1(Xtr, ytr, Xte):
    lo, hi = Xtr.min(0), Xtr.max(0); A = (Xtr - lo) / (hi - lo + 1e-12); B = (Xte - lo) / (hi - lo + 1e-12)
    d = (B ** 2).sum(1)[:, None] + (A ** 2).sum(1)[None] - 2 * B @ A.T; return ytr[d.argmin(1)]

def evaluate(tr, te, inner_fn, seed, groups):
    p = tune(X[tr], y[tr], inner_fn(tr), seed)
    out = {"svr": pipe(X[tr], y[tr], X[te], p, final=True), "train_mean": np.full(len(te), y[tr].mean()), "nn1": nn1(X[tr], y[tr], X[te])}
    res = {"pred": {k: v.tolist() for k, v in out.items()}, "te": te.tolist()}
    for k, pr in out.items():
        e = pr - y[te]; g = groups[te]; ug = np.unique(g); rng = np.random.default_rng(0); bs = []
        for _ in range(1000):
            s = rng.choice(ug, len(ug)); idx = np.concatenate([np.where(g == u)[0] for u in s]); bs.append(np.abs(e[idx]).mean())
        res[k] = dict(mae=float(np.abs(e).mean()), mae_ci=[float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))],
                      rmse=float(np.sqrt((e ** 2).mean())), r=float(np.corrcoef(pr, y[te])[0, 1]) if pr.std() > 0 else None)
    return dict(params=p, n_train=int(len(tr)), n_test=int(len(te)), n_test_groups=int(len(np.unique(groups[te]))), **res)

label_g = np.unique(np.round(y, 3), return_inverse=True)[1]
# label-free groups: connected components of the 1-nearest-neighbour graph (grp_knn1.npy)
groupings = {"label": label_g, "knn1": np.load("../groups/grp_knn1.npy")}
import os
if sys.argv[1] not in groupings: groupings[sys.argv[1]] = np.load(f"../groups/grp_{sys.argv[1]}.npy")
mode = sys.argv[1]; R = {}
if mode == "published":
    # SPXY split exactly as SVR.py (deterministic), inner SPXY 15 %, three Optuna seeds
    n = len(X); D = None
    Xtr_, Xte_, ytr_, yte_ = AF.custom_train_test_split(X, y, 0.3, "SPXY")
    # recover indices
    key = {tuple(np.round(r, 6)): i for i, r in enumerate(X)}
    tr = np.array([key[tuple(np.round(r, 6))] for r in Xtr_]); te = np.array([key[tuple(np.round(r, 6))] for r in Xte_])
    def inner(trn):
        a, b, _, _ = AF.custom_train_test_split(X[trn], y[trn], 0.15, "SPXY")
        k2 = {tuple(np.round(r, 6)): i for i, r in enumerate(X[trn])}
        return np.array([k2[tuple(np.round(r, 6))] for r in a]), np.array([k2[tuple(np.round(r, 6))] for r in b])
    shared = len(set(label_g[tr]) & set(label_g[te])); R["split_info"] = dict(test_labels_also_in_train=int(np.isin(label_g[te], label_g[tr]).sum()), n_test=len(te))
    for seed in range(3): R[f"seed{seed}"] = evaluate(tr, te, inner, seed, label_g)
else:
    g = groupings[mode]
    for seed in [int(x) for x in _os.environ.get('SEEDS','0,1,2,3,4').split(',')]:  # SEEDS=0 etc. runs one split
        tr, te = next(GroupShuffleSplit(1, test_size=0.3, random_state=seed).split(X, y, g))
        def inner(trn, g=g, seed=seed):
            a, b = next(GroupShuffleSplit(1, test_size=0.15, random_state=100 + seed).split(trn, groups=g[trn])); return a, b
        R[f"seed{seed}"] = evaluate(tr, te, inner, seed, g)
        R[f"seed{seed}"]["test_labels_also_in_train"] = int(np.isin(label_g[te], label_g[tr]).sum())
_sfx = ("_s" + _os.environ["SEEDS"].replace(",", "")) if "SEEDS" in _os.environ else ""
json.dump(R, open(f"res3_{mode}{_sfx}.json", "w"), indent=1, default=float); print("done", mode)
