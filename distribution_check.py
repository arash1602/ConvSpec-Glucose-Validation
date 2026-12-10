"""Train-vs-test classifier AUC and Mahalanobis ratio for each design (results/distribution_check.json)."""
import os, json, numpy as np
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_predict, StratifiedKFold
from sklearn.metrics import roc_auc_score
os.chdir(os.path.join(os.path.dirname(os.path.abspath(__file__)), "results"))
X = np.load("../X.npy"); n = len(X); P = PCA(20, random_state=0).fit_transform((X - X.min(0)) / (X.max(0) - X.min(0)))
def auc(te):
    lab = np.zeros(n); lab[te] = 1
    p = cross_val_predict(LogisticRegression(max_iter=2000), P, lab, cv=StratifiedKFold(5, shuffle=True, random_state=0), method="predict_proba")[:, 1]
    return roc_auc_score(lab, p)
files = {"published": "res2_published.json", "label": "res2_label.json", "knn1": "res2_knn1.json"}
for m in ["random_size_matched", "knn1_corr", "knn1_snv_deriv", "knn1_pca20", "complete_thr95"]: files[m] = f"res3_{m}.json"
out = {}
for m, f in files.items():
    R = {s: v for s, v in json.load(open(f)).items() if s.startswith("seed")}; a = []; dr = []
    for v in R.values():
        te = np.array(v["te"]); tr = np.setdiff1d(np.arange(n), te); a.append(auc(te))
        mu = P[tr].mean(0); C = np.linalg.pinv(np.cov(P[tr].T)); md = lambda Z: np.sqrt(np.einsum("ij,jk,ik->i", Z - mu, C, Z - mu))
        dr.append(np.median(md(P[te])) / np.median(md(P[tr])))
    out[m] = (min(a), max(a), min(dr), max(dr)); print(f"{m:20s} AUC {min(a):.2f}-{max(a):.2f} | Mahalanobis ratio {min(dr):.2f}-{max(dr):.2f}")
json.dump(out, open("distribution_check.json", "w"), indent=1)
