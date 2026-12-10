"""Rebuild the label-free group assignments in groups/ (deterministic)."""
import os, numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial.distance import cdist, squareform
from scipy.cluster.hierarchy import linkage, fcluster
from sklearn.decomposition import PCA
os.chdir(os.path.dirname(os.path.abspath(__file__))); os.makedirs("groups", exist_ok=True)
X = np.load("X.npy"); n = len(X)
def comps(D):
    D = D.copy(); np.fill_diagonal(D, np.inf); nn = D.argmin(1)
    return connected_components(coo_matrix((np.ones(n), (np.arange(n), nn)), shape=(n, n)), directed=False)[1]
def snv(A): return (A - A.mean(1, keepdims=True)) / A.std(1, keepdims=True)
sq = (X**2).sum(1); De = np.sqrt(np.maximum(sq[:, None] + sq[None] - 2 * X @ X.T, 0))
G = {"knn1": comps(De), "knn1_corr": comps(cdist(X, X, "correlation"))}
S = np.diff(snv(X), axis=1); G["knn1_snv_deriv"] = comps(cdist(S, S))
P = PCA(20, random_state=0).fit_transform((X - X.min(0)) / (X.max(0) - X.min(0))); G["knn1_pca20"] = comps(cdist(P, P))
D = cdist(X, X); Dn = D.copy(); np.fill_diagonal(Dn, np.inf); thr = np.percentile(Dn.min(1), 95)
G["complete_thr95"] = fcluster(linkage(squareform(D, checks=False), "complete"), thr, "distance")
s = np.bincount(G["knn1"]); perm = np.random.default_rng(0).permutation(n)
G["random_size_matched"] = np.repeat(np.arange(len(s)), s)[np.argsort(perm)]
for k, g in G.items(): np.save(f"groups/grp_{k}.npy", g); print(k, len(np.unique(g)), "groups, max size", np.bincount(np.unique(g, return_inverse=True)[1]).max())
