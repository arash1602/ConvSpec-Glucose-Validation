"""Simplified Figure 1: SVR improvement over predicting the training mean, per run, with group-bootstrap 95% CIs.
Reads results/fig1_rows.csv (written by fig1.py); writes results/Fig1_simple.pdf/.png."""
import os, numpy as np, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
os.chdir(os.path.join(os.path.dirname(os.path.abspath(__file__)), "results"))
R = np.loadtxt("fig1_rows.csv", delimiter=",")            # design, svr_mae, mean_mae, diff(svr-mean), lo, hi
imp, lo, hi = -R[:, 3], -R[:, 5], -R[:, 4]                 # improvement = mean - SVR (positive = SVR better)
rows = [("Released-code\nSPXY split", [0], "#1f5fa8"), ("Random groups\n(size-matched)", [1], "#1f5fa8"),
        ("Same glucose value\nkept together", [2], "#c0582b"), ("Similar spectra kept together\n(5 label-free methods)", [3, 4, 5, 6, 7], "#c0582b")]
markers = ["o", "s", "^", "D", "v"]
fig, ax = plt.subplots(figsize=(6.8, 3.9)); y0 = np.array([4.1, 3.0, 1.9, 0.45]); spread = [0.22, 0.3, 0.3, 0.62]
for (name, ds, col), yy, sp in zip(rows, y0, spread):
    idx = np.where(np.isin(R[:, 0], ds))[0]; k = len(idx); off = np.linspace(sp, -sp, k) if k > 1 else [0]
    for j, (i, o) in enumerate(zip(idx, off)):
        m = "o"
        ax.errorbar(imp[i], yy + o, xerr=[[imp[i] - lo[i]], [hi[i] - imp[i]]], fmt=m, ms=3.2, color=col, elinewidth=0.7, capsize=0)
    fav = int((lo[idx] > 0).sum())
    ax.text(16.4, yy, f"{fav}/{k}", va="center", ha="left", fontsize=8.5, fontweight="bold", color=col)
ax.text(16.4, 4.45, "Runs favouring\nSVR (95% CI)", va="bottom", ha="left", fontsize=7, color="0.3")
ax.axvline(0, color="k", lw=1.0); ax.set_yticks(y0); ax.set_yticklabels([r[0] for r in rows], fontsize=8)
ax.set_xlim(-16, 16); ax.set_ylim(-0.3, 4.5)
ax.set_xlabel("Improvement of SVR over predicting the training mean (mg/dL)\n← mean better      SVR better →", fontsize=8)
ax.tick_params(labelsize=7.5); [ax.spines[s].set_visible(False) for s in ("top", "right")]
plt.tight_layout(); plt.savefig("Fig1_simple.pdf"); plt.savefig("Fig1_simple.png", dpi=300)
for (name, ds, _) in rows:
    idx = np.isin(R[:, 0], ds); print(name.replace("\n", " "), "| SVR %.1f-%.1f | mean %.1f-%.1f | improvement %.1f to %.1f | CI favours SVR %d/%d | favours mean %d" % (
        R[idx, 1].min(), R[idx, 1].max(), R[idx, 2].min(), R[idx, 2].max(), imp[idx].min(), imp[idx].max(), (lo[idx] > 0).sum(), idx.sum(), (hi[idx] < 0).sum()))
