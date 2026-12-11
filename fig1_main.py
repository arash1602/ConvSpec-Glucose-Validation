"""Figure 1 (four panels): a, schematic; b, nearest-neighbour reference-value agreement (min-max-scaled features);
c, SVR and training-mean MAE per run; d, paired improvement with group-bootstrap 95% CIs. Writes results/fig1_main_values.csv."""
import os as _os; _os.chdir(_os.path.join(_os.path.dirname(_os.path.abspath(__file__)), "results"))
import json, numpy as np, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 7.5, "pdf.fonttype": 42, "axes.linewidth": 0.7})
y = np.load("../y.npy").astype(np.float32); mg = 18.02; lab = np.unique(np.round(y, 3), return_inverse=True)[1]; L = lambda k: np.load(f"../groups/grp_{k}.npy")
BLUE, AMB, GRY = "#1f5fa8", "#c0582b", "0.25"
# bands in display order (top to bottom), category index for colour/panel b
bands = [("Released-code SPXY split", "res2_published.json", lab, 0), ("Size-matched random groups", "res3_random_size_matched.json", L("random_size_matched"), 1),
         ("Reference-value groups", "res2_label.json", lab, 2), ("Euclidean NN graph", "res2_knn1.json", L("knn1"), 3),
         ("Correlation NN graph", "res3_knn1_corr.json", L("knn1_corr"), 3), ("SNV + first-derivative NN graph", "res3_knn1_snv_deriv.json", L("knn1_snv_deriv"), 3),
         ("20-PC NN graph", "res3_knn1_pca20.json", L("knn1_pca20"), 3), ("Complete linkage", "res3_complete_thr95.json", L("complete_thr95"), 3)]
rows = []
for bi, (name, f, G, ci) in enumerate(bands):
    for s, v in json.load(open(f)).items():
        if not s.startswith("seed"): continue
        te = np.array(v["te"]); yt = y[te]; es = np.abs(np.array(v["pred"]["svr"]) - yt) * mg; em = np.abs(np.array(v["pred"]["train_mean"]) - yt) * mg
        nn = np.array(v["pred"]["nn1"]); same = 100 * np.mean(np.isclose(nn, yt, atol=1e-4)); look = np.abs(nn - yt).mean() * mg
        g = G[te]; ug = np.unique(g); ib = {u: np.where(g == u)[0] for u in ug}; rng = np.random.default_rng(1)
        d = [(em[k] - es[k]).mean() for k in (np.concatenate([ib[u] for u in rng.choice(ug, len(ug))]) for _ in range(2000))]
        lo, hi = np.percentile(d, [2.5, 97.5]); rows.append((bi, ci, es.mean(), em.mean(), em.mean() - es.mean(), lo, hi, same, look))
R = np.array(rows); np.savetxt("fig1_main_values.csv", R, delimiter=",", fmt="%.3f", header="band,category,svr_mae,mean_mae,improvement,ci_lo,ci_hi,same_value_nn_pct,nn_lookup_mae")
col = lambda ci: BLUE if ci < 2 else AMB
fig = plt.figure(figsize=(7.09, 6.6))
def lab_(x, y0, l, t): fig.text(x, y0, l, fontsize=9.5, fontweight="bold", va="top"); fig.text(x + 0.027, y0 - 0.002, t, fontsize=8.2, va="top")
lab_(0.005, 0.995, "a", "Validation design (illustrative schematic)"); lab_(0.52, 0.995, "b", "Nearest-neighbour reference-value agreement")
lab_(0.005, 0.585, "c", "Prediction error"); lab_(0.585, 0.585, "d", "SVR improvement over the constant baseline")
# a
a = fig.add_axes([0.0, 0.64, 0.47, 0.32]); a.set_xlim(0, 10.4); a.set_ylim(-1.1, 6.6); a.axis("off"); r = np.random.default_rng(3)
centers = [(1.0, 1.5), (2.7, 3.0), (1.2, 4.5), (3.6, 0.9), (3.7, 4.5)]
for k, (title, x0) in enumerate([("Released-code SPXY split\nsimilar spectra on both sides", 0.15), ("Spectral-similarity grouping\nsimilar spectra kept together", 5.65)]):
    a.text(x0 + 2.35, 6.2, title, ha="center", va="center", fontsize=7.0)
    for j, (cx, cy) in enumerate(centers):
        a.add_patch(plt.Circle((cx + x0, cy), 0.72, fill=False, ls=(0, (2.5, 1.5)), lw=0.9, color="0.35"))
        pts = np.array([cx, cy]) + np.array([[-0.3, 0.22], [0.28, 0.28], [0.3, -0.25], [-0.25, -0.3]]) + r.normal(0, 0.04, (4, 2))
        for i, (px, py) in enumerate(pts):
            test = (i == 3) if k == 0 else (j in (1, 3))
            if test: a.scatter(px + x0, py, s=30, marker="s", facecolor="white", edgecolor="k", lw=0.9, zorder=3)
            else: a.scatter(px + x0, py, s=30, marker="o", facecolor="0.3", edgecolor="0.3", lw=0.6, zorder=3)
a.plot([5.2, 5.2], [0.0, 5.5], color="0.85", lw=0.8)
a.scatter([], [], s=30, marker="o", facecolor="0.3", edgecolor="0.3", label="Training spectrum"); a.scatter([], [], s=30, marker="s", facecolor="white", edgecolor="k", label="Test spectrum")
a.plot([], [], ls=(0, (2.5, 1.5)), lw=0.9, color="0.35", label="Closely similar spectra")
a.legend(loc="lower center", bbox_to_anchor=(0.5, -0.04), ncol=3, frameon=False, fontsize=6.6, handletextpad=0.3, columnspacing=0.9)
# b
b = fig.add_axes([0.63, 0.705, 0.35, 0.235]); CN = ["Released-\ncode SPXY", "Size-matched\nrandom", "Reference-\nvalue", "Spectral-\nsimilarity"]
for ci in range(4):
    s = R[R[:, 1] == ci]; c_ = col(ci); b.bar(ci, s[:, 7].mean(), color=c_, alpha=0.22, width=0.64, edgecolor=c_, lw=0.8)
    b.scatter(ci + (np.linspace(-0.2, 0.2, len(s)) if len(s) > 3 else np.zeros(len(s))), s[:, 7], s=8, color=c_, zorder=3)
    if ci == 0: b.text(ci, 104, "98.8%", ha="center", fontsize=10, fontweight="bold", color=c_)
    elif ci == 2: b.text(ci, 5, "0%\n(by design)", ha="center", fontsize=6.6, color=c_)
    else: b.text(ci, s[:, 7].max() + 4, f"{s[:,7].min():.0f}–{s[:,7].max():.0f}%", ha="center", fontsize=7.2, color=c_)
p0 = R[R[:, 1] == 0][:, 8].mean()
b.annotate(f"Copying its value:\nMAE {p0:.2f} mg/dL", xy=(0.33, 95), xytext=(1.45, 106), fontsize=7.6, fontweight="bold", color=BLUE, va="center",
           arrowprops=dict(arrowstyle="-", color=BLUE, lw=0.6))
b.set_xticks(range(4)); b.set_xticklabels(CN, fontsize=6.6); b.set_ylim(0, 118); b.set_yticks([0, 25, 50, 75, 100])
b.set_ylabel("Nearest training spectrum has\nthe same reference value (%)", fontsize=6.6)
# c and d share band layout
c = fig.add_axes([0.235, 0.075, 0.30, 0.47]); d = fig.add_axes([0.585, 0.075, 0.32, 0.47], sharey=c)
nb = len(bands); yb = {bi: nb - 1 - bi + (0 if bi < 3 else 0) for bi in range(nb)}
gap = lambda bi: 0.0 if bi < 3 else -0.8
for bi in range(nb):
    s = R[R[:, 0] == bi]; ci = int(s[0, 1]); c_ = col(ci); yy = yb[bi] + gap(bi) + np.linspace(-0.3, 0.3, len(s)) * (1 if len(s) > 3 else 0.6)
    for sv, mv, y0 in zip(s[:, 2], s[:, 3], yy): c.plot([sv, mv], [y0, y0], color="0.8", lw=0.6, zorder=1)
    c.scatter(s[:, 3], yy, marker="D", s=13, facecolor="white", edgecolor=GRY, lw=1.0, zorder=2, label="Training-mean baseline" if bi == 0 else None)
    c.scatter(s[:, 2], yy, marker="o", s=11, color=c_, zorder=3, label="SVR" if bi == 0 else None)
    d.errorbar(s[:, 4], yy, xerr=[s[:, 4] - s[:, 5], s[:, 6] - s[:, 4]], fmt="o", ms=2.6, color=c_, elinewidth=1.0, capsize=0)
    d.text(16.6, yb[bi] + gap(bi), f"{int((s[:,5]>0).sum())}/{len(s)}", color=c_, fontsize=7.2, fontweight="bold", va="center")
ticks = [yb[bi] + gap(bi) for bi in range(nb)]
c.set_yticks(ticks); c.set_yticklabels([bd[0] for bd in bands], fontsize=6.7); c.set_ylim(min(ticks) - 0.6, max(ticks) + 1.0)
for t in c.get_yticklabels()[3:]: t.set_color("0.15")
import matplotlib.transforms as mtr
c.text(-0.02, (ticks[2] + ticks[3]) / 2 - 0.12, "Spectral-similarity grouping:", transform=mtr.blended_transform_factory(c.transAxes, c.transData), ha="right", va="top", fontsize=6.6, color=AMB, style="italic")
for ax in (c, d):
    ax.axhline((ticks[2] + ticks[3]) / 2, color="0.75", lw=0.6)
    for k in range(3, 7): ax.axhline((ticks[k] + ticks[k + 1]) / 2, color="0.92", lw=0.5)
c.set_xlim(0, 26); c.set_xlabel("Test MAE (mg/dL)", fontsize=7.2); c.legend(frameon=False, fontsize=6.4, loc="upper right", bbox_to_anchor=(1.02, 1.07), ncol=2, handletextpad=0.2, columnspacing=0.8)
d.text(16.6, max(ticks) + 0.75, "CI > 0", color="0.25", fontsize=6.8, fontweight="bold", va="center"); d.axvline(0, color="k", lw=1.0); d.set_xlim(-16, 16); plt.setp(d.get_yticklabels(), visible=False); d.tick_params(axis="y", length=0)

d.set_xlabel("Training-mean MAE minus SVR MAE (mg/dL)\n← baseline better      SVR better →", fontsize=7.2)
for ax in (b, c, d): [ax.spines[s].set_visible(False) for s in ("top", "right")]; ax.tick_params(labelsize=6.6, width=0.6, length=2.5)
fig.savefig("Fig1_main.pdf"); fig.savefig("Fig1_main.png", dpi=400)
for bi, bd in enumerate(bands):
    s = R[R[:, 0] == bi]; print(f"{bd[0]:32s} SVR {s[:,2].min():.1f}-{s[:,2].max():.1f} | mean {s[:,3].min():.1f}-{s[:,3].max():.1f} | impr {s[:,4].min():+.1f}..{s[:,4].max():+.1f} | CI>0 {(s[:,5]>0).sum()}/{len(s)} | CI<0 {(s[:,6]<0).sum()} | same {s[:,7].min():.1f}-{s[:,7].max():.1f}")
