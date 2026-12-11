"""Supplementary Figure 1: pooled improvements (training-mean MAE minus SVR MAE) with reference-value-cluster 95% CIs,
read from results/nn_distance_ci2.txt and results/sensitivity_checks.json."""
import os as _os; _os.chdir(_os.path.join(_os.path.dirname(_os.path.abspath(__file__)), "results"))
import re, json, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 7.5, "pdf.fonttype": 42, "axes.linewidth": 0.7})
T = {}
for line in open("nn_distance_ci2.txt"):
    m = re.match(r"(.+?)\s+pooled ([+-][\d.]+) .*value-cluster CI \[([+-][\d.]+),([+-][\d.]+)\]", line)
    if m: T[m.group(1).strip()] = [-float(m.group(2)), -float(m.group(4)), -float(m.group(3))]  # sign flip: improvement = mean - SVR
B = json.load(open("sensitivity_checks.json"))["balanced"]
BLUE, AMB = "#1f5fa8", "#c0582b"
rows = [("A  Common distance range (0.062–0.164)", None, None),
        ("Size-matched random grouping", T["matched band: shared designs"], BLUE),
        ("Random grouping, distance-reweighted", B["shared, distance-reweighted"], BLUE),
        ("Spectral-similarity grouping", T["matched band: similarity-grouped"], AMB),
        ("B  Random grouping, by neighbour's value", None, None),
        ("Same reference value", T["random: same-value neighbour"], BLUE),
        ("Different reference value", T["random: different-value neighbour"], AMB),
        ("C  As B, within the common distance range", None, None),
        ("Same reference value", T["random, matched band: same-value"], BLUE),
        ("Different reference value", T["random, matched band: different-value"], AMB)]
fig = plt.figure(figsize=(6.5, 3.4)); ax = fig.add_axes([0.40, 0.2, 0.40, 0.77]); n = len(rows); yt, yl = [], []
for i, (nm, v, c) in enumerate(rows):
    yy = n - 1 - i
    if v is None: fig.text(0.01, 0.2 + 0.77 * (yy + 0.6) / n, nm, ha="left", va="center", fontsize=7.2, fontweight="bold"); continue
    ax.errorbar(v[0], yy, xerr=[[v[0] - v[1]], [v[2] - v[0]]], fmt="o", ms=4, color=c, elinewidth=1.1, capsize=2)
    ax.text(14.5, yy, f"{v[0]:+.1f} ({v[1]:+.1f} to {v[2]:+.1f})".replace("-", "\u2212"), va="center", fontsize=6.8); yt.append(yy); yl.append(nm)
ax.set_yticks(yt); ax.set_yticklabels(yl, fontsize=7); ax.axvline(0, color="k", lw=0.9); ax.set_xlim(-6, 14); ax.set_xticks([-5, 0, 5, 10]); ax.set_ylim(-0.6, n - 0.4)
ax.set_xlabel("Training-mean MAE minus SVR MAE (mg/dL; pooled, 95% CI)\n← baseline better      SVR better →", fontsize=8.2); ax.tick_params(labelsize=8)
[ax.spines[s].set_visible(False) for s in ("top", "right")]
fig.savefig("SFig1.pdf"); fig.savefig("SFig1.png", dpi=400)
for nm, v, c in rows: print(nm, v)
