"""Figure 5: quality gain and speed-up of local resolution over global resolution, from the finished scalability runs. Writes outputs/figures/fig6_local_vs_global.pdf."""
import os, sys
import numpy as np, pandas as pd, matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
plt.rcParams.update({"pdf.fonttype": 42, "font.family": "DejaVu Serif", "axes.labelsize": 7.4, "ytick.labelsize": 7.2})
R = sys.argv[1] if len(sys.argv) > 1 else "outputs"
b = pd.read_csv(os.path.join(R, "scalability_results.csv")); b = b[(b.t0 == b.t0.max()) & (b.budget == b.budget.max()) & (b.bays <= 186)].copy()
z = pd.read_csv(os.path.join(R, "large_zones.csv")); z = z[z.bays >= 372].copy(); rows = []
for d in (b, z):
    g = d[d.method == "global"].set_index(["bays", "aligned"])
    for _, l in d[d.method == "local"].iterrows():
        G = g.loc[(l.bays, l.aligned)]; rows.append(dict(bays=int(l.bays), aligned=bool(l.aligned), margin=int(l.margin), qg=100 * (G.cost - l.cost) / G.cost, speedup=G.time / l.time))
D = pd.DataFrame(rows); sizes = sorted(D.bays.unique()); names = {31: "department", 62: "unit", 124: "wing", 186: "service", 372: "district\nhospital", 744: "large\nhospital"}
labels = [f"{s}\n{names.get(s, '')}" for s in sizes]; style = {3: ("o", "-", "#98df8a", "Margin 3"), 6: ("s", "--", "#2ca02c", "Margin 6"), 9: ("^", ":", "#006400", "Margin 9")}
fig, axes = plt.subplots(2, 2, figsize=(6.6, 5.3))
for i, al in enumerate((False, True)):
    for j, (col, ylab) in enumerate((("qg", "Quality gain (%)"), ("speedup", "Speed-up (times, log scale)"))):
        ax = axes[i, j]
        for m, (mk, ls, c, lb) in style.items():
            d = D[(D.margin == m) & (D.aligned == al)].sort_values("bays")
            if len(d): ax.plot(d.bays, d[col], marker=mk, ls=ls, color=c, ms=4.5, lw=1.1, mec="#1b5e20", mew=0.5, label=lb)
        ax.set_xscale("log"); ax.set_xticks(sizes); ax.set_xticklabels(labels, fontsize=6.3); ax.minorticks_off()
        if col == "qg": ax.axhline(0, color="#999999", lw=0.8)
        else: ax.set_yscale("log"); ax.axhline(1, color="#999999", lw=0.8)
        ax.set_title(f"{'Aligned' if al else 'Strict'} interpretation", fontsize=8.2); ax.set_ylabel(ylab)
        for s in ("top", "right"): ax.spines[s].set_visible(False)
h, l = axes[0, 0].get_legend_handles_labels(); fig.legend(h, l, loc="lower center", ncol=3, fontsize=7.4, frameon=False, bbox_to_anchor=(0.5, -0.005)); fig.tight_layout(rect=(0, 0.045, 1, 1))
os.makedirs(os.path.join(R, "figures"), exist_ok=True); fig.savefig(os.path.join(R, "figures", "fig6_local_vs_global.pdf")); print("Figure 5 written to", os.path.join(R, "figures", "fig6_local_vs_global.pdf"))
