"""Figures 4 and 5 of the paper, from the first simulated week (seed 11), which is run again here:
   fig4_meaning_example.pdf   one bay over 17 slots in which the hospital record shows the bay as occupied before the patient arrives (a difference in meaning)
   fig5_bay_status.pdf        bay status at one decision slot of day 6 in truth and under Repair (strict interpretation) and the full framework (aligned interpretation)
The slot and the bay are chosen by the script (the example with the most illustrative difference); outputs/figures/figures_examples.json lists what was chosen, for the captions.
    python figures_examples.py OUTDIR"""
import json, os, sys, time
import numpy as np, matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import evaluation as R
from sim import K_SOC, K_IT, K_CO, LAB_OK, LAB_SEM, LAB_ERR, SLOTS_DAY
from resolve import resolve_local, dispute_analysis
plt.rcParams.update({"pdf.fonttype": 42, "font.family": "DejaVu Sans"})
OUT = sys.argv[1] if len(sys.argv) > 1 else "outputs"; FIG = os.path.join(OUT, "figures"); os.makedirs(FIG, exist_ok=True)
W, STEP, TAU = R.W, R.STEP, R.TAU
w, df, tab = R.setup_run(11); L = w["L"]; D = SLOTS_DAY; sizes = [len(b) for b in L.bays_of]
SAVED = os.path.join(OUT, "decisions", "main_11.pkl.gz"); _saved = None
if os.path.exists(SAVED):                       # the decisions of the finished run are reused; nothing is solved again
    import gzip, pickle; _saved = {r["t0"]: r for r in pickle.load(gzip.open(SAVED))["decisions"]}
def decisions(t0s):
    if _saved is not None: return [_saved[t] for t in t0s if t in _saved]
    res = []
    for t0 in t0s:
        a = t0 - W + 1; sub = df[(df.t >= a) & (df.t <= t0)].reset_index(drop=True); rec = dict(t0=t0); tid = sub.set_index("id").t
        for name, al in (("s", False), ("a", True)):
            Rm, st = resolve_local(L, sub, a, t0, al, ks=0, kt=3, bt=6); recent = [e for e in Rm if tid.loc[e] >= t0 - STEP + 1][:20]
            disp, expl = dispute_analysis(L, sub, a, t0, al, Rm, recent); rec.update({f"R_{name}": Rm, f"disp_{name}": disp, f"expl_{name}": expl, f"stats_{name}": st})
        res.append(rec)
    return res
grid = list(range(D + W - 1, w["T"], STEP)); meta = {}

# ---- Figure 4: a difference in meaning (days 1 to 3)
t0s = [t for t in grid if t < 4 * D]; res = decisions(t0s); best = None
for rec in res:
    a = rec["t0"] - W + 1; sub = df[(df.t >= a) & (df.t <= rec["t0"])]
    sem = sub[(sub.kind == K_IT) & (sub.lab == LAB_SEM) & sub.id.isin(rec["R_s"]) & ~sub.id.isin(rec["R_a"])]
    for bay, g in sem.groupby("s"):
        ts = sorted(g.t.values); span = [t for t in ts if t <= ts[0] + 3]
        if len(span) < 2: continue
        lo = ts[0] - 6; win = df[(df.s == bay) & (df.t >= lo) & (df.t < lo + 17) & df.kind.isin([K_SOC, K_IT, K_CO])]
        err = int(((win.kind == K_SOC) & (win.lab == LAB_ERR)).sum()); score = len(span) * 10 + min(err, 3)
        if lo >= a and lo + 16 <= rec["t0"] and (best is None or score > best[0]): best = (score, rec, bay, lo)
if best is None: sys.exit("No example of a difference in meaning was found in days 1 to 3")
_, rec, bay, lo = best; slots = np.arange(lo, lo + 17); win = df[(df.s == bay) & (df.t >= lo) & (df.t < lo + 17) & df.kind.isin([K_SOC, K_IT, K_CO])]
fig, ax = plt.subplots(figsize=(7.2, 3.1)); occ = w["occ"][bay, lo:lo + 17]; rows = {K_SOC: 2.0, K_IT: 1.0, K_CO: 0.0}; names = {K_SOC: "Sensor", K_IT: "Hospital record", K_CO: "Coordinator report"}
for i, s in enumerate(slots): ax.add_patch(Rectangle((s - 0.5, 2.55), 1, 0.45, facecolor="#d9d9d9" if occ[i] else "white", edgecolor="#808080", linewidth=0.6))
ax.text(lo - 0.9, 2.78, "Truth", ha="right", va="center", fontsize=8.5)
removed_meaning = []
for _, r in win.iterrows():
    y = rows[int(r.kind)]; occupied = (r.v == 1) if r.kind != K_CO else (r.v == 2); kept_by_a = r.id not in rec["R_a"]; removed_s = r.id in rec["R_s"]
    if r.lab == LAB_SEM and removed_s and kept_by_a: col, mk = "#d62728", "o"; removed_meaning.append(int(r.t))
    elif r.lab == LAB_ERR: col, mk = "#7f7f7f", "s"
    else: col, mk = "black", "o"
    ax.scatter([r.t], [y], s=46, marker=mk, facecolors=(col if occupied else "white"), edgecolors=col, linewidths=1.3, zorder=3)
for k, n in names.items(): ax.text(lo - 0.9, rows[k], n, ha="right", va="center", fontsize=8.5)
ax.set_xlim(lo - 0.6, lo + 16.6); ax.set_ylim(-0.6, 3.1); ax.set_yticks([]); ax.set_xticks(slots[::2]); ax.set_xlabel("Time slot", fontsize=8.5); ax.tick_params(axis="x", labelsize=8)
for sp in ("left", "right", "top"): ax.spines[sp].set_visible(False)
leg = [("reports occupied", "black", True), ("reports free", "black", False)]
h = [plt.Line2D([], [], marker="o", ls="", markersize=6.5, markerfacecolor=f if fill else "white", markeredgecolor=f) for _, f, fill in leg] + [plt.Line2D([], [], marker="o", ls="", markersize=6.5, markerfacecolor="#d62728", markeredgecolor="#d62728"), plt.Line2D([], [], marker="s", ls="", markersize=6.5, markerfacecolor="#7f7f7f", markeredgecolor="#7f7f7f")]
fig.legend(h, ["reports occupied", "reports free", "valid, removed under strict, retained under aligned", "erroneous"], loc="lower center", ncol=2, fontsize=7.6, frameon=False, bbox_to_anchor=(0.55, -0.01))
fig.subplots_adjust(left=0.2, right=0.985, top=0.98, bottom=0.34); fig.savefig(os.path.join(FIG, "fig4_meaning_example.pdf")); plt.close(fig)
sens_err = sorted(int(t) for t in win[(win.kind == K_SOC) & (win.lab == LAB_ERR)].t)
meta["figure4"] = dict(bay=int(bay), zone=str(L.zones[int(L.zone_of[bay])]), first_slot=int(lo), last_slot=int(lo + 16), record_meaning_slots=sorted(removed_meaning), sensor_error_slots=sens_err)

# ---- Figure 5: bay status at one decision slot of day 6
t5 = [t for t in grid if 6 * D <= t < 7 * D]; res5 = decisions(t5); out, avail, truth_state = R.run_strategies_ext(w, df, res5); sc = None
for o, rec in zip(out, res5):
    r2 = R.an.rec_set(o["S2"]["P1"], o["S2"]["P2"], o["S2"]["n"], TAU, False); r4 = R.an.rec_set(o["S4"]["P1"], o["S4"]["P2"], o["S4"]["n"], TAU, True); a = o["avail"]
    d4 = (o["S4"]["P1"] >= TAU) != (o["S4"]["P2"] >= TAU); w2 = int((r2 & ~a).sum()); w4 = int((r4 & ~a).sum()); score = (w2 > 0) * 100 + (d4.sum() > 0) * 50 + int((r2 != r4).sum()) * 20 + min(int(r2.sum()), 6) * 5 + w4        # prefer a slot with wrong recommendations, disputed bays and a difference between the configurations
    if sc is None or score > sc[0]: sc = (score, rec["t0"], r2, r4, d4, a, w2, w4)
_, t0, r2, r4, d4, a, w2, w4 = sc; occ_t = w["occ"][:, t0]; blk_t = w["blk"][:, t0]; truth = np.where(occ_t == 1, "occupied", np.where(blk_t == 1, "closed", "available"))
zones = ["Resus", "Monitoring area", "Ambulance side rooms", "Central rooms", "Assessment Suite"]; C = dict(occ="#d62728", ava="#2ca02c", none="#d9d9d9", clo="#8c564b", dis="#ff7f0e", unk="#9467bd")
starts = np.concatenate([[0], np.cumsum(sizes)]); fig, ax = plt.subplots(figsize=(6.4, 6.6)); ax.set_xlim(-8.6, 14.6); ax.set_ylim(-5.0, 33.2); ax.invert_yaxis(); ax.set_aspect("equal"); ax.axis("off")
def panel(y0, title, mode):
    ax.text(-8.4, y0, title, fontsize=10, va="center", ha="left")
    for z, n in enumerate(sizes):
        y = y0 + 1.1 + z * 1.22; ax.text(-0.35, y + 0.5, zones[z], ha="right", va="center", fontsize=8.6)
        for k in range(n):
            b = starts[z] + k; label = None
            if mode == "truth": col = C["occ"] if truth[b] == "occupied" else (C["clo"] if truth[b] == "closed" else C["ava"])
            else:
                r = r2 if mode == "repair" else r4; col = C["ava"] if r[b] else (C["dis"] if (mode == "full" and d4[b]) else C["none"])
                if r[b] and truth[b] != "available": label = "x"
            ax.add_patch(Rectangle((k * 1.0 + 0.05, y + 0.05), 0.9, 0.9, facecolor=col, edgecolor="none"))
            if label: ax.text(k + 0.5, y + 0.52, label, ha="center", va="center", fontsize=11, fontweight="bold")
panel(0.0, "Ground truth", "truth"); panel(8.9, "Repair (strict interpretation)", "repair"); panel(17.8, "Full framework (aligned interpretation)", "full")
legd = [("available / recommended", C["ava"]), ("not recommended", C["none"]), ("disputed", C["dis"]), ("unknown", C["unk"]), ("occupied (truth)", C["occ"]), ("closed or cleaning (truth)", C["clo"])]
for i, (lab, col) in enumerate(legd):
    cx = [-8.3, 1.4][i // 3]; cy = 26.9 + (i % 3) * 1.15; ax.add_patch(Rectangle((cx, cy), 0.9, 0.62, facecolor=col, edgecolor="none")); ax.text(cx + 1.15, cy + 0.32, lab, va="center", fontsize=8.0)
ax.text(-8.4, 30.6, f"Decision slot {t0} (day 6). A cross marks a bay recommended as available that is not.", fontsize=7.8, va="center", ha="left")
fig.subplots_adjust(left=0.01, right=0.99, top=0.995, bottom=0.005); fig.savefig(os.path.join(FIG, "fig5_bay_status.pdf")); plt.close(fig)
zn = lambda m: {zones[z]: int(m[starts[z]:starts[z + 1]].sum()) for z in range(len(sizes)) if m[starts[z]:starts[z + 1]].sum()}
meta["figure5"] = dict(decision_slot=int(t0), recommended_repair=int(r2.sum()), wrong_repair=int((r2 & ~a).sum()), wrong_repair_by_zone=zn(r2 & ~a), recommended_full=int(r4.sum()), wrong_full=int((r4 & ~a).sum()), wrong_full_by_zone=zn(r4 & ~a), disputed_full=int(d4.sum()), disputed_by_zone=zn(d4), disputed_truth=[str(truth[b]) for b in np.where(d4)[0]])
json.dump(meta, open(os.path.join(FIG, "figures_examples.json"), "w"), indent=1); print(json.dumps(meta, indent=1))
