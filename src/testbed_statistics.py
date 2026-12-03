"""Descriptive statistics of the first simulated week (seed 11, days 1 to 7): arrivals and the routes of the patients, patients present, patients in bays and in corridor spaces,
occupancy by zone, the waiting queue, blocked bays and the observations by source and fault label. Writes testbed_statistics.json and testbed_statistics.md in the current folder."""
import json, sys, os
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import evaluation as R
import sim
from sim import SLOTS_DAY

w, df, tab = R.setup_run(11); L = w["L"]; D = SLOTS_DAY; T = w["T"]; ndays = w["days"] - 1
occ = w["occ"][:, D:]; blk = w["blk"][:, D:]; q = np.array(w["q"])[D:]; avail = (occ == 0) & (blk == 0); corr = np.asarray(w["corr"])[:, D:]
pat = [p for p in w["pat"] if p[4] >= D]; ab = [p for p in w["aband"] if p[0] >= D]; nb = [t for t in w["nonbay"] if t >= D]
n_cor = sum(1 for p in pat if len(p) >= 6); n_bay = len(pat) - n_cor
arrivals = float(np.asarray(w["arr"])[D:].sum() / ndays)
nbd = np.maximum(1, np.random.default_rng(11 + 77).lognormal(np.log(sim.NB_MED), sim.NB_SD, len(nb)))
starts = [p[4] for p in pat] + [t0 for t0, t1 in ab] + nb; ends = [p[4] + p[3] + p[2] for p in pat] + [t1 for t0, t1 in ab] + [t + d for t, d in zip(nb, nbd)]
S = np.sort(np.array(starts, float)); E = np.sort(np.array(ends, float)); grid = np.arange(D, T); present = np.searchsorted(S, grid, "right") - np.searchsorted(E, grid, "right")
in_bays = occ.sum(axis=0); in_corr = corr.sum(axis=0); mon = L.bays_of[1]; names = [str(z).rsplit("_", 1)[0] if str(z)[-1].isdigit() else str(z) for z in L.zones]
kinds = {0: "Sensors: bay presence", 1: "Hospital record: bay assignment", 2: "Coordinator: availability report", 3: "Sensors: queue count", 4: "Hospital record: queue count", 5: "Hospital record: zone census"}
labs = {0: "correct", 1: "timing", 2: "meaning", 3: "granularity", 4: "error"}
t = df[df.t >= D].groupby(["kind", "lab"]).size().unstack(fill_value=0)
for c in labs:
    if c not in t.columns: t[c] = 0
t = t[sorted(labs)]; t.columns = [labs[c] for c in t.columns]; t.index = [kinds[i] for i in t.index]; t["total"] = t.sum(axis=1)
zone_occ = {}
for z, n in enumerate(names): zone_occ.setdefault(n, []).append(float(occ[L.bays_of[z]].mean()))
res = dict(bays=int(L.n_bays), zones=len(names), days=int(ndays), arrivals_per_day=arrivals, patients_in_bays_per_day=n_bay / ndays, patients_in_corridor_spaces_per_day=n_cor / ndays, left_without_being_seen_per_day=len(ab) / ndays, not_using_a_bay_per_day=len(nb) / ndays,
           patients_present_mean=float(present.mean()), patients_present_p95=float(np.percentile(present, 95)), patients_present_max=int(present.max()),
           patients_in_bays_mean=float(in_bays.mean()), patients_in_bays_p90=float(np.percentile(in_bays, 90)), patients_in_bays_max=int(in_bays.max()), patients_in_corridor_mean=float(in_corr.mean()), patients_in_corridor_max=int(in_corr.max()),
           mean_occupancy_by_zone_type={k: float(np.mean(v)) for k, v in zone_occ.items()}, bay_occupancy=float(occ.mean()), first_monitoring_area_without_available_bay=float((avail[mon].sum(axis=0) == 0).mean()),
           blocked_share_of_bay_slots=float(blk.mean()), queue_mean=float(q.mean()), queue_mean_by_day=[float(q[k * D:(k + 1) * D].mean()) for k in range(ndays)], queue_max=int(q.max()),
           observations_total=int(t["total"].sum()), observations_by_source_and_label={k: {c: int(v) for c, v in r.items()} for k, r in t.iterrows()})
json.dump(res, open("testbed_statistics.json", "w"), indent=1)
md = ["# Descriptive statistics of the first simulated week (seed 11, days 1 to 7)", "", f"- Bays: {res['bays']} in {res['zones']} zones",
      f"- Arrivals per day: {arrivals:.0f}, of which {res['patients_in_bays_per_day']:.0f} are placed in a bay, {res['patients_in_corridor_spaces_per_day']:.0f} are treated in a corridor space, {res['left_without_being_seen_per_day']:.0f} leave without being seen and {res['not_using_a_bay_per_day']:.0f} do not use a bay",
      f"- Patients present in the department: mean {res['patients_present_mean']:.1f}, 95th percentile {res['patients_present_p95']:.0f}, maximum {res['patients_present_max']}",
      f"- Patients in bays: mean {res['patients_in_bays_mean']:.1f}, 90th percentile {res['patients_in_bays_p90']:.0f}, maximum {res['patients_in_bays_max']}; in corridor spaces: mean {res['patients_in_corridor_mean']:.1f}, maximum {res['patients_in_corridor_max']}",
      f"- Mean bay occupancy {100 * res['bay_occupancy']:.0f}%; by zone type: " + ", ".join(f"{k} {100 * v:.0f}%" for k, v in res["mean_occupancy_by_zone_type"].items()),
      f"- First monitoring area without an available bay in {100 * res['first_monitoring_area_without_available_bay']:.0f}% of the slots", f"- Waiting queue: mean {res['queue_mean']:.1f} (daily means {min(res['queue_mean_by_day']):.1f} to {max(res['queue_mean_by_day']):.1f}), maximum {res['queue_max']}",
      f"- Blocked bay slots: {100 * res['blocked_share_of_bay_slots']:.1f}%", "", f"## Observations by source and fault label ({res['observations_total']:,} in total)", "", "| Source and observation | Correct | Timing | Meaning | Granularity | Error | Total |", "| --- | --- | --- | --- | --- | --- | --- |"]
for k, v in res["observations_by_source_and_label"].items(): md.append(f"| {k} | " + " | ".join(f"{int(v[c]):,}" for c in ("correct", "timing", "meaning", "granularity", "error", "total")) + " |")
open("testbed_statistics.md", "w", encoding="utf-8").write("\n".join(md) + "\n"); print("\n".join(md))
