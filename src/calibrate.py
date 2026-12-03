"""Calibrates the generator of the synthetic world to a table of real attendances and writes the generator parameters and a fidelity table.
Only aggregate statistics are computed and written; no record of the input file is copied.

    python calibrate.py --data data/ED_Real_Data.xlsx --min-age 18 --out params

Required columns: Arrival Timestamp, ED Exit Time, Decision to Admit Date/Time (empty when the patient was not admitted), Discharge Method,
Date and Time Seen by A Clinician and Time Clinician Assign Themselves to Encounter. The sheet named Data is read when the file has several sheets.

The department is the 31 bays of the floor plan. The real attendances exceed what 31 bays can treat, so the department is overcrowded:
patients wait in one shared queue, and a patient who has waited long enough is treated in a corridor space of a zone when one is free.
Fitted to the real data: the arrival profile, the share of attendances that use a bay, that leave without being seen and that do not use a bay,
the time from being seen to exit, the share admitted and the boarding time, and the abandonment of the queue.
Checked against the real data without being fitted: the median wait to be seen, the median time in the ED and the number of patients present."""
import argparse, json, os, subprocess, sys
import numpy as np, pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
NEEDED = ["Arrival Timestamp", "ED Exit Time", "Decision to Admit Date/Time", "Discharge Method", "Date and Time Seen by A Clinician", "Time Clinician Assign Themselves to Encounter"]
TREATED = {"treatment complete", "died in the emergency care facility"}

def load(path, min_age=None):
    if path.lower().endswith((".xlsx", ".xls")):
        sheets = pd.ExcelFile(path).sheet_names; d = pd.read_excel(path, sheet_name=("Data" if "Data" in sheets else sheets[0]))
    else: d = pd.read_csv(path)
    if min_age is not None:
        if "Age on Arrival" not in d.columns: sys.exit("The column 'Age on Arrival' is needed for --min-age")
        d = d[d["Age on Arrival"] >= min_age].reset_index(drop=True)
    miss = [c for c in NEEDED if c not in d.columns]
    if miss: sys.exit(f"Missing columns: {miss}. Found: {list(d.columns)}")
    for c in ("Arrival Timestamp", "ED Exit Time", "Decision to Admit Date/Time", "Date and Time Seen by A Clinician", "Time Clinician Assign Themselves to Encounter"): d[c] = pd.to_datetime(d[c], errors="coerce")
    return d

def real_patterns(path, min_age=None):
    d = load(path, min_age); a = d["Arrival Timestamp"]; ex = d["ED Exit Time"]; dta = d["Decision to Admit Date/Time"]; adm = dta.notna(); dm = d["Discharge Method"].fillna("missing")
    mins = lambda s: s.dt.total_seconds() / 60.0; N = len(d)
    seen = d["Date and Time Seen by A Clinician"].fillna(d["Time Clinician Assign Themselves to Encounter"]); seen_ok = seen.notna() & (seen >= a) & (ex >= seen)
    lw = dm.str.startswith("Left"); bay = ~lw & (seen_ok | adm | dm.str.lower().isin(TREATED)); nb = ~bay & ~lw
    days = (a.dt.normalize().max() - a.dt.normalize().min()).days + 1; per_day = a.dt.normalize().value_counts().sort_index().reindex(pd.date_range(a.dt.normalize().min(), a.dt.normalize().max()), fill_value=0)
    wd = per_day.groupby(per_day.index.dayofweek).mean() / per_day.mean() - 1; occ = per_day.groupby(per_day.index.dayofweek).size()
    h = a.dt.hour.value_counts().sort_index().reindex(range(24), fill_value=0); tot = mins(ex - a); ball = mins(ex - dta)[adm]; b = ball[ball > 0]
    # census of patients present on a 30 minute grid from the second day to the day before the last one
    d0 = a.dt.normalize().min(); grid = pd.date_range(d0 + pd.Timedelta(days=1), a.dt.normalize().max() - pd.Timedelta(minutes=30), freq="30min").values
    S = np.sort(a.values); E = np.sort(ex.values); present = np.searchsorted(S, grid, "right") - np.searchsorted(E, grid, "right")
    wait = mins(seen - a)[seen_ok]; stay = mins(ex - seen)[seen_ok]
    return dict(n=int(N), days=int(days), first=str(a.min()), last=str(a.max()), daily=float(N / days), hourly_share=(h / h.sum()).tolist(), hourly_ratio_10=float(h[10] / h.mean()), share_08_16=float(h[8:16].sum() / h.sum()),
                weekday_factors=[float(x) for x in wd.values], weekday_occurrences=[int(x) for x in occ.values], median_total=float(tot.median()), median_total_admitted=float(tot[adm].median()), median_total_not_admitted=float(tot[~adm].median()),
                logsd_not_admitted=float(np.log(tot[~adm][tot[~adm] > 0]).std()), mean_total=float(tot.mean()), mean_total_admitted=float(tot[adm].mean()), mean_total_not_admitted=float(tot[~adm].mean()), admitted_share=float(adm.mean()), admitted_share_bay=float(adm[bay].mean()), boarding_median=float(ball.median()), boarding_mean=float(ball.mean()),
                boarding_nonpositive=int((ball <= 0).sum()), boarding_logsd=float(np.log(b).std()), boarding_p995=float(b.quantile(0.995)),
                bay_share=float((bay | lw).mean()), left_share=float(lw.mean()), nonbay_share=float(nb.mean()), bay_users=int(bay.sum()), left=int(lw.sum()), nonbay=int(nb.sum()), seen=int(seen_ok.sum()),
                nonbay_median=float(tot[nb].median()), nonbay_logsd=float(np.log(tot[nb][tot[nb] > 0]).std()),
                seen_to_exit_median=float(stay.median()), seen_to_exit_mean=float(stay.mean()), seen_to_exit_median_not_admitted=float(stay[~adm[seen_ok]].median()), seen_to_exit_mean_not_admitted=float(stay[~adm[seen_ok]].mean()),
                seen_to_exit_median_admitted=float(stay[adm[seen_ok]].median()), seen_to_exit_mean_admitted=float(stay[adm[seen_ok]].mean()),
                wait_median=float(wait.median()), wait_mean=float(wait.mean()), left_total_median=float(tot[lw].median()),
                present_mean=float(present.mean()), present_p95=float(np.percentile(present, 95)), present_max=int(present.max()))

def measure(params, seeds, days, tmp):
    json.dump(params, open(tmp, "w")); outs = []
    for s in seeds:
        r = subprocess.run([sys.executable, os.path.join(HERE, "measure_patterns.py"), str(days), str(s)], env=dict(os.environ, ED_PARAMS=tmp), capture_output=True, text=True)
        if r.returncode: sys.exit("Simulation failed:\n" + r.stderr[-1500:])
        outs.append(json.loads(r.stdout.strip().split("\n")[-1]))
    keys = [k for k in outs[0] if not isinstance(outs[0][k], list)]; m = {k: float(np.mean([o[k] for o in outs])) for k in keys}; m["weekday_factors"] = list(np.mean([o["weekday_factors"] for o in outs], axis=0)); return m

def tune(P, real, seeds, days, tmp, iters=12, verbose=False):
    """Fits the time in the bay, the abandonment and the share admitted, for a given corridor threshold."""
    for it in range(iters):
        m = measure(P, seeds, days, tmp)
        # the medians and the means of the time in the ED are fitted together (the mean fixes the number of patients present)
        r1 = (real["median_total_not_admitted"] / m["median_total_not_admitted"] * real["mean_total_not_admitted"] / m["mean_total_not_admitted"]) ** 0.5
        r2 = (real["median_total_admitted"] / m["median_total_admitted"] * real["mean_total_admitted"] / m["mean_total_admitted"]) ** 0.5; r3 = real["logsd_not_admitted"] / m["logsd_not_admitted"]
        r4 = real["left_share"] / max(1e-4, m["left_share"]); r5 = real["admitted_share_bay"] / max(1e-4, m["admitted_share_bay"])
        if verbose: print(f"    step {it}: total not admitted {m['median_total_not_admitted']:.0f} ({real['median_total_not_admitted']:.0f}), admitted {m['median_total_admitted']:.0f} ({real['median_total_admitted']:.0f}), left {100 * m['left_share']:.1f}% ({100 * real['left_share']:.1f}%), wait {m['wait_median']:.0f} ({real['wait_median']:.0f})")
        if max(abs(r1 - 1), abs(r2 - 1), abs(r4 - 1), abs(r5 - 1)) < 0.03 and abs(r3 - 1) < 0.08: break
        P["stay_median_slots"] = round(P["stay_median_slots"] * r1 ** 0.6, 3); P["admit_stay_factor"] = round(P["admit_stay_factor"] * r2 ** 0.6, 4); P["stay_sigma"] = round(min(1.6, P["stay_sigma"] * r3 ** 0.4), 3)
        P["abandon_hazard"] = round(min(0.02, P["abandon_hazard"] * r4 ** 0.8), 5); P["admit_scale"] = round(min(0.95, P["admit_scale"] * r5), 4)
    return P, m

def loss(m, real):
    return float(np.mean([abs(m["present_mean"] / real["present_mean"] - 1), abs(m["present_p95"] / real["present_p95"] - 1), abs(m["present_max"] / real["present_max"] - 1), abs(m["wait_median"] / real["wait_median"] - 1), abs(m["median_total"] / real["median_total"] - 1)]))

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--data", default="data/ED_Real_Data.xlsx"); ap.add_argument("--min-age", type=int, default=None, help="keep only attendances of patients of this age or older")
    ap.add_argument("--out", default="params"); ap.add_argument("--seeds", type=int, default=3, help="simulated seeds per tuning step"); ap.add_argument("--days", type=int, default=29)
    ap.add_argument("--thresholds", default="12,18,24,30,36", help="corridor thresholds (slots of 5 minutes) that are tried"); ap.add_argument("--verbose", action="store_true"); a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True); real = real_patterns(a.data, a.min_age); tmp = os.path.join(a.out, "_trial.json")
    print(f"{real['n']:,} attendances, {real['first']} to {real['last']} ({real['days']} days), {real['daily']:.1f} per day; {100 * real['bay_share']:.1f}% enter the queue for a bay (of these {100 * real['left_share']:.1f}% of all attendances leave without being seen), {100 * real['nonbay_share']:.1f}% do not use a bay")
    sys.path.insert(0, HERE); from layout import ZONES
    wd = np.array(real["weekday_factors"])
    base = dict(scale=1, scale_mode="zones", daily_arrivals_per_unit=real["daily"], hourly_share=[round(x, 6) for x in real["hourly_share"]], weekday_factors=[round(1 + x, 5) for x in wd],
                bay_share=round(real["bay_share"], 4), nonbay_median_slots=round(real["nonbay_median"] / 5.0, 2), nonbay_sigma=round(real["nonbay_logsd"], 3), admit_equal=1.0, admit_scale=round(real["admitted_share_bay"], 4),
                overflow_per_zone=4, pooled_queue=True, stay_median_slots=round(real["seen_to_exit_median_not_admitted"] / 5.0, 3), stay_sigma=round(min(1.2, np.sqrt(2 * np.log(real["seen_to_exit_mean_not_admitted"] / real["seen_to_exit_median_not_admitted"]))), 3),
                admit_stay_factor=1.0, abandon_hazard=0.003, board_median_slots=round(real["boarding_median"] / 5.0 + 0.5, 3), board_sigma=round(real["boarding_logsd"], 3), board_cap_slots=int(np.ceil(real["boarding_p995"] / 5.0)))
    seeds = list(range(1, a.seeds + 1)); best = None
    for W in [int(x) for x in a.thresholds.split(",")]:
        P = dict(base, overflow_wait_slots=W); P, m = tune(P, real, seeds, a.days, tmp, verbose=a.verbose); l = loss(m, real)
        print(f"  corridor threshold {W * 5:3d} min: present mean {m['present_mean']:.1f} p95 {m['present_p95']:.0f} max {m['present_max']:.0f}, wait to be seen {m['wait_median']:.0f} min, time in the ED {m['median_total']:.0f} min, left {100 * m['left_share']:.1f}%  (mean relative error {100 * l:.1f}%)")
        if best is None or l < best[0]: best = (l, dict(P))
    P = best[1]; json.dump(P, open(os.path.join(a.out, "generator_parameters.json"), "w"), indent=1)
    final = measure(P, list(range(11, 31)), a.days, tmp); os.remove(tmp)
    pct = lambda x: f"{100 * x:.0f}\\%"; sgn = lambda v: f"{100 * v:+.1f}\\%".replace("-", "$-$")
    rows = [("Mean daily arrivals", f"{real['daily']:.0f}", f"{final['arrivals_per_day']:.0f}"), ("Hourly peak (10:00) relative to the hourly mean", f"{real['hourly_ratio_10']:.2f}", f"{final['hourly_ratio_10']:.2f}"),
            ("Share of arrivals between 08:00 and 16:00", pct(real["share_08_16"]), pct(final["share_08_16"])), ("Weekday factors (Tuesday; Sunday)", "; ".join(sgn(wd[i]) for i in (1, 6)), "; ".join(sgn(final["weekday_factors"][i]) for i in (1, 6))),
            ("Share of patients admitted", pct(real["admitted_share"]), pct(final["admitted_share"])), ("Median boarding time of admitted patients", f"{real['boarding_median']:.0f} min", f"{final['boarding_median']:.0f} min"),
            ("Median time in the ED (arrival to exit)", f"{real['median_total']:.0f} min", f"{final['median_total']:.0f} min"), ("Median time in the ED, admitted patients", f"{real['median_total_admitted']:.0f} min", f"{final['median_total_admitted']:.0f} min"),
            ("Median time in the ED, patients not admitted", f"{real['median_total_not_admitted']:.0f} min", f"{final['median_total_not_admitted']:.0f} min"),
            ("Patients who leave without being seen", pct(real["left_share"]), pct(final["left_share"])), ("Median wait from arrival to being seen", f"{real['wait_median']:.0f} min", f"{final['wait_median']:.0f} min"),
            ("Patients present: mean; 95th percentile", f"{real['present_mean']:.0f}; {real['present_p95']:.0f}", f"{final['present_mean']:.0f}; {final['present_p95']:.0f}")]
    json.dump(dict(real=real, synthetic=final, parameters=P), open(os.path.join(a.out, "fidelity.json"), "w"), indent=1)
    tex = "\\begin{tabular}{P{0.44\\textwidth}Q{0.20\\textwidth}Q{0.20\\textwidth}}\n\\toprule\n\\textbf{Pattern} & \\textbf{Real data} & \\textbf{Synthetic data} \\\\\n\\midrule\n" + "".join(f"{p} & {r} & {s} \\\\\n" for p, r, s in rows) + "\\bottomrule\n\\end{tabular}\n"
    open(os.path.join(a.out, "fidelity_table.tex"), "w", encoding="utf-8").write(tex)
    print(f"\nDepartment: {int(final['bays'])} bays in {int(final['zones'])} zones | corridor threshold {P['overflow_wait_slots'] * 5} min | bay occupancy {100 * final['occupancy']:.0f}% | patients in corridor spaces {final['corridor_mean']:.1f} on average, up to {final['corridor_max']:.0f} | queue {final['queue_mean']:.0f} on average\n")
    print(f"{'Pattern':58} {'Real':>14} {'Synthetic':>14}"); [print(f"{p:58} {r.replace(chr(92), ''):>14} {s.replace(chr(92), ''):>14}") for p, r, s in rows]
    print("\nFitted: arrival profile, shares, time from being seen to exit, share admitted, boarding, abandonment. Checked without fitting: the wait, the time in the ED, the patients present.")
    print(f"\nWritten: {a.out}/generator_parameters.json, fidelity.json, fidelity_table.tex")

if __name__ == "__main__": main()
