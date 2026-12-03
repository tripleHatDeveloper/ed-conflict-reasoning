"""Tables of the real data used in the testbed section: the inventory of the data provided and the conflicts between the timestamps of the same attendance.
Only aggregate statistics are written; no record and no identifier of the input file is copied.

    python realdata.py --data data/ED_Real_Data.xlsx --out outputs"""
import argparse, json, os
import numpy as np, pandas as pd

PAIRS = [("Triage End Time", "First Clinical Assessment", "Triage end", "First clinical assessment"), ("First Clinical Assessment", "Time Clinician Assign Themselves to Encounter", "First clinical assessment", "Clinician assignment"),
         ("Time Clinician Assign Themselves to Encounter", "Date and Time Seen by A Clinician", "Clinician assignment", "Time seen by a clinician"), ("Date and Time Seen by A Clinician", "Decision to Admit Date/Time", "Time seen by a clinician", "Decision to admit"),
         ("Decision to Admit Date/Time", "ED Exit Time", "Decision to admit", "ED exit")]
MISSING = [("Acuity Level", "Acuity"), ("Triage Start Time", "triage start"), ("Triage End Time", "triage end"), ("First Clinical Assessment", "first clinical assessment"), ("Time Clinician Assign Themselves to Encounter", "clinician assignment"), ("Date and Time Seen by A Clinician", "time seen by a clinician")]

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--data", default="data/ED_Real_Data.xlsx"); ap.add_argument("--out", default="outputs"); a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
    sheets = pd.ExcelFile(a.data).sheet_names if a.data.lower().endswith((".xlsx", ".xls")) else None
    d = pd.read_excel(a.data, sheet_name=("Data" if "Data" in sheets else sheets[0])) if sheets else pd.read_csv(a.data)
    for c in d.columns:
        if "time" in c.lower() or "date" in c.lower() or "timestamp" in c.lower(): d[c] = pd.to_datetime(d[c], errors="coerce")
    n = len(d); adults = int((d["Age on Arrival"] >= 18).sum()); patients = int(d["PERSON_ID"].nunique()) if "PERSON_ID" in d.columns else None; a0 = d["Arrival Timestamp"]
    miss = {nm: float(100 * d[c].isna().mean()) for c, nm in MISSING}
    conf = []
    for x, y, nx, ny in PAIRS:
        m = d[x].notna() & d[y].notna(); g = (d.loc[m, x] - d.loc[m, y]).dt.total_seconds() / 60; late = g[g > 0]
        conf.append(dict(first=nx, second=ny, n=int(len(late)), of=int(m.sum()), share=float(100 * len(late) / m.sum()), median_lateness=float(late.median()), under_15=float(100 * (late < 15).mean()), over_60=float(100 * (late > 60).mean())))
    res = dict(attendances=int(n), patients=patients, adults=adults, first=str(a0.min()), last=str(a0.max()), fields=int(d.shape[1]), missing_percent=miss, conflicts=conf,
               conflict_share_range=[min(c["share"] for c in conf), max(c["share"] for c in conf)], missing_range=[min(miss.values()), max(miss.values())])
    json.dump(res, open(os.path.join(a.out, "real_data_tables.json"), "w"), indent=1)
    f = lambda v: f"{v:,}"
    inv = ("\\begin{tabular}{P{0.20\\textwidth}P{0.37\\textwidth}P{0.33\\textwidth}}\n\\toprule\n\\textbf{Item} & \\textbf{Real data provided} & \\textbf{Required by the framework} \\\\\n\\midrule\n"
           "Source & One hospital information system & Several sources, such as sensors, the hospital record and coordinator reports \\\\\n"
           f"Unit of observation & Patient attendances: {f(n)} from {f(patients) if patients else 'n/a'} patients, {a0.min():%-d} to {a0.max():%-d %B %Y} ({f(adults)} adult attendances) & Bays and zones in time slots \\\\\n"
           f"Content & {res['fields']} patient-level fields: arrival time and mode, acuity, age, gender, triage, assessment and clinician times, decision to admit, ED exit, discharge, length of stay & Occupied, free or closed state of each bay, queue counts and zone census \\\\\n"
           "Bay-level state & Not available (the Trust reported that bed or bay occupancy by zone and the zones visited are not available) & State of each bay in each slot, with closures and cleaning \\\\\n"
           "Ground truth & None & True state of each bay, to label the observations \\\\\n"
           f"Missing values & Acuity {miss['Acuity']:.1f}\\%, triage start and end {miss['triage start']:.1f}\\%, first clinical assessment {miss['first clinical assessment']:.1f}\\%, clinician assignment {miss['clinician assignment']:.1f}\\%, time seen by a clinician {miss['time seen by a clinician']:.1f}\\% & A fact without a valid recent observation is reported as unknown \\\\\n" "\\bottomrule\n\\end{tabular}\n")
    con = ("\\begin{tabular}{P{0.25\\textwidth}P{0.25\\textwidth}R{0.16\\textwidth}R{0.08\\textwidth}R{0.12\\textwidth}}\n\\toprule\n\\textbf{Event expected first} & \\textbf{Event expected second} & \\textbf{Attendances} & \\textbf{Share} & \\textbf{Median lateness} \\\\\n\\midrule\n"
           + "".join(f"{c['first']} & {c['second']} & {f(c['n'])} of {f(c['of'])} & {c['share']:.0f}\\% & {c['median_lateness']:.0f} min \\\\\n" for c in conf) + "\\bottomrule\n\\end{tabular}\n")
    open(os.path.join(a.out, "real_data_inventory_table.tex"), "w", encoding="utf-8").write(inv); open(os.path.join(a.out, "real_data_conflicts_table.tex"), "w", encoding="utf-8").write(con)
    md = [f"# Real data: inventory and conflicts", "", f"- {f(n)} attendances ({a0.min()} to {a0.max()}), {f(adults)} adults, {f(patients) if patients else 'n/a'} patients, {res['fields']} fields",
          "- Missing values: " + ", ".join(f"{k} {v:.1f}%" for k, v in miss.items()), f"- Share of attendances with the events in an unexpected order: {res['conflict_share_range'][0]:.0f}% to {res['conflict_share_range'][1]:.0f}%", ""]
    md += ["| Event expected first | Event expected second | Attendances | Share | Median lateness (min) | Under 15 min | Over 60 min |", "| --- | --- | --- | --- | --- | --- | --- |"]
    md += [f"| {c['first']} | {c['second']} | {f(c['n'])} of {f(c['of'])} | {c['share']:.1f}% | {c['median_lateness']:.1f} | {c['under_15']:.0f}% | {c['over_60']:.0f}% |" for c in conf]
    open(os.path.join(a.out, "real_data_tables.md"), "w", encoding="utf-8").write("\n".join(md) + "\n"); print("\n".join(md))

if __name__ == "__main__": main()
