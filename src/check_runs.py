"""Checks that every expected run of the study has finished. Exits with status 1 if something is missing.
The expected runs follow the settings recorded in run_config.json (the full design if no quick run was started)."""
import argparse, json, os, sys
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

def read(folder, name):
    p = os.path.join(folder, name); return pd.read_csv(p) if os.path.exists(p) else None

def expected_study(cfg):
    import study
    ap = argparse.Namespace(seeds_main=20, seeds_stress=1, sens_seeds=3, oat_params=len(study.PARAMS), lhs_draws=24, lhs_seeds=2, main_step=1, stress_step=1, sens_step=4)
    def apply(args):
        names = {"--seeds-main": "seeds_main", "--seeds-stress": "seeds_stress", "--sens-seeds": "sens_seeds", "--oat-params": "oat_params", "--lhs-draws": "lhs_draws", "--lhs-seeds": "lhs_seeds", "--main-step": "main_step", "--stress-step": "stress_step", "--sens-step": "sens_step"}
        for i, x in enumerate(args):
            if x in names: setattr(ap, names[x], int(args[i + 1]))
    for k in ("experiment1", "sensitivity"):
        if k in cfg: apply(cfg[k])
    T = study.build_tasks(ap); return {st: {t["key"] for t in v} for st, v in T.items()}, ap

def scal_expected(cfg):
    steps = cfg.get("scalability") or [("scalability.py", []), ("scalability_large.py", ["--mode", "zones", "--scales", "12,24", "--margins", "3,6,9"]), ("scalability_large.py", ["--mode", "bays", "--scales", "12,24", "--margins", "3,6"])]
    out = {}
    for script, args in steps:
        g = lambda k, d: (args[args.index(k) + 1] if k in args else d)
        if script == "scalability.py": name, scales, margins = "scalability_results.csv", g("--scales", "1,2,4,6"), g("--margins", "3,6,9")
        else: name, scales, margins = f"large_{g('--mode', 'bays')}.csv", g("--scales", "12,24"), g("--margins", "3,6")
        out[name] = ([31 * int(s) for s in scales.split(",")], [int(m) for m in margins.split(",")])
    return out

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("folder", nargs="?", default="outputs"); a = ap.parse_args(); folder = a.folder
    cfg = json.load(open(os.path.join(folder, "run_config.json"))) if os.path.exists(os.path.join(folder, "run_config.json")) else {}
    ok = True; exp, args = expected_study(cfg); print(f"Checking {os.path.abspath(folder)}\n")
    print(f"{'Run file':28} {'expected':>9} {'finished':>9} {'missing':>8}")
    for st in ("main", "stress", "oat", "lhs"):
        d = read(folder, f"runs_{st}.csv"); have = set(d.key) if d is not None else set(); miss = sorted(exp[st] - have); extra = sorted(have - exp[st])
        print(f"{'runs_' + st + '.csv':28} {len(exp[st]):9d} {len(have & exp[st]):9d} {len(miss):8d}" + (f"   (other runs in file: {len(extra)})" if extra else ""))
        if miss: ok = False; print("   missing:", ", ".join(miss[:8]) + (" ..." if len(miss) > 8 else ""))
        if d is not None and len(d):
            bad = [c for c in ("nonopt_tiles_s", "nonopt_tiles_a", "unverified_s", "unverified_a") if c in d and d[c].sum() > 0]
            if bad: print("   note: " + ", ".join(f"{c} = {int(d[c].sum())}" for c in bad))
    for name, (sizes, margins) in scal_expected(cfg).items():
        d = read(folder, name); need = [(b, al, "global", None) for b in sizes for al in (False, True)] + [(b, al, "local", m) for b in sizes for al in (False, True) for m in margins]
        if d is None: print(f"{name:28} {len(need):9d} {0:9d} {len(need):8d}"); ok = False; continue
        if name == "scalability_results.csv": d = d[(d.t0 == d.t0.max()) & (d.budget == d.budget.max())] if len(d) else d
        have = {(int(r.bays), bool(r.aligned), r.method, (int(r.margin) if r.method == "local" else None)) for r in d.itertuples()}; miss = [n for n in need if n not in have]
        print(f"{name:28} {len(need):9d} {len(need) - len(miss):9d} {len(miss):8d}")
        if miss: ok = False; print("   missing:", ", ".join(f"{b} bays {'aligned' if al else 'strict'} {me}{'' if m is None else ' margin ' + str(m)}" for b, al, me, m in miss[:6]) + (" ..." if len(miss) > 6 else ""))
        if "tiles_nonopt" in d and d.get("tiles_nonopt") is not None and d.tiles_nonopt.sum() > 0: print(f"   note: tile problems that stopped at their time share: {int(d.tiles_nonopt.sum())} (the affected results are marked in the summary)")
    have_stats = os.path.exists(os.path.join(folder, "testbed_statistics.json")); print(f"{'testbed_statistics.json':28} {1:9d} {int(have_stats):9d} {int(not have_stats):8d}"); ok = ok and have_stats
    dec = set(f[:-7] for f in os.listdir(os.path.join(folder, "decisions")) if f.endswith(".pkl.gz")) if os.path.isdir(os.path.join(folder, "decisions")) else set(); need = exp["main"] | exp["stress"]
    print(f"{'decisions/ (main, stress)':28} {len(need):9d} {len(dec & need):9d} {len(need - dec):8d}"); ok = ok and not (need - dec)
    figs = [f for f in ("fig4_meaning_example.pdf", "fig5_bay_status.pdf", "fig6_local_vs_global.pdf") if not os.path.exists(os.path.join(folder, "figures", f))]
    print(f"{'figures (3 files)':28} {3:9d} {3 - len(figs):9d} {len(figs):8d}" + ("   missing: " + ", ".join(figs) if figs else "")); ok = ok and not figs
    print(f"{'real_data_tables.json':28} (written by `python run.py realdata` when the data are present: {'yes' if os.path.exists(os.path.join(folder, 'real_data_tables.json')) else 'not found'})")
    print("\nAll expected runs have finished." if ok else "\nSome expected runs are missing."); sys.exit(0 if ok else 1)

if __name__ == "__main__": main()
