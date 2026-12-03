#!/usr/bin/env python3
"""Command line entry point.

    python run.py data               synthetic data of one week as CSV files (data/)
    python run.py verify             re-runs one week and a small comparison and checks them against the stored results (results/)
    python run.py calibrate          calibrate the generator to the real data (data/ED_Real_Data.xlsx) and write params/
    python run.py realdata           tables of the real data (inventory and conflicts between timestamps) from data/ED_Real_Data.xlsx
    python run.py statistics         descriptive statistics of the first simulated week (numbers of the testbed section)
    python run.py experiment1        normal faults over 20 weeks and the stress test
    python run.py sensitivity        sensitivity to the assumptions of the synthetic world
    python run.py scalability        global against local resolution from 31 to 744 bays
    python run.py check              checks that every expected run, figure and saved run has finished
    python run.py bundle             zips outputs/ into outputs_bundle.zip (results) and decisions_bundle.zip (saved runs); no patient data
    python run.py summary            tables from the stored results (results/), or from a new run with --dir outputs
    python run.py figures            Figures 4, 5 and 6 (the first two re-run the first simulated week, about 10 minutes)
    python run.py all                everything above in this order

New runs are written to outputs/. Every command can be repeated: finished runs are kept and only missing ones are run.
Add --quick to a command for a short test (a few minutes for each experiment)."""
import argparse, hashlib, json, os, subprocess, sys, time

HERE = os.path.dirname(os.path.abspath(__file__)); SRC = os.path.join(HERE, "src"); OUT = os.path.join(HERE, "outputs"); PARAMS = os.path.join(HERE, "params", "generator_parameters.json")
QUICK = dict(experiment1=["--seeds-main", "1", "--main-step", "60", "--seeds-stress", "1", "--stress-step", "20"], sensitivity=["--sens-seeds", "1", "--oat-params", "1", "--sens-step", "60", "--lhs-draws", "2", "--lhs-seeds", "1"],
             scalability=[("scalability.py", ["--scales", "1,2", "--margins", "3,6", "--budgets", "20"]), ("scalability_large.py", ["--mode", "zones", "--scales", "2,3", "--margins", "3", "--budget", "20"]), ("scalability_large.py", ["--mode", "bays", "--scales", "2,3", "--margins", "3", "--budget", "20"])])
FULL_SCAL = [("scalability.py", []), ("scalability_large.py", ["--mode", "zones", "--scales", "12,24", "--margins", "3,6,9"]), ("scalability_large.py", ["--mode", "bays", "--scales", "12,24", "--margins", "3,6"])]

def params_hash(): return hashlib.sha256(open(PARAMS, "rb").read()).hexdigest()[:16] if os.path.exists(PARAMS) else None

def guard():
    """Refuses to mix results of different generator parameters."""
    os.makedirs(OUT, exist_ok=True); h = params_hash(); f = os.path.join(OUT, "params_hash.txt")
    if h is None: sys.exit("No generator parameters found. Run: python run.py calibrate")
    if os.path.exists(f) and open(f).read().strip() != h: sys.exit("The generator parameters changed since the runs in outputs/ were started. Move or delete outputs/ before running again.")
    open(f, "w").write(h)

def set_config(key, value):
    f = os.path.join(OUT, "run_config.json"); c = json.load(open(f)) if os.path.exists(f) else {}; c[key] = value; json.dump(c, open(f, "w"), indent=1)

def run(script, args, log, cwd=OUT, with_params=True):
    os.makedirs(cwd, exist_ok=True); os.makedirs(os.path.join(OUT, "logs"), exist_ok=True)
    env = dict(os.environ, PYTHONPATH=SRC + os.pathsep + os.environ.get("PYTHONPATH", ""), PYTHONUNBUFFERED="1")
    if with_params and os.path.exists(PARAMS): env["ED_PARAMS"] = PARAMS
    with open(os.path.join(OUT, "logs", log), "a", encoding="utf-8") as lg:
        lg.write(f"\n--- {time.strftime('%Y-%m-%d %H:%M:%S')} {script} {' '.join(args)}\n")
        p = subprocess.Popen([sys.executable, os.path.join(SRC, script)] + args, cwd=cwd, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
        try:
            for line in p.stdout: print(line, end="", flush=True); lg.write(line)
            p.wait()
        except KeyboardInterrupt:
            p.terminate(); p.wait(); print("\nStopped. Finished runs are saved; run the same command again to continue.", flush=True); sys.exit(130)
    return p.returncode

def do(cmd, a):
    if cmd == "calibrate":
        return run("calibrate.py", ["--data", os.path.abspath(a.data), "--min-age", str(a.min_age), "--out", os.path.join(HERE, "params")], "calibrate.log", cwd=HERE, with_params=False)
    if cmd in ("experiment1", "sensitivity"):
        guard(); quick = a.quick; workers = ["--workers", str(a.workers)]
        if cmd == "experiment1": args = ["--stages", "main,stress"] + workers + (QUICK["experiment1"] if quick else ["--seeds-main", str(a.weeks), "--seeds-stress", str(a.stress_seeds)]); set_config("experiment1", args)
        else: args = ["--stages", "oat,lhs"] + workers + (QUICK["sensitivity"] if quick else []); set_config("sensitivity", args)
        return run("study.py", args, cmd + ".log")
    if cmd == "scalability":
        guard(); steps = QUICK["scalability"] if a.quick else FULL_SCAL; set_config("scalability", steps)
        for script, args in steps:
            if run(script, args, "scalability.log"): return 1
        return 0
    if cmd == "statistics": guard(); return run("testbed_statistics.py", [], "statistics.log")
    if cmd == "bundle":
        import zipfile
        def pack(name, keep):
            f = os.path.join(HERE, name); n = 0
            with zipfile.ZipFile(f, "w", zipfile.ZIP_DEFLATED) as z:
                for root, _, files in os.walk(OUT):
                    for x in files:
                        p = os.path.join(root, x); rel = os.path.relpath(p, OUT)
                        if keep(rel): z.write(p, rel); n += 1
            print(f"Written {f} ({n} files, {os.path.getsize(f) / 1e6:.0f} MB)")
        pack("outputs_bundle.zip", lambda rel: not rel.startswith("decisions"))
        pack("decisions_bundle.zip", lambda rel: rel.startswith("decisions"))
        print("Send outputs_bundle.zip (tables, figures, run tables, reports) and keep decisions_bundle.zip (the saved runs for any later reanalysis). Neither contains patient data."); return 0
    if cmd == "check": return run("check_runs.py", [OUT], "check.log", cwd=HERE)
    if cmd == "summary": return run("summary.py", ["--dir", os.path.abspath(getattr(a, "dir", None) or OUT)], "summary.log", cwd=HERE)
    if cmd == "data": return run("generate_data.py", ["--seed", str(a.seed), "--out", os.path.abspath(a.out)], "data.log", cwd=HERE)
    if cmd == "verify": return run("verify.py", [os.path.join(HERE, "results")], "verify.log", cwd=HERE)
    if cmd == "realdata": return run("realdata.py", ["--data", os.path.abspath(a.data), "--out", OUT], "realdata.log", cwd=HERE, with_params=False)
    if cmd == "figures": guard(); return run("figure5.py", [OUT], "figures.log", cwd=HERE) or run("figures_examples.py", [OUT], "figures.log", cwd=HERE)

def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter); sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("calibrate", "realdata", "statistics", "experiment1", "sensitivity", "scalability", "check", "summary", "figures", "bundle", "data", "verify", "all"):
        p = sub.add_parser(name)
        if name in ("experiment1", "sensitivity", "scalability", "all"): p.add_argument("--quick", action="store_true")
        if name in ("experiment1", "sensitivity", "all"): p.add_argument("--workers", type=int, default=1, help="independent runs in parallel (decision times then reflect the load of the machine)")
        if name in ("experiment1", "all"): p.add_argument("--weeks", type=int, default=20); p.add_argument("--stress-seeds", type=int, default=20, help="number of stress runs (seeds 31, 32, ...)")
        if name in ("calibrate", "realdata", "all"): p.add_argument("--data", default=os.path.join(HERE, "data", "ED_Real_Data.xlsx")); p.add_argument("--min-age", type=int, default=18, help="keep only patients of this age or older")
        if name == "all": p.add_argument("--recalibrate", action="store_true")
        if name == "summary": p.add_argument("--dir", default="results", help="folder with the run files (results for the stored runs, outputs for a new run)")
        if name == "data": p.add_argument("--seed", type=int, default=11); p.add_argument("--out", default="data")
    a = ap.parse_args()
    if a.cmd != "all": sys.exit(do(a.cmd, a))
    steps = (["realdata"] if os.path.exists(a.data) else []) + (["calibrate"] if (a.recalibrate or not os.path.exists(PARAMS)) else []) + ["statistics", "experiment1", "sensitivity", "scalability", "summary", "figures", "check", "bundle"]
    for s in steps:
        print(f"\n===== {s} =====", flush=True); rc = do(s, a)
        if rc and s != "check": sys.exit(rc)
        if rc and s == "check": print("\nSome expected runs are missing. Repeat `python run.py all` to run them.", flush=True); sys.exit(rc)
    print("\nAll runs finished and checked.")

if __name__ == "__main__": main()
