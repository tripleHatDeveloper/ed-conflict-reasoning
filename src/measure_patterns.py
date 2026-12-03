"""Simulates the department with the parameters in ED_PARAMS and prints, as JSON, the patterns that are compared with the real data.
Usage: python measure_patterns.py DAYS SEED"""
import os, sys, json
import numpy as np
SRC = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, SRC)
import sim

def patterns(days, seed):
    D = sim.SLOTS_DAY; w = sim.simulate(days, seed=seed, lam0=0.5); L = w["L"]; T = w["T"]
    arr = np.asarray(w["arr"])[D:].reshape(-1, D); per_day = arr.sum(1); hr = arr.reshape(len(arr), 24, 12).sum(2).sum(0)
    wk = {}; [wk.setdefault((k + 1) % 7, []).append(per_day[k]) for k in range(len(per_day))]; wd = [float(np.mean(wk[i]) / per_day.mean() - 1) for i in range(7)]
    rng3 = np.random.default_rng(seed + 77)
    pat = [p for p in w["pat"] if p[4] >= D]                              # (admitted, boarding, stay, wait, arrival slot) of the patients placed in a bay
    ab = [p for p in w["aband"] if p[0] >= D]; nb = [t for t in w["nonbay"] if t >= D]
    nbd = np.maximum(1, rng3.lognormal(np.log(sim.NB_MED), sim.NB_SD, len(nb)))      # time in the ED of patients who do not use a bay (slots)
    stay = np.array([p[2] for p in pat]); wait = np.array([p[3] for p in pat]); admf = np.array([p[0] for p in pat]); bd = np.array([p[1] for p in pat])
    total_bay = (stay + wait) * 5.0; total_ab = np.array([(t1 - t0) for t0, t1 in ab]) * 5.0; total_nb = nbd * 5.0
    tot = np.concatenate([total_bay, total_ab, total_nb]); adm = np.concatenate([admf, np.zeros(len(ab) + len(nb), bool)]); n_all = len(tot)
    # census on a 30 minute grid from day 1: all patients present, patients using a bay (waiting or in a bay)
    grid = np.arange(2 * D, T, 6)
    def conc(st, en):
        st = np.sort(np.asarray(st, float)); en = np.sort(np.asarray(en, float)); return np.searchsorted(st, grid, "right") - np.searchsorted(en, grid, "right")
    s_bay = [p[4] for p in pat]; e_bay = [p[4] + p[3] + p[2] for p in pat]; s_ab = [t0 for t0, t1 in ab]; e_ab = [t1 for t0, t1 in ab]; s_nb = nb; e_nb = [t + d for t, d in zip(nb, nbd)]
    present = conc(s_bay + s_ab + s_nb, e_bay + e_ab + e_nb); present_bay = conc(s_bay + s_ab, e_bay + e_ab)
    q = np.array(w["q"])[2 * D:]; occ = w["occ"][:, 2 * D:]; inb = occ.sum(0)
    boarding = (bd[admf] * 5.0)
    return dict(bays=int(L.n_bays), zones=len(L.zones), arrivals_per_day=float(per_day.mean()), hourly_ratio_10=float(hr[10] / hr.mean()), share_08_16=float(hr[8:16].sum() / hr.sum()), weekday_factors=wd,
                median_total=float(np.median(tot)), median_total_admitted=float(np.median(tot[adm])), median_total_not_admitted=float(np.median(tot[~adm])), logsd_not_admitted=float(np.log(tot[~adm][tot[~adm] > 0]).std()),
                mean_total=float(tot.mean()), mean_total_admitted=float(tot[adm].mean()), mean_total_not_admitted=float(tot[~adm].mean()), admitted_share=float(adm.sum() / n_all), admitted_share_bay=float(admf.mean()), boarding_median=float(np.median(boarding)), boarding_mean=float(boarding.mean()),
                bay_user_share=float(len(pat) / n_all), left_share=float(len(ab) / n_all), nonbay_share=float(len(nb) / n_all),
                wait_median=float(np.median(wait) * 5), wait_mean=float(wait.mean() * 5), seen_to_exit_median=float(np.median(stay) * 5), seen_to_exit_mean=float(stay.mean() * 5),
                seen_to_exit_median_admitted=float(np.median(stay[admf]) * 5), seen_to_exit_median_not_admitted=float(np.median(stay[~admf]) * 5), seen_to_exit_logsd_not_admitted=float(np.log(stay[~admf] * 5.0).std()),
                total_bay_median=float(np.median(total_bay)), left_total_median=float(np.median(total_ab)) if len(ab) else 0.0,
                present_mean=float(present.mean()), present_p95=float(np.percentile(present, 95)), present_max=int(present.max()), present_bay_mean=float(present_bay.mean()), present_bay_p95=float(np.percentile(present_bay, 95)), present_bay_max=int(present_bay.max()),
                occupancy=float(occ.mean()), in_bays_mean=float(inb.mean()), corridor_mean=float(np.asarray(w["corr"])[:, 2 * D:].sum(0).mean()), corridor_max=int(np.asarray(w["corr"])[:, 2 * D:].sum(0).max()), treated_present_mean=float((inb + np.asarray(w["corr"])[:, 2 * D:].sum(0)).mean()), treated_present_max=int((inb + np.asarray(w["corr"])[:, 2 * D:].sum(0)).max()), queue_mean=float(q.mean()), queue_p95=float(np.percentile(q, 95)), queue_max=float(q.max()), n_patients=int(n_all))

if __name__ == "__main__":
    print(json.dumps(patterns(int(sys.argv[1]) if len(sys.argv) > 1 else 15, int(sys.argv[2]) if len(sys.argv) > 2 else 1)))
