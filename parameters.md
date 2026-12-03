# Parameters

Values used by the simulator and the framework. A slot is 5 minutes, a day has 288 slots, and day 0 of every simulated week is the calibration day. Parameters of the simulator are in `src/sim.py` and `src/layout.py`; parameters of the framework are in `src/model.py`, `src/resolve.py` and `src/analysis.py`.

## Department

Five zones with 31 bays. All zones except Resus share one waiting queue: the oldest patient in the queue takes the next free bay of any of these zones. The probability of admission is the same in every zone, because the real data contain no information on zones.

| Zone | Bays |
| --- | --- |
| Resus | 4 (direct arrivals only) |
| Main monitoring area | 12 |
| Ambulance side examination rooms | 6 |
| Central examination rooms | 4 |
| Assessment Suite | 5 |

For larger departments, `bays` multiplies the number of bays of every zone (and the corridor spaces), and `zones` repeats the whole set of zones with one shared waiting queue.

## Patient flow

The values below are those of `params/generator_parameters.json`, calibrated on the real attendances of adults (385 per day) as described in the README.

| Parameter | Value |
| --- | --- |
| Arrivals | Poisson in every slot, mean 385 per day, multiplied by the hourly share and by the weekday factor |
| Routes | 84.6% of the arrivals join the queue for a bay (2% of them go directly to Resus); 15.4% do not use a bay and leave after a lognormal time with median 22 slots and sigma 0.59 (they count only in the number of patients present) |
| Hourly share of arrivals (00:00 to 23:00) | .018 .020 .015 .015 .013 .012 .013 .016 .059 .071 .078 .071 .072 .065 .061 .061 .059 .051 .044 .042 .046 .042 .033 .024 |
| Weekday factors (Monday to Sunday) | 1.02 1.11 1.04 1.05 1.00 0.92 0.89 |
| Surge day | arrivals multiplied by 1.6 |
| Time in the bay | lognormal, median 17.1 slots, sigma 1.04, at least 3 slots; for admitted patients (probability 0.30) the time is multiplied by 0.47 and the boarding time is added |
| Boarding of admitted patients | lognormal, median 11.8 slots, sigma 1.72, at most 112 slots |
| Cleaning | a vacated bay is blocked for 2 slots |
| Closures | a free bay closes with probability 0.0015 per slot, for 6 to 30 slots |
| Patients leaving the queue unseen | every patient in the queue leaves with probability 0.00355 per slot |
| Overflow | a patient who has waited 24 slots (120 minutes) is treated in a corridor space of a zone when one is free (4 per zone) for the same time as in a bay; corridor patients are counted in the zone census but do not occupy a bay |

## Data sources

The fault rate factor `fs` is 1 under the normal faults and 3 in the stress test.

| Source | Behaviour |
| --- | --- |
| Bay sensors | every bay and slot; dropout with probability 0.03; stuck episodes of 6 to 20 slots starting with probability 0.001 fs; occupied reported as free with probability 0.02 fs; free reported as occupied with probability fs (0.01 + 0.04 zone occupancy); additional drift of 0.012 per day in the central examination rooms |
| Hospital record | reservation lead of 0, 1 or 2 slots (probabilities 0.5, 0.3, 0.2); discharge lag of 0 to 3 slots (0.3, 0.3, 0.25, 0.15); entry in a neighbouring bay with probability 0.015 fs; very late update (8 to 20 slots) with probability 0.01 fs; update missing with probability 0.10 |
| Coordinator reports | per bay and slot with probability 0.06; the reported state is 0 to 2 slots old; copies the hospital record with probability min(0.5, 0.25 fs); wrong state with probability 0.04 fs |
| Queue counts | sensor: true count plus normal noise with standard deviation 1; hospital record: count 0 to 2 slots old plus Poisson noise with mean 0.7 |
| Zone census | every 3 slots per zone; occupied count of the previous slot plus corridor patients, with an error of one patient with probability 0.1 |

Every observation carries a fault label (valid, timing, meaning, granularity or error) that is used only for evaluation.

## Framework

| Parameter | Value |
| --- | --- |
| Decision interval and window | every 30 minutes (6 slots) over a window of 2 hours (24 slots) |
| Calibration | audited sample of 10% of the observations of day 0; weight of a source and context 100 ln((1 - p) / p), with p = (errors + 1) / (n + 2) limited to 0.01 to 0.49; the strict interpretation counts timing, meaning and granularity differences as errors, the aligned interpretation counts only errors |
| Aggregation | sum of weights, halved every 2 slots of age, over the newest 6 slots; priors from the occupancy and closure rates of day 0 |
| Recommendation threshold | probability of availability of at least 0.9 |
| Dispute | a bay is disputed when its availability under the two alternatives lies on different sides of the threshold; extra weight limit 150, margin 6 slots, 3 s per solve |
| Confirmation | at most 2 requests per decision, accuracy of the simulated coordinator 0.97, weight 3.48 |
| Allowances of the aligned interpretation | reservation lead 2 slots, discharge lag 3 slots, coordinator lag 2 slots, queue record lag 2 slots, census allowance 4, queue growth at most 8 per slot and unit of the base size, queue departures at most 2 per slot |
| Local resolution | one zone with the waiting queue over a block of 6 slots with a margin of 3, 6 or 9 slots; no neighbouring zones; at most 40 rounds of the consistency check |
| Time limits | Experiment 1: 5 s per tile problem and 20 s per solve of the consistency check. Scalability: one budget per instance, 1,800 s, shared by the tile problems (each receives a fair share of the remaining time) and the consistency check (20% of the budget is kept for it); global resolution is limited to the same 1,800 s |

## Baselines

S1 statistical fusion: the aggregator above applied to all observations. S5 Bayesian filter: a hidden Markov model per bay over the 2 hour window, with bay state transitions estimated on day 0 (pseudo count 0.5) and the calibrated source reliabilities. S6 evidential fusion: Dempster's rule over the frame available, occupied, blocked, with the calibrated weights as weights of evidence.

## Seeds

Simulated weeks under the normal faults: seeds 11 to 30. Stress tests: seeds 31 to 50. Sensitivity analysis: 14 assumptions, seeds 101 to 103 (one at a time) and 201 and 202 (together). Scalability: seed 21.
