# Replaying the forecast clock

Run sh replay.sh from this directory with the existing SETU Python environment, NumPy, pandas, SciPy and requests. The replay needs the original ground and wind caches in data/raw and the archived L1 artifacts. It disables HTTP fetches. Raw station data are excluded. Use only the features.pkl generated locally by the replay.

The original evaluation used centered ground windows and wind processing that could depend on later records. The audit reconstructs decision times, checks completed bins and forward fill, uses backward ground differences and a trailing peak, and perturbs future observations. The live forecast pipeline and ledger are unchanged.

On the 5,608 shared station-times, the corrected 60-minute network recorded 532 hits and 333 false alarms at 0.1 nT/s. For 479 hits, the ground threshold was reached at least once from minute t − 59 through issue minute t. Of the remaining 53 hits, 51 came after the first crossing. The other two came a minute before the October crossing at both stations. Neither first crossing with usable history received an alarm 42–60 minutes ahead. The third storm lacked input coverage. A wind row stamped at crossing could have arrived before the last eligible issue in May under zero latency. This was not true in October. The row is a timing diagnostic and cannot identify the physical driver.

Run sh replay.sh --refit with PyTorch to add the optional CPU sensitivity fits. Separate classifiers use 22 training storms and six for cutoff selection. On the narrower panel the corrected ensemble covered three of four eligible May issues. Individual fits covered zero, one and three at their respective cutoffs. None caught October. All comparisons are retrospective and reconstructed availability cannot establish actual telemetry latency or operational performance.

The score output reports hits, false alarms, misses, correct negatives and Heidke skill. The two tuples per method correspond to the archived and revised outcomes. The verification script checks both thresholds and the future perturbations. Intermediate files are ignored by Git.

## Which alarms were early enough?

After the offline replay, run `python3 lead_windows.py` to compare 42–60 and 54–72 minutes of lead. Run `python3 prefix.py` to truncate each reconstructed history at its issue time, rebuild the inputs and compare alarms using the saved cutoffs. All 3,103 distinct storm times and 5,608 station forecasts matched within the tolerances in the script. This check assumes the reconstructed arrival times.

After the optional refits, run `python3 lead_windows.py --refit` and `python3 budgets.py`. At 0.1 nT/s the corrected ensemble shows a tradeoff across cutoffs set on negative calibration rows.

| Allowance | May issues covered | Earlier alarms in 10 available issues | Evaluation false alarms |
|---|---:|---:|---:|
| 2.5% | 0/4 | 0 | 102 |
| 5% | 3/4 | 1 | 183 |
| 7.5% | 4/4 | 7 | 389 |

The 16:05 UTC alarm at 5% falls inside the longer lead window and before the shorter one. The original three-seed ensemble misses all three October issues even at 10%. This retrospective comparison cannot pick a deployment threshold.

## Variation across training runs

After the original refits, run the following on the same saved panel. The optional extra training command uses CPU and writes seven additional prediction arrays. Both training modes regenerate the same inclusion mask.

    python3 refit.py --extra-seeds
    python3 seed_check.py

We examined seeds 4–10 after seeing the first three and the cutoff comparison. We kept the calibration allowance at 5% for the 0.1 nT/s threshold. Six additional runs covered May, and each had already alarmed on at least two of ten available earlier issues. Only seed 5 covered October, on two of three issues with no alarms on the 72 earlier issues. The earlier windows span the six hours before the corresponding lead window. Across all ten fits, seven of the eight that alarmed in the May window also alarmed earlier. Only ten earlier May issues were evaluable. All seven extra fits exceeded 5% on evaluation negatives, with 282 to 397 false alarms across 4,468 negative rows (6.3–8.9%).

Averaging the seven additional logits before fitting the cutoff covered four May issues, five of the ten earlier issues and no October issues. That ensemble recorded 558 hits and 324 false alarms overall. These fits share the same evaluation storms and do not measure variation across new events.

OpenAI Codex prepared this analysis with review and methodological input from Anthropic Claude Opus 5.6.

## Full perturbation check

After the basic replay, run `python3 perturb.py --all-issues` for all 5,608 shared station-times. This writes perturb_all.csv separately from the quick 58-row check. At every issue the script steps later wind Bz up by 5 nT, separately steps later ground Bx up by 100 nT, and tests a ground step starting strictly after minute 12. The wind check uses the reconstructed time axis. Wind histories can repeat across stations.

The wind step changed 5,129 archived probabilities at 0.1 nT/s and 2,683 at 0.3 nT/s by more than 0.000001. The lower threshold gained 21 alarms and lost 14. The higher gained 26 and lost eight. All archived ground peaks changed with the immediate step, and 5,371 with the late step. For the corrected implementation neither alarm changed on any row under perturbation or truncation. These artificial changes diagnose dependence on later data. They do not measure typical forecast errors.

## Storm omissions

After `sh replay.sh --refit`, the following checks reuse the original complete histories and the three original training seeds.

- `python3 stability.py` changes the calibration sample only. It writes cutoffs.csv.
- `python3 stability.py --train` optionally fits 132 CPU models, saves their predictions in omissions/ and writes omission_scores.csv. It keeps complete six-file sets already present. Start in a fresh checkout for a clean reproduction.
- `python3 stability.py --score` scores all saved omissions without retraining.

For each input clock, average three logits and apply a strict cutoff above the 95th percentile of negative calibration scores using the higher order statistic. A training omission removes one of 22 storms at both stations and recomputes the scaler and network. All six calibration storms remain. A calibration omission removes one of the six storms and leaves training fixed. The evaluation storms never change.

| Input and omission | May covered | May and earlier | October covered | Hits | False alarms |
| --- | ---: | ---: | ---: | ---: | ---: |
| Archived inputs, calibration | 6/6 | 2/6 | 0/6 | 493–586 | 185–356 |
| Corrected inputs, calibration | 4/6 | 3/6 | 0/6 | 480–557 | 152–329 |
| Archived inputs, training | 22/22 | 17/22 | 0/22 | 512–612 | 202–504 |
| Corrected inputs, training | 21/22 | 19/22 | 0/22 | 460–607 | 202–449 |

At 0.1 nT/s, coverage means at least one alarm 42–60 minutes before the first crossing. Earlier means over 60 and up to 420 minutes before it. Counts of hits and false alarms are ranges across omissions on 5,204 shared rows. The retrospective fits overlap and omitting data also changes minibatch order. They add no new storms. Archived inputs remain unsuitable for prospective use.

## Check the paired issue panel

Run `python3 paired_panel.py` here. Generate events10.csv, events30.csv and perturb_all.csv first using the replay commands above. Both thresholds must have exactly one row for each of the same 5,608 storm, station and time keys. The output pairs target crossing with alarm status, in that order. At cutoffs 0.20 and 0.02 the hit, false alarm, miss and correct negative counts are (532, 333, 204, 4539) and (70, 352, 64, 5122). Station rows sharing a storm and issue time need not be independent.

## Missing wind observations

Run `python3 diagnostics.py` after replay. Each of the last 12 five-minute bins records the fraction of minutes missing at least one required raw wind field. Recover the integer minute count before applying the cutoff. At most 30 missing minutes includes all 62 cases on the boundary. This keeps 5,083 of 5,608 station-times. Counting abstentions as no alarm gives 451 hits and 326 false alarms at 0.1 nT/s, and 59 hits and 289 false alarms at 0.3 nT/s.
