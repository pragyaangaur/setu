# Replaying the forecast clock

Run sh replay.sh from this directory with the existing SETU Python environment, NumPy, pandas, SciPy and requests. The replay needs the original ground and wind caches in data/raw and the archived L1 artifacts. It disables HTTP fetches. Raw station data are excluded. Use only the features.pkl generated locally by the replay.

The original evaluation used centered ground windows and wind processing that could depend on later records. The audit reconstructs decision times, checks completed bins and forward fill, uses backward ground differences and a trailing peak, and perturbs future observations. The live forecast pipeline and ledger are unchanged.

On the 5,608 shared station-times, the corrected 60-minute network recorded 532 hits and 333 false alarms at 0.1 nT/s. Of the hits, 479 followed an exceedance in the last hour. Neither first crossing with usable history received an alarm 42–60 minutes ahead. The third storm lacked input coverage. A wind row stamped at crossing could have arrived before the last eligible issue in May under zero latency. This was not true in October. The row is a timing diagnostic and cannot identify the physical driver.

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
