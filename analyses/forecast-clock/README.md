# Replaying the forecast clock

Run sh replay.sh from this directory with the existing SETU Python environment, NumPy, pandas, SciPy and requests. The replay needs the original ground and wind caches in data/raw and the archived L1 artifacts. It disables HTTP fetches. Raw station data are excluded. Use only the features.pkl generated locally by the replay.

The original evaluation used centered ground windows and wind processing that could depend on later records. The audit reconstructs decision times, checks completed bins and forward fill, uses backward ground differences and a trailing peak, and perturbs future observations. The live forecast pipeline and ledger are unchanged.

On the 5,608 shared station-times, the corrected 60-minute network recorded 532 hits and 333 false alarms at 0.1 nT/s. Of the hits, 479 followed an exceedance in the last hour. Neither first crossing with usable history received an alarm 42–60 minutes ahead. The third storm lacked input coverage. A wind row stamped at crossing could have arrived before the last eligible issue in May under zero latency. This was not true in October. The row is a timing diagnostic and cannot identify the physical driver.

Run sh replay.sh --refit with PyTorch to add the optional CPU sensitivity fits. Separate classifiers use 22 training storms and six for cutoff selection. On the narrower panel the corrected ensemble covered three of four eligible May issues. Individual fits covered zero, one and three at their respective cutoffs. None caught October. All comparisons are retrospective and reconstructed availability cannot establish actual telemetry latency or operational performance.

The score output reports hits, false alarms, misses, correct negatives and Heidke skill. The two tuples per method correspond to the archived and revised outcomes. The verification script checks both thresholds and the future perturbations. Intermediate files are ignored by Git.

OpenAI Codex prepared this analysis with review and methodological input from Anthropic Claude Opus 5.6.
