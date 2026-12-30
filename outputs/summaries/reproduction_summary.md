# Reproduction summary

| Checkpoint | Result |
| --- | --- |
| Original source and reference fingerprint checks | 87 files |
| Official data availability | 9 required CSV files |
| Cohort construction | 66 primary players; 47,877 eligible opportunities; 4,024 attributed pressures |
| Combine extraction | 32 integrated movement features across 3 drills |
| NFL movement | 47,587 first-second opportunities; 4,020 attributed pressures; 688 games |
| Two-second pre-pressure sample | 39,008 opportunities |
| Direct association checkpoints | Passed; zero primary family-corrected significant associations |
| Draft-class holdout POE error, conventional vs conventional + tracking | 2.3464 vs 2.2812 pp MAE |
| Draft-class holdout MPB error, conventional vs conventional + tracking | 9.8993 vs 10.1743 pp MAE |
| Repeated CV, POE improvement | 5 of 10 repeats |
| Supporting window and positional checks | Passed |
| Approved V5 publication | Byte-identical HTML regeneration |

Primary checkpoints passed in both Kaggle and the new local repository; the local run uses Python 3.13.1 and the original seven direct dependencies. Historical row-level reference comparisons were not performed. The local full principal empirical path was executed in successive stages, not a single cold-start invocation. These are internal reproduction checks, not independent prospective validation.
