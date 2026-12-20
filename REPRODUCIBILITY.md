# Reproducibility: Agent Attribution, Simulated Data

Author: Malahil Ghauri, BS Artificial Intelligence, The Islamia
University of Bahawalpur.

All data in this project is simulated. No real agent, user or
incident data is used. Every accuracy number describes simulated
traces under the generative assumptions in README.md.

## Exact measured scope

- Normal simulated traces: 600 per actor type for types 4, 5 and 6,
  1,800 traces, simulator seed 42, 40 to 80 actions per trace.
- Evasive simulated test traces: 300 type 5e and 300 type 6e, 600
  traces, simulator seed 123. Test only.
- Strong evasive simulated traces: 300 type 5es and 300 type 6es,
  600 traces, simulator seed 2024. Test only.
- Adversarial simulated training traces: 300 type 5et and 300 type
  6et, 600 traces, simulator seed 999, with evasion parameters
  different from the evasive test set. Train only.
- Five seed comparison: stratified 75/25 split, split seeds 0 to 4,
  450 normal test traces per split seed. Standard regime trains on
  1,350 normal traces. Adversarial regime trains on 1,350 normal
  traces plus 600 evasive training traces, 1,950 traces, with class
  weights balancing the extra traces.
- Model grid: 2 training regimes, 5 feature sets, 4 models, 40
  setups in `results/model_comparison.csv`.
- Feature sets: timing only 11, behaviour only 9, combined original
  20, behaviour plus robust 38, combined plus robust 49.
- Models: logistic regression with standard scaling, random forest
  with 300 trees and random state 0, histogram gradient boosting with
  random state 0, soft voting ensemble of the three.
- Latency and paired test scope: 11 named conditions B0 to P7
  retrained on split seed 0 by `scripts/run_stats.py`, with the same
  simulator seeds 42, 123, 999 and 2024. Paired exact McNemar tests
  compare P4 against each other condition on the same 600 evasive
  simulated traces and the same 600 strong evasive simulated traces,
  Holm correction inside each family of 10 comparisons.

## Entry points

| Step | Command | Output |
| --- | --- | --- |
| Install | `pip install -r requirements.txt` | environment |
| Full experiment | `python src/train.py` | `results/metrics.json`, `data/traces_summary.csv`, figures |
| Headline statistics | `python scripts/run_stats.py` | `results/model_comparison.csv`, `results/headline_stats.json`, `figures/model_comparison.png` |
| Tests | `python -m pytest tests/ -q` | 6 tests |

## Statistics protocol

- Five seed intervals in README are seed based 95 percent intervals:
  mean plus or minus 1.96 times standard deviation divided by square
  root of 5, clipped to 0 and 1. The evasive test set is reused
  across split seeds, so these intervals describe split seed
  variation, not fresh test sampling.
- Paired comparisons use exact McNemar tests on correctness per
  simulated trace, with Holm correction. Descriptive accuracies and
  inferential paired tests are reported separately.
- Calibration check: uncalibrated evasive accuracy 0.994 with log
  loss 0.035, calibrated 0.993 with log loss 0.036, simulated data,
  from `results/metrics.json`. Calibration did not help and is not
  used in the headline condition.

## Pins and artefacts

- `requirements.txt` lists numpy, pandas, scikit-learn, matplotlib
  and pytest with minimum versions. The headline statistics run for
  this upgrade used Python 3.12.3, scikit-learn 1.9.1, numpy 2.5.5
  and matplotlib 3.11.2.
- `data/traces_summary.csv` holds the simulated feature table for
  1,800 normal traces. `results/metrics.json` holds every five seed
  metric, per class reports for headline models, confusion matrices
  and logistic coefficients.
- The simulator is seeded and deterministic. A test checks that two
  runs with the same seed produce identical gaps and actions.

## Dual use and release state

This project publishes the defensive finding about which signals
break under evasion. It uses only synthetic data and touches no real
system. The README states the repository stays private until the
infohazard review is finished. No licence file is included, so a
licence decision by the author is required before public release.
