# Claims Ledger: Agent Attribution, Simulated Data

Author: Malahil Ghauri. All data is simulated. Every claim below is
about simulated traces under the stated generative assumptions, never
real-world performance.

| Claim | Evidence | Status |
| --- | --- | --- |
| B0 timing only logistic regression: normal accuracy 0.992, evasive 0.020, strong evasive 0.011, five split seeds, simulated | `results/metrics.json`, `results/model_comparison.csv` | Supported, simulated |
| B3 combined random forest: normal 1.000, evasive 0.002, strong evasive 0.002, simulated | `results/metrics.json` | Supported negative result, simulated |
| B1 behaviour only random forest survives evasion better: normal 0.953, evasive 0.958, strong evasive 0.966, simulated | `results/metrics.json` | Supported, simulated |
| P4 combined plus robust logistic regression with adversarial training is the best simulated setup: normal 0.997, evasive 0.996, strong evasive 0.998, five split seeds | `results/metrics.json`, `results/model_comparison.csv` | Supported, simulated |
| Adversarial training is the main fix: combined logistic regression evasive accuracy rises from 0.872 standard to 0.993 adversarial, simulated | `results/metrics.json` | Supported, simulated |
| Robust features alone help little without adversarial training: P1 evasive 0.891 against B2 0.872, and robust features hurt tree models in standard training, simulated | `results/metrics.json` | Supported, simulated |
| Ensemble does not beat P4: P6 evasive 0.994 and strong evasive 0.979 against P4 0.996 and 0.998, simulated | `results/metrics.json` | Supported, simulated |
| Calibration does not help: evasive accuracy 0.994 uncalibrated to 0.993 calibrated, log loss 0.035 to 0.036, simulated | `results/metrics.json` calibration check | Supported negative result, simulated |
| Split seed 0 paired tests: P4 beats B0, B1, B2, B3 and P1 on evasive traces with Holm p at most 0.00073, and beats every other condition on strong evasive traces with Holm p at most 0.00049, simulated, 600 paired traces per family | `results/headline_stats.json` | Supported, simulated |
| Split seed 0 paired tests: P4 against P2, P3, P5, P6 and P7 on evasive traces is not significant after Holm correction, Holm p 0.625 to 1.0, simulated | `results/headline_stats.json` | Supported, non-significant results reported plainly |
| Failure shape at split seed 0: B0 evasive errors are actor swaps, 291 of 300 type 5 traces called type 6 and 297 of 300 type 6 traces called type 5, simulated | `results/headline_stats.json` confusion counts | Supported, simulated |
| Failure shape at split seed 0: P4 makes 3 evasive errors in 600 traces and 1 strong evasive error in 600 traces, simulated | `results/headline_stats.json` | Supported, simulated |
| Feature extraction measured 2.50 ms per simulated trace over 3,600 traces. P4 fit 0.19 seconds and predict 0.001 ms per trace at split seed 0, against P6 ensemble fit 84.21 seconds and P7 HGB fit 128.59 seconds on the shared CPU run machine, simulated data | `results/headline_stats.json`, `figures/model_comparison.png` | Supported for the recorded CPU run |
| Evasive variants change timing only, so behaviour mimicry is outside the measured scope | README limitations, `src/simulator.py` | Supported scope limit |
| Repository stays private until infohazard review, and no licence file is included | README dual-use section | Supported release state, author decision required before public release |
