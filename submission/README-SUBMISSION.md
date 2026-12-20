# Apart Research Sprint submission package

Author: Malahil Ghauri
Project: Timing Fingerprints: Telling Hijacked Agents from Human-Steered Agents
Track: 3 Attribute, with simulated Track 2 style data

All data is simulated. No real agent, user, incident or production system data is included.

## Files for Drive upload

- Apart-Report-Malahil-Ghauri.pdf: 7 page report plus Appendix A limitations and dual use, 8 pages total.
- Apart-One-Page-Card-Malahil-Ghauri.pdf: one page summary card.
- Apart-Code-and-Data-Malahil-Ghauri.zip: code, simulated data, results, figures, tests and documentation.
- abstract.md: submission abstract.
- MANIFEST-SHA256.txt: checksums for package verification.

## Headline simulated results

P4 combined plus robust logistic regression with adversarial training: normal accuracy 0.997, evasive accuracy 0.996, strong evasive accuracy 0.998, five split seeds, simulated data.

Negative results: timing only collapsed from 0.992 normal to 0.020 evasive. Combined random forest collapsed from 1.000 normal to 0.002 evasive. Ensemble and calibration did not help beyond logistic regression.

## Reproduce from zip

pip install -r requirements.txt
python src/train.py
python scripts/run_stats.py
python -m pytest tests/ -q

Public release note: keep private until infohazard review and licence decision.
