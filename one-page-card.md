# One-page card

**Title:** Timing Fingerprints: Telling Hijacked Agents from
Human-Steered Agents

**Author:** Malahil Ghauri, BS Artificial Intelligence, The Islamia
University of Bahawalpur, Pakistan

**Track:** 3 Attribute (with simulated Track 2 style data)

**Question:** Can timing and behaviour signals distinguish a hijacked
agent (indirect prompt injection) from a closely human-steered agent
and a loosely supervised agent, and do the signals survive evasion?

**Method:** Seeded trace simulator, 600 traces per actor type (4, 5,
6), 40 to 80 actions each, documented generative assumptions,
per-trace jitter so classes overlap. Evasive test variants: human
mimicking agent timing, hijacked agent adding human-like delays, 300
traces each, plus a stronger evasive stress test. Adversarial
training uses a separate evasive training set with different
parameters, so the test stays honest. Features: 11 timing, 9
behaviour, 29 robust sequence, ratio, and rank features. Models:
logistic regression, random forest, gradient boosting, and a
soft-voting ensemble, stratified split, five seeds.

**Key result:** Timing-only accuracy 0.992 to 1.000 collapses to 0.000
to 0.020 under evasion. Behaviour-only accuracy 0.946 to 0.953
survives evasion at 0.958. The best combined model kept only 0.872
under evasion. Adversarial training plus robust features fixed this:
0.997 normal accuracy, 0.996 evasive, 0.998 on the stronger stress
test. The ensemble and calibration did not help beyond logistic
regression. Timing fingerprints are brittle; training data that shows
evasive timing, plus order and ratio features, decide robustness.

**Limitations:** All data is simulated; assumptions may not match real
agents. Evasive variants change timing only, not behaviour, and
adversarial training only covers the evasion styles simulated here.
Types 1 to 3 are out of scope. Needs validation on collected or
reconstructed real traces.

**Dual use:** Defensive finding only; no real systems touched;
repository stays private until infohazard review.
