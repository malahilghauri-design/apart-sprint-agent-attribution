# Abstract

When an AI agent appears in an incident, responders need to know who is
steering it. This project asks whether timing and behaviour signals
can tell three actor types apart: an agent loosely steered by a
malicious human, an agent closely steered by a malicious human, and an
agent hijacked by indirect prompt injection. Because labelled real
traces are scarce, I built a seeded simulator that generates agent
activity traces with documented assumptions about inter-action gaps,
human latency after inbound messages, action patterns, and response
lengths, with per-trace variation so the classes overlap. From 1,800
simulated traces I extracted timing features, behaviour features, and
robust features built from action sequences, ratios, and ranks instead
of raw seconds. Timing features alone reached 0.992 to 1.000 accuracy
but collapsed to 0.000 to 0.020 on evasive traces where a human
mimicked agent timing and a hijacked agent added human-like delays.
Behaviour features survived evasion at 0.958. The best combined model
kept only 0.872 under evasion. Two changes fixed this honestly:
adversarial training on a separate evasive training set with different
parameters from the untouched evasive test set, and the robust
features. Together they reached 0.997 normal accuracy, 0.996 evasive
accuracy, and 0.998 on a stronger evasive stress test. An ensemble and
probability calibration did not help beyond logistic regression. All
data is simulated, so these results show which signals break under
evasion and how to defend them in principle, not real-world
performance.
