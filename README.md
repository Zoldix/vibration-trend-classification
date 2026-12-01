# Vibration Trend Classification and Onset Estimation

Entry for the make.fun bounty
[u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08](https://make.fun/bounty/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08)
($20 winner-take-all, free).

A deterministic Python (stdlib only) classifier for irregularly sampled
vibration series. It reads a JSON line `{"timestamps": [...], "values": [...]}` 
from `MAKEFUN_INPUT_DIR` and writes `{"label": ..., "onset_time": ...}` to
`MAKEFUN_OUTPUT_DIR`, following the program/v1 harness.

Method (see the docstring in `main.py`):
- Work in log10 space; separate low inactive "floor" readings from active
  readings at the largest value gap.
- Rules A/B/C for `insufficient_data` first, verbatim from the kit rules.
- Isolated sensor glitches are dropped for level estimation.
- `spike_recovery`: an elevated run with recovery to the earlier baseline.
- `step_stable` vs `sustained_rise`: best single level split, hinge and
  two-line fits; a rise keeps climbing after the split, a step does not.
- Onset is the midpoint of the two readings bracketing the change (the
  true onset is defined that way in the kit), with a conservative
  line-extrapolation correction for slowly emerging rises.

Verification: 8/8 public dev examples pass the kit checker; two runs are
byte-identical; a 100-case synthetic suite (20 per label) scores ~80/100.
