# Approved short-history procedure for M4 (#421)

Approved on 2026-12-21 for 198 of the original 600 series. Keep the 402
searches and the 198 fixed decisions as separate denominators. Report their
union only as procedure coverage. The legacy name of the route is retained
for compatibility with the sealed TRAIN metadata. Never include HAVOK or a
hybrid containing it in search. The earlier Industrial hybrid is a separate
control, with explicit CPU placement and recorded exclusions for insufficient
embedding length at calibration or fit. Record the actual Ridge window.
This is not a change to the published controls, the
PAPER-08 comparison or the active timing cohort. Never replace a failed
search with a short-history model. Never count it as an evolved DAG.

Use the exact 600 keys in the pinned TRAIN seal. The official horizon H
and period S come from the M4 group. Select the route before reading any
values: for length N >= max(48, 24 + H) + 4H retain the existing full
grid. Otherwise reserve the final H observations of TRAIN solely for
assessment. Never shrink H or add Y15064 to the panel.

For a short prefix use an untuned, equal-weight mean of:

1. Seasonal repetition with period S (last observation when S = 1).
2. Direct Hankel–Ridge, stride 1, alpha 1, using the existing
   LaggedRidgeForecaster in CPU float64. Standardize on the available
   history only, using unit scale for constant prefixes; invert after
   prediction. Set W = min(12, floor((N - 2H + 1) / 2)) before fitting.
   For the earlier origin N-H this gives N-2H-W+1 >= W supervised rows.
   Reject W < 2 rather than padding, changing the horizon or consulting
   future values. Keep W across the final fresh fit.

The prefix for the diagnostic ends at N-H; only a separate call on the
full N-point TRAIN may prepare a final forecast. Do not select branches,
weights, parameters or routes on the diagnostic horizon. There is no
TEST reader here. Validate against analytic examples, the shortest
feasible series and a perturbation of the unavailable suffix. Require
all 600 official IDs exactly once and keep short-route coverage separate.
A complete routing manifest is not a forecast or score.

Generate the manifest from metadata only, using the independent seal
identity from the pinned cohort (not the raw JSON file digest):

```text
python -m benchmark.industrial.protocols.paper_m4_short --seal PANEL/seal.json --seal-sha256 SEAL_ID --out routes.json
```

The opt-in entry point is
`benchmark.industrial.experiments.paper_m4_short.short_forecast`.
It accepts the directory of sealed TRAIN prefixes, the seal object, its
independent identity, one panel ID and an explicit `role='assessment'` or
`role='final'`. It cannot replace a grid-eligible series. The CLI above
never invokes this entry point.
