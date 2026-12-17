# Matched first-generation forecast recipes (PAPER-08)

[Issue #426](https://github.com/aimclub/Fedot.Industrial/issues/426),
`Q-RECIPE`. Base: PAPER-00 (#433, `8e9e9f6f`).
The authorized work is implementation and synthetic verification;
there are no benchmark measurements here.

The historical protocol snapshot SHA-256 is
`ef0bd51bf9f05b90259aad5bb02bc0c47ccdc8768aa2232c51112266598177dc`.
The versioned grid, not the old local scripts, is the runtime source:

| Forecast architecture | Initial learning rates | Batch sizes |
|---|---|---|
| DeepAR | 0.0003, 0.001 | 16, 32, 64 |
| InceptionTime | 0.001, 0.003 | 16, 32, 64 |
| ResNet-1D | 0.001, 0.003 | 16, 32, 64 |

A task is one series, horizon and sealed set of chronological origins,
with one context, network profile, seed, device and time budget.
Evaluate each of the 18 configurations exactly once on each of two
predeclared early TRAIN origins. Rank by mean point RMSE across both
origins. A configuration missing either successful score is ineligible;
if an architecture has no eligible configuration the screened arm is
incomplete. Break equal scores by preferring 0.001/32, then the lower
rate, then the smaller batch. A frozen recipe binds architecture and
task plus source plan; it contains only scalar configuration, never
weights, epoch checkpoints or an optimizer. All screened variants
receive the same map, including a variant with transfer if introduced
later. The fixed control deliberately keeps 0.001/32.

## Time boundaries and refit

The runner verifies both the independent plan pin and the bytes of a
local `forecast-train.npy` containing only the admitted univariate
TRAIN release. The screening target windows precede the assessment
windows, none overlaps by horizon, and all end inside TRAIN. A model
receives a private prefix ending just before its forecast origin; it
cannot see the assessment labels or later rows through a view.

At each origin, one or two trailing internal windows, separate from the
forecast being scored, select the epoch using point RMSE. Require at
least `max(48, context + horizon)` points before the internal validation
windows. Use AdamW and ReduceLROnPlateau with the historical fresh policy:
30–150 epochs, patience 24, scheduler patience 7, factor 0.5,
relative threshold 0.001, grace 5 after a rate reduction and floor 1e-6.
The earliest exact RMSE minimum fixes the epoch. Reinitialize network,
optimizer and preprocessing, and replay the recorded LR schedule up to
that epoch on every complete window from the full available prefix.
There is no checkpoint or donor used for this refit. Both arms use the
same forecast anchors, loss, device, epoch policy and refit procedure.

## Comparisons and costs

Run the same fixed single-architecture anchors at every new origin.
Record forecast values, RMSE, MASE (whose denominator comes from
the TRAIN prefix and is missing when zero or without seasonal pairs),
and candidate status. Pair only on the same architecture and origin.
Each arm has the same total fit
time cap; all attempted screening work, including failed attempts,
is charged to the screened arm before its assessment. Preserve
timeouts/failures and coverage. The wall-cost limit is checked before
and after each job; it cannot preempt a running fit. If one arm is
incomplete, report coverage and diagnostics, not a complete paired
comparison. This fixed-anchor comparison does not imply a gain for a
whole evolution or any form of weight reuse.

## Code and verification

- `paper_forecast_recipes`: frozen plan, grid, selection and
  configuration-only receipt. No new defaults in Industrial.
- `paper_forecast_refit`: reuse Industrial's DeepARModule,
  InceptionBlock, 1D residual blocks and shared TrainingSession for the
  fixed forecast anchors. No dependence on the archived Python scripts.
- `paper_forecast_recipe_run`: one opt-in executor for the two arms.
  After separate authorization, call
  `run_on_train(root, asset, plan, plan_sha256)` on the checked
  `LocalAsset`. It accepts a pinned TRAIN artifact, not a dataset
  split loader. A hash binds bytes; it does not attest a release's role.
- Synthetic unit checks cover all 18 combinations on both origins,
  failed trials, ties, recipe sharing and digest checks, no future input,
  full refit with a fresh normalization/network and complete windows,
  and equal-budget coverage with screening costs. No benchmark or
  official TEST execution is part of this PR.
