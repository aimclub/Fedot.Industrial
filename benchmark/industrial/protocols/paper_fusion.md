# Matched OOF fusion comparison (PAPER-06)

[Issue #424](https://github.com/aimclub/Fedot.Industrial/issues/424),
`Q-FUSION`: does the combiner change quality on the same branch
forecasts? This PR is based on PAPER-00 (#433, `8e9e9f6f`).
It adds an offline comparison for frozen predictions; it neither runs nor
changes branch models, their catalog, or the production search. A future
run needs a trusted producer of the nested OOF predictions; an ordinary
outer-fold export from PAPER-05 is not automatically suitable.

| Task | Fixed control and comparisons | Paired metrics |
|---|---|---|
| TSC | Arithmetic mean; log pool (floor 1e-12); convex weights selected by OOF log loss; logistic regression (C=1) | Accuracy, balanced accuracy, log loss |
| TSER | Arithmetic mean; convex weights selected by OOF RMSE; Ridge (alpha=1) | RMSE and MAE |
| TSF | Arithmetic mean and Ridge (alpha=1, one model across steps of a single series) | RMSE, MAE and absolute error by horizon step |

The same two or three branch identities, revisions, class order, and
coordinates are used by every combiner. Reuse the current quarter-step
weight grid and tie rule in `late_fusion`. Do not select a winning
method or retune hyperparameters on the score role. The report retains
methods that lose to the mean and signed differences (method minus
mean) on the same assessment rows. Across-dataset intervals require a
separately sealed panel; this one-case report does not treat folds,
forecast offsets or time points as independent replicates.

## Pinned roles and input schema

Prepare a JSON plan from the trusted TRAIN/split receipts. Pin its
canonical SHA-256 independently using PAPER-00 `identity`.
It declares `version: industrial_paper_fusion_plan@1`,
`role: train_only`, `task`, `dataset`, `train_sha256`,
`split_sha256`, `producer_sha256`, `branches` (ordered
`{id, graph_sha256}` records), `classes`, `horizon`,
`train_length`, `tuning` (ordered blocks), and `assessment`
(one block). For TSC/TSER, set `horizon` and `train_length` to
null. For TSER/TSF, set `classes` to an empty array.

- **TSC/TSER:** a block declares `{fit, keys}`, both lists of
  distinct nonnegative object keys. Base branch OOF fits and predicted
  rows stay inside assessment-fit, with no row in its own branch fit.
  OOF predictions cover assessment-fit exactly once. Assessment keys
  and assessment-fit are disjoint. Every TSC target block covers the
  declared classes. Rare-class folds without complete support are
  rejected, rather than producing a differently defined metric.
- **TSF:** one artifact is one series and one assessment origin.
  Each block declares `{origin}`. Positions are zero-based; an origin
  k uses fit prefix `[0,k)` and predicts `[k,k+h)`. The fixed
  positive horizon h applies to all branches and windows. Use at least
  two ordered, non-overlapping tuning windows; their target intervals
  must end at or before the assessment origin. Assessment also ends
  within the independently pinned TRAIN length. There is no fitting
  on the assessment targets, on later windows, or on external series.

The single local file `fusion-oof.json` has `version:
industrial_paper_fusion_oof@1`, `role: train_only`, `plan_sha256`,
`tuning` and `assessment`. In each block, targets are
`target: {keys, values}`. The ordered `predictions` array contains
`{id, graph_sha256, fit, keys, classes, values}` for every branch.
For TSF only, the prediction's `fit` is the exclusive endpoint
of the observed prefix, not an array. Values in TSC are normalized
probability rows; other tasks use finite scalar vectors. No silent
reordering, aggregation of duplicates, renormalization at admission
or fallback to a different learned method.

## Execution and acceptance

`paper_fusion.compare_saved(root, asset, plan, plan_sha256)` checks the
independent plan pin and the local artifact's byte SHA-256, then parses
with the repository's duplicate-safe parser. `asset` is a
`LocalAsset` named `fusion-oof.json`. These checks verify binding
and consistency, not that an untrusted producer really fitted on the
rows it claims. This API has no path to dataset loaders or official TEST.

The combiner receives assessment branch predictions but never assessment
targets. Only completed predictions are passed to metrics. The audit
records source hashes, object and branch identities, selected parameters,
predictions, matched coverage and differences against the mean. Invalid,
incomplete or misaligned artifacts cannot emit partial comparative metrics.

- Add `paper_fusion_artifact` for the manifest, exact alignment,
  task policies and asset boundary, and `paper_fusion` for the scorer.
- Reuse `late_fusion.combine_predictions`, probability loss and
  existing estimator settings. No changes to `late_fusion`, DAG
  runtime, or search defaults are required.
- Synthetic unit checks: ordered IDs/classes, duplicate/missing OOF
  keys, absent class, invalid probabilities, pinned/duplicated JSON,
  changed graph/fit scope, chronological cutoff, changed horizon, and
  a hand-calculated log loss. Perturb assessment labels: learned
  parameters and predictions must stay the same even though metrics change.
