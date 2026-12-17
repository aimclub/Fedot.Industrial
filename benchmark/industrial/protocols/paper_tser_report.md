# TSER v2 controls and paired RMSE (PAPER-02B)

[Issue #420](https://github.com/aimclub/Fedot.Industrial/issues/420) asks
whether the Industrial graph procedure lowers regression error on the
same official splits. This PR adds fixed comparison recipes and an
offline evaluator, not new scores or a conclusion about `Q-TSER`.
It builds on the [63-dataset admission protocol](paper_tser.md) from
[#439](https://github.com/aimclub/Fedot.Industrial/pull/439).

## Comparisons fixed before scoring

| Role | Recipe | Interpretation |
|---|---|---|
| Primary competitor | aeon 1.0.0 DrCIFRegressor, 200 trees, one job, no time contract | An independent interval-based method. |
| Feature-based competitor | aeon 1.0.0 FreshPRINCERegressor, tsfresh 0.20.2 comprehensive features, 200 trees and one job | Missing optional packages must not become a substitute method. |
| Convolutional controls | aeon 1.0.0 MiniRocket (10,000 requested kernels) and MultiRocket (6,250), using their pinned feature recipes and scikit-learn 1.3.2 Ridge with fixed alpha 1 | Separate feature transforms, with the same regressor and no alpha search. The existing ROCKET + RidgeCV control is unchanged, and neither control enters graph search. |
| Previous Industrial recipe | Adaptive RBF kernel ensemble with statistical summary features, projected-gradient selection and alpha 1, pinned to Industrial `2884ac22` | Historical architecture as a versioned local control; old published or pilot scores are not its local receipts here. |
| Neural control | aeon 1.0.0 InceptionTimeRegressor with one network, 200 epochs, batch size 64 and scalar MSE; optional TensorFlow 2.16.2 | A standalone neural comparator, not evidence about replacing one graph node. Missing runtime stays unavailable. Transient checkpoints stay in a per-fit temporary directory. |
| External TS2TabPFN | [arXiv v1](https://arxiv.org/html/2608.04174v1#S5.SS2), tsfresh with TabPFN 2.5, 55 TSER datasets and 30 resamples | Reference only. Not a local score, not the official pair, and not a substitute for one. A local variant needs an explicit checkpoint digest, execution mode and admitted dataset subset. |

Use the plan's seed for stochastic controls, the same source-ordered train
objects for all methods, and no tuning on the score split. The budget and
environment are plan metadata, not claims that all algorithms cost the
same. This PR neither creates a new run plan from observed results nor
loads data, starts training or scores an official TEST.

## Pairing and acceptance

- Accept only a separately pinned exploratory, official-score plan and
  separately pinned decisions and score sources. Verify frozen method
  recipes for controls, the TSER v2 catalog and identical split identity
  and scoring source per dataset. Split-zero and unofficial-resample
  exports do not enter the local cohort by matching a dataset name.
- Require one finite prediction in the scoring object's exact order.
  Pair datasets only when both methods completed the exact same planned
  repeat seeds. Within each method, average repeats on that dataset
  before a cross-method comparison. Retain every scored repeat's raw RMSE.
- Report wins, ties and losses and paired ranks (1, 1.5, 2). For pairs
  with two positive RMSEs, report the mean and median of
  `ln(RMSE_Industrial) - ln(RMSE_control)` across equally weighted
  datasets. Negative values favor Industrial. Never average raw RMSE
  across datasets or mix leaderboards whose intersections differ.
- Keep both-zero, Industrial-zero and control-zero pairs in the ranks,
  but out of log ratios; a zero is a valid outcome, not a missing value.
  Count archive size, planned scope, both coverages, compatible pairs,
  log-ratio pairs, mismatched seeds and named omissions separately.
- Synthetic cases must catch swapped keys, short predictions, mixed
  split identities, missing or failed controls, incomplete repeats
  and a zero denominator. Compare log ratios and ranks against a hand
  calculation independently of runtime dependencies.

## Metadata commands

```text
python -m benchmark.industrial.protocols.paper_tser_controls
python -m benchmark.industrial.protocols.paper_tser_report --plan PLAN.json --plan-sha256 PLAN_PIN --locks LOCKS.json --locks-sha256 LOCK_PIN --receipts METRIC_RECEIPTS.json --evidence EVIDENCE.json --results-sha256 SERVER_PIN
```

The recipe command prints each control's `revision`, `config_sha256` and
dependency pins. A future executor can construct a control with
`paper_tser_controls.build_control(method, seed)`; it fails when an
optional package is missing or differs from its pin. This is separate
from the report, which does not import any optional estimator.

Use the [paper metadata schema](paper.md) with `task=tser`,
`source=zenodo_tser`, `release=24195386`, `cohort=exploratory`,
and `score_role=official_test`. The graph method is `industrial_dag`.
The receipt file is a JSON array with scalar `metrics.rmse` for scored
trials. For scored results the private [evidence and original export pin](paper.md)
are mandatory. Use only replayed RMSE values in comparisons. Omit `--receipts`
to inspect the plan's missing-score coverage. The caller must take
plan and lock pins from before evaluation; the report verifies their
bindings but cannot attest archive bytes or a previously unauthorized
evaluation. BoronConcentration and FloodModeling2 retain their known
previous exposure, and the rest are not presumed unseen.
