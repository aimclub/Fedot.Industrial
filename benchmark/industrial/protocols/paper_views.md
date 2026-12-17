# Fixed TSC representation controls (PAPER-05A)

Source: [#423](https://github.com/aimclub/Fedot.Industrial/issues/423),
`Q-VIEWS` and `Q-CWT`. Base: UCR matrix [#437](https://github.com/aimclub/Fedot.Industrial/pull/437)
at `1309ac19`, including PAPER-00 (#433). The research question about
**searched** mixtures needs a separate executor after the DAG comparison
(#443); this PR supplies the fixed controls and paired fold artifacts.

## Fixed controls

The six fits per fold are raw series (ResNet-1D), recurrence quantification
features (standardized, logistic regression with C=1), and recurrence-image
and CWT CNNs at seeds `s` and `s + 1`. Reuse the repository's numeric
transforms, image CNN, CWT normalization and neural training/refit policy.
Use the first declared learning rate and the second declared batch size
for every neural control; do not tune them per view. A branch sees the same
objects in the same order as every other branch. For the image controls,
the branches must match the runtime-reported number of trainable weights
and input planes. Use three recurrence metrics and the three pinned CWT
families on the existing frequency grid. Image heights and widths retain
their native meaning. Neither equal spatial size nor equal compute cost
is asserted. Raw series and table use different estimator families, so their
comparison describes complete pipelines, not a pure representation effect.

| Contrast | Control and reason |
| --- | --- |
| Q-CWT: mixed image pair | Compare both seed orientations to both homogeneous pairs; same CNN width, two seed slots and arithmetic mean, so the number of learners and the combiner cannot explain the difference. Keep each single branch to show the gain from adding a second learner. |
| Q-VIEWS: fixed mixtures | Compare raw + table, raw + image, table + image, and raw + table + image. Repeat the combinations with recurrence and CWT at seed s; compare each triple to all its one- and two-branch subsets. |
| Q-VIEWS: searched mixtures | Not run or implemented here. A follow-up must select only inside the fit role, account for the full selection budget, and report on identical held-out TRAIN rows. The fixed results must not be used to choose the evaluation protocol. |

All mixtures average the aligned class probabilities with equal weights;
there is no fitted combiner. Export ordered row IDs, classes, predictions
of each branch and mixture, parameter counts, preparation/fit/predict times
and the optimizer epoch trace where applicable. Arm costs sum the serial
branch costs; they are not wall time for the shared comparison or latency
of a separately served ensemble. The report computes
accuracy (primary), balanced accuracy and log loss per arm. Paired
differences are candidate minus reference; negative is improvement only
for log loss. Report error overlap (both wrong, only one arm wrong) and
label disagreement on exactly the common objects, including direct
same-seed comparisons of the two single image branches. Store fold-level
contrasts; do not treat dependent folds as independent runs. Archive-level
claims require a separately sealed panel, repetition and uncertainty
analysis; no universal gain is a condition for technical acceptance.

## Data boundary and failure policy

The API accepts a hashed plan and a sealed `development` receipt;
it cannot accept an assessment or official TEST input. Runtime and split
identity must match. Every sealed inner fold is used; rows for fit and
score are disjoint, epoch selection is within fit, and all classes must
occur in each relevant role. Score labels are used only by the report.
The table standardizer is fitted on fit only. The existing CWT normalizer
is fitted without epoch-validation or score rows. Every branch is fitted
fresh, without transfer; run each real plan in its own process. Failures
are visible per branch and prevent dependent arms and contrasts from
being reported; there is no fallback to another view, device or seed.

## Code map and acceptance

- **Reuse without change:** `recurrence.RecurrenceTransform`,
  `scalogram.default_cwt`, `scalogram_comparison._predict_branch`,
  `training.NeuralClassifier`, `data.read_development`.
- **Add:** `paper_views` for alignment, mixtures and matched reports;
  `paper_views_execution` for the frozen plan, branch fits, and fold adapter.
- **Verify without training:** fixtures with distinct keys/labels, incorrect
  class order, invalid probabilities, mismatched image capacity, branch
  failure, explicit seed slots, and hand-computable paired contrasts. A
  stub checks that score labels are inaccessible to branch execution and
  that an invalid receipt cannot initiate a fit.
- **Out of scope:** production TSC and defaults, evolution, MiniRocket,
  SVD, new combiner, new experiments, and official TEST.

The guarded entry point is
`paper_views_execution.run_on_development(plan, plan.key, development)`.
For a future authorized run, record the plan and its hash independently
before supplying the development path; collect the returned report with
the same plan hash. There are no experiment results in this PR.
