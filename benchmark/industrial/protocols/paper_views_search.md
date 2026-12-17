# Matched search for TSC view mixtures (PAPER-05B)

Source: [#423](https://github.com/aimclub/Fedot.Industrial/issues/423),
`Q-VIEWS`. Base: fixed controls [#444](https://github.com/aimclub/Fedot.Industrial/pull/444)
at `65eb9f3b`. This contrast uses the same experimental separation
as [#443](https://github.com/aimclub/Fedot.Industrial/pull/443), but does
not import its classical DAG controller: here the common graph space
contains only a fixed mean over two or three of four existing branches.
It neither tests arbitrary topologies nor changes the production search.
The equal-CNN-capacity `Q-CWT` controls remain in #444.

## Matched work and estimand

- The common library consists of `raw`, `table`, `recurrence_a`, and
  `cwt_a` with the branch recipes from #444. All four branches use the
  same seed slot. Each branch is prepared and trained **once** for
  selection, with predictions shared between arms. No arm can tune branch
  hyperparameters, add branches, or change the arithmetic-mean combiner.
- Both arms score exactly five distinct pairs and two distinct triples
  on the same selection rows. The four shared starts include three pairs
  and one triple. The fixed arm's remaining candidates are predeclared
  from #444, without using scores to order the candidates. The adaptive
  arm makes a single add, drop or replacement of a branch, choosing
  among neighbors of the two best previously scored eligible parents
  using a frozen seed. It filters exhausted widths and seen candidates
  before choosing; there is no replacement or excess scoring. Both
  arms select the highest accuracy, breaking ties by fewer branches
  and canonical order.
- After both mixtures are sealed, prepare and train the same four
  branch types once on the outer fit rows and score the two frozen
  mixtures on the same outer score rows. This shared refit charges
  the same four branch fits to each arm; it is not two measured
  end-to-end runs. Report actual preparation, fit and prediction time
  of the shared library, search time separately, and parameter counts
  and branch costs for the two final mixtures. Differences in the cost
  of serving the two mixtures are not equalized. Equal candidate counts
  also do not imply equal wall time for the two selection policies.
- The paired estimand is adaptive minus fixed-menu accuracy, with
  balanced accuracy, log loss and counts of discordant errors as
  secondary outcomes. A fixed menu has an internally selected winner;
  taking the best fixed mixture using outer labels is forbidden.
  Archive-level estimates and intervals require an independent
  registered panel; dependent folds are not independent replicates.

## Nested data roles and sealed plan

Use only the existing `development` receipt. For each of its outer
folds, the existing `epoch_validation` rows become the mixture selection
score rows, wholly inside outer fit. The remaining outer fit rows are
the selection-training pool. Into that pool, split off
`max(1, floor(n_class/5))` rows per class for epoch selection using the
frozen seed and fold index over sorted keys. This innermost epoch subset
is distinct from mixture selection score and outer score. If a class
cannot occur on both sides, reject the plan before any fitting; do not
substitute other folds. For final refit, use the whole outer fit pool
with its original epoch selection, after composition is frozen.

`prepare_plan(fixed_plan, development)` materializes the keys without
training. Pin the returned plan hash independently before computing.
`run_on_development(plan, plan_sha256, development)` checks the same
receipt, TRAIN, split and runtime fingerprints and recomputes the role
keys before any fits. The selector receives only predictions and labels
from its own score rows. Final scoring uses no selection callback and
never sends outer targets to branch training. Failures in the common
selection or refit library are recorded with their phase, without
falling back, reallocating budget, or reporting a partial quality delta.

## Code map and verification

- **Reuse:** the checked image and non-image branch implementations,
  metrics, row and class alignment, and resource receipts from
  `paper_views` and `paper_views_execution`; extract shared branch
  collection without changing #444 defaults or output.
- **Add:** `paper_views_search` for the two bounded search policies and
  paired metrics; `paper_views_search_execution` for nested roles,
  plan sealing and outer evaluation.
- **Test without training:** equal counts by width, common starts,
  neighborhood moves, no duplicate candidates, fixed schedule invariant
  to scores, adaptive schedule responsive to scores, stable ties,
  forbidden overlapping roles and changed pins, missing/failed arms,
  and a hand-computable paired result. Changing outer target values
  cannot change the chosen mixtures. Also verify the selection and refit
  branch calls and that neither sees score targets. No official TEST,
  experiment, production defaults, new models, or scientific claims.
