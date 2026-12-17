# PAPER-11: paired TSC finalization on reserved TRAIN

Source: [#429](https://github.com/aimclub/Fedot.Industrial/issues/429),
`Q-PRUNE` (manuscript Figure 4 and Table 3). Does simplifying or tuning a
winner improve the chosen deployment metric without exceeding a frozen
quality tolerance? A test of this protocol is not evidence that it does.

## One graph and two TRAIN roles

Reserve the assessment objects **before** the source search. Verify the
fully completed source receipt against the pinned development digest, TRAIN
release, dataset, seed, class order and runtime. A winner already selected
on all of TRAIN is ineligible for a newly carved out independent assessment.
The selection entry point only reads sealed development. It uses its inner
fit/score folds for pruning and tuning. The assessment entry point checks the
independently pinned decision before opening the separately sealed assessment
role; it fits all frozen variants on full development with the same sealed
epoch split. It never uses the assessment as input to pruning or tuning.

Keep the existing UCR admission/exposure rules and the existing explicit
approval for a confirmatory cohort. No technical panel or historical TEST
receipt upgrades the evidence. Neither entry point takes an official TEST
path. Existing optional production pruning and the legacy follow-up are
unchanged.

| Arm | Structure | Parameters |
|---|---|---|
| A | Original frozen winner | Unchanged |
| B | One eligible structural edit, otherwise A | Unchanged |
| C | Exactly A's structure | Tuned on inner TRAIN or unchanged |
| D | Exactly B's structure | Tuned on inner TRAIN or unchanged |

Use the existing typed pruning candidates and tuning grid. Protect operations
that cannot safely be changed/refit, cap both the number of removed nodes and
the size of the pruned graph, and never bypass an invalid typed edge. Apply
the original paired balanced-accuracy mean and worst-fold tolerances.
Additionally bound mean and worst-fold log-loss growth when probabilities
matter: the same pinned nonnegative absolute cap applies to both. A pruning
candidate must be lighter and measurably faster (strictly faster, with a
relative gain at least as large as the pinned latency noise margin).
D must keep B's structural decision and pass the pruning guard relative to A
on selection. If no simplification is admissible, record B=A and D=C; do not
silently promote them as new wins. Failed or incomplete trials stay visible.

## Readouts and branch intervention

On identical, ordered objects, report accuracy, balanced accuracy, log loss,
fitted nodes, C50 and throughput on a pinned batch. Report a fitted parameter
count only when it is available for all scored folds under the same counting
contract; do not substitute zero. Use PR-10A's end-to-end clock, not the sum
of independently timed branches. A fitted full-graph predictor is required
for C50, including for the classical graph variants.
Before timing, check the serving prediction against the evaluation on the
same raw batch and frozen probability tolerance, without charging the
check as an inference sample. A mismatch invalidates the trial. The assessment reports
the observed contrasts B−A, C−A, D−A, D−B and D−C; any loss of guard on
assessment is descriptive, not a reason to change a frozen variant.

For a separate diagnostic, hold fitted branches and the full-width combiner
fixed and neutralize exactly one top-level branch by replacing its
probabilities with the uniform distribution over the frozen class order.
The unchanged prediction must reproduce the archived control on the same
rows. Recompute the metrics on that prediction only. This estimates the
effect of withdrawing branch information under a fixed combiner, not the
effect of deleting nodes, refitting an ensemble, or retraining a predictor.
Retain the B−A and D−C refitted comparisons separately. Do not rank pruning
candidates by assessment ablations.

Synthetic tests cover matching A/B/C/D pairs, unauthorized folds and seals,
unsupported edits/shared dependencies, quality and latency gates, identical
fallback variants, missing evidence and the no-refit intervention. Live
collection of full-graph serving predictions and benchmark execution are
not part of this PR.
