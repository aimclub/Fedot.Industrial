# PAPER-10B: constrained selection on TRAIN

Source: [#428](https://github.com/aimclub/Fedot.Industrial/issues/428),
`Q-PARETO`, manuscript section 5.3 and Table 3. This TSC implementation
tests whether selecting for latency can find solutions absent from an entire
matched scalar trajectory. It does not change the default search or establish
an empirical result. TSER and TSF are not part of this implementation.

## Frozen criteria

- Objectives: mean inner-fold classification error (`1 - accuracy`) and
  warmed, synchronized end-to-end C50 per batch as specified in
  [PR-10A](paper_scalar_c50.md). Use mean `1 - balanced_accuracy` only in a
  separately pinned, fully paired sensitivity run. Historical scalar results
  with only balanced-accuracy loss cannot substitute for the primary control.
- Constraints: C50 no higher than the pinned latency cap; loss no higher than
  the TRAIN reference loss plus a pinned absolute tolerance (limited to 1).
  For `log loss`, the common reference predicts `1/K` for each TRAIN class:
  mean aligned, clipped inner-fold log loss must be at most
  `ln(K) + log_loss_tolerance`. Tolerance is pinned before any search (0 by
  default for log loss). Use natural logarithms, the same class order and
  the same fold weighting as the objectives. An unavailable or malformed
  metric is not a feasible measurement.
- Report the least-loss feasible graph and the fastest feasible graph, with
  deterministic ties. Also report feasible coverage and normalized 2D
  hypervolume over feasible points. Normalize the axes as
  `(loss, C50 / latency_cap)`; the fixed reference is `(1, 1)`
  (raw: `(1, latency_cap)`). Do not infer the reference from observed
  winners. A point on the reference boundary can be feasible and add zero
  area; an empty feasible set has no winner and zero hypervolume.

## Search and controls

Run scalar evolution, random DAG search and constrained NSGA-II. Derive the
filtered scalar arm from the complete saved scalar trajectory, including
nonparents, without re-evaluating it. All three execute the same pinned
initial graphs, typed TSC catalog and mutation/proposal routine, TRAIN
folds, evaluation fidelity, C50 profile and packet sizes. Random DAG search
chooses parents uniformly from the same pool of successfully evaluated
structurally valid graphs, without consulting either objective; it is not
uniform over all possible DAGs. It follows the shared-node and bypass
contracts from the earlier typed-DAG contrast, not its tree-only control.
`run_matched` uses one common evaluator; persist each `Run.to_record()` and
its digest to reconstruct the same comparison with `read_run` and `compare`.
Do not carry fitted states or timing caches across arms.

Use [constrained dominance and crowding from Deb et al.](https://homes.cs.washington.edu/~sagarwal/nsga2j.pdf):
feasible graphs beat infeasible graphs; between infeasible graphs compare
the sum of positive normalized constraint violations. Use Pareto ranks and
normalized crowding to truncate the current parent-plus-offspring pool.
Exact ties break by graph digest, with equal coordinate values receiving
equal crowding contributions. Selected survivors produce the next proposals.
Feasibility is not required for breeding if no feasible solution exists.
GOLEM's SPEA2 selector is not a substitute for this policy.

## Equal budgets and evidence

Pin a budget by evaluation admissions (including failures) or by elapsed
wall time in separate runs. Use an identical evaluator: training, serving
refit/materialization, C50, failures and cleanup all count; do not omit
profiling from the scalar arms. Stop admitting work at the common deadline
and pass the remaining budget to the evaluator. A packet becomes available
at the coordinator barrier; completions after the deadline are recorded
but never influence selection. A runner cannot forcibly stop a backend
that does not support cancellation; report actual elapsed time and overruns.
Keep failures, exhausted spaces and missing feasible solutions visible.
No claim of equal evaluation counts if an arm stopped below the count cap.

The evaluator receives only sealed TRAIN information. It must bind the
quality outcome and C50 to the same plan, packet and graph. The native
adapter can use v3 TSC quality evaluation with an explicit fitted-predictor
provider for the serving fold; it must not substitute a branch-only timing,
fit in the timed callable, or use precomputed features. Before a live
series, supply and review that provider and pin the runtime and recipes
for every arm. This PR exercises synthetic packets and clocks only.

Primary report contrast: constrained NSGA-II versus full scalar-history
filtering. Keep the unfiltered scalar winner and random DAG as controls.
Never choose thresholds or graph variants using official TEST.
