# TSC graph shape and search strategy (PAPER-04)

[Issue #422](https://github.com/aimclub/Fedot.Industrial/issues/422),
`Q-DAG`: do shared nodes and bypasses help independently of fitness-guided
search? Base: [R409 / #436](https://github.com/aimclub/Fedot.Industrial/pull/436)
for the common classical head decoder. PAPER-00 (#433) remains the upstream
provenance protocol for eventual paper results. This PR implements the
contrast; it does not report experimental outcomes.

| Arm | Admissible shape | Parent selection |
|---|---|---|
| Fixed | Recurrence features with random forest | One predetermined graph, no search |
| Tree evolution | Tree after treating the common raw input as read-only | Fitness-guided |
| DAG evolution | Typed acyclic graph, including feature sharing and bypasses | Same fitness-guided rule |
| DAG random | The same typed DAG space | Seeded uniform over discovered admissions, without access to loss |

Trees may branch from the raw input and join independently computed
features or forecasts. No other node may feed multiple consumers.
The common validator still rejects cycles, unreachable nodes, excessive
depth and shape-incompatible edges in every arm. DAGs use the same
validator and ordered canonical key; joins retain parent order.
The contrast starts with the existing classical TSC DAG catalog:
recurrence and supported Riemann transforms, feature scale/join,
logistic regression and random forest, probability mean and log pool.
There are no neural branches, MiniRocket operations, TSER or TSF.

All three search arms receive the same four tree seeds, unchanged node
indices and effective estimator settings, and the same proposal
distribution conditional on a parent. The tree arm rejects an otherwise
valid sharing or bypass proposal; this rejection is a recorded attempt,
not an extra free draw. A seed restart draws from the same common seeds.
Only the evolutionary arms read fitness to pick a parent. The random
arm can walk beyond the seeds by mutating any previously admitted graph.

## Frozen plan and accounting

The plan pins the input shape, seed, TRAIN and development receipts,
inner split and runtime digests, catalog, starts, and both ceilings
before execution. Budget units are proposal attempts and unique
admissions to evaluation. Invalid edits and duplicate keys consume
proposal attempts; a failed/timeout evaluation consumes an admission.
The same evaluator and balanced-accuracy loss apply to all arms.
Elapsed time is descriptive, not a way to increase one arm's budget.
The fixed predictor runs once and is not one of the two search contrasts.

Report the two signed loss differences independently: DAG evolution
minus tree evolution, and DAG evolution minus DAG random (negative
favors DAG evolution). Keep attempted, duplicate, structurally rejected,
invalid, scored, failed and timed-out counts. Do not report a contrast
if either arm lacks a complete quota of successful evaluations. Report
missingness rather than silently choosing the best surviving arm.
The comparison only covers the same pre-pinned TRAIN folds and runtime.
This is not evidence that the extra structures improve official TEST.

The Python API lives in `supervised_pilot.paper_dag_search`. Create a
`Plan` before scoring and store its canonical `key` independently.
The default ceilings are 32 candidate evaluations and 160 proposal
attempts per search arm, including starts. For a future authorized run,
`run_on_development(plan, plan_sha256, arm, development)` accepts
only the sealed `development` role already defined by the TSC pipeline.
It checks runtime identity, release and inner split, then scores every
candidate with the same DAG evaluator on all sealed inner TRAIN folds.
All classes must be represented on both sides of each fold. The
controller uses no cross-candidate cache and does not share state
between arms. The random arm is a blind walk over discovered candidates,
not a claim of uniform sampling over all DAGs.

Use `paired_contrasts(plan, plan_sha256, reports)` on the exported
arm results of a single dataset and seed. It separates the two
comparisons, checks the plan and coverage accounting, and does not
reconstruct missing outcomes. An export is a record from an approved
executor, not an attestation of an arbitrary claim.

## Verification

Synthetic proposal and objective tests must show identical starts,
catalogs and budget; sharing and bypass confined to DAG, valid feature
joins in trees, consistent typed identity, random traces unchanged
when objectives change, bounded accounting, and separately missing
or reported contrasts. Existing TSC production search, checkpoint
formats and settings are not changed. No dataset or model execution
occurs while verifying the synthetic controller.
