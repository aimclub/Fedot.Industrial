# PAPER-12B: fev-bench and pretraining provenance

Source: [#430](https://github.com/aimclub/Fedot.Industrial/issues/430),
`Q-STRESS`, manuscript section 5.1. This evaluates external pretraining
in a separate protocol; it is not an M4 result or evidence of transfer.

## Frozen panel and windows

Use [fev-bench v5][paper] with the [task definitions][tasks] at
`13b1913881bb7c680d47262bbc32327304bb0571` and the [dataset card][data]
at `d3e7e720f4158eab03ebcb021f1cce779cd92acc`. The catalog is a metadata
projection of those files: 100 tasks, 96 dataset configurations, 46
tasks with covariates, and 1,308 task-window definitions. Keep task names,
configuration, source frequency, column order, horizon and minimum context.
Keep the upstream SQL, quantiles 0.1–0.9 and supplementary MASE, WAPE and
WQL (epsilon 1 for the last two).

`python -m benchmark.industrial.protocols.paper_fev --task rohlik_orders_1W`
prints the sealed task definition and weight metadata without network
access. Omit the task argument to print the whole catalog.

The projection keeps the YAML task order. For each row, join the exact
dataset configuration to the dataset card for its frequency, original
source URL and storage path, retain the ordered target/covariate lists,
and materialize task defaults (`target`, minimum context 1, relative
cutoff `-H * W` if absent). The parser checks the normalized metadata
digest; the release record also records the original YAML digest.

For integer cutoffs the first cutoff is `-H * W`, relative to each
series end; subsequent cutoffs advance by `H` rows. The cutoff is the
first index outside the context. Four Rohlik tasks instead use an
inclusive timestamp and advance by `H` native frequency steps. In
particular, weekly windows are anchored to Sunday; keep the explicit
first date even if it is not a Sunday. No origin is inferred from
predictions or from observed TEST values.

The upstream Hugging Face storage split named `train` contains full
trajectories, including official evaluation targets. Nothing in this
protocol opens the parquet files, calls `fev.Task.get_window` or runs
models. The catalog prints window **definitions**, not target values.
The receipt comparison accepts only independently sealed development
validation evidence, not official results. Its scope includes the input
snapshot, ordered item/target grid and a boundary receipt separating
development from the official tail. With relative cutoffs the separation
requires that external receipt; an absolute boundary cannot be proved from
task metadata alone. Explicit calendar cutoff dates are treated as UTC by
the development gate. Official scoring requires a separate authorization
and checked loader.

## Information available at forecast time

Every paired comparison matches the task, origin, item/target grid, horizon,
ordered covariate names and as-of evidence. Target-only and covariate
contexts never share a comparison. Static fields and observed dynamics
are admitted only in their declared roles. A past-only field or a target
cannot be passed as a future covariate. An upstream `known_dynamic` label
alone is insufficient to admit the actual future values of a variable.

The Rossmann daily `DayOfWeek` field has an explicit local admission as a
deterministic calendar feature. Generate it from forecast dates in its
declared representation; do not copy it from a future data frame. For an
external scheduled or forecast covariate, require a pinned evidence
digest and an issuance timestamp no later than origin. For example, do
not convert realized weather or a realized order total into an available
forecast based on the upstream column name. An unsupported model stays
visible instead of silently dropping covariates.

The pinned Chronos-2 adapter uses past and known dynamic fields but not
static fields. TimesFM 2.5 and TiRex are target-only in the declared
profiles. This is not a claim about all releases or all possible adapters.

## Weight and exposure evidence

Reuse the checkpoint schema and weight hashes from PR-03B for Chronos-2,
TimesFM 2.5 and TiRex. Keep versioned model/runtime identity, repository,
checkpoint commit, filename and content SHA-256. Pin the [upstream model
wrappers][wrappers] as the source for dataset overlap declarations.
TimesFM 2.5 and TiRex explicitly name some configurations as seen.
For unlisted configurations, and for Chronos-2 without a complete
reviewed inventory, classify exposure as **unknown**, never clean.
The absence of a positive overlap declaration is not proof of exclusion.

Annotate matching validation pairs separately as declared overlap,
unknown exposure, or clean. Clean requires a complete independently
reviewed exclusion; a local scratch control can have no external
pretraining. A known overlap has priority when the other model's status
is unknown. Count missing, failed and unsupported windows and do not
pool scores across exposure classes, unmatched windows, or models with
different information. This PR adds synthetic admission and receipt
checks; it does not claim that any real fev-bench comparison passed.
The receipt entry point is `compare(plan, expected_sha256, results)` in
`benchmark.industrial.evaluation.paper_fev`.

[paper]: https://arxiv.org/abs/2509.26468v5
[tasks]: https://github.com/autogluon/fev/blob/13b1913881bb7c680d47262bbc32327304bb0571/benchmarks/fev_bench/tasks.yaml
[data]: https://huggingface.co/datasets/autogluon/fev_datasets/tree/d3e7e720f4158eab03ebcb021f1cce779cd92acc
[wrappers]: https://github.com/autogluon/fev/tree/13b1913881bb7c680d47262bbc32327304bb0571/models
