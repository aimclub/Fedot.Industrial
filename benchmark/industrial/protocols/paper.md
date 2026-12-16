# Paper experiment metadata

The paper protocol verifies recorded evidence. It does not open a dataset,
freeze a candidate, score predictions, configure Dask or start a search.
Keep the plan, decisions and receipts as separate artifacts.

1. **Plan before search.** The `industrial_paper_plan@1` document has
   `cohort` (`exploratory` or `confirmatory`), a `score_role`
   (`train_holdout` or `official_test`), and a list of `trials`. Each
   trial binds a task, dataset release, TRAIN and split digests, method and
   revision, configuration and environment digests, seed and search budget.
   Record TEST exposure and its evidence; `unknown` does not qualify as
   `confirmatory`. The checker verifies the declaration, not whether the
   panel is actually independent. Keep separate plans for different hardware
   profiles, budget rules and evaluation roles.
2. **Lock before evaluating.** Keep the existing task-specific path: choose
   winners on TRAIN, fix the decision and graph, attest the authorized
   evaluation input, then score it. Project the pinned records into
   `industrial_paper_locks@1`, with `plan_sha256` and `decisions` keyed
   by trial ID. Each decision has a `decision_sha256`, `graph_sha256`
   (null for a graph-free baseline), and `score_source_sha256`. Do not
   generate locks from already scored receipts. This module does not replace
   the official evaluator's archive checks or verify signatures.
3. **Account for every trial.** An `industrial_paper_receipt@1` binds to
   the plan and trial SHA-256. A successful receipt also binds to the locked
   decision, graph, score source, prediction digest and role of the scoring
   split. Failures, timeouts, partial results and non-admissions have reasons
   and no score. Missing receipts remain missing. An audit can pass with
   incomplete coverage and therefore is not a scientific acceptance decision.

Record digests before each relevant phase, separately from mutable output
files. Document any trust placed in exported metadata. Plan and lock
identities use SHA-256 of sorted, compact, ASCII-escaped UTF-8 JSON with no
trailing newline (see `paper.identity`). The historical CSV is pinned by
its original file bytes, not a decoded or reformatted table.

```text
python -m benchmark.industrial.protocols.paper check PLAN.json --plan-sha256 PLAN_PIN
python -m benchmark.industrial.protocols.paper check PLAN.json --plan-sha256 PLAN_PIN --locks LOCKS.json --locks-sha256 LOCK_PIN --receipts RECEIPTS.json
python -m benchmark.industrial.protocols.paper archive METRICS.csv --sha256 CSV_PIN
```

The UCR archive command reads only the previously exported metric table.
It preserves the `prior` and `new` receipt origins instead of treating
them as one execution or counting the archive as a confirmatory panel.
It does not read predictions, labels or historical model state. Comparison
with published baselines and evaluation of new graphs belong to their
respective task protocols.

The [paper UCR matrix](paper_ucr.md) fixes the cohort, accounts for missing
or incomplete frozen decisions, and does not authorize TEST access.
