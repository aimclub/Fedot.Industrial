# Matched Dask replays (PAPER-07)

Source: [#425](https://github.com/aimclub/Fedot.Industrial/issues/425),
`Q-REUSE`; PAPER-00 base [#433](https://github.com/aimclub/Fedot.Industrial/pull/433)
at `8e9e9f6f`. Reuse the executor and cache already shipped in #391
and #404. This protocol does not run a search or change its defaults.

| Arm | Extra DAG node interning | Classical prediction cache | Group short CPU tasks |
| --- | --- | --- | --- |
| baseline | no | no | no |
| nodes | yes | no | no |
| cache | no | yes | no |
| cpu_packing | no | no | yes |

All arms submit the same ordered packets with the same TSC graph
identities, seeds, sealed TRAIN folds, class order, recipes, device,
worker/accelerator configuration, and deadlines. Base routing and
measured priority cannot vary across arms. A graph's explicit shared
node (multiple outgoing edges) remains one node in every arm. The
node intervention interns duplicated equivalent steps inside the
same dispatch unit; the cache intervention reuses complete classical
component predictions across packet boundaries, not neural weights.
CPU grouping uses only the existing short-task policy, using separately
pinned pilot durations as hints. It does not share feature prefixes;
the existing prefix-only and combined modes are not the CPU grouping
contrast. No fit or prediction is dropped to make a faster arm.

## Replays and measurements

Use separate CPU-only and mixed CPU/CUDA manifests; never pair times
across machines or resource profiles. Pin host/device inventory,
versions and runtime digest, exact packets, TRAIN/development and split
digests, base recipes, timing hints, per-packet deadline, numerical
tolerances, repetition count and common time budget before running.
Use the existing deterministic shared CUDA mode for every mixed arm,
not a per-arm change to Torch. CPU timings and GPU timings are not pooled.

Each arm/temperature/repetition starts a private session and, if enabled,
an empty coordinator cache. Warm trials replay the same whole packet
sequence once before measuring; cold trials do not prime it. The cache
persists across packets of one arm. Warm includes worker-local effects
in all arms; record actual exact neural returns if they occur. Rotate arm
order by repetition, requiring complete blocks of four. Do not carry
executors, caches or measured hints to the next arm. The packet runner
does not own or close the session passed to it.

Record complete packet wall time including dispatch and aggregation;
time plan preparation, priming, startup and teardown separately. Keep ordered results, errors and
attempts, CPU submission counts, cache hits, and GPU-requesting stage
queue and execution times. GPU queue time is time until submission
for a GPU-requesting stage, including worker or scheduler wait; it is
not inferred GPU utilization. Measure successful whole-packet prefix
coverage under the same pinned time budget; this replay statistic is
not the quality or throughput of an adaptive search.

## Equivalence and acceptance

Confirm the same candidate IDs and order within each packet, terminal
status, ordered object keys/class labels, probability tensors and
metrics for all candidates before making a time comparison. A truncated,
failed, cancelled or numerically mismatched pair has no speed estimate.
Use absolute tolerances pinned in advance (zero means exact numerical
comparison); no post-hoc tolerance adjustments. Exact retry reasons and
terminal errors remain in receipts. Unconfirmed resource cleanup stops
a trial; the failed trial cannot become a faster observation.

Report signed wall-time gains (baseline minus arm) and prefix coverage
for complete comparable pairs, stratified by load and temperature.
For the later study, require a complete planned repeat set and a paired
interval over repetitions with positive lower bound for a speed claim.
A no-op intervention (no cache hit, no short batch or no shared step)
does not establish a useful improvement. Run any end-to-end adaptive
search comparison separately at matched time, and do not infer it
from identical-packet replay.

## Code and checks

- `paper_dask_replay`: frozen workload contract, arm schedule,
  equivalence gate and paired comparison.
- `paper_dask_execution`: opt-in replay on a verified development
  receipt. Use `input_pins` to freeze settings, recipes and one hint
  table per packet, keyed by the prepared classical work IDs. After
  authorization, call `run_on_development` for each planned arm,
  temperature and repetition in `Plan.order`, then `compare_pair` on
  the raw receipts. Hardware inventory is declared by the operator;
  a checksum cannot attest that the declared physical hardware was used.
- `dag_runtime` and `tsc_work_dispatch`: expose the no-interning
  control with existing defaults. Add error detail to Dask attempt
  telemetry without changing retry or cancellation policy.
- Check on synthetic/simulated receipts: exact identity/order, frozen
  hints and budgets, cache key changes (window, class, effective
  parameters, seed, dtype/device), independent controls, cold/warm
  isolation, failure reasons, numerical admission and caller ownership.
  No real Dask cluster, official TEST, benchmark data fitting or
  performance experiment is used to verify this PR.
