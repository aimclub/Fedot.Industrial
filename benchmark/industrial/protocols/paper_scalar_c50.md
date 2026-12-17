# PAPER-10A: latency and the scalar-history reference

Source: [#428](https://github.com/aimclub/Fedot.Industrial/issues/428),
`Q-PARETO`. This change builds the control for testing whether NSGA-II finds
solutions absent from a scalar search. It does not implement NSGA-II, random
DAG search, the log-loss constraint, or the hypervolume reference point;
those decisions must be pinned before PR-10B runs. No new empirical evidence.

Entry points: `paper_c50.measure_c50` for an already fitted predictor,
`paper_scalar_reference.read_scalar_history` for the frozen generation
files and `paper_scalar_reference.scalar_reference` to join loss with C50
and apply the pinned policy. The probe is not a fitting or evaluation runner.

## C50

C50 is the median elapsed inference time in nanoseconds per **batch**, not
per item. Pin the device, runtime fingerprint (including hardware and
numerical mode), raw TRAIN batch bytes, batch size, warmups and repetitions.
The batch fingerprint includes shape and dtype. A fitted predictor takes the
raw batch and returns host-ready predictions in input order. The timed call
includes all graph transformations, device transfers and fusion needed to
produce that result. Keep data loading, model fitting, graph selection and
metric computation outside; a caller must not pass a precomputed feature
matrix or fit inside the prediction callable. Drain the device before each
sample and synchronize before stopping the clock. Do not mix timing profiles,
measure several graphs concurrently on the timing device, or reuse a
precomputed prediction. Save the repetitions and total wall time of the
probe (including warmup and synchronization); the probe charge is not C50
multiplied by the number of repetitions.

## Complete trajectory and fixed horizon

The opt-in `tsc_v3_search --capture-scalar-clock` records a single monotonic
clock for a fresh, uninterrupted attempt. As in the scalar optimizer, a
packet becomes available when its batch returns to the coordinator. All new
results in that packet share its timestamp; their recorded proposal order
breaks the accounting tie. An incomplete packet can contain successful
graphs; keep them along with failures and timeouts. The run summary binds
each attempted generation file by digest, including the initial packet.
The reader checks the saved graphs, outcomes and counts against this seal.
Use the full generation files, not GOLEM's elite archive or the winner.
Do not substitute task durations, file dates or resumed attempts for the
search clock. An interrupted attempt without a terminal receipt, or older
history without that clock, cannot support this reference.

Use the same frozen horizon, TRAIN objective, C50 profile and probe charging
policy in each arm. Report the unfiltered scalar winner at that horizon
(only fully accepted generations, as in the actual optimizer) and the
observed standalone scalar runtime separately. For the filtered
reference, replay the scalar history once, inserting the same accounting
charge for each probe into the clock in packet/proposal order. This is a
serial charge on top of elapsed search time, not a reconstruction of actual
parallel execution. Measure all unique successful graphs whose probes can
affect the horizon; a missing probe before that point makes the reference
unavailable, not empty. No fitting is performed by the probe; fitted-graph
materialization, if needed in a future experiment, must be accounted for
consistently outside the probe in all arms. The reference reports failures
and run status, and never starts another scalar search.

Filter the charged prefix by fixed inclusively bounded loss and C50, then
keep the nondominated points (minimize both). Retain equal points, and pick a
representative by loss, C50, graph digest. An empty feasible set after
complete accounting is a valid result. No threshold, graph, or profile is
selected on official TEST.

## Acceptance evidence

On synthetic inputs verify clock/synchronization order, raw-batch identity,
matching receipts, full and incomplete packets, a delayed/missing probe,
inclusive time and quality limits, equal points and an empty reference.
These checks do not establish latency or quality on real data.
