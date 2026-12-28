# Reproducible TRAIN admission, revision 2

Source: 84b57d4e, PAPER-08 (#426), PAPER-03 (#421). This is an opt-in
execution profile, not a new default or a paper result. No changes to
the 600 series, official horizons, neural hyperparameters or Torch flags.

* Use the same first-eligible cohort, TRAIN-only windows, epoch policy,
  full refit and 900-second budget as in the original screen. Y15064
  is external to the panel. Keep all previous attempts separately.
* Verify the first update with frozen activations and output gradients.
  The alternative expresses unit-stride ungrouped 1D convolutions as
  ordered window dot products. Compare values, input and parameter
  gradients with native Conv1d in CPU float64. Fail on unsupported
  layouts. No claim of identical rounding to the CUDA convolution.
  Keep contiguous chronological batches, including a partial final one.
  Bind the numerical profile to the plan, checkpoint and evidence.
* Optional `ordered-cuda-replay@1` uses CUDA Graphs only on batches of
  the captured shape. Capture uses a private sample and restores buffers.
  Before admission compare full and tail steps against `ordered-windows@1`,
  including gradients, buffers and parameters. Require the two complete
  CNN forecasts and their epoch selections to reproduce the eager profile.
  Neither the optimizer nor the scheduler is captured.
* Before screening, require two fresh fits of InceptionTime and ResNet-1D
  on M36763, prefix 767, seed 42, LR 0.001, batch 16. Require equal
  selected epochs and close validation, prediction and RMSE arrays
  (atol 1e-6 and rtol 1e-5), positive CUDA steps in both passes.
* Charge the sum of attempted fit durations per arm, not just elapsed
  time, including failed fits. Two independent processes share the
  same reservation and cannot issue work for another series. Restore
  canonical order before selection. Record elapsed time separately.
  Require 36 grid observations, three selected and three fixed checks.
  Compare identical recipes again on the assessment origin. Stop on
  missing, invalid, over-budget or non-reproducible cases. Start with
  M36763. Compare the three scheduling modes only on a complete,
  single-revision cohort, with no reuse of prior selection or outcomes.
  Select the profile explicitly via `prepare(source, output, fit_profile=...)`
  and invoke the existing screen command. The new profiles run one
  series at a time, M36763 first. The default profile is unchanged.

## Loss of capacity observations

Do not treat a timeout of the GPU telemetry command as a training timeout.
Issue no grants without a fresh reading. Record the interruption and let
active clients finish. After one missed reading require five consecutive
minutes above the recovery reserves (40 GiB RAM, 45 GiB disk, 10 GiB
device) and recheck the full next reservation. A low reading restarts
the stable interval. Abort on another missing reading before recovery or
if the queue drains with insufficient resources. Never retry a model fit
or relax its deadline here. An interrupted timed comparison is not
evidence of a scheduler advantage, even if its jobs eventually succeed.

The cold comparison owns one nvidia-smi stream per block. Require one
GPU UUID and a new reading no older than a second; discard old or repeated
samples. Wait at most five seconds for fresh telemetry, exactly as with
the single-shot probe. A device change or malformed record is fatal.
Never use a previous free-memory measurement as a new launch permit.
* Inventory short histories separately before interpreting panel coverage.
  An alternate method is not a successful full-grid fit. No new TEST
  access, inference about Dask speed or full campaign on failed gates.
