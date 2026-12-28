# AustraliaRainfall: fitting cost versus predictive error

TRAIN pilot following #420. This is **not** the equal-cost fixed versus
selected forecast recipe experiment in #426. Source revision
`a42e6d35c3c911297cff636b6db870ad9e596424`. All results predate this
review. No change to a running calibration or default batch sizes.

## Locked design

Seed 42, NVIDIA A100, PyTorch 2.6.0+cu124, three GPU slots sharing 8192
MiB. On each of three inner splits: 47,865 fit / 11,967 validation,
refit on 59,832 and score 29,916. Both grids have two LR values
(0.001 and 0.003), and batches 8/16/32 or 64/128/256. Each family
therefore needs 36 inner fits, not 36 distinct settings. The smaller
mean of three RMSEs wins within each grid, ties by LR then batch size.
Freeze both winners before seeing the held-out TRAIN suffix of the
protocol (22,438 cases; a disjoint split, not necessarily chronological).
Choose epochs on 71,798 / 17,950, then refit on 89,748. AdamW and
ReduceLROnPlateau; 30 to 150 selection epochs, patience 24. No official
test set. Large grid first for CNN and InceptionTime; small first for
ResNet. Each final pair runs concurrently.

## Q-RMSE and Q-STOP

Population SD across three inner folds, not uncertainty on the single
held-out evaluation. All six final selections stopped by patience.
The number before the slash is the minimum-error epoch (refit length),
the second is the last selection epoch. The last column counts inner
selections reaching 150 epochs out of 18; do not call those converged.

| Family/grid | LR | Batch | Inner mean | SD | Holdout RMSE | Best/last | At cap |
|---|---:|---:|---:|---:|---:|---:|---:|
| cnn2d_regressor/small | 0.003 | 32 | 10.33521 | 1.67385 | 42.15078 | 30/54 | 0 |
| cnn2d_regressor/large | 0.001 | 64 | 10.31707 | 1.69702 | 42.20402 | 27/51 | 0 |
| tser_inception/small | 0.001 | 32 | 10.24117 | 1.70402 | 42.10474 | 56/80 | 0 |
| tser_inception/large | 0.001 | 64 | 10.25262 | 1.67774 | 42.12996 | 40/64 | 0 |
| tser_resnet/small | 0.001 | 16 | 10.22005 | 1.70880 | 42.12037 | 96/120 | 5 |
| tser_resnet/large | 0.001 | 128 | 10.25826 | 1.68371 | 42.11708 | 67/91 | 0 |

Relative changes (large vs small): CNN +0.126%, InceptionTime +0.060%,
ResNet -0.008%. The CNN winner also changed LR. No equivalence tolerance
was set. One split on a single dataset does not establish a general
speed/accuracy trade-off. In particular the inner errors near 10 and
held-out errors near 42 are from different samples; do not report the
inner scores as the deployed accuracy.

## Q-TIME

All times in seconds. Grid is elapsed Dask packet time (18 tasks),
not the sum of overlapping task times. Setup of shared selection and
assessment features is shown once per family in each pair of rows.
Winner fit includes selection and refit, not prediction. Capacity wait,
startup and warmup are excluded. Do not sum winner times or infer a
total search speedup. GPU load from other jobs was not controlled.

| Family/grid | Grid | Shared prep | Select | Refit | Fit | Predict | Fit steps |
|---|---:|---:|---:|---:|---:|---:|---:|
| cnn2d_regressor/small | 19541.69 | 258.80 | 1052.72 | 654.26 | 1706.98 | 1.54 | 205326 |
| cnn2d_regressor/large | 2302.31 | 258.80 | 535.98 | 314.19 | 850.17 | 1.36 | 95103 |
| tser_inception/small | 86905.86 | 0.26 | 4268.16 | 3584.16 | 7852.32 | 2.12 | 336600 |
| tser_inception/large | 8143.38 | 0.26 | 1772.15 | 1338.02 | 3110.18 | 1.31 | 127928 |
| tser_resnet/small | 98336.95 | 0.22 | 9772.84 | 9196.88 | 18969.71 | 2.91 | 1077120 |
| tser_resnet/large | 9425.53 | 0.22 | 1070.18 | 930.85 | 2001.03 | 0.50 | 98085 |

| Family | Grid speedup | Winner fit speedup | Three inner fits for selected large recipe, s |
|---|---:|---:|---:|
| cnn2d_regressor | 8.49x | 2.01x | 1745.14 |
| tser_resnet | 10.43x | 9.48x | 3642.12 |
| tser_inception | 10.67x | 2.52x | 6485.59 |

All three last-column sums exceed 720 seconds. These are service-time
sums from concurrent calibration; they are **not** observed timeout
events for a graph. A graph may execute the three folds serially under
different contention or reuse work. Before promotion, check the
end-to-end candidate deadline on fixed graphs separately.

## Verification

The worker records the actual learning rate at each epoch. The review
matched prediction and trace hashes, row IDs, all 114 RMSEs against the
TRAIN targets, chosen epochs, replayed rates, step counts, and frozen
decisions. Use `python -m pytest -q tests/unit/benchmark/test_tser_convergence.py
tests/unit/benchmark/test_paper_convergence_choice.py` for synthetic
contract tests; no GPU or data release is needed. The original CLI is
bound to the specific campaign, development and role receipts, not an
arbitrary local folder. Re-rendering a curve is not an independent
recalculation of the scores. Private inputs, checkpoints and per-case
outputs are excluded.

* Plan SHA-256: `b213d32bc3ec572fb8ea9d0bb64228991df02700c199a6559b9f3bf878dcbcbc`
* Protocol SHA-256: `072a0ca04b2961fbfe7596c11157dc5b3f6af9d85201aa928718ae1d8675351e`
* Summary SHA-256: `1eee4a3a6f190d2c108a2256ec010b7fa570d87879d2065787f30f5d3d2aeff6`
