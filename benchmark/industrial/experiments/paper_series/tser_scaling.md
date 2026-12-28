# TSER P0: batch and GPU scaling on TRAIN

Source: the AustraliaRainfall follow-up to #420 (2026-12-24), base
`codex/paper-server-admission@819a24da`. This is a new, opt-in campaign
profile, not an amendment to a running campaign.

## Contract

* New paper TSER campaigns can set `tser_execution` in the input config:
  `{"slots": 2, "adaptive_batches": true}`. With no override, one slot and
  the original training policy remain in effect. The frozen plan governs
  both calibration and search. No live environment overrides.
* Use 64/128/256 only when the smallest inner epoch-fit partition contains
  at least 8192 objects (32 full batches at 256). Otherwise keep 8/16/32.
  Keep both LR values, the three model families, fold identities, seed,
  optimizer, early stopping, refit, search limits and Torch settings.
  No TEST data, TSC/M4 changes, cross-grid resume or use of pilot models.
* Three single-threaded Dask processes share 8192 MiB of reservations
  across one, two or three concurrent neural stages. A reservation is an
  admission rule plus a peak check, not an allocator cap. Never enlarge it
  automatically or silently drop a failed trial from the new comparison.

## Code map

- Change `paper_series/campaign.py` and `supervised.py`: freeze and apply
  the same execution choices to both steps. Bind choices to receipts.
- Add a TSER profile in `paper_series`; parameterize the policy at
  `supervised_pilot/execution.py:calibration_jobs`. Keep the generic
  policy, default grids and Dask scheduling algorithm unchanged.
- Verify `staged.fit_heads` and `AcceleratorBudget.admits` without changing
  them. Reject malformed budgets, incompatible grids and incomplete
  calibration. Test threshold boundaries and fallback on the smallest fold.
- Add a disposable, TRAIN-only probe in `paper_series`; it cannot generate
  a search decision. No code in the probe writes to a campaign.

## Acceptance

Compare one complete epoch including validation, using the first inner
split of the same TRAIN receipt, seed 42, AdamW and ordered windows.
Report wall time from dispatch to last result, actual overlap, peak
reserved memory, errors and validation RMSE. Exclude one-time feature
construction, process startup and warm-up. Never count exact weight reuse
as a fit. CNN: one serial pack at the old grid (cost control), then two
packs per slot count with the large grid. Mixed: one CNN, Inception and
ResNet each at 0.001/128, twice per slot count. Reverse slot order for
the second pass. Keep paired predictions and RMSE within rtol 1e-5,
atol 1e-6 for a fixed recipe. Grid changes may change RMSE. Prefer fewer
slots within 5%; require a median time reduction of at least 5% in both
packs before recommending a common parallel setting. This measures
throughput, not convergence, full search duration or generalization.

Run from a clean checkout in the pinned environment:
`python -m benchmark.industrial.experiments.paper_series.tser_probe DEVELOPMENT RECEIPT_SHA256 NEW_OUTPUT`.
The development folder must be an admitted AustraliaRainfall TRAIN
partition. Store outputs outside the checkout; never reuse an output path.
Check the completed records with
`python -m benchmark.industrial.experiments.paper_series.tser_probe_report NEW_OUTPUT`.
The common recommendation minimizes the worse time ratio across the two
workloads, subject to the criteria above; it never edits a campaign.
