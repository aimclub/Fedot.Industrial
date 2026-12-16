# M4 controls and input modes (PAPER-03B)

[Issue #421](https://github.com/aimclub/Fedot.Industrial/issues/421),
`Q-M4`: on which frequencies does the Industrial graph improve on
models that see the same training prefix? This change fixes the
comparison recipes and validates their declared access. It builds on
the [panel and OWA protocol](paper_m4.md) from #441. It does not answer
the research question or produce new forecasts.

## Frozen comparisons

| Mode | Models | Allowed competition data |
|---|---|---|
| Local | Industrial DAG; StatsForecast AutoARIMA (AICc, stepwise selection on TRAIN, period from the M4 group); fixed Industrial DeepAR; Hankel–Ridge; earlier Industrial hybrid ensemble; reproduced Naive2 | A separate fit or preparation for each series, using only that series' admitted TRAIN prefix. |
| Global | AutoGluon-TimeSeries 1.4.0, one DeepAR configuration without an ensemble or hyperparameter search | One fit per frequency on exactly its 100 pinned TRAIN prefixes; only the target prefix is supplied for the forecast. Missing inputs block that fit, not a smaller substitute cohort. |
| Pretrained | Chronos-2, TimesFM-2.5 and TiRex | Frozen checkpoint, no M4 fit, no cross-series inference or future covariates. The target's admitted prefix is the only competition input. The checkpoint may carry external pretraining information. |

Naive2 reproduced on TRAIN is a local comparator, not the organizer
archive required for official OWA. The earlier Industrial hybrid recipe
comes from the versioned M4 composite example, not a reconstructed
performance number. The new graph is a separately frozen search recipe,
not a fixed-control recipe. All configurations, releases and external
weight digests are exposed by the recipe catalog. This PR adds manifests
and checks, not a new inference backend or a training launcher.

[Chronos-2 Appendix A](https://arxiv.org/html/2510.15821v1#A1) and
[TiRex Table 5](https://arxiv.org/html/2505.23719v2) list Daily, Hourly,
Monthly and Weekly M4 series in pretraining. Mark these groups as known
series-level overlap. The remaining groups are unknown here; exclusions
reported for a different evaluation protocol do not prove which
observations the checkpoint saw for this official M4 split.
The [TimesFM-2.5 card](https://huggingface.co/google/timesfm-2.5-200m-pytorch)
does not establish checkpoint-level exclusion of this panel: mark its
M4 exposure unknown. None of the three receives a clean-TEST claim.

## Acceptance

- Check independently pinned TRAIN and access receipts before any
  model call. Match the M4 revision, panel, published TRAIN blob IDs,
  exact series IDs, prefix lengths and prefix digests. The forecast
  origin is the number of admitted TRAIN observations; fit and context
  declarations cannot extend past it or use another source.
- Reject a mislabeled mode, a substituted checkpoint or fixed recipe,
  a future/foreign prefix, a partial global cohort, and a pretrained fit.
  Bind a finite forecast with exact ordered official steps to the
  checked access record. No adapter, dataset or weight file is opened
  by these checks.
- Pair by series ID under the same TRAIN seal and evaluation source.
  Use the intersection separately for each metric and forecast step;
  report missing rows and keep local, global and pretrained comparisons
  labeled separately. A cross-mode row is a reference, not evidence
  of an improvement under the same information.
- Verify on synthetic receipts and forecast vectors, including wrong
  horizon, permuted leads, unknown exposure and a dropped control.
  Benchmark runs, installing runtime dependencies and opening official
  TEST are out of scope.

## Metadata interface

```text
python -m benchmark.industrial.protocols.paper_m4_controls
python -m benchmark.industrial.protocols.paper_m4_access --seal TRAIN_SEAL.json --seal-sha256 TRAIN_PIN --access ACCESS.json --access-sha256 ACCESS_PIN
```

The TRAIN seal is an `industrial_paper_m4_train@1` document with
`revision`, `panel_sha256`, `role=train` and `prefixes` keyed by
series ID. Each prefix declares `length`, `sha256` and
`train_git_blob`. A seal can record partial availability without
changing the panel. Its digest must come from the trusted TRAIN
preparer; self-authored metadata does not verify physical input files.

An `industrial_paper_m4_access@1` receipt binds `seal_sha256`,
`method`, `mode`, `recipe_sha256`, `checkpoint_sha256`
(null except for pretrained models), `series_id`, `origin`,
`horizon`, and `fit_prefixes` and `context_prefixes` keyed by
series ID with `length` and `sha256`. Keep both canonical pins
independently. The graph recipe pin must come from its frozen search
plan; control recipe pins come from the catalog command above.

After execution, `check_prediction` verifies an
`industrial_paper_m4_prediction@1` receipt with `access_sha256`,
`series_id`, ordered `steps` and finite `values`. Freeze this before
an authorized evaluation. `paired_reports` compares already-scored
rows bound to that access and to the same pinned evaluation source.
It preserves distinct candidate-only/control-only IDs and masks an
undefined metric on both sides. A local-vs-global or pretrained
comparison cannot be promoted to a local same-prefix claim.

Checkpoint records refer to the specific publisher revisions for
[Chronos-2](https://huggingface.co/amazon/chronos-2/tree/29ec3766d36d6f73f0696f85560a422f50e8498c),
[TimesFM-2.5](https://huggingface.co/google/timesfm-2.5-200m-pytorch/tree/1d952420fba87f3c6dee4f240de0f1a0fbc790e3)
and [TiRex](https://huggingface.co/NX-AI/TiRex/tree/43ebaaff068c1390785c387b3e5178df3f4c92ca).
Only their public file metadata was used here; checkpoint contents
were not downloaded or loaded. A future executor must check the
checkpoint bytes before inference.
