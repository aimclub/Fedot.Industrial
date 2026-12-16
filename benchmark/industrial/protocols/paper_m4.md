# M4 panel and official OWA (PAPER-03A)

[Issue #421](https://github.com/aimclub/Fedot.Industrial/issues/421),
`Q-M4`: on which frequencies does the Industrial graph improve on
models that see the same training prefix? This change fixes the
metadata, panel and metric boundaries; it does not answer that question.
Base: PAPER-00 (#433). Controls and training belong to PAPER-03B.

## Frozen design

The [pinned organizer catalog](https://github.com/Mcompetitions/M4-methods/blob/6c1067e5a57161249b17289a565178dc7a3fb3ca/Dataset/M4-info.csv)
defines the complete 100,000-series archive. Its SHA-256 and the six
official TRAIN filenames, sizes and Git blob IDs are part of the catalog.
These are source identities, not an attestation of any local copy.

| Frequency | Official count | Forecast horizon | MASE lag |
|---|---:|---:|---:|
| Yearly | 23,000 | 6 | 1 |
| Quarterly | 24,000 | 8 | 4 |
| Monthly | 48,000 | 18 | 12 |
| Weekly | 359 | 13 | 1 |
| Daily | 4,227 | 14 | 1 |
| Hourly | 414 | 48 | 24 |

Within each frequency, rank the official IDs by the SHA-256 bytes of
`industrial-m4-panel@1:<ID>` (ASCII), breaking ties by ID, and keep the
first 100 in that order. The canonical JSON mapping of frequency to
ordered IDs has SHA-256
`df7980fa638cc2bf115751460d45e4de55b3087276963edb6c8c62cb065392ff`.
The 600 IDs are a fixed exploratory panel, not a representative sample
weighted to match the full archive. Only catalog metadata is used.
Do not swap short, missing or previously exposed series for other IDs.
Tourism, Monash mirrors and internal TRAIN windows do not certify official
M4 coverage.

## Metric boundaries and acceptance

- Check the exact series ID, expected horizon, and ordered steps 1 through
  the horizon. Distinguish missing coverage from undefined metrics. Panel
  reports give sMAPE and MASE by frequency and forecast step, with counts.
  They never return official OWA.
- The [organizers' R evaluator](https://github.com/Mcompetitions/M4-methods/blob/6c1067e5a57161249b17289a565178dc7a3fb3ca/Benchmarks%20and%20Evaluation.R)
  defines per-step sMAPE as `200 * |y-f| / (|y|+|f|)` and scales
  absolute errors for MASE using the mean training lag difference.
  Mark a zero sMAPE denominator or a missing/zero MASE scale as
  undefined; do not inject epsilon, substitute a different lag or turn
  an undefined value into a zero error.
- Compute official OWA only from pinned, already exported official-score
  receipts. Require exactly every official ID and horizon on both sides,
  a shared verified score-source identity and the organizers' pinned
  [Naive2 archive](https://github.com/Mcompetitions/M4-methods/blob/6c1067e5a57161249b17289a565178dc7a3fb3ca/Point%20Forecasts/submission-Naive2.rar)
  as the reference. Reproduced or substituted baselines cannot claim
  that provenance. Reject undefined series metrics or zero aggregate
  reference errors instead of dropping series or changing weights.
- First take the mean across steps within each series, then give each
  series equal weight across the archive. OWA is half the sum of the
  two aggregate error ratios against Naive2 (sMAPE and MASE). Do not
  average six frequency OWA values or per-series ratios.
- Synthetic checks must detect a substituted ID even with the same
  count, reordered forecast steps, a wrong Hourly horizon, short
  histories, constant-series scales, unverified references, missing
  frequencies, and incorrect weighting on an uneven panel.
  Keep the existing single-group and Monash APIs unchanged.

## Metadata and metric commands

```text
python -m benchmark.industrial.protocols.paper_m4 catalog
python -m benchmark.industrial.protocols.paper_m4 check-metadata M4-info.csv
python -m benchmark.industrial.protocols.paper_m4_score --model MODEL_METRICS.json --model-sha256 MODEL_PIN --naive2 NAIVE2_METRICS.json --naive2-sha256 NAIVE2_PIN
```

The catalog command prints all 600 ordered IDs; `check-metadata`
validates the 100,000 ID/frequency/horizon/period tuples in the pinned
metadata file. Neither command loads observations. The `score_series`
and `panel_report` Python functions work on supplied vectors and per-step
errors, respectively; they report per-metric coverage on the frozen panel.
The older single-frequency `score_m4` helper is diagnostic, not an
official result for the full archive.

The OWA command takes two exports using version
`industrial_paper_m4_scores@1`, with fields `revision`, `score_role`
(`official_test`), `score_source_sha256`, `method`, and `rows`. Each
row has `series_id`, `horizon`, and the within-series means `smape`
and `mase` over the entire official horizon. The Naive2 export alone
uses `method=organizer_naive2` and `naive2_archive_blob`.
The shared score-source digest must be issued by the verified evaluator
and identify the ordered official TRAIN/TEST inputs and horizon policy.
Record both canonical JSON pins independently of this reader. The
command checks metadata and computes the aggregate; it does not certify
a self-authored receipt, unzip Naive2, read TEST, or compute an experiment.

The official metadata audit verified 100,000 entries at the pinned
revision. OWA tests use synthetic error exports; no official OWA or new
model result was computed here.

See [PAPER-03B](paper_m4_controls.md) for frozen control recipes and
training-access rules.
