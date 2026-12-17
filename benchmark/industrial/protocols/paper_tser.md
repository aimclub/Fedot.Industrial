# TSER v2 archive admission (PAPER-02A)

[Issue #420](https://github.com/aimclub/Fedot.Industrial/issues/420) asks
whether the Industrial procedure improves on strong TSER controls on
the same official splits. This PR fixes the data boundary for that
comparison. It does not evaluate models or answer `Q-TSER`.

## Input contract

The [Zenodo v2 record](https://zenodo.org/records/24195386) lists
`TSER Archive Datasets 2024.zip`, 900,293,686 bytes, MD5
`6e779f855c0b7d736c6cf58a7a4b5b33`. The [public archive listing](https://zenodo.org/records/24195386/preview/TSER%20Archive%20Datasets%202024.zip?include_deleted=0)
and the [immutable TSML catalog](https://github.com/time-series-machine-learning/tsml-repo/blob/bf70850fffa51f47f77ccd8755cfb83107a74c85/archive_lists/Regression63-MonashExtendedClean.txt)
agree on 63 datasets and exactly 126 files:
`<dataset>/<dataset>_TRAIN.ts` and `<dataset>/<dataset>_TEST.ts`. Preserve
case and suffixes such as `_nmv` and `_eq` as part of the IDs.
`Tecator` is an external pilot dataset, not part of this archive.

| Record updated in v2 | Required provenance |
|---|---|
| [BenzeneConcentration_nmv](https://zenodo.org/records/21871727) | The training data must be the release that removes `PT08.S2`, a deterministic function of the target. Its TRAIN header declares seven channels and length 240. A matching name or shape alone is not sufficient. |
| [TetuanEnergyConsumption](https://zenodo.org/records/18734328) | Corrected TRAIN declares `@equalLength true` and `@missing false`. Use the corrected bytes; the publisher reports unchanged data values. |

The manifest records the standalone file sizes and MD5 values for both
roles of these two corrected releases. It compares only archive member
names when auditing an inventory. It neither hashes the whole ZIP nor
opens a TEST member. Agreement with the inventory is not proof of the
bytes of an extracted pair. Old TSER splits and the pilot's internal
TRAIN assessment are not substitutes.

## Acceptance

- The inventory must match the published names exactly. Reject missing,
  substituted or duplicate files; the same number of files is not enough.
- Load only TRAIN from a declared local root and an independently pinned
  receipt. Check both declared roles before reading any data and reject
  redirected paths. The returned panel keeps row order and binds one scalar
  target to each case. The API has no TEST reader or random-split fallback.
- Validate a finite, rectangular, untimestamped panel and a scalar
  regression target, including declared channel count, length, and
  univariate status when present. Reject unsupported timestamped, ragged
  or missing data rather than silently changing the examples. For the
  corrected releases, verify the published TRAIN byte fingerprint and
  the corrected header independently.
- Unit tests use small synthetic arrays, including a long case, a
  multichannel case, and swapped paths that must fail before I/O. Future
  benchmark runners must keep historical exposure and independent evaluation
  decisions separate from technical admission.

## Reproduce the metadata check

```text
python -m benchmark.industrial.protocols.paper_tser catalog
python -m benchmark.industrial.protocols.paper_tser check-members PUBLISHED_MEMBER_NAMES.json
```

The second command takes a JSON array of file names with their archive
relative paths, excluding directory entries. The published listing returns
`member_names_verified` for 63 datasets and 126 files with catalog identity
`6007009721a50bf4dfcc2e24e768bf195d5556f1e4f3eb96cf1eeb40cfbe74c6`.
It does not certify local copies or check TEST bytes.

Future training callers use `paper_tser.load_train(root, dataset, receipt, receipt_sha256)`.
The receipt has version `industrial_paper_tser_v2_train@1`, fields
`dataset`, `archive_record`, `archive_md5`, `train_member`, `test_member`,
`train_sha256` and `source` (provenance of the TRAIN snapshot).
The receipt and its canonical digest must come from an independently
verified extraction record. Hashing an arbitrary file and constructing a
receipt around it is not proof of its provenance. Only the local TRAIN
snapshot is read; the TEST member name is used to check the declared
pair, not to find or read the file. The existing original-19 loader
and pilot assessment remain unchanged.

See [PAPER-02B](paper_tser_report.md) for frozen controls and the paired
report over already exported score receipts.
