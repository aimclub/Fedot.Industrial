# UCR matrix for the paper (PAPER-01A)

[Issue #419](https://github.com/aimclub/Fedot.Industrial/issues/419) and
[paper metadata protocol](paper.md). This is an offline admission check.
It cannot run a search, train a model, open the official archive or
score a prediction. It does not change the existing UCR executor.

| Boundary | Contract and check |
|---|---|
| Archive identity | The exact 128 IDs match [the final UCR catalog in aeon](https://github.com/aeon-toolkit/aeon/blob/b34ca5c0a7537aa00575a83a8c10286595aa0219/aeon/datasets/tsc_datasets.py) and the existing Industrial TRAIN seal for the [UCR 2018 release](https://www.cs.ucr.edu/~eamonn/time_series_data_2018/). A missing or substituted ID breaks admission, even if the total remains 128. |
| Procedure | 124 graph datasets. Only Fungi, PigAirwayPressure, PigArtPressure and PigCVP have fixed Euclidean 1-NN, without search. The graph-only denominator is 124; the procedure denominator is 128. An incomplete graph search does not turn into a fallback. |
| Exposure | The 78 names in the previous score export are marked seen. All other names are unknown, not unseen. The old 17-name lower bound is contained in the 78. No independent panel is approved by this protocol; the existing follow-up gate remains unchanged. |
| Frozen decisions | Reuse the current UCR freeze verifier with independent pins for TRAIN, decision and runtime. Accept graph decisions only with a valid graph, a completed receipt for the selected seed and the exact class order from TRAIN metadata. Reject historical seed-42 freezes here; they remain available through their existing retrospective path. |
| Coverage | Missing decisions and searches without a completed candidate are distinct, visible states. An admitted frozen decision is metadata, not a score or permission to open TEST. Tests use synthetic seals and decisions, including a switched role, an invalid graph and reordered class keys. |

The archive digest comes from the existing Industrial TRAIN seal, not a
new read of an archive. Class order is the lexicographic label order
stored in the existing development receipts. The exposure inventory uses
dataset identifiers only, from the saved 78-row metrics export pinned by
SHA-256 `58eede2d675bd2918234e40688b22c2bf8b8f0fe4801e221c51bcb352baf0938`.
No label rows, scores or model states are embedded here.

## Metadata commands

```text
python -m benchmark.industrial.protocols.paper_ucr plan --seal TRAIN_SEAL.json --seal-sha256 TRAIN_PIN --procedure graph_only
python -m benchmark.industrial.protocols.paper_ucr check-freeze --seal TRAIN_SEAL.json --seal-sha256 TRAIN_PIN --procedure with_fallback --freeze FREEZE.json --freeze-sha256 FREEZE_PIN --runtime-sha256 RUNTIME_PIN
```

`TRAIN_PIN` and `FREEZE_PIN` are trusted canonical JSON digests, not file
byte digests. For `FREEZE_PIN` use the independently recorded digest of
the payload, as in the existing scorer. JSON output records all dataset
states and both denominators. No seeds, resource budgets, graph rules or
evaluation metrics are changed here. See [PAPER-01B](paper_tsc_report.md)
for pinned controls, coverage and paired reporting.
