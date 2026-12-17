# TSC controls and paired accuracy (PAPER-01B)

[Issue #419](https://github.com/aimclub/Fedot.Industrial/issues/419) asks
whether the frozen Industrial procedure improves accuracy over a
reproducible Mantis on comparable data. This change pins the controls
and implements the report; it does not answer that question. An approved
independent panel and comparable local receipts are still required.

## Frozen controls

| Report ID | Recipe and evidence |
|---|---|
| `minirocket_logreg` | [Industrial MiniRocket feature map on CPU](https://github.com/aimclub/Fedot.Industrial/blob/2884ac22ad991b90b20916c557c4ce61c1abde8b/benchmark/industrial/experiments/supervised_pilot/runtime.py) and fixed logistic regression (`C=1`, `max_iter=1000`). No search over this control, and no MiniRocket in the Industrial search. This is not MiniRocket + Ridge. |
| `hivecote2` | [aeon 1.0.0 HIVECOTEV2](https://github.com/aeon-toolkit/aeon/blob/225c2b655285391b9bbd5b86ea8e42f31048e11e/aeon/classification/hybrid/_hivecote_v2.py) with pinned component defaults, one job, and no top-level time contract. A time-contracted run or a published resample average is not this control. |
| `legacy_industrial` | [Earlier Industrial adaptive MKL preset](https://github.com/aimclub/Fedot.Industrial/blob/2884ac22ad991b90b20916c557c4ce61c1abde8b/benchmark/experiments/kernel_learning/defaults.json): RBF, projected-gradient weights and quantile, wavelet, Fourier, recurrence and tabular features. This pinned preset is not asserted to reproduce published MoKA or an undocumented historical export. |
| `mantis_local` | [Pinned author code](https://github.com/vfeofanov/mantis/blob/23ecfe493830db177546ef159947de7d79a573bd/getting_started/intermediate_layers.ipynb) and [pinned MantisV2 weights](https://huggingface.co/paris-noah/MantisV2/blob/99fe0f548960e272fbfa4b82fd9b5b5956779dfd/model.safetensors). Sealed UCR preprocessing, then float32 linear interpolation to 512; layer index 2; concatenate CLS and mean of other tokens. Frozen encoder, no self-ensemble; fit 200 unrestricted-depth Random Forest trees on TRAIN embeddings. The checkpoint defaults alone do not select this layer and token output. The plan declares the local repeats and seeds. |
| `mantis_published` | The plain **Mantis** accuracy column in arXiv v2 [Table 18](https://arxiv.org/html/2502.15637v2#A4.T18) and [Table 19](https://arxiv.org/html/2502.15637v2#A4.T19), not SE-Mantis or the UCR-91 experiment. Exact original repeats and irregular-series preparation are not verified; local reproduction is not an exact replay. The tables' reported spread is not a paired interval. |

`industrial_dag` is the frozen graph procedure from [PAPER-01A](paper_ucr.md).
`fallback_1nn` is allowed only on Fungi and the three designated Pig datasets.
These recipes specify what a future receipt can claim; they do not train
controls or turn old scores into new local receipts.

## Offline report

```text
python -m benchmark.industrial.protocols.paper_tsc_report --seal TRAIN_SEAL.json --seal-sha256 TRAIN_PIN --published published_ucr128.csv --format markdown
```

By default the command pins the exact bytes of the normalized 128-dataset
publication export. To use another authorized export, supply its independently
recorded byte digest with `--published-sha256`. The CSV needs the columns
`dataset_name,model_name,metric_name,metric_value,split_protocol,paper_table,source_url`.
It may include other models; only the exact `Mantis` rows, fractional
accuracy, `standard_ucr` and the matching v2 table URL are accepted for
this reference. `--historical test-78.csv` adds the pinned 78-row
historical **metrics export**, not the official dataset.

For local evidence, supply `--local-evidence`, `--local-evidence-sha256`,
`--plan-sha256` and `--locks-sha256` together. The first file is a JSON object
with version `industrial_paper_tsc_scores@2`, the [paper plan and locks](paper.md),
`rows` with `receipt` and ordered `classes` (null when unscored), and the
private `evidence` mapping from the scoring host. Its independent envelope
pin covers all these fields. Only replayed metrics enter the paired table.
All four JSON digests (including TRAIN) are canonical. Keep plan and lock
pins from before scoring; only provide score envelopes from the approved
scorer. The report rejects edits to the export but cannot attest to an
independently unrecorded freeze. A local trial uses
`task=tsc`, `source=ucr`, `release=UCR2018`, the TRAIN digest and exposure
from the sealed matrix, and the control revision and config digest emitted
in the report's `recipes`. Trial seeds are planned repetitions of a method;
they are not the internal search seeds used to select a single frozen graph.

The JSON distinguishes missing, incomplete, failed, timed-out and
not-admitted trials. Local pairs use the same dataset, split, locked score
source and class order. Average all planned repeats within each model and
dataset first; exclude a dataset for that metric if any planned repeat
is missing or does not carry the metric. Both models must have the same
repeat seeds, except a single fixed deterministic 1-NN may be paired
with the mean of complete control repeats. Coverage uses the full
124- and 128-dataset denominators, not just the input export.

Each dataset has equal weight on the paired intersection. Positive
accuracy deltas favor Industrial; differences within 0.05 percentage
points count as ties. The descriptive 95% percentile interval uses
2,000 paired dataset resamples with seed 419 and is omitted for fewer
than two pairs. The interval does not establish significance across
related datasets. Balanced accuracy and log loss are separate local-only
metrics with their own coverage; negative log loss deltas favor Industrial.
Published comparisons use the stated official split, not verified matching
split bytes or local seeds, and are explicitly external references.

## Verification using saved exports

With the previously pinned 78-graph export and all 128 published Mantis
values, the retrospective comparison has **78/124** graph datasets with
both accuracies: Industrial **79.967%**, Mantis **79.916%**, mean difference
**+0.050 pp** (descriptive interval **[-1.700, +1.655] pp**; 45 wins, 2
ties, 31 losses). The archived graphs are not new observations, and no
local control receipts are admitted by this example. In particular,
local Mantis coverage is **0/128**, not **128/128**. This does not resolve
`Q-TSC` or change the search, scorer, data-access policy or exposure audit.
