# PAPER-12A: Electricity and Weather at long horizons

Source: [#430](https://github.com/aimclub/Fedot.Industrial/issues/430),
`Q-STRESS`, manuscript section 5.1. This is the multivariate long-horizon
control, separate from M4 and OWA. It does not address the pretrained model
protocol or leave-session-out experiments.

Print the eight pinned protocol records with
`python -m benchmark.industrial.protocols.paper_ltsf`. This command
does not read datasets.

## Frozen releases and roles

Use the [THUML Time-Series-Library snapshot][data] at
`ffdb671c1a34bbed9fa689dbc4bcbf1ac7c5ba4a`. Pin the Electricity LFS content
SHA-256 and the Weather Git blob ID and byte sizes published by the host.
These identify the full releases, not locally obtained data. The Weather
file's header contains literal replacement characters in three labels; use
those bytes in the manifest, not guessed corrections. Keep CSV channel order
including `OT`: 321 targets for Electricity, 21 for Weather, no extra
observed or known-future covariates.

| Dataset | Rows | Nominal grid | TRAIN rows | Validation rows | Reserved TEST rows |
|---|---:|---|---|---|---|
| Electricity | 26,304 | 1 h | [0, 18412) | [18412, 21044) | [21044, 26304) |
| Weather | 52,696 | 10 min | [0, 36887) | [36887, 42157) | [42157, 52696) |

Use the [Dataset_Custom convention][split]: floor 70% for TRAIN and floor
20% for TEST; validation gets the remainder. Index rows as supplied,
without sorting or filling gaps. Timestamps must be increasing, unique and
on the nominal grid. Window length and horizon count observed rows.
For each origin (last seen row), input is the previous 96 rows including
the origin, and the 96/192/336/720 following rows are the target. Step is
one row. All target rows lie inside their own split. A validation input can
use observed history at the end of TRAIN, but a TRAIN target cannot cross
that boundary.

The loader accepts only a separately prepared local TRAIN+validation
prefix, with an independently pinned receipt binding the source revision,
exact byte count, SHA-256 of the prefix and its custody evidence. Neither
the full CSV nor any TEST values are admitted. Full-release identifiers
are source metadata; they are not a substitute for a reviewed prefix
receipt. Preparing a real prefix is outside this PR. Only published
metadata, headers and the initial TRAIN timestamps were checked. No full
datasets, model fitting or benchmark executions were used.

## DLinear and comparison

Fit one `StandardScaler` per release on TRAIN rows only (independent
statistics per channel). Keep it fixed for validation. Measure MSE and MAE
in this standardized scale, weighting each origin, forecast step and
channel equally. Forecasts must carry the same ordered origins, channels
and scaler identity as the targets. Do not rank a univariate projection,
a different scale or a 336-point input against this protocol.

Use the [DLinear architecture][model] in shared-channel mode: a 25-point
moving average padded by repeating each endpoint, then one linear map for
the trend and one for the residual, summed into the direct horizon output.
The [Electricity][ecl] and [Weather][weather] scripts use input 336; only the
architecture and training settings carry across, not their table scores.
Freeze Adam with MSE, batch 16, seed 2021, 10 epochs maximum and patience 3.
Initial LR is 0.001 for Electricity and 0.0001 for Weather; use the upstream
type-1 post-epoch schedule. Shuffle TRAIN windows and drop incomplete TRAIN
batches; evaluate every validation origin in order, and keep the earliest
epoch in a tie. Never call the upstream runner that evaluates TEST during
training. Ship the local TRAIN/validation entry point without invoking it
on real data. Only synthetic boundary, scheduler and forward-pass checks
are included as evidence.

[data]: https://huggingface.co/datasets/thuml/Time-Series-Library/tree/ffdb671c1a34bbed9fa689dbc4bcbf1ac7c5ba4a
[split]: https://github.com/cure-lab/LTSF-Linear/blob/0c113668a3b88c4c4ee586b8c5ec3e539c4de5a6/data_provider/data_loader.py
[model]: https://github.com/cure-lab/LTSF-Linear/blob/0c113668a3b88c4c4ee586b8c5ec3e539c4de5a6/models/DLinear.py
[ecl]: https://github.com/cure-lab/LTSF-Linear/blob/0c113668a3b88c4c4ee586b8c5ec3e539c4de5a6/scripts/EXP-LongForecasting/Linear/electricity.sh
[weather]: https://github.com/cure-lab/LTSF-Linear/blob/0c113668a3b88c4c4ee586b8c5ec3e539c4de5a6/scripts/EXP-LongForecasting/Linear/weather.sh
