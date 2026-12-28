# Scope of the paper queues (#418–421)

`campaign.prepare` pins inputs, splits and runtime before `jobs` builds
the queues. Launching the full campaign can reach official scoring; it
is **not** a dry run. No raw target files belong in Git.

* UCR: 124 searches per seed (42 and 123); Fungi and three Pig datasets
  are fixed 1-NN decisions. Count searches and scored datasets separately.
* TSER v2: 63 datasets. Tecator belongs to technical admission only.
  Check generation count, phases, roles and configuration before scoring.
  At freeze and again before scoring, replay proposals in seed order and
  recompute each fold RMSE from the saved predictions and sealed TRAIN rows.
  Require the global minimum (graph key breaks ties). Bind every generation
  to the decision; a historical summary alone cannot authorize scoring.
* M4: 402 searches and 198 short-history decisions. A failed search is
  never a reason to take the short route. A frequency is scored only
  after all 100 terminal records are available. An interrupted score must
  be investigated before any new access.

## Observed panel, not the official leaderboard

Aggregate from the earlier **completed** panel including later recovery
work, not this intermediate commit alone. Lower is better. Panel OWA
averages ratios of mean errors to Naive2 within the same group. Do not
average six OWA rows to reconstruct the pooled result. The ARIMA column
is a separate reference, not the ARIMA(1,1,1) graph candidate.

| Frequency | n | Industrial sMAPE (%) | MASE | Panel OWA | ARIMA panel OWA |
|---|---:|---:|---:|---:|---:|
| all | 600 | 12.0036 | 2.5765 | 1.0197 | 0.8998 |
| Y | 100 | 19.3408 | 3.5290 | 1.2045 | 1.0757 |
| Q | 100 | 13.1093 | 1.4865 | 1.0104 | 0.8344 |
| M | 100 | 14.7489 | 1.0545 | 1.0439 | 0.9012 |
| W | 100 | 9.9780 | 2.8639 | 1.1034 | 0.9619 |
| D | 100 | 3.1966 | 5.6038 | 1.3164 | 1.0290 |
| H | 100 | 11.6479 | 0.9211 | 0.5447 | 0.5537 |

Industrial is ahead of this reference only on Hourly. On all 600 tasks
it ranks eighth of thirteen by panel OWA. This is descriptive: no interval
or claim of superiority on a new population. Hourly motivated the later
TRAIN-only study; this panel is not new confirmatory data. Global and
pretrained controls and the rest of #421 remain separate.

Evidence: m4-panel.csv SHA-256
`7cfd4f945055e731844ded2ddfe73dde2a5f6eb6ec80c7fdc9b49cc757092d6c`.
