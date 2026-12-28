# Three-queue technical admission

This is a TRAIN-only workload, not an official scoring command, an evolution
launcher or evidence of a search-quality improvement. Use a clean pinned
runtime and a single Linux host with one visible NVIDIA GPU. Record its driver,
environment, CPUs, source revision, operator-approved run plan and all parent
pins outside the output tree. Never pass an official evaluation bundle to this
driver.

> **Restart limitation:** Do not restart the dispatcher after losing its
> coordinator until the recorded process groups have been checked for live
> workers. JSON decodes the journal's process group IDs as strings, but the
> operating system reports numeric IDs. The current restart check can miss
> a surviving worker and grant its reservation twice. An existing journal
> is not evidence that the earlier work has stopped.

## Inputs

* `inputs/fedot_ind/data/<case>/<case>_TRAIN.tsv`: the four hashed sources
  from the [TSC gate](../supervised_pilot/paper_admission.md). The measured
  packet is the three graph methods on the first inner fold. It does not time
  HIVE-COTE, MiniRocket, MKL or Mantis.
* `inputs/tser/{seal.json,<case>/development/}`: the four existing supervised
  pilot development receipts. `inputs/tser-v2/train-pins.json` maps each
  official dataset to its TRAIN receipt and receipt identity per
  [PAPER-02A](../../protocols/paper_tser.md). Store only TRAIN members under
  this root. Verify the archive and record both manifest file digests
  independently. For the three shared cases compare released TRAIN features
  and targets on the exact development keys. AppliancesEnergy retains the
  original temporal split: the v2 untimestamped release cannot reconstruct
  that split by itself. Tecator is an external engineering check.
* `inputs/m4/`: original M4-info.csv and six group TRAIN CSVs from the
  [pinned M4 release](../../protocols/paper_m4.md). The 600 prefixes and
  the technical cohort have separate identities. Within each group, take
  the first panel ID in hash order with enough observations for epoch
  selection, two chronological screening horizons and a later evaluation
  horizon. Context 24, seed 42. The minimum length for horizon H is
  `max(48,24+H)+4H`. No selected Yearly prefix is long enough. Y15064
  is authorized ONLY for technical testing. Never count it in the panel.

## Preparation

Use a fresh private directory OUT outside the repository. Prepare the input
directories above. In the admitted environment call
`server_admission.forecast.prepare(OUT / 'inputs/m4', OUT / 'panel')`
with pathlib paths. This verifies organizer metadata, Git blob IDs and the
frozen panel. Keep its returned digest separately. Set the approved thread
limits before launching workers. Do not edit the runtime while screening.

For the explicit two-worker admission use
`prepare(source, output, fit_profile='ordered-cuda-replay@1')` instead.
This keeps the native profile unchanged and requires a **new** cohort pin.
First verify ordered temporal projections, full and partial batches, and
independent fresh refits on the target GPU as described in the
[screening protocol](screening.md). During screening two processes share one
grant, with at most 4 GiB of reported peak allocation per worker. M36763
runs first. The 900-second limit applies to summed measured fit times per
arm, including the selected models' assessment, not to concurrent wall
time. Both arms use the same pool. Each timed M4 packet still has one
Dask worker. There is no automatic production fallback: see the separate
[short-history proposal](../../protocols/paper_m4_short.md).

From the repository, with the project and pinned dependencies on PYTHONPATH:

```text
python -m benchmark.industrial.experiments.server_admission.screen OUT/panel PANEL_PIN OUT/screen
python -m benchmark.industrial.experiments.server_admission OUT freeze SELECTION_PIN ARCHIVE_PINS_SHA256 PILOT_SEAL_SHA256
python -m benchmark.industrial.experiments.server_admission OUT run PACKET_PIN OUT/comparison
```

Record each printed pin before proceeding. The screen runs all 36 evaluations
per series once, then both recipe variants on a separate TRAIN window. The
900-second screened budget includes its evaluation, as in PAPER-08; no
selective reuse of failed rows. Every compared mode refits the same three
selected configurations on the assessment prefix, never repeats LR selection
and never carries weights between modes. The timing worker verifies the
frozen choice against the full grid.

## Numerical and monitoring profiles

The supervised admission packets pin `ordered-windows@1`. The neural heads
use explicit temporal windows or image patches for ordinary ungrouped
unit-stride convolutions, without changing Torch settings. This profile
is part of the fit-cache key. It changes floating-point reduction order:
compare independent runs within the profile, not against native weights
or predictions. The general supervised pilot keeps its native default.

On the single-device Linux host, optionally append `--resident-monitor`
to **freeze** to retain one CUDA context in the coordinator for each
block. This is off by default and part of the packet pin. No worker
inherits that context. Initialization is outside the block timer;
`monitor.json` records startup seconds and initial free and total bytes.
Do not add this memory back to available capacity. Keep the same policy
for all modes. A separate `nvidia-smi` stream supplies fresh readings
under both policies. The first missing reading after 5 s pauses grants;
recovery requires 300 healthy seconds, and a second failure during
recovery stops dispatch. A block with a telemetry timeout is **never**
eligible for the comparison, even if all predictions are correct.

## Limits and interpretation

The dispatch lock coordinates processes of this user using this launcher,
not arbitrary GPU clients. Each grant admits a complete cold packet and
reserves 12 physical cores, 32 GiB host RAM and 8 GiB GPU memory. CPU topology
is specific to the measured two-socket host. Dask worker limits are explicit
(8 GiB per process). The original TSC graph packet uses two 4 GiB stages;
TSER uses one 8 GiB stage and three workers. M4 uses a single CUDA worker.
A grant is not a hardware partition. GPU memory that cannot be attributed
to a worker PID is counted conservatively. GNU timeout limits a timed
packet to 1200 s from dispatch, excluding queue wait. A failed block stops
further dispatch; allow running work to exit and investigate the retained
logs before creating another run. Do not release a live worker's reservation.

The serial reference measures one cold packet at a time. Static allows one
per queue. Adaptive grants a second independent case to a busy queue only
when capacity is available and no other eligible queue needs its first
grant. Each of three rotations changes which mode runs first. Compare
end-to-end block times, not sums of concurrent job durations. Use the same
case IDs, predictions, class/row order and metrics throughout (absolute
tolerance 1e-6, relative 1e-5). The cold comparison includes process and
cluster startup. It does not estimate warm throughput or the effect of
individual cache optimizations in PAPER-07.

Each block retains `events.jsonl`, per-task logs and artifacts, `block.json`
and, only after comparison, `verified.json`. Read `summary.json` only for
three complete matched rotations. No quality result or production launch
is implied. Keep raw arrays, weights, credentials and logs out of Git.
