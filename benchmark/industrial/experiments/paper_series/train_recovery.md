# P0.2. Interrupted TRAIN work

The campaign command `<directory> <plan-sha256> resume-train <tsc|tser> <dataset>`
is explicit, per dataset and never dispatches scoring. Do not run it alongside
a live queue. Only a pinned plan with the same runtime and environment may
continue its own output. A frozen decision, a terminal receipt, a timeout
or any scoring marker is a hard stop, not an instruction to retry. Keep
the original data, role split, seed, device, recipe and execution profile.
If interrupted before publication of a complete role binding, prepare a
fresh working directory instead of guessing the split.

* TSC/TSER search: replay the deterministic proposals from the journal.
  Only missing candidate keys are submitted; partial batches cannot breed.
* TSER calibration: store each finalized success with stage times under a
  coordinator lock. Check the grid order, aliases and TRAIN predictions
  before reuse. Publish recipes only for the complete grid. A manual stop
  is not a timeout. No optimizer state for a partially trained model is
  implied; incomplete jobs restart from scratch. Each local submission
  session records attempts (including worker errors) and elapsed time.
  The total covers those sessions only, excluding downtime and imported
  history. A checkpoint needs its corresponding successful attempt.
  A failed calibration receipt cannot be overwritten by `resume-train`.
* Importing the older operator snapshot is a separate, explicit trust
  decision, not a bypass for a failed runtime check. Prepare a **new**
  pinned campaign. In its input config set `operator_resume[lane][dataset]`
  with `sha256` (stop record), `runtime` and `plan_sha256` (source),
  `seed`, plus `checkpoint_sha256` for TSC. Stage only TRAIN files in
  `<lane>/<dataset>/prior/`: `stop.json` and, for TSC, `checkpoint/`.
  Authorize these pins only from an independently verified snapshot.
  TSER expects operator-stop.v1 and an identical roles digest. TSC checks
  the checkpoint inventory, old binding, each generation and its saved
  predictions. The TSC seed must belong to exactly one job for that
  dataset (42 or 123); only that job consumes the import. The TSER seed
  remains bound to the campaign. Never mix new adaptive batches into an old seed.
* Initial and recovered work is linked to its source. Importing does not
  declare two runtimes numerically equivalent. No raw predictions, data
  or checkpoints belong in Git.

Acceptance: interrupt after successful evaluation and after a complete grid;
check exact remaining keys, immutable evidence and rejection of changed
inputs, invalid folds, untrusted pins and terminal attempts. Verify on
archived TRAIN artifacts without submitting any work.
