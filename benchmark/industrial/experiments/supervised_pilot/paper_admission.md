# Four-case TRAIN admission (Q-PROVENANCE, Q-TSC, Q-REUSE)

Base: integrated #433–456, f22271ad. This checks execution and replay,
not ranking, model selection, search speedup or the official UCR matrix.
There is no TEST input. Do not run this as a full search or copy these
results to an official comparison. The frozen list below intentionally
does not depend on observed scores.

After a control fails, keep the original receipt. Select only that method
with `--batch controls --control legacy_industrial` (or the actual failed
control) in a new directory, using the original TRAIN and split digests.
Weights are required only when Mantis is selected. Do not replace a prior
success. Record the new revision and environment as a separate attempt.
An MKL prediction made after an operation failed is not a success, even
when the preset silently returns a replacement. Register Industrial for
the whole fit/predict call. Allow only the preset's own budget policy to
substitute a generator and record that decision, including its reasons.
The nested default tabular generators must use the FEDOT TensorData
bridge, fit on the fit partition once and only predict on the score rows.

* Python 3.10, FEDOT d1875e7a, scikit-learn 1.3.2, Dask/distributed
  2024.4.2, aeon 1.0.0. Seed 42. Four pinned UCR TRAIN TSVs:
  ACSF1, ECG200, ArrowHead, GunPoint. Same stratified three-fold profile
  as tsc.json, only inner fold 0; do not score the 20% reserved assessment.
  These local file hashes are not a certificate of an independent cohort.
* The three fixed GPU admission graphs (shared classical DAG, shared DAG
  with CWT-CNN, bypass with recurrence CNN) go through the existing Dask
  executor, two processes, two CUDA admissions, 4096 MiB per reservation,
  240 s per candidate, 900 s per packet. Keep neural_defaults.json, no
  model tuning. Do not infer GPU use from availability: require a training
  trace with a positive optimizer step count on cuda:0 for both networks.
* Controls per PR-01B: MiniRocket + logistic regression outside search,
  earlier Industrial MKL, frozen MantisV2 and HIVE-COTE 2.0. No substitute
  estimator on unavailable input. Run HIVE-COTE separately with its original
  uncontracted parameters. Use probability argmax (including for MKL/SVC),
  not a separate hard decision function. Record accuracy, balanced accuracy
  and log loss. Normalize only probability rounding errors (1e-6).
* Freeze decisions and score-source identities before scoring; keep the
  original export pins separately. Reject incomplete, misordered or altered
  predictions. Require all 28 verified rows, whole-fold coverage, eight
  CUDA traces and identical offline replays. Failures block readiness;
  keep their records and retry only after diagnosing the cause.

The CLI below runs from a clean checkout with the matching dependencies
and the pinned Mantis source on PYTHONPATH. Keep the local model file,
trusted pins and all private vectors outside Git. A fresh output directory
is required for each attempt. The model source and checkpoint must match
the revisions in paper_tsc_controls. The existing paper check CLI also
supports offline verification of each export using its three printed pins.

```text
python -m benchmark.industrial.experiments.supervised_pilot.paper_admission --root TRAIN_ROOT --output FRESH_DIR --batch graphs
python -m benchmark.industrial.experiments.supervised_pilot.paper_admission --root TRAIN_ROOT --output FRESH_DIR --batch controls --weights model.safetensors
python -m benchmark.industrial.experiments.supervised_pilot.paper_admission --root TRAIN_ROOT --output FRESH_DIR --batch hive
```

The technical gate records elapsed wall time, Dask stages and worker peak
reserved CUDA memory. It is not a benchmark of isolated CPU or GPU time.
Inspect the frozen lock before passing the source and predictions to the
offline checker. Report missing methods explicitly; never replace them
with published Mantis scores.
