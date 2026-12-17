# ElectricMotorTemperature: transfer between measurement sessions

PAPER-12C, [#430](https://github.com/aimclub/Fedot.Industrial/issues/430),
Q-STRESS. Base: PR-02A at 4e33be9e. This is an optional stress protocol
inside TRAIN, not the official TSER v2 RMSE comparison.

The [archive construction, Appendix 1.4.1](https://doi.org/10.1007/s10618-024-01027-w)
uses six channels, 60 samples at 2 Hz and maximum rotor temperature in each
window. The archive split is by example, not evidence of separate sessions.
The [source PMSM release](https://www.kaggle.com/datasets/wkirgsn/electric-motor-temperature)
identifies sessions by profile_id. Neither row order nor equal window length
identifies the session. Do not rebuild an alternative random split.

## Inputs and decision

Use the pinned PR-02A TRAIN receipt and a separately authenticated mapping
from the archive producer or a verified join against the original profiles.
The mapping contains version, dataset, train_sha256, source_sha256 (original
profile export), provenance, profiles and windows. A profile gives its
integer profile_id and half-open raw sample interval [start, stop). A
window gives its zero-based TRAIN row, profile_id, absolute raw start and
feature_sha256 (canonical JSON of the six channel vectors in archive order).
An ambiguous join cannot be attested. Do not infer identities from targets.
The independent manifest digest attests provenance; the adapter cannot
authenticate a self-declared mapping. No raw measurements are committed.

Call `paper_motor_sessions.session_plan(root, receipt, receipt_sha256,
manifest, manifest_sha256)`. The adapter loads only TRAIN via
`paper_tser.load_train`, binds every row to one complete source window
and leaves out each whole represented session once. Each fold reports
ordered keys, sizes and the held profile. Use grouped inner splits within
the remaining profiles only. This does not invoke the random outer holdout
of the regression pilot. Missing mapping means `not_admitted` before I/O.
An altered digest, missing ID, overlapping or cross-boundary window,
fragmented profile or mixed partition is an error before any fit.

Acceptance: synthetic reordered windows, exact fold counts and disjoint
profile checks, plus negative cases above. No authenticated crosswalk has
been supplied: **not admitted** for real measurements. No transfer or
quality claim follows from these tests.
