# Exact forecast weight reuse (PAPER-09A)

Source: [#427](https://github.com/aimclub/Fedot.Industrial/issues/427),
`Q-EXACT`. Base: [PR-08 #448](https://github.com/aimclub/Fedot.Industrial/pull/448)
at `2d2b0db6`. Scratch and exact-only use the same fitting/refit path
on a miss. This is a forecast-state artifact, not FEDOT history or
`CpuCheckpoint`; it cannot resume an optimizer, run a donor search or
fine-tune an existing network. No production default changes.

## Exact identity

The versioned key binds the task, complete admitted TRAIN artifact
digest, declared split and role (screening or assessment), prefix
cutoff and actual ordered prefix bytes/shape/dtype, architecture and
its width/depth, input representation and context, horizon, effective
LR and batch size, epoch policy, seed, runtime and numerical profile.
The latter records actual Torch dtype, version, device and device
properties, thread counts, deterministic flags, autocast and TF32.
Changing anything admitted by the key is a miss. Candidate, generation
and comparison time budget are not weight identities. In this PR the
input representation is the fixed univariate anchor from PR-08; no
cross-representation reuse or partial-prefix match is possible.
As in PR-08, input classification by role must come from the trusted
TRAIN release. The prefix API cannot attest the history of bytes a
caller mislabels.

## Publication and reads

Only a completed fresh full-prefix refit with a valid finite forecast
can publish. Store CPU copies of the model's named tensors, including
buffers, the two normalization scales and scalar fit evidence. Do not
store optimizer state or mutable model objects. Use a private local
artifact directory on a filesystem supporting same-directory hard
links. Write and flush a temporary file before its atomic
no-replacement link. Concurrency policy: the first complete checkpoint
wins; an identical concurrent publication is idempotent and a
different payload for the same key is an explicit conflict. Failure or
cancellation before publication leaves the key without a new entry;
a cancellation after the commit boundary does not revoke a valid entry.
The runner observes cancellation at the fit and publication boundaries;
it does not promise to interrupt a running fit.

The reader uses Torch weights-only loading with CPU mapping. It verifies
schema, complete key, metadata and tensor checksums, finite values,
exact tensor names, shapes and dtypes before applying weights to a
fresh model. Unsupported or corrupt records raise, not silently
retrain. No consumer gets a reference to the stored tensors. Restoring
uses ordinary copy semantics and must not allocate an optimizer,
run epoch selection, or take an optimizer step. Use source trace for
provenance and zero work counters for the current hit. Record lookup,
load/copy and publication costs separately from training.

## Code map and verification

- `paper_exact_weights`: immutable disk checkpoint and typed
  compatibility errors. The pre-existing CPU session checkpoint
  and FEDOT search checkpoints are not modified.
- `paper_forecast_refit`: share the same fresh refit between scratch
  and exact-only; expose opt-in `fit_exact_prefix` on an admitted
  prefix. Pass the independently pinned PR-08 plan, family, recipe,
  role and an optional `ExactWeightStore`; omitting the store gives
  scratch. The helper is for an admitted prefix, not a dataset loader.
  PR-08's executor remains scratch by default.
- Synthetic checks cover changes to every part of identity, partially
  written/corrupt checkpoints, tensor layout mismatch without modifying
  the receiver, cancellation/failure, concurrent publication, independent
  loads and bitwise-identical forecasts from synthetic state. No
  official TEST, benchmark or training experiment is part of this PR.
