# Previous-generation forecast donor (PAPER-09B)

Source: [#427](https://github.com/aimclub/Fedot.Industrial/issues/427),
`Q-WARM`. Base: [PR-09A #449](https://github.com/aimclub/Fedot.Industrial/pull/449)
at `39995e79`. Control: `exact-only`; treatment:
`exact-plus-warm`. An exact hit has priority in both. Scratch remains
the PR-09A reference; a failed donor load is not a silent fallback.
This PR does not run evolution, modify FEDOT history or resume optimizer
state. It is an opt-in building block for one-hop transfer on fixed
forecast candidates.

## Admission

For generation g, the coordinator freezes an independently pinned
catalog of already accepted, successfully published fresh-fit receipts
before starting any candidate in g. Every record binds generation,
candidate ID, exact key, verified checkpoint checksum and preparation
cost. Only **g − 1** is eligible for the primary comparison. Older
receipts may remain in the catalog but are not donors. Records of
generation g are accepted only in the separate diagnostic after that
generation closes; they cannot change the measured treatment or
leak through the completion order. If several compatible donors are
available, choose the longest admissible prefix, then candidate ID,
then exact key as a final tie-break. No fitness or holdout label is
used. No compatible donor means the same fresh path as exact-only.

A donor must match task, TRAIN release, split and role, architecture,
input layout, context, horizon, recipe, seed, epoch policy, runtime
and numeric profile. Only prefix content and cutoff may differ. The
donor prefix must match the target's actual ordered history bytes up
to that cutoff. Its cutoff must not exceed the **start of internal
epoch-selection validation** and must be an admitted origin of the
same role in the frozen TRAIN plan. The donor therefore sees neither
the inner selection labels nor the outer assessment window.

## Training and artifacts

Copy the immutable donor tensors into a new network before creating
AdamW. Use the same target normalization, LR/batch recipe, epoch rule
and full refit as the control. Initialization is a transfer of tensors
into the target normalization, not an assertion that the donor's raw
forecast is unchanged before adaptation. Both epoch selection and
full-prefix refit start from the same donor, with a new optimizer each
time. The epoch schedule is selected on the current prefix and then
replayed on its full available history. Donor tensors, donor
normalization and optimizer state are not mutated or shared. A warm
result is never published under a fresh/exact identity and is not
eligible for later donor chains in this one-hop protocol.

Expose `fit_generation_prefix` on an admitted prefix as in PR-09A.
The donor catalog is not built by scanning the weight directory.
`accept_fresh_donor` binds a committed successful result after its
caller accepts it; `same_generation_candidates` reports a separate
diagnostic and never supplies a donor to the treatment.

## Matched evidence

Run exact-only and exact-plus-warm on the same frozen candidate and
TRAIN window, with independently managed exact stores in comparable
initial states. A pair with different exact hit/miss state, different
source checkpoints on exact hits, or failed work is not a quality
comparison. Reports distinguish exact, fresh, and prior-generation
warm routes, source identity, cutoff, selected epochs, steps,
copy/load time, selection/refit time, and donor preparation cost.
A one-pair cost view charges the donor's preparation and catalog
verification once. When aggregating a campaign, charge a shared donor
once by checkpoint checksum and catalog verification once per sealed
generation, not once per candidate; retain failed attempts and the
planned paired coverage. Pass an `on_failure` observer to collect
elapsed time and any selected donor on a failed or cancelled admitted
attempt; the original failure still propagates. No inference about
gains is made from the synthetic tests.

Tests must cover rejection of future/cross-role/cross-recipe or altered
prefix donors, stable selection independent of receipt order, same-gen
exclusion, publication/checksum checks, exact-hit precedence, and
two fresh optimizers from independent copies of one donor. Do not
open official TEST or train on benchmark data for this PR.
