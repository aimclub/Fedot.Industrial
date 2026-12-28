# P0.3. Per-graph TSER service deadline

The fixed 720 s cutoff may reject a neural branch whose own TRAIN calibration
already took longer. Raising every timeout also delays detecting stalled
classical work. New paper campaign plans therefore pin
`"tser_graph_limits": {"factor": 1.5, "cap_seconds": 172800}` by default.
These are conservative engineering guards, **not** measured speedups
or convergence guarantees. The cap bounds active work to 48 hours even
when a previous measurement was unusually long. Set the policy before
preparing a new plan. Existing fixed plans and the generic Dask default
are unchanged.

1. Before submitting missing calibration jobs, validate every retained
   success (imported or local): each must have one successful `prepare`
   and one successful `neural` stage with finite positive execution time.
   Apply the same check to new results before releasing recipes. Fixed
   plans do not require stage times. Only selected recipes set limits.
   For each of the three selected recipes use the successful prepare and
   neural stage execution seconds over the whole calibration job (already
   includes all folds and refitting). Ignore queue time, failed attempts,
   unselected grid points and the outer wall clock. Reject incomplete,
   ambiguous or non-finite timing evidence before starting the search.
2. Sum those costs for the neural branches actually present in a graph.
   They execute serially within the same candidate. The current TSER space
   admits neural heads only with mean fusion, without extra OOF fits.
   No assumed cache savings. Use
   `min(cap_seconds, max(720, ceil(factor * sum)))`; the empty sum is zero.
   Cap and factor must be finite, cap >= 720, factor >= 1.
3. Bind the cost table to the search journal. Save the limits by graph in
   each generation. Rebuild the Dask vector for only the missing candidates
   in submission order. A retry or a stage transition cannot reset the
   candidate clock. Wait for a GPU remains excluded. Do not introduce any
   aggregate TSER timeout, calibration limit or change to TSC or M4.

Acceptance: test_paper_graph_deadlines.py checks selected costs, arithmetic,
integrity, caching and batch ordering. test_dask_stage_handoff.py checks the
actual timeout boundary and GPU waiting with a synthetic clock. Hardware
validation and measurements of false timeout rates are deferred.
