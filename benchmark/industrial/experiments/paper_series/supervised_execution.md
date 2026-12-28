# Supervised paper queues: execution contracts

## P0.1. TSC GPU profile

In a **new** campaign use `"tsc_execution": {"slots": 2, "adaptive_batches": true}`.
Three Dask processes share 8192 MiB of reservations; choose 1, 2 or 3 simultaneous
neural stages (per-stage reservation = integer division). This is admission,
not a hardware partition. It does not parallelize branches inside one task.
Omission keeps the original single slot, LR 0.001 and batch 16.

TSC uses one recipe, not a TSER grid. For adaptive runs retain at least
32 full batches on the smallest inner epoch-fit split when increasing the
batch: choose the largest of 32, 64, 128, 256 that fits, otherwise keep 16.
Do not use the outer sample count or any score targets. Keep the same
recipe across seeds, architectures and refit. Changing the policy,
recipe or GPU reservation invalidates reuse. Validate at both search and
freeze, including the second freeze check before scoring.

Acceptance: test_tsc_scaling.py checks boundaries, Dask dispatch and
mismatched records. Queue throughput, convergence and actual peak memory
need separate measurement before rollout. No Torch settings change.
