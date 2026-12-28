# Three-queue technical admission (2026-12-21)

Server follow-up to #425, not an experiment on cross-candidate reuse.
Comparison B used 9dc192ad with an external block-local context owner;
cedde084 then brought the option into the benchmark. A transient loss
of telemetry invalidated an earlier timing block. Do not mix it in.

One NVIDIA A100, 14 identical TRAIN jobs per block: 4 TSC, 4 TSER and
6 forecasting tasks. Each mode occupied each position once. The gate
checks row/class identity and atol=1e-6, rtol=1e-5 for predictions and
metrics. Across 126 jobs there were 378 matched responses, 342 CUDA
training records and zero maximum observed discrepancy. Cold starts included.

| Block | Wall s | TSC jobs/h | TSER jobs/h | M4 jobs/h |
|---|---:|---:|---:|---:|
| 0-serial | 633.065 | 173.063 | 40.874 | 109.394 |
| 0-static | 329.660 | 163.651 | 43.685 | 102.345 |
| 0-adaptive | 224.233 | 150.843 | 64.229 | 118.298 |
| 1-static | 311.995 | 169.316 | 46.160 | 104.758 |
| 1-adaptive | 243.336 | 171.296 | 59.187 | 119.510 |
| 1-serial | 562.056 | 180.016 | 49.677 | 112.469 |
| 2-adaptive | 217.630 | 173.135 | 66.179 | 121.373 |
| 2-serial | 576.656 | 180.005 | 47.224 | 112.739 |
| 2-static | 321.380 | 166.539 | 44.812 | 106.005 |

Serial lane time is first grant to last release; concurrent lane time
starts at block launch. For each lane take the median of the three
within-rotation rate ratios to serial. Balance is the smallest of these
medians divided by the largest. Static: 321.38 s median, balance 0.986.
Adaptive: 224.23 s, balance 0.679. Serial: 576.66 s. With a minimum
balance of 0.8 the admitted concurrent policy is static, not the fastest
block. This relative rate does not measure a split of VRAM, GPU time
or energy. This is not a measurement of total search acceleration.

Source: gate7-comparison-b-blocks.csv SHA-256
`cf9b196f849ac5a4ca276dae481fb9aafc444a14dc02eb71a72d1bd90e01c9c7`.
