# GPU admission on AustraliaRainfall (Q-GRID, Q-GPU, Q-CHOICE)

Pilot on 2026-12-24, first inner TRAIN fold, seed 42, NVIDIA A100,
47,865 epoch-fit rows. Measured on 29cb1c4d, verified on 87ad23f1.
One epoch per trial, including validation. Pack wall time in seconds.
The original serial grid was measured once; the new grid and mixed pack
use medians of two passes with reversed slot order.

| Pack | One slot | Two slots | Three slots | One / three |
|---|---:|---:|---:|---:|
| CNN, 8/16/32, two learning rates | 212.36 | n/a | n/a | n/a |
| CNN, 64/128/256, two learning rates | 40.69 | 20.81 | 14.33 | 2.84 |
| CNN + ResNet + InceptionTime, 0.001/128 | 22.86 | 13.16 | 9.48 | 2.41 |

Changing just the grid at one slot reduced CNN packet time by a factor
of 5.22; changing both the grid and the slot count by 14.82. Only the
last column isolates concurrency. All 60 measured trainings used CUDA;
repeated configurations matched. The best CNN validation RMSE after
one epoch changed from 8.52945 to 8.57338. It is not a held-out score.
Three slots meet the 5% rule on both new packs. The single-host 8192 MiB
reservation is shared, not allocated per worker. The existing series
was not switched to this opt-in profile.

Source: p0-train-summary.json SHA-256
`0d0863af77279c964e9aa92488c50f2b2993f9b0d3c2d7c1ee16cce5a85640c9`.
