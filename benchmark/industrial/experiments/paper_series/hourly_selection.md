# MH100 v1: selection after evolution on the Hourly panel

Follow-up to #421. Retrospective report on the fixed 100 series, not
an official M4 score or a new independent panel. The original source
was `4db1f36bf6e6628297e325fc97ea792b54382531`. The selection logic
does not depend on the TSER scaling profile.

## Boundaries

* 35 TRAIN histories of length 700 and 65 of length 960. Seed 42,
  horizon 48 and lag 24. Eleven consecutive disjoint horizons end at
  the end of TRAIN. At each origin only the earlier prefix is available.
* C1,C2: 18 neural recipes on each window, then a population of ten,
  two elites, eight generations with eight new proposals each. Archive
  all 74 graphs. S1–S5: rescore the same archive with uniform weights.
* K2/K4/K5 use nested suffixes of S. M is mean RMSE. R adds half
  the population SD. Ties use graph UID. These are selection rules,
  not different evolutionary operators.
* W1,W2: U uses uniform weights. W minimizes mean window RMSE divided
  by the uniform mean plus 0.05 times squared distance to uniform on
  the simplex. A pair is close if on **each** W window the RMSE between
  its forecasts is at most 5% of the target SD and 10% of the smaller
  branch error. Require complete linkage. Keep the medoid. D drops
  redundant branches and renormalizes; S transfers the group mass;
  0 does nothing. Zero retained mass under D is a recorded failure.
* LATE: an independent search on W1,W2. Freeze all 36 policies,
  LATE and the control recipes before V1/V2. V1 observations can be
  part of the V2 prefix; V1 is a consistency check, not an independent
  replication. The external test split is not used.

## Eight predeclared contrasts

d = 200 (new RMSE - reference RMSE) / (new RMSE + reference RMSE),
zero when both vanish. Negative favors the first arm. The interval
is a percentile interval on the paired mean d on V2 (50,000 draws,
stratified by length, seed 421, Bonferroni 99.375%). W/T/L use a
practical tie of |d| <= 1. Large losses count ordinary RMSE increases
above 10%, except comparison 6 which uses 5%.

| # | New | Reference | n | d V1 | d V2 | Adjusted interval | W/T/L | Large losses |
|---:|---|---|---:|---:|---:|---:|---:|---:|
| 1 | K4-M-U-0 | K2-M-U-0 | 100 | -4.319 | -4.092 | [-10.011, 1.479] | 38/40/22 | 13 |
| 2 | K5-M-U-0 | K2-M-U-0 | 100 | -5.249 | -3.015 | [-9.263, 3.040] | 38/37/25 | 15 |
| 3 | K5-M-U-0 | K4-M-U-0 | 100 | -0.931 | 1.054 | [-2.982, 5.705] | 20/63/17 | 11 |
| 4 | K5-R-U-0 | K5-M-U-0 | 100 | 0.115 | 0.274 | [-3.836, 4.505] | 14/75/11 | 7 |
| 5 | K5-R-W-0 | K5-R-U-0 | 70 | 0.706 | 3.752 | [-1.287, 9.056] | 24/13/33 | 18 |
| 6 | K5-R-W-S | K5-R-W-0 | 9 | -0.322 | -0.295 | [-0.618, -0.056] | 0/9/0 | 0 |
| 7 | K5-R-W-S | K2-M-U-0 | 100 | -4.708 | -0.210 | [-7.142, 6.820] | 48/18/34 | 22 |
| 8 | K5-R-W-S | LATE | 100 | -6.803 | -3.568 | [-11.345, 3.897] | 41/20/39 | 25 |

A superiority claim requires mean d <= -1, upper adjusted limit below
zero, at most 10% large losses and mean d on V1 <= 1. Comparison 5
requires at least ten ensembles. Comparison 6 requires ten changed
graphs, fewer branches in each, upper limit below +1, the V1 check
and the 5% loss guard. **None passed the full rule.**

1. Q-WINDOW: four windows are worth checking independently, especially
   on shorter histories, but the adjusted interval still crosses zero.
2. Q-RISK: adding the penalty changed 25 winners. Lower dispersion on S
   did not establish stability on the later windows.
3. Q-WEIGHT: on 70 ensembles mean d was -7.93 at fitting, then positive
   on V1 and V2. This does not distinguish overfitting from drift.
4. Q-MERGE: 22 branches became 13 on nine graphs. All were practical
   ties on V2; the minimum sample size was missed by one. No independent
   latency measurements.
5. Q-COMBINED: do not replace LATE. A smaller mean error is not sufficient
   given the large-loss counts.

## What this code can reproduce

The public entry point only admits H2, H12, H174 and H182. The other
96 were processed by a separate local inventory and continuation
wrapper with the same core. This PR does not expose that wrapper,
the private inputs, the report generator or a general launch command.
Do not bypass the four-ID boundary. The combined evidence spans
200 histories, 7,400 policy forecasts and 800 control forecasts.

Offline tests: `python -m pytest -q tests/unit/benchmark/test_mh100_hourly.py
tests/unit/benchmark/test_mh100_admission.py tests/unit/benchmark/test_hourly_policy_invariants.py`.

* Frozen plan SHA-256: `51ab24a0aff7ab1fa6ed8ce0f78de521f88915d7b84a42453b95734166c67ea5`
* Paired table SHA-256: `7a2b2c6c0ecfc44d41f8cac98089e5117c7425b4d5f637be96464ec53680ed90`
* Contrasts SHA-256: `b9977bcb317d50c46ccb4257f800af9dce5942550e7d3709fd45cf3bf42fd699`
