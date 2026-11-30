# Paths and time to a given accuracy — all benchmarks, all methods

Paths and time per estimate (10 threads, compiled tape; generation of the random inputs excluded) needed to reach an
RMSE (including the bias) of 1% and of 0.5% of each Greek, on benchmarks 1–5 of this repository, for

- **smoothing** (every indicator replaced by a logistic of width ε × a natural scale), MC and Sobol: the best ε of the
  grid per Greek and target (an oracle in its favour); "ε …" = the calibration cost, one estimate per ε of the grid at
  that N;
- **the correction of this repository** (unbiased): MC, Sobol option B (time without / with the one-off pilot of the
  rotation, 512 paths), option A where the model layout is known; on benchmarks 4 and 5 with the exact integration of
  the exponential default threshold ("coin");
- **the Kovalov–Naumann corrections** ([comparison](comparison_kovalov_naumann.md)): GVA-local (best mollification
  width s of the grid {0.01, 0.03, 0.1, 0.3} × sd(g), "s …" = its calibration cost), GVA-integral (slice along a coordinate
  axis), and on benchmarks 4 and 5 the event-time correction of first order (drift surrogate) and second order (Stein,
  1-D quadrature), each with the delta correction on the other discontinuities.

Cells: "≈" extrapolated beyond the measured grid (std ∝ N^-1/2; for biased methods from RMSE² = std²·N_big/N + bias²);
"unreachable: bias ≥ x%" — the bias at the largest N exceeds the target at 2 standard errors; "not reached by N
(… not significant)" — the target is not reached on the grid and the bias is not significant. Repetitions: 32 for the
correction (16 from 2^15; 16 on benchmark 5), 16 for smoothing (8 from 2^21), 16 for the Kovalov–Naumann methods (8 on
benchmark 5).

Reproduce — the commands that produced these tables (each script documents its options):

```
C="R=32 R_HI=16 M_RSWITCH=15 STOP_TARGET=0.005 N_PILOT=512 M_LO=8"; export OPENBLAS_NUM_THREADS=1
env $C PRODUCT=b1 M_HI=20 OUT=paths_b1.json python benchmarks/bench_paths_for_accuracy.py
env $C PRODUCT=b3 M_HI=20 OUT=paths_b3.json python benchmarks/bench_paths_for_accuracy.py
env $C PRODUCT=b2 M_HI=20 NO_OPTION_A=1 OUT=paths_b2.json python benchmarks/bench_paths_for_accuracy.py
env $C PRODUCT=credit M_HI=19 MODES=coin OUT=paths_credit.json python benchmarks/bench_paths_for_accuracy.py
R=16 STOP_TARGET=0.005 N_PILOT=512 M_LO=8 PRODUCT=lgm M_HI=11 OUT=paths_lgm.json python benchmarks/bench_paths_for_accuracy.py
for b in b1 b2 b3; do
  PRODUCT=$b REF_JSON=paths_$b.json EPS=0.01,0.03,0.1,0.3,1,3,10 M_LO=10 M_HI=21 R=16 OUT=smooth_$b.json python benchmarks/bench_smoothing_paths.py
  PRODUCT=$b REF_JSON=paths_$b.json EPS=0.01,0.03,0.1,0.3 M_LO=21 M_HI=23 R=8 OUT=smooth_${b}_big.json python benchmarks/bench_smoothing_paths.py
done
PRODUCT=credit REF_JSON=paths_credit.json EPS=0.02,0.05,0.1,0.2,0.5,1,2 M_LO=10 M_HI=20 R=16 OUT=smooth_credit.json python benchmarks/bench_smoothing_paths.py
PRODUCT=lgm REF_JSON=paths_lgm.json EPS=0.1,0.3,1,2,5,10,20 M_LO=10 M_HI=18 R=16 OUT=smooth_lgm.json python benchmarks/bench_smoothing_paths.py
REF_DIR=. S_FRACS=0.03,0.1,0.3 python benchmarks/bench_kn_paths.py                                   # kn_<product>.json
REF_DIR=. CASES=credit,lgm S_FRACS=0.01 SKIP_EVENT=1 OUT_SUFFIX=_s001 python benchmarks/bench_kn_paths.py  # s = 0.01
python benchmarks/make_accuracy_tables.py . > accuracy_tables.md
```

### Benchmark 1: down-and-out call (GBM, 50 dates)

| | dV/dS0 | dV/dsigma |
|---|---|---|
| ***RMSE ≤ 1%*** | | |
| smoothing + MC | 32K (0.02 s; ε 0.15 s) | 2M (1.0 s; ε 11.4 s) |
| smoothing + Sobol | 32K (0.02 s; ε 0.17 s) | 1M (0.54 s; ε 3.7 s) |
| correction + MC | 16K (1.4 s) | 128K (10.3 s) |
| **correction + Sobol, option B** | 512 (0.46 s / 0.56 s) | 8K (0.72 s / 0.81 s) |
| correction + Sobol, option A (model layout) | 512 (0.47 s) | 4K (0.54 s) |
| GVA-local (Naumann) + MC | 32K (4.3 s; s 17.3 s) | ≈456K (≈21.5 s) |
| GVA-local (Naumann) + Sobol | 4K (0.78 s; s 2.8 s) | 128K (17.0 s; s 74.9 s) |
| GVA-integral, axis (Naumann) + MC | 16K (2.2 s) | ≈227K (≈26.3 s) |
| GVA-integral, axis (Naumann) + Sobol | 2K (1.1 s) | 32K (3.8 s) |
| ***RMSE ≤ 0.5%*** | | |
| smoothing + MC | 128K (0.07 s; ε 0.45 s) | 8M (4.2 s; ε 16.6 s) |
| smoothing + Sobol | 64K (0.04 s; ε 0.26 s) | 8M (4.1 s; ε 16.7 s) |
| correction + MC | 64K (4.8 s) | 512K (45.7 s) |
| **correction + Sobol, option B** | 2K (0.49 s / 0.58 s) | 16K (1.2 s / 1.3 s) |
| correction + Sobol, option A (model layout) | 2K (0.49 s) | 16K (1.2 s) |
| GVA-local (Naumann) + MC | 128K (6.2 s; s 75.3 s) | ≈992K (≈129.0 s) |
| GVA-local (Naumann) + Sobol | 16K (2.1 s; s 8.6 s) | 128K (17.0 s; s 74.9 s) |
| GVA-integral, axis (Naumann) + MC | 64K (7.3 s) | ≈1.4M (≈157.1 s) |
| GVA-integral, axis (Naumann) + Sobol | 4K (1.2 s) | 128K (15.3 s) |

### Benchmark 2: 3-asset Phoenix autocallable (Heston)

| | dV/dS1 | dV/dS3 | dV/dxi1 | dV/dkappa1 |
|---|---|---|---|---|
| ***RMSE ≤ 1%*** | | | | |
| smoothing + MC | 512K (0.23 s; ε 1.4 s) | 1M (0.47 s; ε 2.8 s) | 4M (1.5 s; ε 6.0 s) | 1M (0.40 s; ε 2.8 s) |
| smoothing + Sobol | 512K (0.19 s; ε 1.3 s) | 1M (0.39 s; ε 2.7 s) | 4M (1.5 s; ε 6.0 s) | 256K (0.10 s; ε 0.67 s) |
| correction + MC | 64K (4.4 s) | 32K (2.4 s) | 1M (107.4 s) | 256K (16.3 s) |
| **correction + Sobol, option B** | 16K (1.3 s / 1.4 s) | 32K (2.2 s / 2.3 s) | 256K (16.3 s / 16.3 s) | 64K (4.2 s / 4.3 s) |
| GVA-local (Naumann) + MC | ≈888K (≈37.2 s) | ≈598K (≈73.3 s) | unreachable: bias ≥ 28% | ≈1.9M (≈79.3 s) |
| GVA-local (Naumann) + Sobol | ≈432K (≈18.2 s) | ≈290K (≈35.6 s) | ≈2.5M (≈104.3 s) | ≈1.1M (≈44.8 s) |
| GVA-integral, axis (Naumann) + MC | unreachable: bias ≥ 100% | ≈148K (≈11.6 s) | unreachable: bias ≥ 100% | unreachable: bias ≥ 100% |
| GVA-integral, axis (Naumann) + Sobol | unreachable: bias ≥ 100% | 64K (5.2 s) | unreachable: bias ≥ 100% | unreachable: bias ≥ 100% |
| ***RMSE ≤ 0.5%*** | | | | |
| smoothing + MC | 2M (0.76 s; ε 8.8 s) | 8M (3.1 s; ε 12.3 s) | ≈107.6M (≈39.5 s) | 2M (0.77 s; ε 8.8 s) |
| smoothing + Sobol | 4M (1.5 s; ε 6.0 s) | 8M (3.1 s; ε 12.3 s) | ≈44.8M (≈16.4 s) | 2M (0.77 s; ε 8.5 s) |
| correction + MC | 256K (16.3 s) | 128K (8.6 s) | ≈1.8M (≈188.5 s) | 1M (107.4 s) |
| **correction + Sobol, option B** | 256K (16.3 s / 16.3 s) | 128K (8.4 s / 8.5 s) | 1M (100.8 s / 100.9 s) | 256K (16.3 s / 16.3 s) |
| GVA-local (Naumann) + MC | ≈4.9M (≈206.5 s) | unreachable: bias ≥ 6% | unreachable: bias ≥ 0.53% | unreachable: bias ≥ 18% |
| GVA-local (Naumann) + Sobol | ≈2.0M (≈85.9 s) | ≈3.2M (≈392.5 s) | ≈10.9M (≈459.0 s) | ≈4.3M (≈180.9 s) |
| GVA-integral, axis (Naumann) + MC | unreachable: bias ≥ 100% | ≈593K (≈46.4 s) | unreachable: bias ≥ 100% | unreachable: bias ≥ 100% |
| GVA-integral, axis (Naumann) + Sobol | unreachable: bias ≥ 100% | ≈340K (≈26.9 s) | unreachable: bias ≥ 100% | unreachable: bias ≥ 100% |

### Benchmark 3: down-and-out call (GBM + Hull–White)

| | dV/dS0 | dV/dsigma | dV/dr0 | dV/dsigma_r |
|---|---|---|---|---|
| ***RMSE ≤ 1%*** | | | | |
| smoothing + MC | 32K (0.03 s; ε 0.20 s) | 1M (0.69 s; ε 4.8 s) | 8K (0.01 s; ε 0.08 s) | 2M (1.4 s; ε 15.2 s) |
| smoothing + Sobol | 16K (0.02 s; ε 0.13 s) | 1M (0.69 s; ε 4.8 s) | 2K (0.00 s; ε 0.03 s) | 128K (0.09 s; ε 0.61 s) |
| correction + MC | 16K (1.6 s) | 64K (6.5 s) | 8K (0.97 s) | 1M (295.0 s) |
| **correction + Sobol, option B** | 512 (0.58 s / 0.82 s) | 8K (0.95 s / 1.2 s) | 512 (0.58 s / 0.82 s) | 64K (6.2 s / 6.4 s) |
| correction + Sobol, option A (model layout) | 512 (0.58 s) | 8K (0.94 s) | 512 (0.58 s) | 16K (1.6 s) |
| GVA-local (Naumann) + MC | 32K (2.3 s; s 25.8 s) | ≈176K (≈35.2 s) | 8K (0.91 s; s 6.9 s) | ≈1.0M (≈69.2 s) |
| GVA-local (Naumann) + Sobol | 8K (1.6 s; s 6.8 s) | 64K (13.3 s; s 52.8 s) | ≤1K (0.67 s; s 2.1 s) | 128K (26.0 s; s 116.8 s) |
| GVA-integral, axis (Naumann) + MC | 16K (2.8 s) | ≈218K (≈34.2 s) | 16K (2.8 s) | ≈558K (≈87.5 s) |
| GVA-integral, axis (Naumann) + Sobol | 4K (1.5 s) | 64K (10.0 s) | ≤1K (1.4 s) | 64K (10.0 s) |
| ***RMSE ≤ 0.5%*** | | | | |
| smoothing + MC | 128K (0.08 s; ε 0.60 s) | 8M (5.5 s; ε 21.9 s) | 64K (0.05 s; ε 0.33 s) | 8M (5.5 s; ε 21.9 s) |
| smoothing + Sobol | 128K (0.09 s; ε 0.61 s) | 2M (1.4 s; ε 15.2 s) | 8K (0.01 s; ε 0.09 s) | 1M (0.69 s; ε 4.8 s) |
| correction + MC | 64K (6.5 s) | 1M (295.0 s) | 64K (6.5 s) | ≈3.8M (≈18 min) |
| **correction + Sobol, option B** | 2K (0.63 s / 0.87 s) | 32K (3.1 s / 3.4 s) | 2K (0.63 s / 0.87 s) | 128K (13.4 s / 13.6 s) |
| correction + Sobol, option A (model layout) | 2K (0.64 s) | 16K (1.6 s) | 2K (0.64 s) | 64K (6.2 s) |
| GVA-local (Naumann) + MC | 128K (9.0 s; s 117.0 s) | ≈910K (≈181.9 s) | 32K (6.1 s; s 25.8 s) | ≈4.4M (≈15 min) |
| GVA-local (Naumann) + Sobol | 16K (3.2 s; s 12.8 s) | ≈295K (≈58.6 s) | 4K (1.0 s; s 3.9 s) | ≈208K (≈41.2 s) |
| GVA-integral, axis (Naumann) + MC | 64K (10.0 s) | ≈938K (≈147.1 s) | 64K (10.0 s) | ≈4.8M (≈12 min) |
| GVA-integral, axis (Naumann) + Sobol | 32K (5.0 s) | ≈497K (≈78.6 s) | 4K (1.5 s) | 128K (20.7 s) |

### Benchmark 4: credit-linked autocallable (σλ = 0.10)

| | dV/dlambda0 | dV/dsigma_lambda | dV/dS1 |
|---|---|---|---|
| ***RMSE ≤ 1%*** | | | |
| smoothing + MC | unreachable: bias ≥ 1.82% | ≈94.9G (≈46.7 h) | ≈5.5M (≈9.2 s) |
| smoothing + Sobol | ≈69.7M (≈123.1 s) | unreachable: bias ≥ 10% | ≈2.6M (≈4.4 s) |
| correction, coin + MC | 4K (1.6 s) | 256K (73.1 s) | 256K (73.1 s) |
| **correction, coin + Sobol, option B** | 2K (1.2 s / 4.3 s) | 64K (17.3 s / 20.4 s) | 64K (17.3 s / 20.4 s) |
| GVA-local (Naumann) + MC | unreachable: bias ≥ 8% | unreachable: bias ≥ 1.50% | unreachable: bias ≥ 1.21% |
| GVA-local (Naumann) + Sobol | unreachable: bias ≥ 10% | unreachable: bias ≥ 10% | ≈421K (≈19 min) |
| GVA-integral, axis (Naumann) + MC | 8K (14.9 s) | not reached by 32K (\|mean−ref\| ≈ 1.31%, not significant) | unreachable: bias ≥ 107% |
| GVA-integral, axis (Naumann) + Sobol | ≤1K (8.8 s) | ≈36K (≈52.1 s) | unreachable: bias ≥ 107% |
| event time (Kovalov–Naumann), 1st order (drift) + MC | unreachable: bias ≥ 1.29% | ≈4.0M (≈14 min) | ≈133K (≈27.5 s) |
| event time (Kovalov–Naumann), 1st order (drift) + Sobol | unreachable: bias ≥ 1.29% | ≈55K (≈12.0 s) | ≈107K (≈23.5 s) |
| event time (Kovalov–Naumann), 2nd order (Stein) + MC | ≈63K (≈13.0 s) | not reached by 32K (\|mean−ref\| ≈ 2.69%, not significant) | ≈133K (≈27.4 s) |
| event time (Kovalov–Naumann), 2nd order (Stein) + Sobol | ≈50K (≈10.7 s) | not reached by 32K (\|mean−ref\| ≈ 2.88%, not significant) | ≈107K (≈22.7 s) |
| event time (Kovalov–Naumann), 2nd order (quadrature) + MC | 8K (3.4 s) | not reached by 32K (\|mean−ref\| ≈ 1.75%, not significant) | ≈133K (≈28.6 s) |
| event time (Kovalov–Naumann), 2nd order (quadrature) + Sobol | 4K (3.3 s) | ≈121K (≈25.2 s) | ≈107K (≈22.3 s) |
| ***RMSE ≤ 0.5%*** | | | |
| smoothing + MC | unreachable: bias ≥ 1.82% | unreachable: bias ≥ 5% | unreachable: bias ≥ 3% |
| smoothing + Sobol | ≈291.8M (≈515.4 s) | unreachable: bias ≥ 10% | ≈23.2M (≈40.4 s) |
| correction, coin + MC | 16K (4.7 s) | ≈2.2M (≈37 min) | ≈608K (≈10 min) |
| **correction, coin + Sobol, option B** | 4K (1.6 s / 4.7 s) | 256K (73.5 s / 76.6 s) | 256K (73.5 s / 76.6 s) |
| GVA-local (Naumann) + MC | unreachable: bias ≥ 8% | unreachable: bias ≥ 1.50% | unreachable: bias ≥ 1.21% |
| GVA-local (Naumann) + Sobol | unreachable: bias ≥ 10% | unreachable: bias ≥ 0.66% | unreachable: bias ≥ 14% |
| GVA-integral, axis (Naumann) + MC | 32K (46.2 s) | not reached by 32K (\|mean−ref\| ≈ 1.31%, not significant) | unreachable: bias ≥ 107% |
| GVA-integral, axis (Naumann) + Sobol | 4K (10.5 s) | ≈149K (≈214.5 s) | unreachable: bias ≥ 107% |
| event time (Kovalov–Naumann), 1st order (drift) + MC | unreachable: bias ≥ 1.29% | not reached by 32K (\|mean−ref\| ≈ 0.90%, not significant) | ≈534K (≈110.2 s) |
| event time (Kovalov–Naumann), 1st order (drift) + Sobol | unreachable: bias ≥ 1.29% | ≈416K (≈90.8 s) | ≈626K (≈136.7 s) |
| event time (Kovalov–Naumann), 2nd order (Stein) + MC | ≈834K (≈172.0 s) | not reached by 32K (\|mean−ref\| ≈ 2.69%, not significant) | ≈534K (≈110.1 s) |
| event time (Kovalov–Naumann), 2nd order (Stein) + Sobol | ≈207K (≈43.9 s) | not reached by 32K (\|mean−ref\| ≈ 2.88%, not significant) | ≈626K (≈132.4 s) |
| event time (Kovalov–Naumann), 2nd order (quadrature) + MC | 32K (7.0 s) | not reached by 32K (\|mean−ref\| ≈ 1.75%, not significant) | ≈534K (≈114.9 s) |
| event time (Kovalov–Naumann), 2nd order (quadrature) + Sobol | 16K (4.0 s) | not reached by 32K (\|mean−ref\| ≈ 0.53%, not significant) | ≈626K (≈130.0 s) |

### Benchmark 5: range accrual on a 3M LGM rate (252 days)

| | dV/dR0 | dV/dsigma_r | dV/dlambda0 |
|---|---|---|---|
| ***RMSE ≤ 1%*** | | | |
| smoothing + MC | 64K (0.35 s; ε 2.5 s) | 32K (0.20 s; ε 1.4 s) | ≈339.0M (≈31 min) |
| smoothing + Sobol | ≤1K (0.02 s; ε 0.12 s) | 4K (0.04 s; ε 0.27 s) | ≈23.1M (≈123.4 s) |
| correction, coin + MC | 512 (39.8 s) | 2K (31.9 s) | 1K (33.0 s) |
| **correction, coin + Sobol, option B** | ≤256 (23.3 s / 71.8 s) | ≤256 (23.3 s / 71.8 s) | ≤256 (23.3 s / 71.8 s) |
| GVA-local (Naumann) + MC | not reached by 1K (\|mean−ref\| ≈ 2.39%, not significant) | unreachable: bias ≥ 1.31% | unreachable: bias ≥ 26% |
| GVA-local (Naumann) + Sobol | not reached by 1K (\|mean−ref\| ≈ 1.04%, not significant) | unreachable: bias ≥ 1.49% | unreachable: bias ≥ 7% |
| GVA-integral, axis (Naumann) + MC | not reached by 1K (\|mean−ref\| ≈ 2.58%, not significant) | not reached by 1K (\|mean−ref\| ≈ 1.10%, not significant) | 512 (61.2 s) |
| GVA-integral, axis (Naumann) + Sobol | not reached by 1K (\|mean−ref\| ≈ 1.65%, not significant) | ≈10K (≈11 min) | ≤256 (55.1 s) |
| event time (Kovalov–Naumann), 1st order (drift) + MC | 512 (34.5 s) | ≈3K (≈82.3 s) | 1K (30.7 s) |
| event time (Kovalov–Naumann), 1st order (drift) + Sobol | ≤256 (20.7 s) | ≤256 (20.7 s) | ≤256 (20.7 s) |
| event time (Kovalov–Naumann), 2nd order (Stein) + MC | 512 (34.2 s) | ≈3K (≈82.5 s) | 1K (30.8 s) |
| event time (Kovalov–Naumann), 2nd order (Stein) + Sobol | ≤256 (20.3 s) | ≤256 (20.3 s) | ≤256 (20.3 s) |
| event time (Kovalov–Naumann), 2nd order (quadrature) + MC | 512 (34.7 s) | ≈3K (≈82.2 s) | 1K (30.6 s) |
| event time (Kovalov–Naumann), 2nd order (quadrature) + Sobol | ≤256 (20.6 s) | ≤256 (20.6 s) | ≤256 (20.6 s) |
| ***RMSE ≤ 0.5%*** | | | |
| smoothing + MC | ≈304K (≈1.6 s) | 128K (0.66 s; ε 4.7 s) | unreachable: bias ≥ 3% |
| smoothing + Sobol | 4K (0.04 s; ε 0.27 s) | 16K (0.13 s; ε 0.84 s) | ≈136.6M (≈12 min) |
| correction, coin + MC | 1K (33.0 s) | ≈4K (≈64.9 s) | 2K (31.9 s) |
| **correction, coin + Sobol, option B** | ≤256 (23.3 s / 71.8 s) | ≤256 (23.3 s / 71.8 s) | ≤256 (23.3 s / 71.8 s) |
| GVA-local (Naumann) + MC | not reached by 1K (\|mean−ref\| ≈ 2.39%, not significant) | unreachable: bias ≥ 0.86% | unreachable: bias ≥ 26% |
| GVA-local (Naumann) + Sobol | unreachable: bias ≥ 0.56% | unreachable: bias ≥ 1.49% | unreachable: bias ≥ 7% |
| GVA-integral, axis (Naumann) + MC | not reached by 1K (\|mean−ref\| ≈ 2.58%, not significant) | not reached by 1K (\|mean−ref\| ≈ 1.10%, not significant) | ≈2K (≈112.4 s) |
| GVA-integral, axis (Naumann) + Sobol | not reached by 1K (\|mean−ref\| ≈ 1.65%, not significant) | ≈401K (≈7.5 h) | ≤256 (55.1 s) |
| event time (Kovalov–Naumann), 1st order (drift) + MC | 1K (30.7 s) | ≈47K (≈24 min) | ≈1K (≈40.2 s) |
| event time (Kovalov–Naumann), 1st order (drift) + Sobol | ≤256 (20.7 s) | ≤256 (20.7 s) | ≤256 (20.7 s) |
| event time (Kovalov–Naumann), 2nd order (Stein) + MC | 1K (30.8 s) | ≈47K (≈24 min) | ≈1K (≈40.3 s) |
| event time (Kovalov–Naumann), 2nd order (Stein) + Sobol | ≤256 (20.3 s) | ≤256 (20.3 s) | ≤256 (20.3 s) |
| event time (Kovalov–Naumann), 2nd order (quadrature) + MC | 1K (30.6 s) | ≈47K (≈24 min) | ≈1K (≈40.2 s) |
| event time (Kovalov–Naumann), 2nd order (quadrature) + Sobol | ≤256 (20.6 s) | ≤256 (20.6 s) | ≤256 (20.6 s) |
