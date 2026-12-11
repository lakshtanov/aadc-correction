# Paths and time to a given accuracy — all benchmarks, all methods, the automatic selection first

Paths and time per estimate (wall clock, a budget of 10 AADC threads, compiled tape; generation of the random inputs excluded; [performance.md](performance.md)) needed to reach an
RMSE (including the bias) of 1% and of 0.5% of each Greek, on benchmarks 1–6 and the timer option, for

- **the automatic selection** (`auto_select.AutoSelectDriver`, [docs/auto_select.md](auto_select.md); rows "auto-select") — always the first rows. Above each
  table: the families of discontinuities it found on the tape and the method it chose. Where it chose a driver that is
  also in the table (benchmarks 1–5: the δ-correction, with the coin on 4 and 5), its rows are that driver's run on the
  same paths, and the run is checked to be **bitwise equal** (`benchmarks/bench_hybrid_check.py`). Where it chose
  something else (benchmark 6: a bump with common random numbers), its rows are its own run, and its one-off setup
  (family detection, calibration of ε or of the bump steps) is shown;
- **smoothing** (every indicator replaced by a logistic of width ε × a natural scale), MC and Sobol: the best ε of the
  grid per Greek and target (an oracle in its favour; the automatic selection has no oracle and calibrates ε itself); "ε …" = the
  calibration cost, one estimate per ε of the grid at that N;
- **the δ-correction of this repository** (unbiased for the grid model): MC, Sobol option B (time without / with the
  one-off pilot of the rotation, 512 paths), option A where the model layout is known; on benchmarks 4 and 5 with the
  exact integration of the exponential default threshold ("coin"); on benchmark 6 with every crossing of the line;
- **the Kovalov–Naumann corrections** ([comparison](comparison_kovalov_naumann.md); their Sobol times include the one-off
  pilot of the rotation, as for the correction: GVA the rotation of the product's tape, the hybrid that of its event tape): GVA-local (best mollification
  width s of the grid {0.01, 0.03, 0.1, 0.3} × sd(g), "s …" = its calibration cost), GVA-integral (slice along a coordinate
  axis), and on benchmarks 4, 5 and the timer the event-time correction of first order (drift surrogate) and second order
  (Stein, 1-D quadrature), each with the δ-correction on the other discontinuities. They were not run on benchmark 6
  (no event time; GVA was not adapted to the margin-call cascades).

Cells: "≈" extrapolated beyond the measured grid (std ∝ N^-1/2; for biased methods from RMSE² = std²·N_big/N + bias²);
"unreachable: bias ≥ x%" — the bias at the largest N exceeds the target at 2 standard errors of the method and the
reference combined; "not reached by N (… not significantly above the target)" — the target is not reached on the
grid and the bias is not significantly larger than the target. Extrapolated times use the best per-path rate of the
three largest N (a load spike of the shared machine at the largest N must not scale the forecast). Sobol times include
the one-off pilot of the rotation for every method that needs one (the correction, the Kovalov–Naumann methods, the
bump of benchmark 6, and smoothing on benchmarks 4–6; smoothing on benchmarks 1–3 uses the Brownian bridge, no pilot). Repetitions: 32 for the correction (16 from 2^15; 16 on benchmark 5; 8 on benchmark 6), 16 for smoothing
(32 on benchmarks 1 and 6 since 6.12, 2^10–2^21 and 2^10–2^18; 8 from 2^21), 16 for the Kovalov–Naumann methods (8 on benchmark 5), 8 for the automatic selection on benchmark 6,
16 on the timer. References and their precision, the two targets (grid model / continuous event time), the time rules:
[methodology.md](methodology.md).

**Summary.** The automatic selection is never slower than the driver it chooses — it *is* that driver on benchmarks 1–5. Where
the correction is the fastest unbiased method (the barrier vegas, every credit Greek) the selection inherits it; where
smoothing with the best ε is faster (deltas, rate Greeks, the Phoenix), smoothing is an oracle and biased at 0.5% in
several cells. On benchmark 6 the correction is unbiased but needs hours; the selection detects the many crossings per
line and switches to a bump with tuned steps (1% on ∂V/∂σ in 2.4 s MC, 0.78 s Sobol, plus a 22 s setup). On the timer
it uses the event-time term of Kovalov–Naumann when the continuous target is asked for and the tails allow it, and δ
otherwise; at ξ = 0.3 with 208 steps this fallback is conservative (Hill index 2.26 against the threshold 2.3): the
event-time term would have reached 1% on ∂V/∂v0 for the continuous target in about a minute, δ needs ≈61 min with MC (≈121 s with Sobol) for the
grid target.

Reproduce — every input is in [results/](../results/README.md):

```
# benchmarks 1-5: the runs of results/accuracy (commands in results/README.md) and the hybrid check
OPENBLAS_NUM_THREADS=1 OUT_DIR=hybrid python benchmarks/bench_hybrid_check.py                  # hybrid_<p>.json
# benchmark 6
python benchmarks/bench_cva_csa_bump_ref.py                                                      # reference, 2^23 paths
PRODUCT=cva_csa R=8 M_LO=8 M_HI=11 N_PILOT=512 BUMP_M=131072 OUT=paths_cva_csa.json python benchmarks/bench_paths_for_accuracy.py
PRODUCT=cva_csa MODES=hybrid REF_GREEK=<from the reference> R=8 M_LO=10 M_HI=17 N_PILOT=512 BUMP_M=131072 \
    OUT=paths_cva_csa_hybrid.json python benchmarks/bench_paths_for_accuracy.py
PRODUCT=cva_csa REF_JSON=paths_cva_csa.json EPS=0.1,0.3,1,3 M_LO=10 M_HI=18 R=8 OUT=smooth_cva_csa.json python benchmarks/bench_smoothing_paths.py
# the tables of benchmarks 1-6
mkdir in && cp results/accuracy/*.json results/hybrid/*.json results/cva_csa/smooth_cva_csa*.json in/
python benchmarks/merge_cva_csa_inputs.py results/cva_csa/paths_cva_csa.json results/cva_csa/paths_cva_csa_hybrid.json \
    results/cva_csa/bump_ref_cva_csa.json in
python benchmarks/make_accuracy_tables.py in
# the timer
XI=<0.3|0.5> NSTEP=<52|208> R=16 M_LO=10 M_HI=<15|14> python benchmarks/bench_timer_paths.py
python benchmarks/make_timer_tables.py results/timer/hybrid_choice.json results/timer/timer_paths_xi{0.3,0.5}_N{52,208}.json
```

### Benchmark 1: down-and-out call (GBM, 50 dates)

Automatic selection (auto_select.py, target discrete): families {'coin': 0, 'chain_long': [], 'chain_short': 0, 'multi_root': 0, 'cascade': 0, 'dated': 50} -> **delta**; bitwise equal to the run of 'correction' on the same paths: True.

| | dV/dS0 | dV/dsigma |
|---|---|---|
| ***RMSE ≤ 1%*** | | |
| **auto-select + MC** | **16K (1.4 s)** | **128K (10.3 s)** |
| **auto-select + Sobol, option B** | **512 (0.46 s / 0.56 s)** | **8K (0.72 s / 0.81 s)** |
| smoothing + MC | 32K (0.02 s; ε 0.19 s) | 2M (1.1 s; ε 11.6 s) |
| smoothing + Sobol | 16K (0.02 s; ε 0.15 s) | 1M (0.53 s; ε 4.2 s) |
| correction + MC | 16K (1.4 s) | 128K (10.3 s) |
| **correction + Sobol, option B** | 512 (0.46 s / 0.56 s) | 8K (0.72 s / 0.81 s) |
| correction + Sobol, option A (model layout) | 512 (0.47 s) | 4K (0.54 s) |
| GVA-local (Naumann) + MC | 16K (2.1 s; s 8.6 s) | ≈456K (≈21.5 s) |
| GVA-local (Naumann) + Sobol | 4K (0.88 s; s 2.8 s) | 128K (17.1 s; s 74.9 s) |
| GVA-integral, axis (Naumann) + MC | 16K (2.2 s) | ≈227K (≈25.1 s) |
| GVA-integral, axis (Naumann) + Sobol | 2K (1.2 s) | 32K (3.9 s) |
| ***RMSE ≤ 0.5%*** | | |
| **auto-select + MC** | **64K (4.8 s)** | **512K (45.7 s)** |
| **auto-select + Sobol, option B** | **2K (0.49 s / 0.58 s)** | **16K (1.2 s / 1.3 s)** |
| smoothing + MC | 128K (0.07 s; ε 0.55 s) | 8M (4.2 s; ε 16.6 s) |
| smoothing + Sobol | 64K (0.04 s; ε 0.37 s) | 8M (4.1 s; ε 16.7 s) |
| correction + MC | 64K (4.8 s) | 512K (45.7 s) |
| **correction + Sobol, option B** | 2K (0.49 s / 0.58 s) | 16K (1.2 s / 1.3 s) |
| correction + Sobol, option A (model layout) | 2K (0.49 s) | 16K (1.2 s) |
| GVA-local (Naumann) + MC | 64K (8.6 s; s 34.0 s) | ≈992K (≈129.0 s) |
| GVA-local (Naumann) + Sobol | 16K (2.2 s; s 8.6 s) | 128K (17.1 s; s 74.9 s) |
| GVA-integral, axis (Naumann) + MC | 64K (7.3 s) | ≈1.4M (≈150.3 s) |
| GVA-integral, axis (Naumann) + Sobol | 4K (1.3 s) | 128K (15.4 s) |

### Benchmark 2: 3-asset Phoenix autocallable (Heston)

Automatic selection (auto_select.py, target discrete): families {'coin': 0, 'chain_long': [], 'chain_short': 0, 'multi_root': 0, 'cascade': 7, 'dated': 24} -> **delta**; bitwise equal to the run of 'correction' on the same paths: True.

| | dV/dS1 | dV/dS3 | dV/dxi1 | dV/dkappa1 |
|---|---|---|---|---|
| ***RMSE ≤ 1%*** | | | | |
| **auto-select + MC** | **64K (4.4 s)** | **32K (2.4 s)** | **1M (107.4 s)** | **256K (16.3 s)** |
| **auto-select + Sobol, option B** | **16K (1.3 s / 1.4 s)** | **32K (2.2 s / 2.3 s)** | **256K (16.3 s / 16.3 s)** | **64K (4.2 s / 4.3 s)** |
| smoothing + MC | 512K (0.23 s; ε 1.4 s) | 1M (0.47 s; ε 2.8 s) | 4M (1.5 s; ε 6.0 s) | 1M (0.40 s; ε 2.8 s) |
| smoothing + Sobol | 512K (0.19 s; ε 1.3 s) | 1M (0.39 s; ε 2.7 s) | 4M (1.5 s; ε 6.0 s) | 256K (0.10 s; ε 0.67 s) |
| correction + MC | 64K (4.4 s) | 32K (2.4 s) | 1M (107.4 s) | 256K (16.3 s) |
| **correction + Sobol, option B** | 16K (1.3 s / 1.4 s) | 32K (2.2 s / 2.3 s) | 256K (16.3 s / 16.3 s) | 64K (4.2 s / 4.3 s) |
| GVA-local (Naumann) + MC | ≈888K (≈33.3 s) | ≈598K (≈70.8 s) | not reached by 128K (5.5 s at 128K; \|mean−ref\| ≈ 1.41%, not significantly above the target) | ≈1.9M (≈71.0 s) |
| GVA-local (Naumann) + Sobol | ≈432K (≈16.0 s) | ≈290K (≈34.4 s) | ≈2.5M (≈91.2 s) | ≈1.1M (≈39.2 s) |
| GVA-integral, axis (Naumann) + MC | unreachable: bias ≥ 100% (10.2 s at 128K) | ≈148K (≈11.6 s) | unreachable: bias ≥ 100% (10.2 s at 128K) | unreachable: bias ≥ 100% (10.2 s at 128K) |
| GVA-integral, axis (Naumann) + Sobol | unreachable: bias ≥ 100% (10.4 s at 128K) | 64K (5.2 s) | unreachable: bias ≥ 100% (10.4 s at 128K) | unreachable: bias ≥ 100% (10.4 s at 128K) |
| ***RMSE ≤ 0.5%*** | | | | |
| **auto-select + MC** | **256K (16.3 s)** | **128K (8.6 s)** | **≈1.8M (≈114.4 s)** | **1M (107.4 s)** |
| **auto-select + Sobol, option B** | **256K (16.3 s / 16.3 s)** | **128K (8.4 s / 8.5 s)** | **1M (100.8 s / 100.9 s)** | **256K (16.3 s / 16.3 s)** |
| smoothing + MC | 2M (0.79 s; ε 5.8 s) | 8M (3.1 s; ε 12.3 s) | ≈107.6M (≈39.5 s) | 2M (1.1 s; ε 5.8 s) |
| smoothing + Sobol | 4M (1.5 s; ε 6.0 s) | 2M (0.76 s; ε 5.4 s) | ≈44.8M (≈16.3 s) | 2M (0.77 s; ε 5.4 s) |
| correction + MC | 256K (16.3 s) | 128K (8.6 s) | ≈1.8M (≈114.4 s) | 1M (107.4 s) |
| **correction + Sobol, option B** | 256K (16.3 s / 16.3 s) | 128K (8.4 s / 8.5 s) | 1M (100.8 s / 100.9 s) | 256K (16.3 s / 16.3 s) |
| GVA-local (Naumann) + MC | ≈4.9M (≈184.9 s) | not reached by 128K (5.5 s at 128K; \|mean−ref\| ≈ 0.62%, not significantly above the target) | not reached by 128K (5.5 s at 128K; \|mean−ref\| ≈ 1.41%, not significantly above the target) | not reached by 128K (5.5 s at 128K; \|mean−ref\| ≈ 0.82%, not significantly above the target) |
| GVA-local (Naumann) + Sobol | ≈2.0M (≈75.1 s) | ≈3.2M (≈378.7 s) | ≈10.9M (≈401.4 s) | ≈4.3M (≈158.2 s) |
| GVA-integral, axis (Naumann) + MC | unreachable: bias ≥ 100% (10.2 s at 128K) | ≈593K (≈46.4 s) | unreachable: bias ≥ 100% (10.2 s at 128K) | unreachable: bias ≥ 100% (10.2 s at 128K) |
| GVA-integral, axis (Naumann) + Sobol | unreachable: bias ≥ 100% (10.4 s at 128K) | ≈340K (≈26.9 s) | unreachable: bias ≥ 100% (10.4 s at 128K) | unreachable: bias ≥ 100% (10.4 s at 128K) |

### Benchmark 3: down-and-out call (GBM + Hull–White)

Automatic selection (auto_select.py, target discrete): families {'coin': 0, 'chain_long': [], 'chain_short': 0, 'multi_root': 0, 'cascade': 0, 'dated': 50} -> **delta**; bitwise equal to the run of 'correction' on the same paths: True.

| | dV/dS0 | dV/dsigma | dV/dr0 | dV/dsigma_r |
|---|---|---|---|---|
| ***RMSE ≤ 1%*** | | | | |
| **auto-select + MC** | **16K (1.6 s)** | **64K (6.5 s)** | **8K (0.97 s)** | **1M (295.0 s)** |
| **auto-select + Sobol, option B** | **512 (0.58 s / 0.82 s)** | **8K (0.95 s / 1.2 s)** | **512 (0.58 s / 0.82 s)** | **64K (6.2 s / 6.4 s)** |
| smoothing + MC | 32K (0.03 s; ε 0.20 s) | 1M (0.69 s; ε 4.8 s) | 8K (0.01 s; ε 0.08 s) | 2M (1.4 s; ε 9.7 s) |
| smoothing + Sobol | 16K (0.02 s; ε 0.13 s) | 1M (0.69 s; ε 4.8 s) | 2K (0.00 s; ε 0.03 s) | 128K (0.09 s; ε 0.61 s) |
| correction + MC | 16K (1.6 s) | 64K (6.5 s) | 8K (0.97 s) | 1M (295.0 s) |
| **correction + Sobol, option B** | 512 (0.58 s / 0.82 s) | 8K (0.95 s / 1.2 s) | 512 (0.58 s / 0.82 s) | 64K (6.2 s / 6.4 s) |
| correction + Sobol, option A (model layout) | 512 (0.58 s) | 8K (0.94 s) | 512 (0.58 s) | 16K (1.6 s) |
| GVA-local (Naumann) + MC | 32K (2.3 s; s 25.8 s) | ≈176K (≈33.0 s) | 8K (0.91 s; s 6.9 s) | ≈1.0M (≈68.9 s) |
| GVA-local (Naumann) + Sobol | 8K (1.8 s; s 6.8 s) | 64K (13.5 s; s 52.8 s) | ≤1K (0.86 s; s 2.1 s) | 128K (26.2 s; s 116.8 s) |
| GVA-integral, axis (Naumann) + MC | 16K (2.8 s) | ≈218K (≈33.3 s) | 16K (2.8 s) | ≈558K (≈85.3 s) |
| GVA-integral, axis (Naumann) + Sobol | 4K (1.7 s) | 64K (10.2 s) | ≤1K (1.6 s) | 64K (10.2 s) |
| ***RMSE ≤ 0.5%*** | | | | |
| **auto-select + MC** | **64K (6.5 s)** | **1M (295.0 s)** | **64K (6.5 s)** | **≈3.8M (≈411.7 s)** |
| **auto-select + Sobol, option B** | **2K (0.63 s / 0.87 s)** | **32K (3.1 s / 3.4 s)** | **2K (0.63 s / 0.87 s)** | **128K (13.4 s / 13.6 s)** |
| smoothing + MC | 128K (0.08 s; ε 0.60 s) | 8M (5.5 s; ε 21.9 s) | 64K (0.05 s; ε 0.33 s) | 8M (5.5 s; ε 21.9 s) |
| smoothing + Sobol | 128K (0.09 s; ε 0.61 s) | 4M (2.8 s; ε 11.1 s) | 8K (0.01 s; ε 0.09 s) | 1M (0.69 s; ε 4.8 s) |
| correction + MC | 64K (6.5 s) | 1M (295.0 s) | 64K (6.5 s) | ≈3.8M (≈411.7 s) |
| **correction + Sobol, option B** | 2K (0.63 s / 0.87 s) | 32K (3.1 s / 3.4 s) | 2K (0.63 s / 0.87 s) | 128K (13.4 s / 13.6 s) |
| correction + Sobol, option A (model layout) | 2K (0.64 s) | 16K (1.6 s) | 2K (0.64 s) | 64K (6.2 s) |
| GVA-local (Naumann) + MC | 128K (9.0 s; s 117.0 s) | ≈910K (≈170.6 s) | 32K (6.1 s; s 25.8 s) | ≈4.4M (≈14 min) |
| GVA-local (Naumann) + Sobol | 16K (3.4 s; s 12.8 s) | ≈295K (≈53.8 s) | 4K (1.2 s; s 3.9 s) | ≈208K (≈37.9 s) |
| GVA-integral, axis (Naumann) + MC | 128K (20.6 s) | ≈938K (≈143.4 s) | 64K (10.0 s) | ≈4.8M (≈12 min) |
| GVA-integral, axis (Naumann) + Sobol | 32K (5.2 s) | ≈497K (≈75.6 s) | 4K (1.7 s) | 128K (20.9 s) |

### Benchmark 4: credit-linked autocallable (σλ = 0.10)

Automatic selection (auto_select.py, target discrete): families {'coin': 104, 'chain_long': [], 'chain_short': 1, 'multi_root': 0, 'cascade': 0, 'dated': 14} -> **coin + delta**; bitwise equal to the run of 'correction, coin' on the same paths: True.

| | dV/dlambda0 | dV/dsigma_lambda | dV/dS1 |
|---|---|---|---|
| ***RMSE ≤ 1%*** | | | |
| **auto-select + MC** | **4K (1.6 s)** | **256K (73.1 s)** | **256K (73.1 s)** |
| **auto-select + Sobol, option B** | **2K (1.2 s / 4.3 s)** | **64K (17.3 s / 20.4 s)** | **64K (17.3 s / 20.4 s)** |
| smoothing + MC | not reached by 1M (1.8 s at 1M; \|mean−ref\| ≈ 2.51%, not significantly above the target) | ≈94.9G (≈44.6 h) | ≈5.5M (≈9.2 s) |
| smoothing + Sobol | ≈69.7M (≈121.8 s) | not reached by 1M (4.9 s at 1M; \|mean−ref\| ≈ 2.87%, not significantly above the target) | ≈2.6M (≈7.5 s) |
| correction, coin + MC | 4K (1.6 s) | 256K (73.1 s) | 256K (73.1 s) |
| **correction, coin + Sobol, option B** | 2K (1.2 s / 4.3 s) | 64K (17.3 s / 20.4 s) | 64K (17.3 s / 20.4 s) |
| GVA-local (Naumann) + MC | unreachable: bias ≥ 8% (17.6 s at 32K) | unreachable: bias ≥ 1.49% (17.6 s at 32K) | not reached by 32K (17.6 s at 32K; \|mean−ref\| ≈ 1.92%, not significantly above the target) |
| GVA-local (Naumann) + Sobol | unreachable: bias ≥ 10% (20.6 s at 32K) | not reached by 32K (20.6 s at 32K; \|mean−ref\| ≈ 9.26%, not significantly above the target) | ≈421K (≈18 min) |
| GVA-integral, axis (Naumann) + MC | 4K (10.5 s) | not reached by 32K (46.2 s at 32K; \|mean−ref\| ≈ 1.31%, not significantly above the target) | unreachable: bias ≥ 107% (46.2 s at 32K) |
| GVA-integral, axis (Naumann) + Sobol | 2K (12.2 s) | ≈36K (≈55.2 s) | unreachable: bias ≥ 107% (50.2 s at 32K) |
| hybrid: δ + event time (Kovalov–Naumann), 1st order (drift) + MC | unreachable: bias ≥ 1.29% (6.8 s at 32K) | ≈4.0M (≈14 min) | ≈133K (≈27.5 s) |
| hybrid: δ + event time (Kovalov–Naumann), 1st order (drift) + Sobol | unreachable: bias ≥ 1.28% (10.4 s at 32K) | ≈55K (≈15.3 s) | ≈107K (≈26.7 s) |
| hybrid: δ + event time (Kovalov–Naumann), 2nd order (Stein) + MC | ≈63K (≈13.0 s) | not reached by 32K (6.8 s at 32K; \|mean−ref\| ≈ 2.69%, not significantly above the target) | ≈133K (≈27.4 s) |
| hybrid: δ + event time (Kovalov–Naumann), 2nd order (Stein) + Sobol | ≈50K (≈13.9 s) | not reached by 32K (10.2 s at 32K; \|mean−ref\| ≈ 2.88%, not significantly above the target) | ≈107K (≈26.0 s) |
| hybrid: δ + event time (Kovalov–Naumann), 2nd order (quadrature) + MC | 8K (3.4 s) | not reached by 32K (7.0 s at 32K; \|mean−ref\| ≈ 1.75%, not significantly above the target) | ≈133K (≈28.6 s) |
| hybrid: δ + event time (Kovalov–Naumann), 2nd order (quadrature) + Sobol | 8K (6.6 s) | ≈121K (≈28.4 s) | ≈107K (≈25.6 s) |
| ***RMSE ≤ 0.5%*** | | | |
| **auto-select + MC** | **16K (4.7 s)** | **≈2.2M (≈10 min)** | **≈608K (≈164.1 s)** |
| **auto-select + Sobol, option B** | **4K (1.6 s / 4.7 s)** | **256K (73.5 s / 76.6 s)** | **256K (73.5 s / 76.6 s)** |
| smoothing + MC | not reached by 1M (1.8 s at 1M; \|mean−ref\| ≈ 2.51%, not significantly above the target) | not reached by 1M (1.8 s at 1M; \|mean−ref\| ≈ 0.98%, not significantly above the target) | not reached by 1M (1.8 s at 1M; \|mean−ref\| ≈ 0.58%, not significantly above the target) |
| smoothing + Sobol | ≈291.8M (≈499.9 s) | not reached by 1M (4.9 s at 1M; \|mean−ref\| ≈ 2.87%, not significantly above the target) | ≈23.2M (≈43.5 s) |
| correction, coin + MC | 16K (4.7 s) | ≈2.2M (≈10 min) | ≈608K (≈164.1 s) |
| **correction, coin + Sobol, option B** | 4K (1.6 s / 4.7 s) | 256K (73.5 s / 76.6 s) | 256K (73.5 s / 76.6 s) |
| GVA-local (Naumann) + MC | unreachable: bias ≥ 8% (17.6 s at 32K) | unreachable: bias ≥ 1.49% (17.6 s at 32K) | not reached by 32K (17.6 s at 32K; \|mean−ref\| ≈ 1.92%, not significantly above the target) |
| GVA-local (Naumann) + Sobol | unreachable: bias ≥ 10% (20.6 s at 32K) | unreachable: bias ≥ 0.66% (20.6 s at 32K) | not reached by 32K (20.6 s at 32K; \|mean−ref\| ≈ 0.51%, not significantly above the target) |
| GVA-integral, axis (Naumann) + MC | 32K (46.2 s) | not reached by 32K (46.2 s at 32K; \|mean−ref\| ≈ 1.31%, not significantly above the target) | unreachable: bias ≥ 107% (46.2 s at 32K) |
| GVA-integral, axis (Naumann) + Sobol | 8K (18.1 s) | ≈149K (≈217.7 s) | unreachable: bias ≥ 107% (50.2 s at 32K) |
| hybrid: δ + event time (Kovalov–Naumann), 1st order (drift) + MC | unreachable: bias ≥ 1.29% (6.8 s at 32K) | not reached by 32K (6.8 s at 32K; \|mean−ref\| ≈ 0.90%, not significantly above the target) | ≈534K (≈110.2 s) |
| hybrid: δ + event time (Kovalov–Naumann), 1st order (drift) + Sobol | unreachable: bias ≥ 1.28% (10.4 s at 32K) | ≈416K (≈94.1 s) | ≈626K (≈139.9 s) |
| hybrid: δ + event time (Kovalov–Naumann), 2nd order (Stein) + MC | ≈834K (≈172.0 s) | not reached by 32K (6.8 s at 32K; \|mean−ref\| ≈ 2.69%, not significantly above the target) | ≈534K (≈110.1 s) |
| hybrid: δ + event time (Kovalov–Naumann), 2nd order (Stein) + Sobol | ≈207K (≈47.1 s) | not reached by 32K (10.2 s at 32K; \|mean−ref\| ≈ 2.88%, not significantly above the target) | ≈626K (≈135.6 s) |
| hybrid: δ + event time (Kovalov–Naumann), 2nd order (quadrature) + MC | 32K (7.0 s) | not reached by 32K (7.0 s at 32K; \|mean−ref\| ≈ 1.75%, not significantly above the target) | ≈534K (≈114.9 s) |
| hybrid: δ + event time (Kovalov–Naumann), 2nd order (quadrature) + Sobol | 32K (10.1 s) | not reached by 32K (10.1 s at 32K; \|mean−ref\| ≈ 0.53%, not significantly above the target) | ≈626K (≈133.3 s) |

### Benchmark 5: range accrual on a 3M LGM rate (252 days)

Automatic selection (auto_select.py, target discrete): families {'coin': 252, 'chain_long': [], 'chain_short': 0, 'multi_root': 0, 'cascade': 0, 'dated': 504} -> **coin + delta**; bitwise equal to the run of 'correction, coin' on the same paths: True.

| | dV/dR0 | dV/dsigma_r | dV/dlambda0 |
|---|---|---|---|
| ***RMSE ≤ 1%*** | | | |
| **auto-select + MC** | **512 (14.7 s)** | **2K (32.7 s)** | **1K (19.0 s)** |
| **auto-select + Sobol, option B** | **≤256 (6.9 s / 55.3 s)** | **≤256 (6.9 s / 55.3 s)** | **≤256 (6.9 s / 55.3 s)** |
| smoothing + MC | 64K (0.35 s; ε 2.5 s) | 32K (0.20 s; ε 1.4 s) | ≈339.0M (≈31 min) |
| smoothing + Sobol | ≤1K (48.4 s; ε 0.12 s) | 4K (48.5 s; ε 0.27 s) | ≈23.1M (≈171.9 s) |
| correction, coin + MC | 512 (14.7 s) | 2K (32.7 s) | 1K (19.0 s) |
| **correction, coin + Sobol, option B** | ≤256 (6.9 s / 55.3 s) | ≤256 (6.9 s / 55.3 s) | ≤256 (6.9 s / 55.3 s) |
| GVA-local (Naumann) + MC | not reached by 1K (25.2 s at 1K; \|mean−ref\| ≈ 2.39%, not significantly above the target) | not reached by 1K (25.2 s at 1K; \|mean−ref\| ≈ 1.08%, not significantly above the target) | not reached by 1K (25.2 s at 1K; \|mean−ref\| ≈ 10.55%, not significantly above the target) |
| GVA-local (Naumann) + Sobol | not reached by 1K (72.7 s at 1K; \|mean−ref\| ≈ 1.04%, not significantly above the target) | not reached by 1K (72.7 s at 1K; \|mean−ref\| ≈ 1.84%, not significantly above the target) | unreachable: bias ≥ 7% (72.7 s at 1K) |
| GVA-integral, axis (Naumann) + MC | not reached by 1K (67.9 s at 1K; \|mean−ref\| ≈ 2.58%, not significantly above the target) | not reached by 1K (67.9 s at 1K; \|mean−ref\| ≈ 1.10%, not significantly above the target) | 512 (61.2 s) |
| GVA-integral, axis (Naumann) + Sobol | not reached by 1K (129.1 s at 1K; \|mean−ref\| ≈ 1.65%, not significantly above the target) | ≈10K (≈12 min) | ≤256 (115.1 s) |
| hybrid: δ + event time (Kovalov–Naumann), 1st order (drift) + MC | 512 (15.8 s) | ≈3K (≈55.3 s) | 1K (20.6 s) |
| hybrid: δ + event time (Kovalov–Naumann), 1st order (drift) + Sobol | ≤256 (57.4 s) | ≤256 (57.4 s) | ≤256 (57.4 s) |
| hybrid: δ + event time (Kovalov–Naumann), 2nd order (Stein) + MC | 512 (15.1 s) | ≈3K (≈51.7 s) | 1K (19.3 s) |
| hybrid: δ + event time (Kovalov–Naumann), 2nd order (Stein) + Sobol | ≤256 (57.5 s) | ≤256 (57.5 s) | ≤256 (57.5 s) |
| hybrid: δ + event time (Kovalov–Naumann), 2nd order (quadrature) + MC | 512 (15.0 s) | ≈3K (≈52.1 s) | 1K (19.4 s) |
| hybrid: δ + event time (Kovalov–Naumann), 2nd order (quadrature) + Sobol | ≤256 (57.5 s) | ≤256 (57.5 s) | ≤256 (57.5 s) |
| ***RMSE ≤ 0.5%*** | | | |
| **auto-select + MC** | **1K (19.0 s)** | **≈4K (≈66.6 s)** | **2K (32.7 s)** |
| **auto-select + Sobol, option B** | **≤256 (6.9 s / 55.3 s)** | **≤256 (6.9 s / 55.3 s)** | **≤256 (6.9 s / 55.3 s)** |
| smoothing + MC | ≈304K (≈1.6 s) | 64K (0.35 s; ε 2.5 s) | not reached by 256K (1.3 s at 256K; \|mean−ref\| ≈ 0.55%, not significantly above the target) |
| smoothing + Sobol | 4K (48.5 s; ε 0.27 s) | 16K (48.6 s; ε 0.84 s) | ≈136.6M (≈13 min) |
| correction, coin + MC | 1K (19.0 s) | ≈4K (≈66.6 s) | 2K (32.7 s) |
| **correction, coin + Sobol, option B** | ≤256 (6.9 s / 55.3 s) | ≤256 (6.9 s / 55.3 s) | ≤256 (6.9 s / 55.3 s) |
| GVA-local (Naumann) + MC | not reached by 1K (25.2 s at 1K; \|mean−ref\| ≈ 2.39%, not significantly above the target) | not reached by 1K (25.2 s at 1K; \|mean−ref\| ≈ 1.08%, not significantly above the target) | not reached by 1K (25.2 s at 1K; \|mean−ref\| ≈ 10.55%, not significantly above the target) |
| GVA-local (Naumann) + Sobol | not reached by 1K (72.7 s at 1K; \|mean−ref\| ≈ 2.29%, not significantly above the target) | not reached by 1K (72.7 s at 1K; \|mean−ref\| ≈ 1.84%, not significantly above the target) | unreachable: bias ≥ 7% (72.7 s at 1K) |
| GVA-integral, axis (Naumann) + MC | not reached by 1K (67.9 s at 1K; \|mean−ref\| ≈ 2.58%, not significantly above the target) | not reached by 1K (67.9 s at 1K; \|mean−ref\| ≈ 1.10%, not significantly above the target) | ≈2K (≈112.4 s) |
| GVA-integral, axis (Naumann) + Sobol | not reached by 1K (129.1 s at 1K; \|mean−ref\| ≈ 1.65%, not significantly above the target) | ≈401K (≈7.5 h) | ≤256 (115.1 s) |
| hybrid: δ + event time (Kovalov–Naumann), 1st order (drift) + MC | 1K (20.6 s) | ≈47K (≈16 min) | ≈1K (≈27.0 s) |
| hybrid: δ + event time (Kovalov–Naumann), 1st order (drift) + Sobol | ≤256 (57.4 s) | ≤256 (57.4 s) | ≤256 (57.4 s) |
| hybrid: δ + event time (Kovalov–Naumann), 2nd order (Stein) + MC | 1K (19.3 s) | ≈47K (≈15 min) | ≈1K (≈25.3 s) |
| hybrid: δ + event time (Kovalov–Naumann), 2nd order (Stein) + Sobol | ≤256 (57.5 s) | ≤256 (57.5 s) | ≤256 (57.5 s) |
| hybrid: δ + event time (Kovalov–Naumann), 2nd order (quadrature) + MC | 1K (19.4 s) | ≈47K (≈15 min) | ≈1K (≈25.5 s) |
| hybrid: δ + event time (Kovalov–Naumann), 2nd order (quadrature) + Sobol | ≤256 (57.5 s) | ≤256 (57.5 s) | ≤256 (57.5 s) |

### Benchmark 6: CVA with a CSA (examples/example_cva_csa.py; path-dependent discontinuities)

Automatic selection (auto_select.py, target discrete): families {'coin': 0, 'chain_long': [], 'chain_short': 63, 'multi_root': 207, 'cascade': 216, 'dated': 10} -> **central bump with common random numbers (4 Greeks): ~2.59s to 1% against ~114s for the best smoothing**; its rows are its own run (below).

| | dV/dsigma | dV/dr0 | dV/dh |
|---|---|---|---|
| ***RMSE ≤ 1%*** | | | |
| **auto-select + MC** (setup 22.3 s) | **128K (2.4 s)** | **128K (2.4 s)** | **4K (0.11 s)** |
| **auto-select + Sobol** (setup 23.9 s) | **32K (0.78 s)** | **32K (0.78 s)** | **≤1K (0.06 s)** |
| smoothing + MC | ≈544K (≈3.6 s) | 128K (0.79 s; ε 4.7 s) | 2K (0.02 s; ε 0.09 s) |
| smoothing + Sobol | 256K (5.3 s; ε 11.9 s) | 16K (1.7 s; ε 0.78 s) | ≤1K (1.6 s; ε 0.09 s) |
| correction, all roots + MC | ≈73K (≈3.9 h) | ≈27K (≈87 min) | ≈3K (≈572.9 s) |
| **correction, all roots + Sobol, option B** | ≈25K (≈78 min) | ≈11K (≈36 min) | ≤256 (102.7 s / 104.3 s) |
| ***RMSE ≤ 0.5%*** | | | |
| **auto-select + MC** (setup 22.3 s) | **≈202K (≈3.8 s)** | **≈2.1M (≈38.4 s)** | **8K (0.22 s)** |
| **auto-select + Sobol** (setup 23.9 s) | **128K (2.5 s)** | **≈399K (≈7.6 s)** | **≤1K (0.06 s)** |
| smoothing + MC | not reached by 256K (1.6 s at 256K; \|mean−ref\| ≈ 8.84%, not significantly above the target) | ≈361K (≈2.2 s) | 8K (0.07 s; ε 0.36 s) |
| smoothing + Sobol | not reached by 256K (3.2 s at 256K; \|mean−ref\| ≈ 0.77%, not significantly above the target) | 64K (2.1 s; ε 2.3 s) | ≤1K (1.6 s; ε 0.09 s) |
| correction, all roots + MC | ≈292K (≈15.5 h) | ≈109K (≈5.8 h) | ≈12K (≈38 min) |
| **correction, all roots + Sobol, option B** | ≈100K (≈5.2 h) | ≈46K (≈2.4 h) | 1K (219.5 s / 221.1 s) |

## The timer option: two targets

The call is paid when the realised variance reaches a fixed budget (Heston, T = 2). Its event time can be read on the
grid (the contract checks weekly or daily) or continuously; the two Greeks differ by a few per cent ([methodology.md](methodology.md#two-targets)), so each method is compared with the reference of its own target. Run: `benchmarks/bench_timer_paths.py`, 16 repetitions; outputs in `results/timer/`.

### Timer option, xi = 0.3, 52 steps

Automatic selection, target continuous: Hill index of the event-time term 2.67 -> **event-time term, 2nd order (1-D quadrature) + delta**.

Target: **grid** (reference dV/dS0 +0.6086, dV/dv0 -16.1126, dV/dtheta -28.3858)

| | dV/dS0 | dV/dv0 | dV/dtheta |
|---|---|---|---|
| ***RMSE ≤ 1%*** | | | |
| **auto-select, target grid** + MC | 16K (4.1 s) | ≈773K (≈188.9 s) | ≈574K (≈140.3 s) |
| **auto-select, target grid** + Sobol | 2K (1.5 s / 1.8 s) | 32K (7.8 s / 8.1 s) | 32K (7.8 s / 8.1 s) |
| δ-correction + MC | 16K (4.2 s) | ≈773K (≈184.7 s) | ≈574K (≈137.2 s) |
| δ-correction + Sobol | 2K (1.5 s / 1.8 s) | 32K (7.8 s / 8.1 s) | 32K (7.8 s / 8.1 s) |
| ***RMSE ≤ 0.5%*** | | | |
| **auto-select, target grid** + MC | 32K (8.0 s) | ≈3.1M (≈13 min) | ≈2.3M (≈561.1 s) |
| **auto-select, target grid** + Sobol | 8K (2.5 s / 2.8 s) | ≈122K (≈29.3 s) | ≈76K (≈18.3 s) |
| δ-correction + MC | 32K (7.8 s) | ≈3.1M (≈12 min) | ≈2.3M (≈548.7 s) |
| δ-correction + Sobol | 8K (2.5 s / 2.7 s) | ≈122K (≈29.3 s) | ≈76K (≈18.3 s) |

Target: **continuous** (reference dV/dS0 +0.6086, dV/dv0 -16.6243, dV/dtheta -29.3547)

| | dV/dS0 | dV/dv0 | dV/dtheta |
|---|---|---|---|
| ***RMSE ≤ 1%*** | | | |
| **auto-select, target continuous** + MC | 16K (0.25 s) | ≈660K (≈9.8 s) | ≈617K (≈9.1 s) |
| **auto-select, target continuous** + Sobol | 2K (0.05 s / 0.29 s) | ≈164K (≈2.7 s) | ≈134K (≈2.2 s) |
| hybrid: δ + event time (Kovalov–Naumann), 2nd order (1-D quadrature) + MC | 16K (0.25 s) | ≈660K (≈9.8 s) | ≈617K (≈9.2 s) |
| hybrid: δ + event time (Kovalov–Naumann), 2nd order (1-D quadrature) + Sobol | 2K (0.04 s / 0.29 s) | ≈164K (≈2.7 s) | ≈134K (≈2.2 s) |
| ***RMSE ≤ 0.5%*** | | | |
| **auto-select, target continuous** + MC | 32K (0.50 s) | ≈2.6M (≈39.1 s) | ≈2.5M (≈36.6 s) |
| **auto-select, target continuous** + Sobol | 8K (0.12 s / 0.36 s) | ≈658K (≈10.0 s) | ≈536K (≈8.2 s) |
| hybrid: δ + event time (Kovalov–Naumann), 2nd order (1-D quadrature) + MC | 32K (0.53 s) | ≈2.6M (≈39.2 s) | ≈2.5M (≈36.7 s) |
| hybrid: δ + event time (Kovalov–Naumann), 2nd order (1-D quadrature) + Sobol | 8K (0.12 s / 0.36 s) | ≈658K (≈9.9 s) | ≈536K (≈8.1 s) |

### Timer option, xi = 0.3, 208 steps

Automatic selection, target continuous: Hill index of the event-time term 2.26 -> **delta (fallback)**.

Target: **grid** (reference dV/dS0 +0.6071, dV/dv0 -15.3276, dV/dtheta -30.6762)

| | dV/dS0 | dV/dv0 | dV/dtheta |
|---|---|---|---|
| ***RMSE ≤ 1%*** | | | |
| **auto-select, target grid** + MC | 8K (32.2 s) | ≈993K (≈62 min) | ≈980K (≈61 min) |
| **auto-select, target grid** + Sobol | 2K (15.0 s / 23.8 s) | ≈30K (≈120.6 s) | ≈44K (≈173.9 s) |
| **auto-select, target continuous → δ** + MC | 8K (32.3 s) | ≈993K (≈58 min) | ≈980K (≈57 min) |
| **auto-select, target continuous → δ** + Sobol | 2K (15.1 s / 23.9 s) | ≈30K (≈118.7 s) | ≈44K (≈171.1 s) |
| δ-correction + MC | 8K (32.3 s) | ≈993K (≈58 min) | ≈980K (≈57 min) |
| δ-correction + Sobol | 2K (15.1 s / 23.9 s) | ≈30K (≈118.7 s) | ≈44K (≈171.1 s) |
| ***RMSE ≤ 0.5%*** | | | |
| **auto-select, target grid** + MC | ≈35K (≈132.9 s) | ≈4.0M (≈4.1 h) | ≈3.9M (≈4.1 h) |
| **auto-select, target grid** + Sobol | 8K (32.2 s / 41.0 s) | ≈119K (≈456.1 s) | ≈176K (≈11 min) |
| **auto-select, target continuous → δ** + MC | ≈35K (≈124.0 s) | ≈4.0M (≈3.9 h) | ≈3.9M (≈3.8 h) |
| **auto-select, target continuous → δ** + Sobol | 8K (32.7 s / 41.5 s) | ≈119K (≈448.6 s) | ≈176K (≈11 min) |
| δ-correction + MC | ≈35K (≈124.0 s) | ≈4.0M (≈3.9 h) | ≈3.9M (≈3.8 h) |
| δ-correction + Sobol | 8K (32.7 s / 41.5 s) | ≈119K (≈448.6 s) | ≈176K (≈11 min) |

Target: **continuous** (reference dV/dS0 +0.6071, dV/dv0 -15.5221, dV/dtheta -30.9751)

| | dV/dS0 | dV/dv0 | dV/dtheta |
|---|---|---|---|
| ***RMSE ≤ 1%*** | | | |
| **auto-select, target continuous** + MC | tails too heavy: falls back to δ (grid target, table above) | tails too heavy: falls back to δ (grid target, table above) | tails too heavy: falls back to δ (grid target, table above) |
| **auto-select, target continuous** + Sobol | tails too heavy: falls back to δ (grid target, table above) | tails too heavy: falls back to δ (grid target, table above) | tails too heavy: falls back to δ (grid target, table above) |
| hybrid: δ + event time (Kovalov–Naumann), 2nd order (1-D quadrature) + MC | 8K (0.71 s) | ≈855K (≈58.4 s) | ≈771K (≈52.6 s) |
| hybrid: δ + event time (Kovalov–Naumann), 2nd order (1-D quadrature) + Sobol | 2K (0.13 s / 8.9 s) | ≈534K (≈45.3 s) | ≈340K (≈32.0 s) |
| ***RMSE ≤ 0.5%*** | | | |
| **auto-select, target continuous** + MC | tails too heavy: falls back to δ (grid target, table above) | tails too heavy: falls back to δ (grid target, table above) | tails too heavy: falls back to δ (grid target, table above) |
| **auto-select, target continuous** + Sobol | tails too heavy: falls back to δ (grid target, table above) | tails too heavy: falls back to δ (grid target, table above) | tails too heavy: falls back to δ (grid target, table above) |
| hybrid: δ + event time (Kovalov–Naumann), 2nd order (1-D quadrature) + MC | ≈35K (≈2.4 s) | ≈3.4M (≈233.8 s) | ≈3.1M (≈210.6 s) |
| hybrid: δ + event time (Kovalov–Naumann), 2nd order (1-D quadrature) + Sobol | 8K (0.73 s / 9.5 s) | ≈2.1M (≈154.9 s) | ≈1.4M (≈101.8 s) |

### Timer option, xi = 0.5, 52 steps

Automatic selection, target continuous: Hill index of the event-time term 1.58 -> **delta (fallback)**.

Target: **grid** (reference dV/dS0 +0.6324, dV/dv0 -5.7038, dV/dtheta -3.8185)

| | dV/dS0 | dV/dv0 | dV/dtheta |
|---|---|---|---|
| ***RMSE ≤ 1%*** | | | |
| **auto-select, target grid** + MC | 16K (4.4 s) | ≈5.9M (≈25 min) | ≈27.6M (≈115 min) |
| **auto-select, target grid** + Sobol | 2K (1.7 s / 1.9 s) | ≈209K (≈52.8 s) | ≈9.3M (≈39 min) |
| **auto-select, target continuous → δ** + MC | 16K (4.6 s) | ≈5.9M (≈27 min) | ≈27.6M (≈2.1 h) |
| **auto-select, target continuous → δ** + Sobol | 2K (1.7 s / 1.9 s) | ≈209K (≈52.5 s) | ≈9.3M (≈39 min) |
| δ-correction + MC | 16K (4.6 s) | ≈5.9M (≈27 min) | ≈27.6M (≈2.1 h) |
| δ-correction + Sobol | 2K (1.7 s / 1.9 s) | ≈209K (≈52.5 s) | ≈9.3M (≈39 min) |
| ***RMSE ≤ 0.5%*** | | | |
| **auto-select, target grid** + MC | 16K (4.4 s) | ≈23.6M (≈99 min) | ≈110.4M (≈7.7 h) |
| **auto-select, target grid** + Sobol | 8K (2.6 s / 2.9 s) | ≈834K (≈210.4 s) | ≈37.1M (≈2.6 h) |
| **auto-select, target continuous → δ** + MC | 16K (4.6 s) | ≈23.6M (≈109 min) | ≈110.4M (≈8.5 h) |
| **auto-select, target continuous → δ** + Sobol | 8K (2.6 s / 2.8 s) | ≈834K (≈209.4 s) | ≈37.1M (≈2.6 h) |
| δ-correction + MC | 16K (4.6 s) | ≈23.6M (≈109 min) | ≈110.4M (≈8.5 h) |
| δ-correction + Sobol | 8K (2.6 s / 2.8 s) | ≈834K (≈209.4 s) | ≈37.1M (≈2.6 h) |

Target: **continuous** (reference dV/dS0 +0.6324, dV/dv0 -6.4014, dV/dtheta -5.5593)

| | dV/dS0 | dV/dv0 | dV/dtheta |
|---|---|---|---|
| ***RMSE ≤ 1%*** | | | |
| **auto-select, target continuous** + MC | tails too heavy: falls back to δ (grid target, table above) | tails too heavy: falls back to δ (grid target, table above) | tails too heavy: falls back to δ (grid target, table above) |
| **auto-select, target continuous** + Sobol | tails too heavy: falls back to δ (grid target, table above) | tails too heavy: falls back to δ (grid target, table above) | tails too heavy: falls back to δ (grid target, table above) |
| hybrid: δ + event time (Kovalov–Naumann), 2nd order (1-D quadrature) + MC | 16K (0.19 s) | ≈13.7M (≈162.0 s) | ≈77.6M (≈15 min) |
| hybrid: δ + event time (Kovalov–Naumann), 2nd order (1-D quadrature) + Sobol | 2K (0.04 s / 0.28 s) | ≈11.4M (≈142.6 s) | ≈27.3M (≈340.6 s) |
| ***RMSE ≤ 0.5%*** | | | |
| **auto-select, target continuous** + MC | tails too heavy: falls back to δ (grid target, table above) | tails too heavy: falls back to δ (grid target, table above) | tails too heavy: falls back to δ (grid target, table above) |
| **auto-select, target continuous** + Sobol | tails too heavy: falls back to δ (grid target, table above) | tails too heavy: falls back to δ (grid target, table above) | tails too heavy: falls back to δ (grid target, table above) |
| hybrid: δ + event time (Kovalov–Naumann), 2nd order (1-D quadrature) + MC | 16K (0.19 s) | ≈54.8M (≈11 min) | ≈310.2M (≈61 min) |
| hybrid: δ + event time (Kovalov–Naumann), 2nd order (1-D quadrature) + Sobol | 8K (0.11 s / 0.34 s) | ≈45.7M (≈569.8 s) | ≈109.2M (≈23 min) |

### Timer option, xi = 0.5, 208 steps

Automatic selection, target continuous: Hill index of the event-time term 1.26 -> **delta (fallback)**.

Target: **grid** (reference dV/dS0 +0.6260, dV/dv0 -7.0337, dV/dtheta -9.7584)

| | dV/dS0 | dV/dv0 | dV/dtheta |
|---|---|---|---|
| ***RMSE ≤ 1%*** | | | |
| **auto-select, target grid** + MC | 8K (32.8 s) | ≈3.3M (≈3.7 h) | ≈7.7M (≈8.5 h) |
| **auto-select, target grid** + Sobol | 2K (16.1 s / 26.2 s) | ≈115K (≈464.7 s) | ≈1.6M (≈103 min) |
| **auto-select, target continuous → δ** + MC | 8K (33.7 s) | ≈3.3M (≈3.8 h) | ≈7.7M (≈8.8 h) |
| **auto-select, target continuous → δ** + Sobol | 2K (16.1 s / 26.1 s) | ≈115K (≈489.0 s) | ≈1.6M (≈108 min) |
| δ-correction + MC | 8K (33.7 s) | ≈3.3M (≈3.8 h) | ≈7.7M (≈8.8 h) |
| δ-correction + Sobol | 2K (16.1 s / 26.1 s) | ≈115K (≈489.0 s) | ≈1.6M (≈108 min) |
| ***RMSE ≤ 0.5%*** | | | |
| **auto-select, target grid** + MC | ≈37K (≈147.2 s) | ≈13.3M (≈14.8 h) | ≈30.7M (≈34.1 h) |
| **auto-select, target grid** + Sobol | 8K (32.4 s / 42.4 s) | ≈460K (≈30 min) | ≈6.2M (≈6.9 h) |
| **auto-select, target continuous → δ** + MC | ≈37K (≈151.3 s) | ≈13.3M (≈15.2 h) | ≈30.7M (≈35.1 h) |
| **auto-select, target continuous → δ** + Sobol | 8K (36.0 s / 46.0 s) | ≈460K (≈32 min) | ≈6.2M (≈7.2 h) |
| δ-correction + MC | ≈37K (≈151.3 s) | ≈13.3M (≈15.2 h) | ≈30.7M (≈35.1 h) |
| δ-correction + Sobol | 8K (36.0 s / 46.0 s) | ≈460K (≈32 min) | ≈6.2M (≈7.2 h) |

Target: **continuous** (reference dV/dS0 +0.6260, dV/dv0 -6.9827, dV/dtheta -9.9676)

| | dV/dS0 | dV/dv0 | dV/dtheta |
|---|---|---|---|
| ***RMSE ≤ 1%*** | | | |
| **auto-select, target continuous** + MC | tails too heavy: falls back to δ (grid target, table above) | tails too heavy: falls back to δ (grid target, table above) | tails too heavy: falls back to δ (grid target, table above) |
| **auto-select, target continuous** + Sobol | tails too heavy: falls back to δ (grid target, table above) | tails too heavy: falls back to δ (grid target, table above) | tails too heavy: falls back to δ (grid target, table above) |
| hybrid: δ + event time (Kovalov–Naumann), 2nd order (1-D quadrature) + MC | 8K (0.63 s) | ≈6.5M (≈434.5 s) | ≈29.4M (≈33 min) |
| hybrid: δ + event time (Kovalov–Naumann), 2nd order (1-D quadrature) + Sobol | 2K (0.12 s / 10.2 s) | ≈4.8M (≈347.3 s) | ≈10.9M (≈13 min) |
| ***RMSE ≤ 0.5%*** | | | |
| **auto-select, target continuous** + MC | tails too heavy: falls back to δ (grid target, table above) | tails too heavy: falls back to δ (grid target, table above) | tails too heavy: falls back to δ (grid target, table above) |
| **auto-select, target continuous** + Sobol | tails too heavy: falls back to δ (grid target, table above) | tails too heavy: falls back to δ (grid target, table above) | tails too heavy: falls back to δ (grid target, table above) |
| hybrid: δ + event time (Kovalov–Naumann), 2nd order (1-D quadrature) + MC | ≈37K (≈2.5 s) | ≈26.0M (≈29 min) | ≈117.7M (≈2.2 h) |
| hybrid: δ + event time (Kovalov–Naumann), 2nd order (1-D quadrature) + Sobol | 8K (0.63 s / 10.7 s) | ≈19.3M (≈23 min) | ≈43.7M (≈51 min) |

