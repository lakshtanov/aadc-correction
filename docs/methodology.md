# Methodology of the benchmark tables (and the checks behind it)

## References
Every RMSE is measured against a reference Greek. Its error must be well below the targets (1%, 0.5%).

| benchmark | reference | relative s.e. of the reference |
|---|---|---|
| B1 down-and-out (GBM) | correction + Sobol, N = 16K, 32 scramblings | 0.02% (∂V/∂S0), 0.08% (∂V/∂σ) |
| B2 Phoenix (Heston) | correction + Sobol, N = 1M, 16 scramblings | 0.03–0.10% |
| B3 down-and-out (GBM + Hull–White) | correction + Sobol, N = 128K, 16 scramblings | 0.01–0.08% |
| B4 credit autocall | correction (coin) + Sobol, N = 256K, 16 scramblings | 0.01–0.10% |
| B5 LGM range accrual | correction (coin) + Sobol, N = 256, 16 scramblings | 0.01–0.07% |
| B6 CVA with a CSA | central bump with common random numbers, 2^23 paths, steps h and 2h, Richardson | 0.1% (∂V/∂σ), 0.2% (∂V/∂r0), 0.02% (∂V/∂h) |

The correction is unbiased for the grid model, so its large-N Sobol estimate is a valid reference. It is checked against bumps with two steps:
- B1–B5: [paper draft](../README.md), Section "Benchmarks";
- B6: [correction_details.md](correction_details.md#path-dependent-discontinuities-cva-with-a-csa) (`results/examples/example_cva_csa.log`).

On B6 the correction (all crossings) is too expensive for a precise reference: at 2K paths its error is still ~1%. A first table built against it was wrong for smoothing (it hid a ~1% bias at ε = 0.1). The bump reference replaced it.

## Cells of the tables
- **Unbiased methods** (the correction; the hybrid when it chooses the correction): the smallest N of the grid whose standard deviation over the repetitions is ≤ target. Beyond the grid: "≈" extrapolated with std ∝ N^-1/2.
- **Biased methods** (smoothing, GVA, the event-time term against the grid model, the hybrid when it chooses smoothing or a bump): RMSE = sqrt(std² + bias²) ≤ target, with the bias of each ε (or s) taken from its largest N, where it is least noisy: bias² = max((mean − ref)² − std²/R, 0). (Until 6.12.2026 each cell used its own mean; with a bias close to the target the cheapest passing cell was then often one whose noise had lowered the bias — on B6 smoothing reached 1% in 1.4 s with 8 repetitions, 4.5 s with 32 and the pooled bias. The change moved 20 of ~200 cells of B1–B6, both ways, and the fastest method only on B6 at 1%.) If never reached:
  - "≈N" — extrapolated from RMSE² = std² N_big/N + bias²;
  - "unreachable: bias ≥ x%" — the bias at the largest N exceeds the target by more than 2 standard errors of **the method and the reference combined**;
  - "not reached by N (… not significantly above the target)" — otherwise: the bias may be significant, but not significantly larger than the target.
- **Smoothing and GVA-local**: the best ε (s) of the grid per Greek and target, an oracle in their favour. The calibration cost (one estimate per ε of the grid at that N) is shown. The hybrid does not use the oracle: it calibrates ε itself (below).

## Two targets
- The correction and the coin compute the derivative of the **grid model** (an event is checked at grid points).
- The event-time term of Kovalov & Naumann computes the derivative with a **continuous event time**.

The rows of both kinds are compared with the grid reference, so the gap between the targets is part of the event-time rows. Measured gap (event-time term, 2nd order, 1-D quadrature, Sobol, largest N, minus the grid reference):
- B4: +0.21% ± 0.10% (∂V/∂λ0), −0.5% ± 0.4% (∂V/∂σλ), −0.3% ± 0.4% (∂V/∂S1);
- B5: within ±0.1%.

The bias of the first-order event-time term (B4, ∂V/∂λ0: −1.37% ± 0.04%) is therefore a bias of the method, not of the target. On the timer option the gap is several per cent ($`\approx c/\sqrt N`$), and its tables use one reference per target.

## Time
- Time per estimate, wall clock, a budget of 10 AADC threads per method (AADC `workers=10`; the drivers' own thread pools share them — measured 0.7–10.5 cores in use: ~10.5 for the event-time correction on B4, ~1 for GVA-local on B5; [performance.md](performance.md)), `OPENBLAS_NUM_THREADS=1`, compiled tapes (`aadc_extensions.compile_tape`). The machine (40 cores) is shared: repeated runs differ by up to ~30%. Cores used, CPU time and the cost of every method against one AAD pass: [performance.md](performance.md).
- The generation of the random inputs (MC normals, Sobol points) is excluded for every method.
- The one-off pilot of Sobol option B (512 paths) is shown separately: "time without / with the pilot".
- For the hybrid, the setup (family detection, calibration of ε or of the bump steps, tail check) is shown separately.

## The hybrid's own choices
- **ε of the smoothing.** On 2^16 common paths: S(ε) for the ε grid, then a weighted least-squares fit S(ε) = G + c ε on the three smallest ε (weights 1/s.e.², so a very sharp logistic hardly counts), bias c ε. The hybrid takes the ε with the fewest paths to the target, N(ε) = v(ε)/(target² − bias²).
- **Bump steps.** Per Greek, h = r |θ| for r ∈ {0.003, 0.01, 0.03, 0.1}; bias (g(2h) − g(h))/3 on common paths; the step with the fewest paths to the target. For a discontinuous payoff the variance of a CRN bump grows like 1/h, so a fixed small step wastes paths.
- **Smoothing or bump.** The one with the smaller expected time to the target; the bump only for at most 4 Greeks (2 forward passes per Greek per path).
- **Event-time tails.** On 4096 pilot paths the Hill index of the event-time term. Below 2.3 the variance is infinite or nearly so, and the hybrid uses δ instead, i.e. the derivative of the grid model, and says so. Timer option: index 2.67 (ξ = 0.3, 52 steps: event time), 2.26 (ξ = 0.3, 208 steps: δ), 1.58 and 1.26 (ξ = 0.5, 52 and 208 steps: δ). The threshold 2.3 was fixed before the runs; at ξ = 0.3 with 208 steps it is conservative — the event-time term reached its target there without trouble ([timer tables](accuracy_tables.md#the-timer-option-two-targets)). At ξ = 0.5 the "≈" extrapolations of the event-time rows assume a finite variance, which an index below 2 does not support: read them as optimistic.
