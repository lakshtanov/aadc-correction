# Automatic method selection: the method chosen per family of discontinuities

`auto_select.AutoSelectDriver` (formerly `auto_hybrid.AutoHybridDriver`) looks at the tape and chooses, for each family of discontinuities, the method that is
exact for the requested target and cheapest. The decision uses pilot paths only; the pricing code is not marked up
(except for declaring an event if the continuous event time is wanted).

## Families (detected on the tape)

| family | signature on pilot paths | examples |
|---|---|---|
| **coin** | an input normal that only selects the branch of its comparisons (`coins.py`) | default by intensity: $`E=-\log\Phi(-z_E)`$ |
| **chain** | comparisons $`g_1\le g_2\le\dots\le g_N`$ on every pilot path: an accumulator against one threshold, one per step | variance budget of a timer option; default by intensity |
| **multi-root** | $`u\mapsto g(z+uv)`$ crosses zero more than once | margin calls of a CSA |
| **cascade** | crossing $`g_i`$ makes other $`g_j`$ jump | alive flags of an autocall; collateral |
| **dated** | one crossing per line | barriers, coupons and autocalls on dates |

## Methods

**Target `"discrete"`: the derivative of the grid model**, as observed contractually on dates.
- **coin** — exact integration over the coin: closed-form root and weight, no root finding ([README, coins](../README.md)).
- **multi-root** — δ-correction over every crossing of the line: a partition of unity along the line, one crossing per piece, and the **signed** $`\partial_u g`$ in the weight.
- **cascade, dated, short chain** — δ-correction, one root per (path, switch); cascades are accepted as part of the jump.

**Target `"continuous"`: the derivative with a continuous event time**, for a long chain with a declared `event_time.AccumulatorEvent`.
- the hybrid ([hybrid.md](hybrid.md)): the event-time correction of Kovalov & Naumann, second order with the 1-D quadrature generator, one term per event instead of one root per step, with the δ-correction on all other discontinuities.

For a fixed-threshold accumulator on a discrete schedule the two targets differ by $`\approx c/\sqrt N`$ (measured on the timer: ∂V/∂v0 differs by 3% (ξ = 0.3) and 12% (ξ = 0.5) at 52 steps, by 1.3% and 0.7% at 208 steps — at ξ = 0.5 not like $`c/\sqrt N`$, and its event-time reference has a Hill index below 2). The target is a modelling decision:
- a default is continuous by nature;
- a contractual observation schedule is discrete.

**Formula of the δ-term with several crossings.** For a.e. $`w`$, the crossings $`u^*_r`$ of the line with $`\partial_u g\neq0`$ contribute

```math
\sum_r \Delta_r F\,\frac{\varphi(u^*_r)}{\partial_u g(Z^*_r)}\,\frac{\partial g}{\partial\theta}\Big|_{Z^*_r},\qquad
\Delta_r F=\lim_{\varepsilon\downarrow0}\big[F(Z^*_r+\varepsilon v)-F(Z^*_r-\varepsilon v)\big].
```

At a decreasing crossing both $`\Delta_rF`$ and $`\partial_u g`$ change sign. With $`|\partial_u g|`$ such crossings would be subtracted. Exact check, $`F=\mathbb 1\{1+\theta+0.5z_1-z_1^2>0\}`$: all crossings give 0.22787 ± 0.00016 against the exact 0.22789.

## Where each method wins (measured)

Paths and time per estimate to an RMSE of 1% of the Greek (wall clock, a budget of 10 AADC threads; Sobol option B, its one-off pilot after the "/"; full tables: [accuracy_tables.md](accuracy_tables.md)):

| benchmark | Greek | the selection chooses | its cost | the alternatives |
|---|---|---|---|---|
| B1 down-and-out (GBM) | ∂V/∂σ | δ (dated) | 8K (0.72 s / 0.81 s) | smoothing 1M (0.54 s + ε calibration 3.7 s); GVA-integral 32K (3.9 s) |
| B2 Phoenix (Heston) | ∂V/∂S1 | δ (cascades) | 16K (1.3 s / 1.4 s) | smoothing 512K (0.19 s + ε 1.3 s); GVA-integral unreachable |
| B4 credit autocall | ∂V/∂λ0 | coin + δ | 2K (1.2 s / 4.3 s) | hybrid δ + event time 2nd order 4K (6.6 s with its pilot); smoothing ≈70M |
| B5 LGM range accrual | ∂V/∂λ0 | coin + δ | ≤256 (6.9 s / 55 s) | hybrid δ + event time 2nd order ≤256 (57.5 s with its pilot); smoothing ≈23M |
| B6 CVA with a CSA | ∂V/∂σ | CRN bump, step per Greek (multi-root: 207 switches) | 128K (2.4 s) MC, 32K (0.78 s) Sobol; setup 22 s | δ all crossings ≈73K (≈3.9 h) MC; smoothing (oracle ε) 128K (0.69 s), but 0.5% not reached by 256K; δ one root per pair: biased, 4–14 s.e. off the bump |
| timer, ξ = 0.3, 52 steps (continuous) | ∂V/∂v0 | event time, 2nd order (Hill index 2.67) | ≈660K (≈10 s) MC, ≈164K (≈2.8 s) Sobol | δ for the grid target ≈773K (≈189 s) MC |
| timer, ξ = 0.3, 208 steps (continuous) | ∂V/∂v0 | δ — fallback, Hill index 2.26 < 2.3 (2.2649) | ≈993K (≈61 min) MC, ≈30K (≈121 s) Sobol, grid target | event time would have taken ≈855K (≈58 s) MC: the fallback is conservative here |
| timer, ξ = 0.5 (continuous) | ∂V/∂v0 | δ — fallback, Hill index 1.58 / 1.26 | grid target: ≈5.9M MC / ≈209K Sobol (52 steps) | event-time variance not finite by the index; its extrapolated rows are optimistic |

Known limits:
- **Sobol gains little where the corrected estimator still jumps along the path:**
  - B2: the autocall jump, "100 now" against the whole future;
  - B6: cascades of the collateral.
- **The event-time term has heavy tails** (index $`1+\nu`$) for a CIR-type rate with $`\nu=2\kappa\theta/\xi^2<1`$. The driver measures the Hill index on 4096 pilot paths and below 2.3 falls back to δ for that event (the grid-model Greek), and says so. The threshold was fixed before the runs; at ξ = 0.3 with 208 steps (index 2.26) it turned out conservative.
- **The calibration of the smoothing is noisy where the bias is small.** On B6 it estimated ~114 s to 1% for the best ε against ~2.6 s for the bump, while smoothing with the oracle ε needs 0.7 s at 1%; the choice of the bump is still the safe one at 0.5%, where smoothing is not reached.

## Reproduce

```
OPENBLAS_NUM_THREADS=1 OUT_DIR=<folder> python benchmarks/bench_hybrid_check.py   # families, choice, bitwise check
```
Outputs: `results/hybrid/`. The full commands of every table (B1–B6, timer): [accuracy_tables.md](accuracy_tables.md).

## The race: picking by measured time (`race.py`, `benchmarks/bench_race.py`)

The rules above pick the method that is exact for each family, not the fastest. The race measures every applicable
method on calibration paths and picks the fastest forecast for the requested accuracy on all Greeks:

1. Candidates: the δ-correction; smoothing on a grid of ε (one ε, or the best ε per Greek); the CRN bump on a grid of
   steps (the best step per Greek; at most 4 Greeks); the hybrid δ + event time where the product declares an event —
   each with MC and with Sobol (option B, its pilot included).
2. Calibration: each candidate on 8 MC batches and 32 Sobol scramblings of two sizes, the batch size chosen for about 5 s
   per candidate (time per call = fixed + per path, from two probe sizes).
3. Bias: the paired difference with the referee on the **same Sobol points**; the referee — the unbiased δ-correction —
   is run until its standard error is a third of the target (or 30 budgets); bias$`^2`$ estimated as
   $`m^2-\mathrm{se}^2`$. Where the δ-correction is too costly to calibrate (B6), the referee is a bump extrapolated by
   Richardson.
4. Forecast: per Greek, the paths for $`s(N)^2+b^2\le\text{target}^2`$, with $`s(N)`$ extrapolated from the measured
   standard deviations (MC: $`N^{-1/2}`$; Sobol: the measured rate, between $`N^{-1/2}`$ and $`N^{-1}`$); time = time per path ×
   the largest N (one run gives all Greeks), summed over the Greeks for the bump.

Measured (1% on all Greeks, 32 Sobol scramblings; the measured time of the pick, the fastest method in brackets):
B1 bump with Sobol (forecast 0.22 s; no measured Sobol bump; fixed-step MC bump 0.43 s); B2 δ-correction 16.3 s
(smoothing 1.5 s); B3 smoothing 1.4 s (smoothing with another ε, 0.69 s); B4 δ + coin 20.4 s (= the fastest); B5 δ +
coin 55 s (fixed-step bump 4.6 s; its bias at the table's step, measured on $`10^7`$ MC paths, is zero within 0.1–0.4%; the race's ~100% on ∂V/∂λ0 is for steps of 0.3–1% of λ0, under which no default flips on its few hundred calibration paths); B6 bump
1.8 s (= the fastest; smoothing 4.5 s with 32 repetitions — the 1.4 s of 8 repetitions was a cell whose noise lowered the bias). Calibration: 2–25 min per benchmark. Forecasts are 3–17× above the measured times; with 8
scramblings (an earlier run) the picks on B2 and B3 were different. The race reliably excludes methods that cannot
reach the target (smoothing on B4, the δ-correction on B6) but does not rank methods whose forecasts are close.
Raw outputs: `results/race/`.
