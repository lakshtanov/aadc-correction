# aadc-correction

Monte Carlo Greeks of discontinuous payoffs (barriers, digitals, autocallables, defaults, collateral) on an AAD tape
(AADC), **without smoothing and without tuning**. A **hybrid driver** looks at the tape, recognises the families of
discontinuities and applies to each the method that is exact for it and cheapest:
- the **δ-correction** of this repository;
- the exact integration of a default threshold (the **coin**);
- the **event-time correction of Kovalov & Naumann**;
- calibrated smoothing or a bump where neither pays off.

Every benchmark below prints the hybrid against all the other methods.

**Contents:**
- [Quick start](#quick-start)
- [The hybrid method](#the-hybrid-method)
- [The δ-correction](#component-1-the-δ-correction)
- [The event-time correction of Kovalov & Naumann](#component-2-the-event-time-correction-kovalov--naumann)
- [Smoothing and bump](#component-3-calibrated-smoothing-and-the-crn-bump)
- [Quasi-Monte Carlo](#quasi-monte-carlo)
- [Benchmarks](#benchmarks)
- [Examples](#examples)
- [QuantLib](#quantlib-compatibility)
- [API](#api)
- [References](#references)

Documents:
- [docs/hybrid.md](docs/hybrid.md) — the hybrid;
- [docs/correction_details.md](docs/correction_details.md) — solver, coins, QMC in detail;
- [docs/comparison_kovalov_naumann.md](docs/comparison_kovalov_naumann.md) — the Kovalov–Naumann methods;
- [docs/accuracy_tables.md](docs/accuracy_tables.md) — all tables;
- [docs/methodology.md](docs/methodology.md) — references, rules, checks;
- [results/README.md](results/README.md) — the raw outputs behind every number.

## Quick start

```bash
pip install "aadc>=2.22.1"                      # switch registry
python examples/example_barrier.py              # δ-correction on a barrier option
python examples/example_cva_csa.py              # path-dependent discontinuities (CVA with a CSA)
```

```python
fn = aadc.Functions(); fn.start_recording(register_switches=aadc.SWITCH_JUMP)
# ... pricing code with aadc.iif(S > B, ...) -- unchanged ...
fn.stop_recording()
from auto_hybrid import AutoHybridDriver
drv = AutoHybridDriver(fn, payoff, z_args, theta_args)      # target="discrete" (grid model) by default
drv.precompute_directions(theta_values)                     # families, choice: drv.families, drv.choice
greeks = drv.run(Z)["total"]                                # Z: (paths, inputs) normals, MC or Sobol
```

## The hybrid method

1. **Record** the pricing once with the AADC switch registry. Every comparison $`a>b`$ gives a switch function
   $`g=a-b`$, every `max`/`min` a kink.
2. **Detect the families** of discontinuities on 64 pilot paths, with no markup of the pricing code:

   | family | signature | examples |
   |---|---|---|
   | coin | an input normal that only selects the branch of its comparisons | default by intensity, $`E=-\log\Phi(-z_E)`$ |
   | chain | $`g_1\le g_2\le\dots\le g_N`$ on every pilot path: an accumulator against one threshold | variance budget of a timer option |
   | multi-root | $`u\mapsto g(z+uv)`$ crosses zero several times | margin calls of a CSA |
   | cascade | crossing $`g_i`$ makes other switch functions jump | alive flags, collateral |
   | dated | one crossing per line | barriers, coupons, autocalls on dates |

3. **Choose the method per family**, for the requested target. The target is either the derivative of the grid model (`"discrete"`, a contractual schedule) or of the continuous event time (`"continuous"`, e.g. a default).

   | family | method |
   |---|---|
   | coin | exact integration over the coin: closed-form root and weight |
   | dated, cascade, short chain | δ-correction (one root per path and switch; cascades are part of the jump) |
   | multi-root | δ-correction over every crossing (partition of unity along the line) — or, when that needs many roots per path, **calibrated smoothing** or a **CRN bump** (at most 4 Greeks), whichever reaches the target accuracy in less time |
   | long chain, target `"continuous"` | event-time correction of Kovalov & Naumann, 2nd order (1-D quadrature) — unless its pilot tail index is below 2.3 (infinite variance), then δ |

4. **Run** with MC or scrambled Sobol (rotation from the tape). Sampling and replays are vectorised and compiled.

The decision and its reasons are in `drv.choice`; the families in `drv.families`. Details: [docs/hybrid.md](docs/hybrid.md).

## Component 1: the δ-correction

For $`F=P\,\mathbb 1\{g>0\}`$ (and any composition of indicators) the Greek is the pathwise derivative plus a boundary term. For each path, the normals are written as $`Z=u\,v+w`$ along a fixed direction $`v`$, and the boundary is the root $`u^*`$ of $`g(u^*v+w)=0`$:

```math
\partial_\theta V=\mathbb E\big[\partial_\theta F\big]+\mathbb E\Big[\sum_i\sum_r\Delta_{i,r}F\,\frac{\varphi(u^*_{i,r})}{v_i\cdot\nabla_Zg_i}\,\partial_\theta g_i\Big|_{Z^*_{i,r}}\Big].
```

- $`\Delta F`$ is the jump of the **whole** payoff across the boundary, by two forward replays.
- The sum over $`r`$ runs over every crossing of the line; $`r=1`$ when $`g`$ is monotone along $`v`$.
- The derivative $`v\cdot\nabla g`$ is **signed**: at a decreasing crossing both the jump and the derivative change sign.

How the driver finds the boundary and the jump:
- **Root.** A safeguarded Newton step per (path, switch): rtsafe with an Illinois bracket and a search. Linear switch functions start at their common root.
- **Jump.** By two forward replays. Cascades are accepted as part of the jump; fake roots, where $`g_i`$ itself jumps through zero, are rejected.
- **Several crossings.** For a.e. $`w`$, an adaptive scan of the line and bisection.
- **Coin.** For an exponential default threshold the root and weight are in closed form, $`z^*=-\Phi^{-1}(e^{-A_k})`$ with weight $`e^{-A_k}`$: all steps of the default are integrated exactly, without root finding.

Every pair is solved (no screening); the counters `newton_unconverged`, `newton_far`, `jump_unresolved`, `jump_cascade`, `fake_root`, `roots_found` are returned. Unbiased for the grid model; checked against bumps on every benchmark. Details and measurements: [docs/correction_details.md](docs/correction_details.md).

## Component 2: the event-time correction (Kovalov & Naumann)

For an event "accumulator $`A_t=\int_0^ta_sds`$ reaches a threshold", the pathwise derivative misses the motion of the event time $`\tau`$. On the grid, with $`A`$ linear inside the step,

```math
\partial_\theta\tau=-\frac{\partial_\theta A_{k-1}+(\tau-t_{k-1})\,\partial_\theta a_{k-1}}{a_{k-1}},
```

and the value paid at the event changes by $`\partial_\theta\tau`$ times the generator of the payment. The generators:
- **1st order** (the surrogate of Kovalov & Naumann): drift only.
- **2nd order:** with the Itô term,
  - by Stein's identity,
  - or by Gauss–Hermite quadrature over the step normals,
  - or by a **1-D quadrature** along the mean gradient of the payment (exact when the payment depends on the step normals through one direction).

One term per event replaces one root per step. It targets the **continuous** event time; on a discrete schedule it differs from the grid model by $`\approx c/\sqrt N`$.

The term carries $`1/a`$, so for a CIR-type rate the tail index is $`1+\nu`$, $`\nu=2\kappa\theta/\xi^2`$: the variance is infinite for $`\nu<1`$. The module measures it (Hill index), and the hybrid falls back to δ.

Implementation: `event_time.py` (`EventTimeDriver`, `AccumulatorEvent`). Mathematics and comparisons, including Naumann's GVA (local and integral): [docs/comparison_kovalov_naumann.md](docs/comparison_kovalov_naumann.md).

## Component 3: calibrated smoothing and the CRN bump

Where the correction needs many roots per path — dozens of coupled discontinuities per path, as with the collateral of a CSA — its cost per path explodes, while the jumps are small. The hybrid then compares two alternatives:

- **Smoothing.** The product supplies `smooth_tape(eps)`: the same pricing with every comparison replaced by a logistic.
  - ε is calibrated on $`2^{16}`$ common paths: a weighted fit $`S(\varepsilon)=G+c\,\varepsilon`$ gives the bias.
  - The ε with the fewest paths to the target is taken.
- **CRN central bump.** At most 4 Greeks.
  - The step is chosen per Greek: bias $`(g(2h)-g(h))/3`$, variance $`\propto1/h`$.

The one with less time to the target accuracy is used; the calibration cost is reported. Rules: [docs/methodology.md](docs/methodology.md).

## Quasi-Monte Carlo

`rqmc.CorrectionDriverRQMC`: scrambled Sobol points rotated from the tape (option B: eigenvectors of the pilot gradients of the payoff plus the normals of the switch surfaces; 512 pilot paths, reported separately) or by a Brownian bridge on a known layout (option A). After the correction the integrand is smooth where the switch functions are, so Sobol gains up to 69× in standard deviation (LGM range accrual). It gains little where the corrected estimator still jumps along the path: the autocall of B2, the collateral cascades of B6. Details: [docs/correction_details.md](docs/correction_details.md#randomized-qmc-sobol).

## Benchmarks

| | product | model | inputs per path | discontinuities | Greeks | hybrid chooses |
|---|---|---|---|---|---|---|
| B1 | down-and-out call, 50 dates; S0 = 100, K = 90, B = 80, T = 1 | GBM, σ = 0.25 | 50 | 50 dated barrier checks | ∂S0, ∂σ | δ |
| B2 | 3-asset worst-of Phoenix: 8 quarterly dates, coupon 5% if worst > 70%, autocall if worst > 100%, T = 2 | Heston (drift-implicit $`\sqrt v`$) | 48 | 31 (coupons, autocalls, worst-of kinks) | ∂S1, ∂S3, ∂ξ1, ∂κ1 | δ (7 cascade sources) |
| B3 | down-and-out call, 50 dates | GBM + Hull–White short rate | 100 | 50 dated barrier checks | ∂S0, ∂σ, ∂r0, ∂σr | δ |
| B4 | credit-linked autocallable: 2 equities, quarterly coupon/autocall, recovery 40% at default, T = 2 | GBM + CIR intensity, Cox default, 104 weekly steps | 313 | 104 default steps (coin) + 16 dated | ∂λ0, ∂σλ, ∂S1 | coin + δ |
| B5 | range accrual on a 3M rate, corridor 2–4% daily for a year, quarterly coupon, with a default | LGM / Hull–White + CIR intensity | 505 | 504 corridor checks + 252 default steps (coin) | ∂R0, ∂σr, ∂λ0 | coin + δ |
| B6 | CVA of a collateralised portfolio of 5 swaps at the money, monthly margin calls (thresholds ±0.10, MTA 0.02), 10 years | Gaussian short rate (Vasicek), flat hazard rate | 120 | 240 margin-call tests: cascades, several crossings per line, flat switch functions | ∂σ, ∂r0, ∂h | CRN bump (δ: hours; smoothing: ~1% off at 256K paths) |
| timer | call paid when the realised variance $`\int v\,dt`$ reaches $`V^*=0.04`$, T = 2 | Heston, 52 or 208 steps | 104 / 416 | one accumulator chain | ∂S0, ∂v0, ∂θ | target grid: δ; target continuous: event time (if tails allow) |

Paths and time per estimate to an RMSE of 1% of the Greek, hybrid against all methods (wall clock, at most 10 cores — [docs/performance.md](docs/performance.md); Sobol: time including the one-off pilot of the rotation). One Greek per benchmark — the hardest for the correction or the most material; every Greek is in the full tables:

| | Greek | **hybrid: MC** | **hybrid: Sobol** | smoothing, best ε (oracle): MC / Sobol | δ-correction alone: MC / Sobol | best Kovalov–Naumann method: MC / Sobol |
|---|---|---|---|---|---|---|
| B1 | ∂V/∂σ | **128K (10.3 s)** | **8K (0.81 s)** | 2M (1.0 s) / 1M (0.54 s) | = hybrid | GVA-integral ≈227K (≈26 s) / 32K (3.8 s) |
| B2 | ∂V/∂ξ1 | **1M (107 s)** | **256K (16.3 s)** | 4M (1.5 s) / 4M (1.5 s) | = hybrid | GVA-local: not reached by 128K (5.5 s; bias 1.4%) / ≈2.5M (≈104 s) |
| B3 | ∂V/∂σr | **1M (295 s)** | **64K (6.4 s)** | 2M (1.4 s) / 128K (0.09 s) | = hybrid | GVA-local ≈1.0M (≈69 s) / GVA-integral 64K (10.0 s) |
| B4 | ∂V/∂λ0 | **4K (1.6 s)** | **2K (4.3 s)** | not reached by 1M (1.8 s; bias 2.5%) / ≈70M (≈123 s) | = hybrid | event time 2nd order (quadrature) 8K (3.4 s) / 4K (3.3 s); 1st order unreachable (bias 1.3%) |
| B4 | ∂V/∂σλ | **256K (73 s)** | **64K (20.4 s)** | ≈95G (≈47 h) / not reached by 1M (1.8 s; bias 2.9%) | = hybrid | event time 1st order ≈4.0M (≈14 min) / ≈55K (≈12 s) |
| B5 | ∂V/∂λ0 | **1K (19.0 s)** | **≤256 (55 s)** | ≈339M (≈31 min) / ≈23M (≈123 s) | = hybrid | event time, any order, 1K (19–21 s) / ≤256 (7.5 s) |
| B6 | ∂V/∂σ | **128K (2.4 s)** | **32K (0.78 s)** | 128K (0.69 s) / 128K (0.72 s); 0.5%: not reached by 256K (1.4 s) | ≈73K (≈3.9 h) / ≈25K (≈78 min) | not run |
| timer, ξ = 0.3, 52 steps, continuous target | ∂V/∂v0 | **≈660K (≈10 s)** | **≈164K (≈2.8 s)** | — | grid target: ≈773K (≈189 s) / 32K (8.1 s) | event time 2nd order = hybrid |
| timer, ξ = 0.3, 208 steps, continuous target | ∂V/∂v0 | → δ (grid): ≈993K (≈61 min) | → δ: ≈30K (≈121 s) | — | = hybrid (grid target) | event time 2nd order ≈855K (≈58 s) / ≈534K (≈45 s) |

How to read it:
- B1–B5: the hybrid **is** the δ-correction (with the coin on B4, B5): bitwise the same numbers. It wins where the
  correction is the fastest unbiased method — the vegas of the barriers at 0.5%, every credit Greek (B4 ∂V/∂λ0: 2K
  Sobol paths against ≈70M for smoothing). Smoothing with the best ε is faster on smooth-ish Greeks (B2, B3 ∂V/∂σr),
  but that ε is an oracle (chosen against the reference) and smoothing is biased at 0.5% in several cells.
- B6: many crossings per line make the correction cost hours; the hybrid measures that on pilot paths and switches to
  a bump with common random numbers and a step tuned per Greek. Setup (family detection and calibration): 22 s.
  Smoothing with the oracle ε is 3× faster at 1%, but at 0.5% on ∂V/∂σ it is not reached by 256K paths (mean
  0.7–0.95% off the reference; the hybrid's own calibration could not rule that bias out and chose the bump).
- Timer: with the continuous target the hybrid uses the event-time term of Kovalov–Naumann (ξ = 0.3, 52 steps: 18×
  less time with MC than δ needs for the grid target). When the tails of that term are too heavy (Hill index < 2.3) it falls back to δ, i.e. to
  the grid-model Greek, and says so; at ξ = 0.3 with 208 steps (index 2.26) the fallback is conservative and costs time.
- Time: per estimate, wall clock, at most 10 cores (cores actually used and CPU time per method: [docs/performance.md](docs/performance.md)); Sobol: with the one-off pilot of the rotation; B6: plus the setup above.

All tables (1% and 0.5%, all Greeks, every method incl. the Kovalov–Naumann variants and GVA): [docs/accuracy_tables.md](docs/accuracy_tables.md). How the references, the cells and the times are defined, and the checks behind them: [docs/methodology.md](docs/methodology.md). Raw outputs and the exact commands: [results/README.md](results/README.md).

## Examples

| file | what it shows |
|---|---|
| `examples/example_digital.py`, `examples/example_barrier.py` | the δ-correction on a digital and a barrier (GBM) |
| `examples/example_autocallable.py` | an autocallable: indicators inside recursive alive/dead logic |
| `examples/example_heston_rqmc.py` | Sobol after the correction; why the model scheme must be smooth |
| `examples/example_barrier_hw_ql.py` | QuantLib's processes and payoff on the tape, Sobol through the rotation, frozen-branch check |
| `examples/example_cva_csa.py` | path-dependent discontinuities: cascades, several crossings, the signed derivative |

## QuantLib compatibility

`tests/test_quantlib_compat.py` runs the driver on models taken from QuantLib's own processes, recorded on the AADC
tape with the AADC build of QuantLib (`pip install aadc-quantlib-tracing`; the test is skipped without it). Use a
separate environment: that package pins its own `aadc` version.

| QuantLib process | product | Greeks | driver vs CRN bump |
|---|---|---|---|
| `BlackScholesMertonProcess` | down-and-out call | delta, vega | +0.1 / -1.6 sd |
| `HestonProcess` (QE, QuantLib's default) | digital call | delta, d/d(xi) | -1.4 / -1.0 sd |
| `HullWhiteProcess` (short rate) + GBM spot | down-and-out call | delta, d/d(sigma_r) | +1.1 / -1.0 sd |

No lost root-finding pairs. QuantLib's internal comparisons appear in the switch registry too (e.g. the branches of
the QE scheme): the driver handles them as ordinary indicators. Known issue in aadc-quantlib-tracing 1.41.4, not in
the driver: `HestonProcess` with `FullTruncation` / `PartialTruncation` gives NaN states on the tape on paths where the
variance went negative (the same code without the tape is finite), so a digital on the tape prices 0.25 instead of
0.58; `QuadraticExponentialMartingale` and `Reflection` are identical to plain QuantLib. The test prints this check.

## API

```python
from correction_driver_vec2 import CorrectionDriverVec2

# Record with switch registry
fn = aadc.Functions()
fn.start_recording(register_switches=aadc.SWITCH_JUMP)
# ... model code ...
fn.stop_recording()

# Setup driver: indicators are taken from the switch registry when indicator_res is not given
# (or pass them explicitly: indicator_res=[sw.g for sw in fn.cmp_switches()])
driver = CorrectionDriverVec2(fn, payoff_res, z_args, theta_args, num_threads=4)
driver.precompute_directions({S_arg: S0, vol_arg: sigma})

# Run
result = driver.run(z_all)
# result['price'], result['pathwise'], result['correction'], result['total']
```

## References

- Lakshtanov, E. "Unbiased Monte Carlo Greeks for Discontinuous Payoffs", arXiv:2609.06137 (2026)
- Fries, C.P., "Stochastic algorithmic differentiation of (expectations of) discontinuous functions", arXiv:1811.05741, 2018
- Joshi, M. and D. Kainth, "Rapid and accurate development of prices and Greeks for nth to default credit swaps", *Quantitative Finance* 4(3), 2004
- Chan, J.H. and M.S. Joshi, "Fast Monte Carlo Greeks for financial products with discontinuous pay-offs", *Mathematical Finance* 23(3), 2013
- Kovalov, A. and U. Naumann, "Surrogate Greeks for Regime-Switching Processes via Corrected AD", poster, RWTH Aachen, STCE, 2026 — poster and code: [gitlab.stce.rwth-aachen.de/a.kovalov/hsde-sensitivity](https://gitlab.stce.rwth-aachen.de/a.kovalov/hsde-sensitivity) (see [docs/comparison_kovalov_naumann.md](docs/comparison_kovalov_naumann.md))
- Naumann, U., "Greeks Value Adjustment (GVA) — or: Algorithmic Differentiation Software beyond Algorithmic Differentiability", talk, [QuantMinds International 2026](https://informaconnect.com/quantminds-international/), London, November 2026
- `pip install aadc` — [matlogica.com](https://matlogica.com)
