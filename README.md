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

### Which method is fastest

Time per estimate to reach an RMSE of 1% and of 0.5% on **all** Greeks of the benchmark (wall clock, at most 10 cores;
for each method the better of MC and Sobol, Sobol including its one-off pilot). The correction, smoothing and the
Kovalov–Naumann methods give every Greek in one run; the bump needs a pair of replays per Greek, summed over the Greeks.
The fastest method of each row is in bold.

| benchmark (Greeks) | accuracy | δ-correction | smoothing (best ε) | Kovalov–Naumann (best variant) | CRN bump | **fastest** | hybrid today |
|---|---|---|---|---|---|---|---|
| B1 barrier (GBM) (2) | 1% | 0.81 s (Sobol) | 0.54 s (Sobol) | 3.8 s (GVA-integral, Sobol) | **0.43 s (MC)** | **bump** | δ: 0.81 s (2× slower) |
|  | 0.5% | **1.3 s (Sobol)** | 4.1 s (Sobol) | 15.3 s (GVA-integral, Sobol) | 1.7 s (MC) | **δ** | δ: 1.3 s |
| B2 Phoenix (Heston) (4) | 1% | 16.3 s (Sobol) | **1.5 s (Sobol)** | 2 min (GVA-local, Sobol) | 16.2 s (MC) | **smoothing** | δ: 16.3 s (11× slower) |
|  | 0.5% | 2 min (Sobol) | **16.4 s (Sobol)** | 8 min (GVA-local, Sobol) | 1 min (MC) | **smoothing** | δ: 2 min (6× slower) |
| B3 barrier (GBM+HW) (4) | 1% | 6.4 s (Sobol) | **0.69 s (Sobol)** | 10.0 s (GVA-integral, Sobol) | 10.9 s (MC) | **smoothing** | δ: 6.4 s (9× slower) |
|  | 0.5% | 13.6 s (Sobol) | **1.4 s (Sobol)** | 58.6 s (GVA-local, Sobol) | 43.8 s (MC) | **smoothing** | δ: 13.6 s (10× slower) |
| B4 credit autocall (3) | 1% | **20.4 s (Sobol)** | not reached | 25.2 s (event time, 2nd order (quadrature), Sobol) | 2 min (MC) | **δ** | δ: 20.4 s |
|  | 0.5% | **1 min (Sobol)** | not reached | not reached | 6 min (MC) | **δ** | δ: 1 min |
| B5 range accrual (LGM) (3) | 1% | 32.7 s (MC) | 2 min (Sobol) | 7.5 s (event time, 1st order (drift), Sobol) | **4.6 s (MC)** | **bump** | δ: 32.7 s (7× slower) |
|  | 0.5% | 55.3 s (Sobol) | 12 min (Sobol) | **7.5 s (event time, 1st order (drift), Sobol)** | 18.4 s (MC) | **K–N** | δ: 55.3 s (7× slower) |
| B6 CVA with CSA (3) | 1% | 1.3 h (Sobol) | **0.72 s (MC)** | not run | 0.78 s (Sobol) | **smoothing** | bump: 0.78 s |
|  | 0.5% | 5.2 h (Sobol) | not reached | not run | **7.6 s (Sobol)** | **bump** | bump: 7.6 s |

- **No method wins everywhere.** The δ-correction is fastest on the credit autocallable (smoothing cannot reach 1% at
  all) and on the GBM barrier at 0.5%; smoothing on the Phoenix, the Hull–White barrier and the CSA at 1%; the bump on
  the GBM barrier at 1%, the range accrual at 1% and the CSA at 0.5%; the event time of Kovalov–Naumann on the range
  accrual at 0.5%.
- **The hybrid today picks by the type of discontinuity, not by measured cost** (last column): it is the fastest on the
  credit autocallable and the CSA, and 2–11× slower than the best method elsewhere. A version that races the applicable
  methods on calibration paths and keeps the fastest — with the unbiased correction as the referee for the bias of
  smoothing and of the bump — is in progress.
- Caveats: smoothing uses the ε chosen against the reference (an oracle in its favour); the bump of B1–B5 has a fixed
  step whose bias is not counted (B6: steps tuned per Greek, bias counted). Timer option (accumulator over many steps):
  [docs/accuracy_tables.md](docs/accuracy_tables.md#the-timer-option-two-targets). Script: `benchmarks/make_summary_table.py`.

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
