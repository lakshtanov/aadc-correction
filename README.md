# aadc-correction

Monte Carlo Greeks of discontinuous payoffs (barriers, digitals, autocallables, defaults, collateral) on an AAD tape
(AADC). The repository contains several methods and a driver that chooses among them:

- the **δ-correction** of this repository — unbiased for the grid model, for any discontinuity recorded on the tape;
  with the **coin**, the exact integration of an exponential default threshold;
- the **hybrid** — the δ-correction combined with the **event-time correction of Kovalov & Naumann**: the event time
  on accumulators crossing a threshold over many steps (one term per event instead of one root per step), δ on all
  other discontinuities, in one estimator;
- the baselines **smoothing** and the **CRN bump**, and Naumann's **GVA** (local and integral) for comparison;
- **automatic method selection** (`auto_select.py`): it recognises the families of discontinuities on the tape and
  picks a method — by rules per family, or by a race of the methods on calibration paths.

Every benchmark below prints all the methods side by side: [which method is fastest](#which-method-is-fastest).

**Contents:**
- [Quick start](#quick-start)
- [The δ-correction](#the-δ-correction)
- [The hybrid: δ + the event time of Kovalov & Naumann](#the-hybrid-δ--the-event-time-of-kovalov--naumann)
- [Smoothing and the CRN bump](#smoothing-and-the-crn-bump)
- [Automatic method selection](#automatic-method-selection)
- [Quasi-Monte Carlo](#quasi-monte-carlo)
- [Benchmarks](#benchmarks) (incl. [bucket risks](#bucket-risks))
- [Examples](#examples)
- [QuantLib](#quantlib-compatibility)
- [API](#api)
- [References](#references)

Documents:
- [docs/correction_details.md](docs/correction_details.md) — the δ-correction: solver, coins, QMC in detail;
- [docs/hybrid.md](docs/hybrid.md) — the hybrid δ + event time;
- [docs/comparison_kovalov_naumann.md](docs/comparison_kovalov_naumann.md) — the Kovalov–Naumann methods;
- [docs/auto_select.md](docs/auto_select.md) — automatic method selection;
- [docs/accuracy_tables.md](docs/accuracy_tables.md) — all tables;
- [docs/methodology.md](docs/methodology.md) — references, rules, checks;
- [docs/performance.md](docs/performance.md) — vectorisation, threads, cost against one AAD pass;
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
from correction_driver_vec2 import CorrectionDriverVec2      # the δ-correction
drv = CorrectionDriverVec2(fn, payoff, z_args, theta_args)
drv.precompute_directions(theta_values)
greeks = drv.run(Z)["total"]                                  # Z: (paths, inputs) normals, MC or Sobol
# or let the driver choose the method:
from auto_select import AutoSelectDriver
sel = AutoSelectDriver(fn, payoff, z_args, theta_args)       # target="discrete" (grid model) by default
sel.precompute_directions(theta_values)                      # sel.families, sel.choice
```

## The δ-correction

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

Every pair is solved (no screening); the counters `newton_unconverged`, `newton_far`, `jump_unresolved`, `jump_cascade`, `fake_root`, `roots_found`, `jump_eps_reduced`, `jump_eps_increased` are returned (the last two: pairs whose jump bracket had to shrink or grow ε; on B5 the bracket reduces ε on 6, 10 and 52 pairs at 512, 1024 and 4096 paths; an estimator without this retry — one ε try, measured in a separate in-tape re-implementation of the B5 estimator — moved ∂R0, ∂σr by up to 3.1e-5 relative). Unbiased for the grid model; checked against bumps on every benchmark. Details and measurements: [docs/correction_details.md](docs/correction_details.md).

## The hybrid: δ + the event time of Kovalov & Naumann

One estimator, two techniques: for an event "an accumulator crosses a threshold" over many steps (a default by
intensity, the variance budget of a timer option) the **event-time term** of Kovalov & Naumann — one term per event
instead of one root per step; for every other discontinuity (dates, coupons, autocalls) the **δ-correction**.
Implementation: `event_time.py` (`EventTimeDriver`, `AccumulatorEvent`; the δ part is `CorrectionDriverVec2`).
Details and where it wins: [docs/hybrid.md](docs/hybrid.md).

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

The term carries $`1/a`$, so for a CIR-type rate the tail index is $`1+\nu`$, $`\nu=2\kappa\theta/\xi^2`$: the variance is infinite for $`\nu<1`$. The module measures it (Hill index); the automatic selection then falls back to δ.

Implementation: `event_time.py` (`EventTimeDriver`, `AccumulatorEvent`). Mathematics and comparisons, including Naumann's GVA (local and integral): [docs/comparison_kovalov_naumann.md](docs/comparison_kovalov_naumann.md).

## Smoothing and the CRN bump

- **Smoothing.** The product supplies `smooth_tape(eps)`: the same pricing with every comparison replaced by a logistic
  of width ε. Biased; ε must be calibrated against an unbiased reference.
- **CRN central bump.** Two replays per Greek with common random numbers; the step is chosen per Greek (bias
  $`(g(2h)-g(h))/3`$, variance $`\propto1/h`$ for a discontinuous payoff).

## Automatic method selection

`auto_select.AutoSelectDriver` (formerly `auto_hybrid.AutoHybridDriver`; the old name still works).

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

3. **Choose the method** (current rules, by family):

   | family | method |
   |---|---|
   | coin | exact integration over the coin |
   | dated, cascade, short chain | δ-correction |
   | long chain, target `"continuous"` | the hybrid (event time + δ), unless the pilot tail index of the event-time term is below 2.3, then δ |
   | multi-root with many roots per path | calibrated smoothing or a CRN bump (at most 4 Greeks), whichever is faster on calibration paths |

   These rules pick the method exact for each family, not the fastest: on several benchmarks another method is 2–11×
   faster ([table](#which-method-is-fastest)). The race version measures every applicable method on calibration
   paths, with the unbiased δ-correction as the referee for the bias of smoothing and of the bump, and keeps the
   fastest (`race.py`, `benchmarks/bench_race.py`; results to follow).

Details: [docs/auto_select.md](docs/auto_select.md).

## Quasi-Monte Carlo

`rqmc.CorrectionDriverRQMC`: scrambled Sobol points rotated from the tape (option B: eigenvectors of the pilot gradients of the payoff plus the normals of the switch surfaces; 512 pilot paths, reported separately) or by a Brownian bridge on a known layout (option A). After the correction the integrand is smooth where the switch functions are, so Sobol gains up to 69× in standard deviation (LGM range accrual). It gains little where the corrected estimator still jumps along the path: the autocall of B2, the collateral cascades of B6. Details: [docs/correction_details.md](docs/correction_details.md#randomized-qmc-sobol).

## Benchmarks

| | product | model | inputs per path | discontinuities | Greeks | selection by rules |
|---|---|---|---|---|---|---|
| B1 | down-and-out call, 50 dates; S0 = 100, K = 90, B = 80, T = 1 | GBM, σ = 0.25 | 50 | 50 dated barrier checks | ∂S0, ∂σ | δ |
| B2 | 3-asset worst-of Phoenix: 8 quarterly dates, coupon 5% if worst > 70%, autocall if worst > 100%, T = 2 | Heston (drift-implicit $`\sqrt v`$) | 48 | 31 (coupons, autocalls, worst-of kinks) | ∂S1, ∂S3, ∂ξ1, ∂κ1 | δ (7 cascade sources) |
| B3 | down-and-out call, 50 dates | GBM + Hull–White short rate | 100 | 50 dated barrier checks | ∂S0, ∂σ, ∂r0, ∂σr | δ |
| B4 | credit-linked autocallable: 2 equities, quarterly coupon/autocall, recovery 40% at default, T = 2 | GBM + CIR intensity, Cox default, 104 weekly steps | 313 | 104 default steps (coin) + 16 dated | ∂λ0, ∂σλ, ∂S1 | coin + δ |
| B5 | range accrual on a 3M rate, corridor 2–4% daily for a year, quarterly coupon, with a default | LGM / Hull–White + CIR intensity | 505 | 504 corridor checks + 252 default steps (coin) | ∂R0, ∂σr, ∂λ0 | coin + δ |
| B6 | CVA of a collateralised portfolio of 5 swaps at the money, monthly margin calls (thresholds ±0.10, MTA 0.02), 10 years | Gaussian short rate (Vasicek), flat hazard rate | 120 | 240 margin-call tests: cascades, several crossings per line, flat switch functions | ∂σ, ∂r0, ∂h | CRN bump (δ: hours; smoothing: ~1% off at 256K paths) |
| timer | call paid when the realised variance $`\int v\,dt`$ reaches $`V^*=0.04`$, T = 2 | Heston, 52 or 208 steps | 104 / 416 | one accumulator chain | ∂S0, ∂v0, ∂θ | target grid: δ; target continuous: event time (if tails allow) |

### Which method is fastest

Time per estimate to reach an RMSE of 1% and of 0.5% on **all** Greeks of the benchmark (wall clock, a budget of 10 AADC threads;
for each method the better of MC and Sobol; Sobol always including its one-off pilot of the rotation). The
δ-correction, the hybrid, smoothing and GVA give every Greek in one run; the bump needs a pair of replays per Greek,
summed over the Greeks. The fastest method of each row is in bold. Last column: what the automatic selection (the race)
picks for 1%, and the measured time of that choice.

| benchmark (Greeks) | accuracy | δ-correction (+ coin on B4, B5) | hybrid: δ + event time | smoothing (best ε) | GVA (Naumann) | CRN bump | **fastest** | automatic selection |
|---|---|---|---|---|---|---|---|---|
| B1 barrier (GBM) (2) | 1% | 0.81 s (Sobol) | n/a | 0.53 s (Sobol) | 3.9 s (GVA-integral, Sobol) | **0.43 s (MC)†** | **bump** | CRN bump (race forecast; no measured Sobol bump), Sobol: 0.22 s |
|  | 0.5% | **1.3 s (Sobol)** | n/a | 4.1 s (Sobol) | 15.4 s (GVA-integral, Sobol) | 1.7 s (MC)† | **δ-correction** |  |
| B2 Phoenix (Heston) (4) | 1% | 16.3 s (Sobol) | n/a | **1.5 s (Sobol)** | 91.2 s (GVA-local, Sobol) | 16.2 s (MC)† | **smoothing** | δ-correction, Sobol: 16.3 s |
|  | 0.5% | 100.9 s (Sobol) | n/a | **16.3 s (Sobol)** | 401.4 s (GVA-local, Sobol) | 64.6 s (MC)† | **smoothing** |  |
| B3 barrier (GBM + Hull–White) (4) | 1% | 6.4 s (Sobol) | n/a | **0.69 s (Sobol)** | 10.2 s (GVA-integral, Sobol) | 10.9 s (MC)† | **smoothing** | smoothing ε=0.1, MC: 1.4 s |
|  | 0.5% | 13.6 s (Sobol) | n/a | **2.8 s (Sobol)** | 53.8 s (GVA-local, Sobol) | 43.8 s (MC)† | **smoothing** |  |
| B4 credit autocallable (3) | 1% | **20.4 s (δ + coin, Sobol)** | 28.4 s (2nd order (quadrature), Sobol) | not reached | not reached | 94.6 s (MC)† | **δ + coin** | δ + coin, Sobol: 20.4 s |
|  | 0.5% | **76.6 s (δ + coin, Sobol)** | not reached | not reached | not reached | 378.2 s (MC)† | **δ + coin** |  |
| B5 range accrual (LGM) (3) | 1% | 32.7 s (δ + coin, MC) | 51.7 s (2nd order (Stein), MC) | 268.8 s (Sobol) | not reached | **4.6 s (MC)†** | **bump** | δ + coin, Sobol: 55.3 s |
|  | 0.5% | 55.3 s (δ + coin, Sobol) | 57.4 s (1st order (drift), Sobol) | 14 min (Sobol) | not reached | **18.4 s (MC)†** | **bump** |  |
| B6 CVA with a CSA (3) | 1% | 78 min (Sobol) | n/a | 4.5 s (MC) | not run | **1.8 s (MC)** | **bump** | CRN bump, MC: 1.8 s |
|  | 0.5% | 5.2 h (Sobol) | n/a | not reached | not run | **7.3 s (Sobol)** | **bump** |  |

† fixed step (B1–B5): its bias is not in the time; it is measured separately, by the same step on $`10^6`$–$`2\cdot10^8`$ MC
paths against the δ-correction reference (`benchmarks/bench_bump_bias_mc.py`, `results/bump_bias/`). At the step of the
table it is zero within its standard error on every Greek of B1–B5: |bias| ≤ 0.34%, s.e. 0.1–0.6% of the Greek (B4
∂V/∂σλ: s.e. 1.7%; B4 ∂V/∂S1: −1.0% ± 0.6%). Hence the bump's wins on B1 and B5 at 1% stand; at 0.5% on B5 the bias
of ∂V/∂λ0 (+0.34% ± 0.42%) is not resolved against the target. The ~100% the race measured on B5 ∂V/∂λ0 is for much smaller
steps (0.3–1% of λ0): on a few hundred calibration paths no default flips under such a step and the bump misses the
jump term entirely; the step must be large enough for defaults to flip.

- **No method wins everywhere.** The δ-correction **with the coin** (the default threshold integrated exactly) is
  fastest on the credit autocallable (smoothing and GVA are not reached by 1M paths there) and the δ-correction on the
  GBM barrier at 0.5%; smoothing (with the best ε) on the Phoenix and the Hull–White barrier; the bump
  (fixed step, its bias measured: zero within 0.1–0.4%) on the GBM barrier and the range accrual at 1%, and (steps tuned, bias counted) on the CSA. The hybrid δ + event time applies where an accumulator crosses a threshold (B4, B5, the timer); on B4 and
  B5 the δ-correction with the coin is cheaper, on the timer the hybrid is the method ([docs/hybrid.md](docs/hybrid.md)).
- **The automatic selection (race)** measures every applicable method on calibration paths, with the δ-correction as
  the unbiased referee for the bias of smoothing and of the bump, and picks the fastest forecast (`race.py`, 32 Sobol
  scramblings). Its pick is the fastest on B4 and B6, within 2× on B3; on B2 it picks the δ-correction, 11×
  slower than smoothing (their forecasts differ by 7%, their measured times by 10×); on B1 and B5 it picks a bump with
  its step bias counted, which the table's fixed-step bump does not count. Its forecasts are 3–17× above the measured
  times, and with 8 Sobol scramblings it picked differently on B2 and B3: it reliably rules out methods that cannot
  work (smoothing on B4, the δ-correction on B6), but does not rank close methods reliably. Its calibration costs
  2–25 min: it pays only when reused. Details: [docs/auto_select.md](docs/auto_select.md), raw outputs `results/race/`.
- Caveats: smoothing uses the ε chosen against the reference (an oracle in its favour). The bias of a biased method
  (smoothing, GVA, the hybrid's event-time variants) is taken for each ε from its largest N, minus the noise of that
  mean: with each cell's own mean, a bias close to the target let the cheapest passing cell be one whose noise happened
  to lower the bias (B6 at 1%: smoothing 1.4 s with 8 repetitions; 4.5 s with 32 and the pooled bias); the bump of B1–B5 has a fixed
  step whose bias is measured separately (†), not in its time (B6: steps tuned per Greek, bias counted). Timer option:
  [docs/accuracy_tables.md](docs/accuracy_tables.md#the-timer-option-two-targets). Script:
  `benchmarks/make_summary_table.py <inputs> markdown results/race` (the last column from the race JSON).

### Bucket risks

The benchmarks above have 2–4 Greeks, where a bump (two replays per Greek) is cheap. A risk report has many: the same
products with bucketed parameters (`benchmarks/bench_buckets.py`):
- **B1b** — the barrier of B1 with a term structure of volatility, σ on 10 buckets of 5 dates: delta + 10 bucket vegas (11 Greeks);
- **B2b** — the Phoenix of B2 with the full Heston risk of each of the 3 assets: S, v0, θ, κ, ξ, ρ (18 Greeks);
- **B5b** — the range accrual of B5 with the initial forward curve on 15 monthly buckets, plus σr and λ0 (17 Greeks).

With all parameters at their B1/B2/B5 values the tapes give bitwise the prices of B1/B2/B5 (B5b in its coin, event and
plain versions); the bucket vegas sum to the vega of B1, the curve-bucket Greeks to ∂V/∂R0 of B5. Two accuracy targets, both shown — a bucket is small, so "1% of the bucket" is much stricter than "1% of
the total":

**Target A — each Greek within the given fraction of its group's total** (a bucket vega within 1% of the total vega):

| benchmark (Greeks) | accuracy | δ-correction (+ coin on B4, B5) | hybrid: δ + event time | smoothing (best ε) | GVA (Naumann) | CRN bump | **fastest** |
|---|---|---|---|---|---|---|---|
| B1b barrier, 10 vega buckets + delta (11) | 1% | 0.62 s (Sobol) | n/a | **0.07 s (MC)** | 1.4 s (GVA-integral, Sobol) | 0.60 s (MC)† | **smoothing** |
|  | 0.5% | 0.97 s (Sobol) | n/a | **0.24 s (Sobol)** | 1.8 s (GVA-integral, Sobol) | 2.4 s (MC)† | **smoothing** |
| B2b Phoenix, full Heston risk of 3 assets (18) | 1% | 5.9 s (Sobol) | n/a | **0.62 s (Sobol)** | 34.5 s (GVA-local, Sobol) | 56.8 s (MC)† | **smoothing** |
|  | 0.5% | 28.2 s (Sobol) | n/a | **1.6 s (Sobol)** | not reached | 227.3 s (MC)† | **smoothing** |
| B5b range accrual, 15 forward-curve buckets + σr + λ0 (17) | 1% | 33.6 s (δ + coin, MC) | 56.6 s (1st order (drift), MC) | 237.6 s (Sobol) | 14 min (GVA-integral, Sobol) | **6.9 s (MC)†** | **bump** |
|  | 0.5% | 63.0 s (δ + coin, Sobol) | 88.4 s (2nd order (quadrature), Sobol) | 16 min (Sobol) | not reached | **27.5 s (MC)†** | **bump** |

**Target B — each Greek within the given fraction of itself** (every bucket on its own):

| benchmark (Greeks) | accuracy | δ-correction (+ coin on B4, B5) | hybrid: δ + event time | smoothing (best ε) | GVA (Naumann) | CRN bump | **fastest** |
|---|---|---|---|---|---|---|---|
| B1b barrier, 10 vega buckets + delta (11) | 1% | **17.9 s (Sobol)** | n/a | not reached | 228.1 s (GVA-local, Sobol) | 70.0 s (MC)† | **δ-correction** |
|  | 0.5% | **71.3 s (Sobol)** | n/a | not reached | not reached | 279.9 s (MC)† | **δ-correction** |
| B2b Phoenix, full Heston risk of 3 assets (18) | 1% | 37.3 s (Sobol) | n/a | **30.2 s (Sobol)** | not reached | 16 min (MC)† | **smoothing** |
|  | 0.5% | **149.2 s (Sobol)** | n/a | not reached | not reached | 63 min (MC)† | **δ-correction** |
| B5b range accrual, 15 forward-curve buckets + σr + λ0 (17) | 1% | **16 min (δ + coin, MC)** | not reached | not reached | not reached | 85 min (MC)† | **δ + coin** |
|  | 0.5% | **66 min (δ + coin, MC)** | not reached | not reached | not reached | 5.7 h (MC)† | **δ + coin** |

- **The bump loses with many Greeks**: on B2b it is 8–10× slower than the δ-correction under target A and 25× under
  target B (and its step bias is not even counted); on B1b it matches the δ-correction only under target A at 1%.
- **Smoothing** (with its best ε, an oracle) wins under target A — its bias on one bucket is small against the total —
  and fails target B at 0.5% (its bias on a single bucket exceeds 0.5% of that bucket).
- **The δ-correction** is the fastest under target B on B1b and at 0.5% on B2b: every Greek comes from the same run, and
  it is unbiased per bucket.
- **B5b**: the δ-correction with the coin is the fastest unbiased method; the hybrid δ + event time is slower (57–88 s
  against 34–63 s under target A) and, on its grid (up to 1K paths), does not reach target B. The fixed-step bump wins
  target A, but its step bias is not in the table: measured against the δ-correction on the same Sobol points
  (`bench_bump_bias.py`, 16 × 4096), it is ≤ 0.17% of the curve total on the 15 buckets, 0.42% ± 0.25% on σr — most
  of a 0.5% budget — and not resolved on λ0 (+6.8% ± 5.4%, +4.3% ± 2.9% at 2h). Its win at 1% is plausible, at 0.5% not
  established.
- Target-B times of the δ-correction are extrapolated (≈): its runs stopped when target A was met.

Raw outputs and commands: `results/buckets/`; `python benchmarks/make_summary_table.py <inputs> buckets` prints both tables.

All tables (1% and 0.5%, all Greeks, every method incl. the Kovalov–Naumann variants and GVA): [docs/accuracy_tables.md](docs/accuracy_tables.md). How the references, the cells and the times are defined, and the checks behind them: [docs/methodology.md](docs/methodology.md). Raw outputs and the exact commands: [results/README.md](results/README.md).

## Examples

| file | what it shows |
|---|---|
| `examples/example_digital.py`, `examples/example_barrier.py` | the δ-correction on a digital and a barrier (GBM) |
| `examples/example_autocallable.py` | an autocallable: indicators inside recursive alive/dead logic |
| `examples/example_heston_rqmc.py` | Sobol after the correction; why the model scheme must be smooth |
| `examples/example_barrier_hw_ql.py` | QuantLib's processes and payoff on the tape, Sobol through the rotation, frozen-branch check |
| `examples/example_cva_csa.py` | path-dependent discontinuities: cascades, several crossings, the signed derivative |
| `examples/example_cancellable_swap.py` | a swap with the right to cancel = the full swap + a Bermudan swaption into the opposite swap: same price and Greeks; the exercise boundary's correction vanishes as the rule approaches the optimal one |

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
