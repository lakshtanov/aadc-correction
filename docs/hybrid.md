# The hybrid: δ-correction + the event time of Kovalov & Naumann

One estimator that combines two techniques, each where it is exact and cheap:

- **event time** (Kovalov & Naumann) for an event "an accumulator $`A_t=\int_0^ta_s\,ds`$ crosses a threshold" over many
  steps — a default by intensity, the variance budget of a timer option. The pathwise derivative misses the motion of
  the event time $`\tau`$; on the grid, with $`A`$ linear inside the step,

  ```math
  \partial_\theta\tau=-\frac{\partial_\theta A_{k-1}+(\tau-t_{k-1})\,\partial_\theta a_{k-1}}{a_{k-1}},
  ```

  and the value paid at the event changes by $`\partial_\theta\tau`$ times the generator of the payment: one term per
  event instead of one root per step;
- **δ-correction** for every other discontinuity (dated barriers, coupons, autocalls): the boundary term of
  [the correction](correction_details.md) on each switch.

Generators of the payment (`event_time.EventTimeDriver(generator=...)`):
- 1st order, `"drift"` — the surrogate of Kovalov & Naumann (drift only);
- 2nd order with the Itô term: `"stein"` (Stein's identity), `"quadrature"` (Gauss–Hermite over the step normals),
  `"quadrature1d"` (a 1-D quadrature along the mean gradient of the payment; exact when the payment depends on the step
  normals through one direction).

**Target.** The event-time term is the derivative with a **continuous** event time; the δ-correction is the derivative
of the **grid** model (the event checked at grid points). On a discrete schedule the two differ by $`\approx c/\sqrt N`$
(measured on the timer: ∂V/∂v0 differs by 3% (ξ = 0.3) and 12% (ξ = 0.5) at 52 steps, by 1.3% and 0.7% at 208 steps — at ξ = 0.5 not like $`c/\sqrt N`$, and its event-time reference has a Hill index below 2): the target is a modelling decision ([methodology](methodology.md#two-targets)).

**Tails.** The term carries $`1/a`$; for a CIR-type rate the tail index is $`1+\nu`$, $`\nu=2\kappa\theta/\xi^2`$: infinite
variance for $`\nu<1`$. The driver reports the Hill index of the term on pilot paths.

Implementation: `event_time.py` (`EventTimeDriver`, `AccumulatorEvent`; the δ part is `CorrectionDriverVec2`).

## Where it wins (measured)

Time per estimate to reach an RMSE of 1% / 0.5% on all Greeks (full tables: [accuracy_tables.md](accuracy_tables.md)):

| benchmark | hybrid (best variant) | δ-correction | other methods |
|---|---|---|---|
| B4 credit autocallable (default by intensity) | 37 s (2nd order, quadrature, Sobol) / not reached at 0.5% | **20 s / 1 min** | smoothing not reached; bump 2 min |
| B5 range accrual with a default | 52 s (2nd order, MC) / 57 s (1st order, Sobol) | 33 s / 55 s | bump **4.6 s** at 1%, **18 s** at 0.5% |
| timer option, ξ = 0.3, 52 steps, continuous target, ∂V/∂v0 | ≈10 s (MC) / **≈2.8 s** (Sobol) | grid target: ≈189 s (MC) | — |

- Where the default is an exponential threshold (B4, B5) the exact integration over the coin of the δ-correction is
  cheaper than the event-time term (Sobol times include the one-off pilot of the rotation for both: B5 50 s).
- With a fixed threshold and many steps (timer) one event term replaces one root per step: the hybrid is the method.
- The first-order (drift) term is biased when the payment at the event is curved in the step's noise (B4 ∂V/∂λ0:
  −1.37%); the second order removes it.

Comparison with Naumann's GVA and the mathematics of all variants: [comparison_kovalov_naumann.md](comparison_kovalov_naumann.md).
