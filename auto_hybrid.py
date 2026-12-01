"""
auto_hybrid.py -- the hybrid driver: the method is chosen per family of discontinuities found on the tape.

Families (detect_families, from pilot paths only, no markup of the pricing code):
  coin        a comparison driven by a "coin" -- an input normal that only decides which side the path is on, such as
              the threshold E = -log Phi(-z_E) of an intensity default (coins.py)
  chain       a run of comparisons g_1 <= g_2 <= ... <= g_N on every pilot path: a monotone accumulator against one
              threshold, one comparison per step (default by intensity, variance budget of a timer option)
  multi-root  a comparison that crosses zero several times along its line u -> g(z + u v) (path dependence)
  cascade     a comparison whose crossing makes other comparisons jump (alive flags, collateral)
  dated       everything else: one crossing per line (barriers, coupons, autocalls on dates)

Methods (AutoHybridDriver), for the target derivative:
  target="discrete" -- the derivative of the grid model (event checked at grid points):
      coin -> exact integration over the coin (closed-form root and weight, no root finding)
      multi-root -> delta correction with every crossing of the line (all_roots; partition of unity along the line)
      cascade, dated, chain -> delta correction (cascade_jumps)
  target="continuous" -- the derivative with a continuous event time, for a long chain WITH a declared
      event_time.AccumulatorEvent: the event-time correction of Kovalov & Naumann, second order with the 1-D quadrature
      generator (one term per event instead of one root per step); delta on all other discontinuities. Without a
      declared event, or for a short chain, as "discrete".
The choice and the families are in driver.choice, driver.families. All replays: compiled tape, vectorised, threads.
Mathematics and measurements: docs/hybrid.md.
"""
import io
import contextlib
import numpy as np
from correction_driver_vec2 import CorrectionDriverVec2


def detect_families(drv, n_pilot=64, seed=20261201, min_chain=20, scan=(-6.0, 6.0, 49)):
    """drv: CorrectionDriverVec2 after precompute_directions (coins="auto" to see coins). Returns dict of index lists."""
    K, d = drv.n_ind, drv.d
    Zp = np.random.default_rng(seed).standard_normal((n_pilot, d))
    G = drv.vf.evaluate_forward(Zp)[:, 1:]
    coin = set(drv.coin_skip)
    chains, cur = [], [0] if K else []
    for k in range(1, K):
        mono = np.all(G[:, k] >= G[:, k - 1] - 1e-12 * (1.0 + np.abs(G[:, k - 1])))
        if mono and (k - 1) not in coin and k not in coin:
            cur.append(k)
        else:
            if len(cur) > 1:
                chains.append(cur)
            cur = [k]
    if len(cur) > 1:
        chains.append(cur)
    U = np.linspace(scan[0], scan[1], int(scan[2]))
    multi, cascade = set(), set()
    for i, (v, nrm) in enumerate(drv.directions):
        if nrm <= 1e-15 or i in coin:
            continue
        u0 = Zp @ v
        pts = (Zp[:, None, :] + (U[None, :] - u0[:, None])[:, :, None] * v[None, None, :]).reshape(-1, d)
        V = drv.vf.evaluate_forward(pts)[:, 1:].reshape(n_pilot, len(U), K)
        sc = np.sign(V[:, 1:, i]) != np.sign(V[:, :-1, i])
        if (sc.sum(1) > 1).any():
            multi.add(i)
        dV = np.abs(np.diff(V, axis=1))
        jump = (dV > 50.0 * (np.median(dV, axis=1, keepdims=True) + 1e-300)) & sc[:, :, None]
        jump[:, :, i] = False
        if jump.any():
            cascade.add(i)
    in_chain = {k for ch in chains for k in ch}
    return dict(coin=sorted(coin), chain_long=[c for c in chains if len(c) >= min_chain],
                chain_short=[c for c in chains if len(c) < min_chain], multi_root=sorted(multi),
                cascade=sorted(cascade), dated=sorted(set(range(K)) - coin - in_chain - multi - cascade))


class AutoHybridDriver:
    """Same interface as CorrectionDriverVec2: precompute_directions(theta_values), run(Z) -> dict (total, ...)."""

    def __init__(self, funcs, payoff_res, z_args, theta_args, events=None, target="discrete", defaults=None,
                 num_threads=10, min_chain=20, **kw):
        if target not in ("discrete", "continuous"):
            raise ValueError("target: 'discrete' (grid model) or 'continuous' (event time)")
        self.args = (funcs, payoff_res, z_args, theta_args)
        self.events, self.target, self.defaults = list(events or []), target, list(defaults or [])
        self.num_threads, self.min_chain, self.kw = num_threads, min_chain, kw
        self.driver = self.families = self.choice = None

    def precompute_directions(self, theta_values):
        funcs, payoff_res, z_args, theta_args = self.args
        probe = CorrectionDriverVec2(funcs, payoff_res, z_args, theta_args, num_threads=self.num_threads, coins="auto",
                                     defaults=self.defaults)
        with contextlib.redirect_stdout(io.StringIO()):
            probe.precompute_directions(theta_values)
        fam = self.families = detect_families(probe, min_chain=self.min_chain)
        if self.target == "continuous" and self.events and fam["chain_long"] + fam["coin"]:
            from event_time import EventTimeDriver
            self.driver = EventTimeDriver(funcs, payoff_res, z_args, theta_args, events=self.events,
                                          monitoring="continuous", generator="quadrature1d", indicator_threads=8)
            self.choice = "event-time term, 2nd order (1-D quadrature) + delta"
        else:
            kw = dict(self.kw)
            if fam["multi_root"]:
                kw["all_roots"] = set(fam["multi_root"])
            self.driver = CorrectionDriverVec2(funcs, payoff_res, z_args, theta_args, num_threads=self.num_threads,
                                               coins="auto", defaults=self.defaults, **kw)
            self.choice = ("coin + " if fam["coin"] else "") + ("delta, all crossings on %d switches" % len(fam["multi_root"])
                                                                 if fam["multi_root"] else "delta")
        with contextlib.redirect_stdout(io.StringIO()):
            self.driver.precompute_directions(theta_values)
        self.theta_values = getattr(self.driver, "theta_values", theta_values)

    def run(self, Z):
        return self.driver.run(Z)
