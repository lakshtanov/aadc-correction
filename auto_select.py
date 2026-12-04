"""
auto_select.py -- automatic method selection: for each family of discontinuities found on the tape, the method that is
exact for it and cheapest -- the δ-correction, the hybrid (δ + the event time of Kovalov-Naumann), smoothing or a bump.
(Formerly auto_hybrid.AutoHybridDriver; "hybrid" now names only the method δ + event time.)

Families (detect_families, from pilot paths only, no markup of the pricing code):
  coin        a comparison driven by a "coin" -- an input normal that only decides which side the path is on, such as
              the threshold E = -log Phi(-z_E) of an intensity default (coins.py)
  chain       a run of comparisons g_1 <= g_2 <= ... <= g_N on every pilot path: a monotone accumulator against one
              threshold, one comparison per step (default by intensity, variance budget of a timer option)
  multi-root  a comparison that crosses zero several times along its line u -> g(z + u v) (path dependence)
  cascade     a comparison whose crossing makes other comparisons jump (alive flags, collateral)
  dated       everything else: one crossing per line (barriers, coupons, autocalls on dates)

Methods (AutoSelectDriver), for the target derivative:
  target="discrete" -- the derivative of the grid model (event checked at grid points):
      coin -> exact integration over the coin (closed-form root and weight, no root finding)
      multi-root -> delta correction with every crossing of the line (all_roots; partition of unity along the line)
      cascade, dated, chain -> delta correction (cascade_jumps)
  target="continuous" -- the derivative with a continuous event time, for a long chain WITH a declared
      event_time.AccumulatorEvent: the event-time correction of Kovalov & Naumann, second order with the 1-D quadrature
      generator (one term per event instead of one root per step); delta on all other discontinuities. Without a
      declared event, or for a short chain, as "discrete".
Many small coupled discontinuities (several crossings per line on many switches: the correction needs many roots per
path, its cost per path explodes) -> calibrated smoothing, if the product supplies smooth_tape(eps) (the same pricing
recorded with every comparison replaced by a logistic of width eps): pathwise AAD, all Greeks in one pass; eps
calibrated on n_calib common paths: the largest eps of the grid with |S(eps) - S(eps_min)| + 2 s.e. below half the
target accuracy (the bias of eps_min is the smallest of the grid; differences on common paths have a small error;
the calibration cost is part of the setup). The corrected estimator is not used for the calibration: on such products
its noise per path is as large as the bias to detect. If no eps
reaches the target (bias) or there is no smooth tape, and there are at most bump_max (4) Greeks: central bump with
common random numbers (2 forward passes per Greek). Otherwise the delta correction with all crossings.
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


class AutoSelectDriver:
    """Same interface as CorrectionDriverVec2: precompute_directions(theta_values), run(Z) -> dict (total, ...)."""

    def __init__(self, funcs, payoff_res, z_args, theta_args, events=None, target="discrete", defaults=None,
                 num_threads=10, min_chain=20, smooth_tape=None, eps_grid=(0.03, 0.1, 0.3, 1.0, 3.0), target_rel=0.01,
                 n_calib=1 << 16, max_roots=20.0, bump_max=4, bump_h=None, h_grid=(0.003, 0.01, 0.03, 0.1), tail_min=2.3,
                 n_tail=4096, **kw):
        if target not in ("discrete", "continuous"):
            raise ValueError("target: 'discrete' (grid model) or 'continuous' (event time)")
        self.args = (funcs, payoff_res, z_args, theta_args)
        self.events, self.target, self.defaults = list(events or []), target, list(defaults or [])
        self.num_threads, self.min_chain, self.kw = num_threads, min_chain, kw
        self.smooth_tape, self.eps_grid, self.target_rel, self.n_calib = smooth_tape, tuple(eps_grid), target_rel, n_calib
        self.max_roots, self.bump_max, self.bump_h = max_roots, bump_max, bump_h
        self.tail_min, self.n_tail = tail_min, n_tail
        self.h_grid = tuple(h_grid); self.bump_steps = {}
        self.mode = None
        self.driver = self.families = self.choice = None

    def precompute_directions(self, theta_values):
        funcs, payoff_res, z_args, theta_args = self.args
        from aadc_extensions import compile_tape
        compile_tape(funcs)                                         # compiled kernels for every replay (bump included)
        probe = CorrectionDriverVec2(funcs, payoff_res, z_args, theta_args, num_threads=self.num_threads, coins="auto",
                                     defaults=self.defaults)
        with contextlib.redirect_stdout(io.StringIO()):
            probe.precompute_directions(theta_values)
        fam = self.families = detect_families(probe, min_chain=self.min_chain)
        if self.target == "continuous" and self.events and fam["chain_long"] + fam["coin"]:
            from event_time import EventTimeDriver
            import warnings
            drv = EventTimeDriver(funcs, payoff_res, z_args, theta_args, events=self.events,
                                  monitoring="continuous", generator="quadrature1d", indicator_threads=8)
            with contextlib.redirect_stdout(io.StringIO()), warnings.catch_warnings():
                warnings.simplefilter("ignore")
                drv.precompute_directions(theta_values)
                ti = drv.run(np.random.default_rng(31).standard_normal((self.n_tail, len(z_args)))).get("event_tail_index", {})
            self.tail_index = ti
            if all(v >= self.tail_min for v in ti.values()):
                self.driver = drv
                self.choice = "hybrid: event-time term (Kovalov-Naumann), 2nd order (1-D quadrature) + delta"
                self.theta_values = getattr(drv, "theta_values", theta_values)
                return
            self.choice_note = (f"event-time tails (Hill index {ti}) below {self.tail_min}: delta instead -- the derivative"
                                f" of the grid model, not of the continuous event time")
        if fam["multi_root"] and len(fam["multi_root"]) * self._roots_per_line(probe, fam) > self.max_roots:
            if self.smooth_tape is not None and self._calibrate_smoothing(theta_values, probe, fam) is not None:
                self.theta_values = theta_values
                return
            if len(theta_args) <= self.bump_max:
                self.mode = "bump"
                self.choice = ("central bump with common random numbers (%d Greeks)" % len(theta_args) +
                               ("; smoothing cannot reach %g%% (bias)" % (100 * self.target_rel) if self.smooth_tape else ""))
                self.theta_values = theta_values
                return
        if self.driver is None:                                     # the delta correction
            kw = dict(self.kw)
            if fam["multi_root"]:
                kw["all_roots"] = set(fam["multi_root"])
            self.driver = CorrectionDriverVec2(funcs, payoff_res, z_args, theta_args, num_threads=self.num_threads,
                                               coins="auto", defaults=self.defaults, **kw)
            self.choice = ("coin + " if fam["coin"] else "") + ("delta, all crossings on %d switches" % len(fam["multi_root"])
                                                                 if fam["multi_root"] else "delta")
            if getattr(self, "choice_note", None):
                self.choice += " (" + self.choice_note + ")"
        with contextlib.redirect_stdout(io.StringIO()):
            self.driver.precompute_directions(theta_values)
        self.theta_values = getattr(self.driver, "theta_values", theta_values)

    def _roots_per_line(self, probe, fam, n=16, seed=7):
        """mean number of crossings per line of the multi-root switches on a few pilot paths"""
        d = probe.d; Zp = np.random.default_rng(seed).standard_normal((n, d)); U = np.linspace(-6.0, 6.0, 49); tot = 0.0
        for i in fam["multi_root"][:8]:
            v = probe.directions[i][0]; u0 = Zp @ v
            pts = (Zp[:, None, :] + (U[None, :] - u0[:, None])[:, :, None] * v[None, None, :]).reshape(-1, d)
            g = probe.vf.evaluate_forward(pts)[:, 1 + i].reshape(n, len(U))
            tot += (np.sign(g[:, 1:]) != np.sign(g[:, :-1])).sum(1).mean()
        return tot / max(1, min(8, len(fam["multi_root"])))

    def _calibrate_smoothing(self, theta_values, probe, fam, batches=8, n_fit=3):
        """eps of the grid with the fewest paths to the target RMSE, or None if no eps reaches it. On n_calib common
        paths: S(eps) and its error (batches) for every eps; S(eps) = G + c eps fitted by weighted least squares on the
        n_fit smallest eps (weights 1/s.e.^2: a very sharp logistic is noisy and gets little weight); bias b = c eps;
        variance per path v(eps); N(eps) = v / (target^2 - b^2) for the worst Greek, target = target_rel |G|; eps with
        |b| + 2 s.e.(b) >= target are excluded."""
        import aadc, time
        from aadc_extensions import compile_tape
        funcs, payoff_res, z_args, theta_args = self.args
        t0 = time.perf_counter()
        Zc = np.random.default_rng(20261202).standard_normal((self.n_calib, len(z_args)))
        grid = sorted(self.eps_grid); tapes, mean, se, var = {}, {}, {}, {}
        for eps in grid:
            t = tapes[eps] = self.smooth_tape(eps); compile_tape(t["fn"])
            inp = {a: np.ascontiguousarray(Zc[:, j]) for j, a in enumerate(t["za"])}; inp.update(t["thv"])
            t1 = time.perf_counter()
            _, dd, _ = aadc.evaluate(funcs=t["fn"], request={t["rP"]: list(t["th"])}, inputs=inp, workers=self.num_threads)
            tpp = (time.perf_counter() - t1) / self.n_calib                             # time per path
            P = np.array([np.asarray(dd[t["rP"]][a]) for a in t["th"]])                 # (n_theta, n_calib)
            mean[eps] = P.mean(1); var[eps] = P.var(1, ddof=1); tpath = tpp
            se[eps] = P.reshape(len(theta_args), batches, -1).mean(2).std(1, ddof=1) / np.sqrt(batches)
        fit = grid[:n_fit]; E = np.array(fit); self.calibration = []
        G = np.zeros(len(theta_args)); c = np.zeros(len(theta_args)); c_se = np.zeros(len(theta_args))
        for k in range(len(theta_args)):
            w = 1.0 / np.maximum(np.array([se[e][k] for e in fit]) ** 2, 1e-300); y = np.array([mean[e][k] for e in fit])
            A = np.column_stack([np.ones_like(E), E]); W = np.diag(w)
            cov = np.linalg.inv(A.T @ W @ A); beta = cov @ A.T @ W @ y
            G[k], c[k], c_se[k] = beta[0], beta[1], np.sqrt(cov[1, 1])
        tgt = self.target_rel * np.abs(G); best, best_n = None, np.inf
        for eps in grid:
            b = c * eps; b_se = c_se * eps
            ok = bool(np.all(np.abs(b) + 2.0 * b_se < tgt))
            n_need = float(np.max(var[eps] / np.maximum(tgt ** 2 - b ** 2, 1e-300))) if ok else np.inf
            self.calibration.append(dict(eps=eps, rel_bias=(b / np.abs(G)).tolist(), rel_bias_se=(b_se / np.abs(G)).tolist(),
                                         n_to_target=n_need))
            if n_need < best_n:
                best, best_n = eps, n_need
        # the CRN bump on the same paths (few Greeks), the step chosen per Greek: h = r |theta| for r in h_grid;
        # bias(h) ~ (g(2h) - g(h)) / 3 (central difference, O(h^2)); per-path variance of g(h); fewest paths to target
        t_smooth = best_n * tpath if best is not None else np.inf; t_bump = np.inf; self.bump_steps = {}
        if len(theta_args) <= self.bump_max:
            base = {a: np.ascontiguousarray(Zc[:, j]) for j, a in enumerate(z_args)}
            def fwd(a, val):
                inp = dict(base); inp.update(theta_values); inp[a] = val
                return np.asarray(aadc.evaluate(funcs=funcs, request={payoff_res: []}, inputs=inp, workers=self.num_threads)[0][payoff_res])
            n_bump = 0.0; t1 = time.perf_counter(); n_fwd = 0
            for k, a in enumerate(theta_args):
                th0 = theta_values[a]; scale = abs(th0) if th0 != 0.0 else 1e-2; best_h, best_nh = None, np.inf
                for rr in self.h_grid:
                    h = rr * scale
                    up1, dn1, up2, dn2 = fwd(a, th0 + h), fwd(a, th0 - h), fwd(a, th0 + 2 * h), fwd(a, th0 - 2 * h); n_fwd += 4
                    g1 = (up1 - dn1) / (2 * h); g2 = (up2 - dn2) / (4 * h)
                    d = (g2 - g1) / 3.0; bias = d.mean(); bse = d.reshape(batches, -1).mean(1).std(ddof=1) / np.sqrt(batches)
                    t_k = self.target_rel * abs(g1.mean())
                    nh = g1.var(ddof=1) / max(t_k ** 2 - bias ** 2, 1e-300) if abs(bias) + 2 * bse < t_k else np.inf
                    if nh < best_nh:
                        best_h, best_nh = h, nh
                self.bump_steps[a] = best_h; n_bump = max(n_bump, best_nh)
            tb = (time.perf_counter() - t1) / self.n_calib / n_fwd * 2 * len(theta_args)   # 2 passes per Greek per path
            t_bump = n_bump * tb
            self.calibration.append(dict(method="bump", steps={str(i): h for i, h in enumerate(self.bump_steps.values())},
                                         n_to_target=n_bump, time_to_target=t_bump))
        self.calibration.append(dict(method="smoothing", eps=best, n_to_target=best_n, time_to_target=t_smooth))
        self.calibration_time = time.perf_counter() - t0
        if not np.isfinite(min(t_smooth, t_bump)):
            return None
        if t_bump < t_smooth:
            self.mode = "bump"
            self.choice = (f"central bump with common random numbers ({len(theta_args)} Greeks): ~{t_bump:.3g}s to "
                           f"{100 * self.target_rel:g}% against ~{t_smooth:.3g}s for the best smoothing")
            return "bump"
        self.mode, self.smooth, self.eps = "smoothing", tapes[best], best
        self.choice = (f"calibrated smoothing, eps={best:g}: ~{t_smooth:.3g}s to {100 * self.target_rel:g}% "
                       f"(bump ~{t_bump:.3g}s; {self.n_calib} calibration paths)")
        return best

    def run(self, Z):
        if self.mode == "smoothing":
            import aadc
            t = self.smooth
            inp = {a: np.ascontiguousarray(Z[:, j]) for j, a in enumerate(t["za"])}; inp.update(t["thv"])
            _, dd, _ = aadc.evaluate(funcs=t["fn"], request={t["rP"]: list(t["th"])}, inputs=inp, workers=self.num_threads)
            g = np.array([np.mean(dd[t["rP"]][a]) for a in t["th"]])
            return dict(total=g, pathwise=g, correction=np.zeros_like(g))
        if self.mode == "bump":
            import aadc
            funcs, payoff_res, z_args, theta_args = self.args
            base = {a: np.ascontiguousarray(Z[:, j]) for j, a in enumerate(z_args)}; out = []
            for a in theta_args:
                h = (self.bump_h or {}).get(a) or self.bump_steps.get(a) or 1e-2 * max(abs(self.theta_values[a]), 1e-2)
                v = []
                for sg in (1, -1):
                    inp = dict(base); inp.update(self.theta_values); inp[a] = self.theta_values[a] + sg * h
                    v.append(np.asarray(aadc.evaluate(funcs=funcs, request={payoff_res: []}, inputs=inp, workers=self.num_threads)[0][payoff_res]).mean())
                out.append((v[0] - v[1]) / (2 * h))
            g = np.array(out)
            return dict(total=g, pathwise=g, correction=np.zeros_like(g))
        return self.driver.run(Z)
