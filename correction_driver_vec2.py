"""
correction_driver_vec2.py — Fully vectorized correction using selective evaluate.

Single VectorFunctionSelectiveAD replaces all per-indicator VFs.
evaluate() returns jac_z AND jac_theta — no scalar loops needed (step 1 only).
evaluate_selective_theta() for Newton (1 reverse pass per indicator, also
gives dg/dθ at the root — no full reverse after Newton).
evaluate_forward() for jump (0 reverse passes).
"""
import math
import time
import numpy as np
from concurrent.futures import ThreadPoolExecutor
import aadc
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from aadc_extensions import VectorFunctionSelectiveAD


STEP_CLIP = 8.0       # max Newton step along v (rtsafe): stops a near-zero slope throwing the point far; 3 cost +3% work
U_FAR = 40.0          # |u| beyond which phi(u) == 0 in double precision (phi(38.6) ~ 1e-324)


class _Line:
    """points z_p + shift * v (p in rows of the paths) of one indicator's line, built lazily: executed alone it gives
    exactly the columns of the previous code; merged with other requests it is gathered into one input matrix"""
    __slots__ = ("z_cols", "paths", "shift", "v", "nz", "d")

    def __init__(self, z_cols, paths, shift, v, nz):
        self.z_cols, self.paths, self.shift, self.v, self.nz, self.d = z_cols, paths, shift, v, nz, len(v)

    def __len__(self):
        return self.z_cols.shape[0] if self.paths is None else len(self.paths)

    def cols(self):
        z, v, nz, sh = self.z_cols, self.v, self.nz, self.shift
        if self.paths is None:
            return [z[:, j] + sh * v[j] if nz[j] else z[:, j] for j in range(self.d)]
        r = self.paths
        return [z[r, j] + sh * v[j] if nz[j] else z[r, j] for j in range(self.d)]


def phi_normal_vec(x):
    return np.exp(-0.5 * x * x) / math.sqrt(2.0 * math.pi)


class CorrectionDriverVec2:

    def __init__(self, funcs, payoff_res, z_args, theta_args,
                 indicator_res=None, indicator_types=None,
                 skip_sigma=None, jump_eps=1e-7, cascade_jumps=True, pilot_directions=True, all_roots=None,
                 root_scan=(-6.0, 6.0, 97), root_refine=(16, 8), max_newton=50, num_threads=4, indicator_threads=3,
                 vector_kind="best", indicator_workers=None, root_tol_u=1e-10, jump_tries=6, root_solver="rtsafe", linear_roots=True,
                 coins="auto", defaults=None, batch_indicators="auto", batch_rows=1 << 15, step_threads=None, merge_below=4096, small_rows=4096):
        """
        Args:
            funcs: aadc.Functions with recorded tape.
            payoff_res: Result handle for the payoff output.
            z_args: list of Argument handles for stochastic inputs (normals).
            theta_args: list of Argument handles for model parameters.
            indicator_res: list of Result handles for g. If None, auto-discovered
                from funcs.cmp_switches() (requires register_switches at recording).
            indicator_types: list of 'jump' or 'kink'. If None, auto-discovered.
            indicator_threads: indicators processed concurrently (Python threads; AADC releases the GIL).
            batch_indicators: "auto" (default: on with >= 500 indicators and <= 1024 paths), True, False. On: the jobs of all indicators
                advance in lock step and their small forward requests are merged into large AADC calls (one call
                instead of hundreds; sign flips of all indicators as a bit mask) -- for tapes with many indicators and
                few paths per call, where the per-call cost of AADC dominates. Results are bitwise identical either way.
            indicator_workers: AADC workers of each concurrent indicator job; None: num_threads (measured faster
                than splitting num_threads among the jobs). Results do not depend on it.
                Each aadc.evaluate call with num_threads > 1 costs ~2 ms of thread start-up, and the
                driver makes several calls per indicator; overlapping the calls of different indicators
                hides that cost. Results do not depend on it (contributions are summed in indicator order).
            vector_kind: AADC vector workspace: "best" (the tape is compiled -- aadc_extensions.compile_tape --
                and replayed on the workspace of its kernels; 5x faster than the interpreter), None (engine default),
                or "scalar" / "avx2" / "avx512". Results are bitwise identical across kinds.
            skip_sigma: optional screening — skip a (path, indicator) pair when the LINEARISED distance |g| / |dg/du|
                exceeds skip_sigma. Off by default (None): where g is flat at the path point the linearised
                distance is far too large and pairs with a nearby root and a non-negligible weight phi(u*) were
                dropped (timer option, xi = 0.5: -5% of dV/dv0).
            max_newton: Newton iterations per pair (only pairs not yet converged iterate, so a high cap is cheap).
                Every step is clipped to +-STEP_CLIP; a pair whose iterate leaves |u| <= 40 is dropped (phi = 0 there exactly),
                counted in result['newton_far']; result['newton_unconverged'] counts the others that did not converge.
                8 was too few where g is convex and flattens towards the root (default threshold E = -log Phi(-z) of
                a Cox model: 11% of the pairs did not converge, dV/dlambda0 lost 6%).
            root_solver: "rtsafe" (default): Newton while it converges, the Illinois method on the bracket once a
                Newton step leaves it or makes no progress twice in a row (|g| not below 0.9 x its best while the
                step reverses or |g| grows) (plain Newton cycles on piecewise-smooth g such
                as min(S_i) / S0 - B of a worst-of, and was dropping pairs whose root exists); "newton": the
                previous plain Newton (results as before).
            root_tol_u: Newton stops when the root is located to |g / dg_du| < root_tol_u along v_i
                (|g| < 1e-8 alone is not enough where g is flat along v_i); on the last allowed step |g| < 1e-8
                is accepted.
            linear_roots: (rtsafe only) an indicator whose gradient is parallel to its direction v_i on all pilot
                paths is a function of u = v_i . z alone (g = h(v_i . z): a barrier on a GBM, a corridor on an
                LGM / Hull-White rate); its boundary is u = U*_i for every path. U*_i is found once (bisection on
                the line u v_i) and used as the starting point of the solver, which then converges in one step.
                The solver still checks the root, so a wrong detection only costs iterations, never accuracy.
            coins: "auto" (default): comparisons driven by a coin -- an input normal that only decides which side of
                its comparisons the path is on, such as the threshold E = -log Phi(-z_E) of an intensity default --
                are integrated over the coin exactly (root and weight in closed form, no Newton; see coins.py);
                "off": the delta correction with the default directions on every comparison.
            defaults: optional CoxDefault markups (coins.py) of the product: fast path of the coin term.
            jump_eps, jump_tries: the jump is P(z* + eps v) - P(z* - eps v). It is accepted only if, between the two
                points, indicator i changes sign and no other indicator does; otherwise eps is reduced (another
                indicator crossed: two boundaries closer than eps) or increased (indicator i not bracketed), at
                most jump_tries times; eps never goes below 4x the root error. Pairs left unresolved are
                counted in result['jump_unresolved'] and contribute nothing. Pairs whose eps had to be reduced at
                least once (another indicator flips within eps of the root) are counted in
                result['jump_eps_reduced'], pairs whose eps was increased in result['jump_eps_increased']; a counted
                pair may still end unresolved or fake (e.g. eps changed on the last try); the counters do not change the
                estimator.
            cascade_jumps: True (default): crossing a boundary may make other switch functions JUMP (path-dependent
                state, e.g. collateral after a margin call changes the later margin-call comparisons): their sign
                change at the same point is part of the payoff jump, not a second boundary. Accepted when g_i crosses
                zero continuously and every other flip persists, with a non-shrinking change, as eps is reduced
                (result['jump_cascade']). A "root" where g_i itself jumps through zero is the boundary of another
                indicator (its jump is counted there): no contribution, result['fake_root']. On products without
                such dependence nothing changes.
            pilot_directions: True (default): an indicator whose gradient vanishes at z = 0 (e.g. g = max(x, 0) - c,
                flat where x < 0) gets the direction of the mean unit gradient on 64 pilot paths where it is
                non-zero, instead of being skipped.
            all_roots: None (default): one root per (path, indicator), the solver below -- exact when g is monotone
                along the direction (every benchmark of this repository). "auto": indicators with more than one sign
                change along the line on the pilot paths use the all-roots mode; True: every indicator; or a set of
                indicator indices. All-roots mode (Theorem 1 with a partition of unity along the line, one root per
                piece): g on root_scan = (u_min, u_max, points) along the line of each path, every sign change refined
                by bisection, the jump at each root with the bracket below (cascades accepted, fake roots -- a jump of
                g through zero -- rejected), the contributions of all roots summed. Roots outside [u_min, u_max]
                (phi < 1e-8 at |u| = 6) are not seen (result['roots_found']).
            root_refine: adaptive scan of the all-roots mode: a cell of the grid is subdivided (factors per level, e.g.
                (16, 8)) where g at its ends is within 2 typical steps of zero (max |Delta g| over the cell and its
                neighbours) -- where two crossings or a jump through zero can hide inside the cell; cells far from
                zero are not refined. A uniform grid of 97 points missed ~8% of the roots on the collateralised CVA.
        """
        self.funcs = funcs
        self.payoff_res = payoff_res
        self.z_args = z_args
        self.theta_args = theta_args
        self.skip_sigma = skip_sigma
        self.jump_eps = jump_eps
        self.cascade_jumps = cascade_jumps
        self.pilot_directions = pilot_directions
        self.all_roots = all_roots
        self.root_scan = root_scan
        self.root_refine = tuple(root_refine)
        self.multi_root = set()
        self.max_newton = max_newton
        self.root_tol_u = root_tol_u
        if root_solver not in ("rtsafe", "newton"):
            raise ValueError("root_solver: 'rtsafe' or 'newton'")
        self.root_solver = root_solver
        self.linear_roots = bool(linear_roots) and root_solver == "rtsafe"
        self.u_star = None
        self.jump_tries = jump_tries
        if coins not in ("auto", "off"):
            raise ValueError("coins: 'auto' or 'off'")
        self.coins_mode, self.defaults = coins, list(defaults or [])
        self.coins, self.coin_skip = None, set()
        self.num_threads = num_threads
        self.indicator_workers = indicator_workers
        self.indicator_threads = max(1, int(indicator_threads))
        self.batch_indicators, self.batch_rows = batch_indicators, int(batch_rows)
        self.merge_below, self.small_rows = int(merge_below), int(small_rows)
        self.step_threads = int(step_threads) if step_threads else num_threads

        # Auto-discover indicators from switch registry
        if indicator_res is None:
            switches = funcs.cmp_switches()
            indicator_res = [sw.g for sw in switches]
            indicator_types = [sw.origin for sw in switches]

        self.indicator_res = indicator_res
        self.indicator_types = indicator_types or ['jump'] * len(indicator_res)

        self.d = len(z_args)
        self.n_ind = len(indicator_res)
        self.n_theta = len(theta_args)

        # ONE VF for everything: all outputs, selective reverse
        all_res = [payoff_res] + list(indicator_res)
        self.vf = VectorFunctionSelectiveAD(
            funcs, z_args, all_res,
            param_args=theta_args, num_threads=num_threads, vector_kind=vector_kind
        )

        self.directions = None

    def precompute_directions(self, theta_values):
        self.theta_values = theta_values
        self.theta_list = [theta_values[a] for a in self.theta_args]
        self.vf.set_params(self.theta_list)
        # Other inputs the caller gave values for (e.g. a spot that is not differentiated):
        # they must reach evaluate too, aadc.evaluate reads garbage for a missing input.
        theta_set = set(self.theta_args)
        self.vf.set_fixed_inputs({a: v for a, v in theta_values.items() if a not in theta_set})

        ws = self.funcs.create_workspace("scalar")        # 1 lane: after compile_tape() the default is vector
        for j in range(self.d):
            ws.set_val(self.z_args[j], 0.0)
        for arg, val in theta_values.items():
            ws.set_val(arg, val)
        ws.forward()

        self.directions = []
        for i in range(self.n_ind):
            ws.reset_diff()
            ws.set_diff(self.indicator_res[i], 1.0)
            ws.reverse()
            v = np.zeros(self.d)
            for j in range(self.d):
                v[j] = ws.diff(self.z_args[j])
            norm = np.linalg.norm(v)
            if norm > 1e-15:
                v /= norm
            self.directions.append((v, norm))
        # AADC workers of each concurrent indicator job (default num_threads: splitting num_threads among the jobs
        # was measured slower)
        import copy
        self.vf_ind = copy.copy(self.vf)
        if self.indicator_workers is not None:
            self.vf_ind._num_threads = int(self.indicator_workers)
        self._vf_cache = {}                                                    # vf per AADC thread count (batched driver)
        self.coins, self.coin_skip = None, set()
        if self.coins_mode == "auto":
            from coins import Coins
            self.coins = Coins(self, self.defaults)
            self.coin_skip = self.coins.setup()
            self.coins.force_generic_directions()
        if self.pilot_directions or self.all_roots == "auto":
            self._pilot_directions_and_roots()
        if self.all_roots is True:
            self.multi_root = set(i for i in range(self.n_ind) if i not in self.coin_skip)
        elif isinstance(self.all_roots, (set, list, tuple)):
            self.multi_root = set(self.all_roots)
        if self.linear_roots:
            self._find_linear_roots()

    def _find_linear_roots(self, n_pilot=64, seed=20261124):
        """U*_i for the indicators that are functions of v_i . z alone (see linear_roots); nan for the others."""
        self.u_star = np.full(self.n_ind, np.nan)
        cand = [i for i, (v, nrm) in enumerate(self.directions) if nrm > 1e-15]
        if not cand:
            return
        Zp = np.random.default_rng(seed).standard_normal((n_pilot, self.d))
        _, J, _, _ = self.vf.evaluate(Zp)                         # (n_pilot, 1 + n_ind, d)
        lin = []
        for i in cand:
            v = self.directions[i][0]
            G = J[:, 1 + i, :]; gn = np.linalg.norm(G, axis=1)
            if np.all(gn > 1e-300) and np.all(G @ v >= gn * (1.0 - 1e-12)):   # parallel to v, same sign: monotone in u
                lin.append(i)
        if not lin:
            return
        # bisection on the lines u v_i, all linear indicators in one forward pass per iteration
        V = np.stack([self.directions[i][0] for i in lin])        # (n_lin, d)
        grid = np.linspace(-40.0, 40.0, 161)
        gv = np.stack([self.vf.evaluate_forward(u * V)[np.arange(len(lin)), [1 + i for i in lin]] for u in grid], 1)
        lo = np.full(len(lin), np.nan); hi = np.full(len(lin), np.nan)
        for r in range(len(lin)):
            ch = np.where(np.sign(gv[r, :-1]) != np.sign(gv[r, 1:]))[0]
            if len(ch) == 1:                                       # monotone along v: one sign change at most
                lo[r], hi[r] = grid[ch[0]], grid[ch[0] + 1]
        ok = np.isfinite(lo)
        if not ok.any():
            return
        idx = np.where(ok)[0]; rows = np.array([1 + lin[r] for r in idx])
        a, b = lo[idx].copy(), hi[idx].copy()
        ga = self.vf.evaluate_forward(a[:, None] * V[idx])[np.arange(len(idx)), rows]
        for _ in range(60):
            m = 0.5 * (a + b)
            gm = self.vf.evaluate_forward(m[:, None] * V[idx])[np.arange(len(idx)), rows]
            left = np.sign(gm) == np.sign(ga)
            a = np.where(left, m, a); ga = np.where(left, gm, ga); b = np.where(left, b, m)
        for r, u in zip(idx, 0.5 * (a + b)):
            self.u_star[lin[r]] = u

    def run(self, z_all):
        M = z_all.shape[0]
        t_start = time.time()

        # ── Step 1: one forward + reverse over the paths, in batches. Per indicator only its directional
        # derivative v_i . grad_z g_i is kept (that is all the solver needs at the path point); the payoff gets
        # its theta-derivatives (pathwise Greeks). Memory O(paths x indicators), not O(paths x indicators x d).
        n_out = 1 + self.n_ind
        vals_all = np.zeros((M, n_out))
        vdg_all = np.zeros((M, self.n_ind))
        pw_sum = np.zeros(self.n_theta)
        main = [i for i in range(self.n_ind) if i not in self.coin_skip and self.directions[i][1] > 1e-15]
        nz = {i: np.nonzero(self.directions[i][0])[0] for i in main}
        need = sorted({j for i in main for j in nz[i]})
        zargs_needed = [self.z_args[j] for j in need]
        BATCH = int(max(256, min(5000, 2.0e8 / max(1, (1 + len(main)) * max(1, len(need))))))
        req = {self.payoff_res: list(self.theta_args)}
        req.update({self.indicator_res[i]: [] for i in range(self.n_ind) if i not in self.coin_skip})   # values
        req.update({self.indicator_res[i]: [self.z_args[j] for j in nz[i]] for i in main})              # + reverse
        fixed = {a: float(v) for a, v in self.theta_values.items()}
        for start in range(0, M, BATCH):
            end = min(start + BATCH, M)
            inp = {a: np.ascontiguousarray(z_all[start:end, j]) for j, a in enumerate(self.z_args)}
            inp.update(fixed)
            vals, ders, _ = self.vf._evaluate(self.funcs, req, inp, self.num_threads)
            vals_all[start:end, 0] = vals[self.payoff_res]
            for i in range(self.n_ind):
                if i not in self.coin_skip:
                    vals_all[start:end, 1 + i] = vals[self.indicator_res[i]]
            for i in main:
                v_i = self.directions[i][0]; d_i = ders[self.indicator_res[i]]
                acc = np.zeros(end - start)
                for j in nz[i]:
                    acc += np.asarray(d_i[self.z_args[j]]) * v_i[j]
                vdg_all[start:end, i] = acc
            for q, a in enumerate(self.theta_args):
                pw_sum[q] += float(np.sum(np.asarray(ders[self.payoff_res][a])))
        t1 = time.time()
        print(f"  Step 1 (batch fwd + directional derivatives): {t1-t_start:.1f}s")

        prices = vals_all[:, 0]
        g_all = vals_all[:, 1:]
        price = prices.mean()
        pathwise = pw_sum / M
        t2 = time.time()
        print(f"  Step 1b (pathwise): {t2-t1:.3f}s")

        # ── Step 2: Per-indicator correction ──────────────────────────
        sum_correction = np.zeros(self.n_theta)
        total_active = 0
        jump_unresolved = 0
        newton_unconverged = 0
        newton_far = 0
        jump_cascade = 0
        fake_root = 0
        roots_found = 0
        jump_eps_reduced = 0
        jump_eps_increased = 0

        z_cols = np.asfortranarray(z_all)             # once: columns of the paths for the Newton/jump points
        gens = {i: self._indicator_correction(i, z_all, z_cols, g_all, vdg_all) for i in range(self.n_ind)}
        # "auto": many indicators and few paths per call (measured: B5, 756 indicators, 2.2x faster at 512 paths, 1.4x at
        # 1024, slower from 2048; B6, 240 indicators: faster only below 256 paths)
        batched = (self.n_ind >= 500 and M <= 1024) if self.batch_indicators == "auto" else bool(self.batch_indicators)
        if batched:
            res = self._drive_batched(gens)
        else:                                          # one indicator at a time per thread, its calls one by one
            run1 = lambda i: self._drive_one(gens[i])
            if self.indicator_threads > 1 and self.n_ind > 1:
                with ThreadPoolExecutor(self.indicator_threads) as ex:
                    res = dict(zip(range(self.n_ind), ex.map(run1, range(self.n_ind))))
            else:
                res = {i: run1(i) for i in range(self.n_ind)}
        parts = [res[i] for i in range(self.n_ind)]
        for i, part in enumerate(parts):              # indicator order: same sums as the sequential loop
            if part is None:
                continue
            contrib_i, n_keep, n_unres, n_unconv, n_far, n_c, n_fk, n_rt, n_red, n_inc = (tuple(part) + (0,) * 5)[:10]
            jump_cascade += n_c; fake_root += n_fk; roots_found += n_rt
            jump_eps_reduced += n_red; jump_eps_increased += n_inc
            sum_correction += contrib_i
            total_active += n_keep
            jump_unresolved += n_unres
            newton_unconverged += n_unconv
            newton_far += n_far
            if (i + 1) % 10 == 0:
                print(f"  Step 2: indicator {i+1}/{self.n_ind}, "
                      f"active={total_active}")

        coin_terms = 0
        if self.coins is not None and self.coins.exp:
            ct = self.coins.term(z_all)
            sum_correction += ct.sum(axis=0)
            coin_terms = len(self.coin_skip)
        t3 = time.time()
        print(f"  Step 2 (correction): {t3-t2:.1f}s")

        correction = sum_correction / M
        total = pathwise + correction

        print(f"  Total: {t3-t_start:.1f}s")

        return {
            'price': price,
            'pathwise': pathwise,
            'correction': correction,
            'total': total,
            'total_active': total_active,
            'jump_unresolved': jump_unresolved,
            'jump_cascade': jump_cascade,
            'fake_root': fake_root,
            'roots_found': roots_found,
            'jump_eps_reduced': jump_eps_reduced,
            'jump_eps_increased': jump_eps_increased,
            'multi_root_indicators': len(self.multi_root),
            'newton_unconverged': newton_unconverged,
            'newton_far': newton_far,
            'coin_comparisons': coin_terms,
        }

    # ── AADC requests of the indicator jobs ───────────────────────────────────────────────────────────────────────
    # An indicator job (_indicator_correction) is a generator: it yields its AADC requests and receives the results.
    #   ("fwd", cols, out)          values of one output            -> (n,)
    #   ("fwd_all", cols)           values of all outputs           -> (n, 1 + n_ind)
    #   ("newton", cols, out, v)    forward + reverse of one output -> (g, dg . v, dg/dtheta)
    #   ("theta", z)                dV/dtheta of the payoff         -> evaluate_selective_theta
    # Every row of a request is evaluated independently by AADC, so merging the forward requests of many indicators
    # into one call changes no number; it replaces hundreds of small calls (thread start-up, Python glue, a few
    # rows per AADC thread) by a few large ones.

    def _exec(self, req, vf=None):
        vf = vf or self.vf_ind
        kind = req[0]
        if kind == "pair":                             # alone: the two points one after the other (previous calls)
            up = vf.forward_columns_all(req[1].cols()); dn = vf.forward_columns_all(req[2].cols())
            return self._pair_result(up[:, 0], dn[:, 0], up[:, 1 + req[3]], dn[:, 1 + req[3]],
                                     (up[:, 1:] >= 0.0) != (dn[:, 1:] >= 0.0), lambda rr: np.abs(up[rr, 1:] - dn[rr, 1:]), req[3])
        if kind != "theta" and isinstance(req[1], _Line):
            req = (kind, req[1].cols()) + tuple(req[2:])
        if kind == "fwd":
            return vf.forward_columns(req[1], req[2])
        if kind == "fwd_all":
            return vf.forward_columns_all(req[1])
        if kind == "newton":
            return vf.newton_step_columns(req[1], req[2], req[3])
        return vf.evaluate_selective_theta(req[1], [self.payoff_res])

    @staticmethod
    def _pair_result(up0, dn0, upi, dni, flips, dfun, i):
        oth = flips.sum(axis=1) - flips[:, i]
        drows = np.nonzero(oth > 0)[0]
        return dict(up0=up0, dn0=dn0, upi=upi, dni=dni, flips=flips, drows=drows, D=dfun(drows))

    def _vf_workers(self, w):
        """a copy of the vector function evaluating with w AADC threads (cached)"""
        c = self._vf_cache.get(w)
        if c is None:
            import copy
            c = copy.copy(self.vf); c._num_threads = w; self._vf_cache[w] = c
        return c

    def _rows(self, req):
        return len(req[1]) if req[0] == "theta" or isinstance(req[1], _Line) else len(req[1][0])

    def _drive_one(self, gen):
        """the job of one indicator, its requests executed one by one (the previous behaviour)"""
        try:
            req = next(gen)
            while True:
                req = gen.send(self._exec(req))
        except StopIteration as e:
            return e.value

    def _forward_merged(self, items):
        """the forward requests [(key, req)] ("fwd", "fwd_all", "pair") in large merged AADC calls; {key: result}.
        Layout of a chunk: the lines of the fwd / fwd_all requests, then the upper points of all pairs, then their
        lower points in the same order -- so the sign flips of indicator j over all pairs are one comparison."""
        out, res = {}, self.vf_ind._res
        chunk, rows = [], 0
        def place(X, L, a):
            n = len(L); zt = L.z_cols.T if L.paths is None else L.z_cols[L.paths].T
            nzi = np.nonzero(L.nz)[0]; zi = np.nonzero(~L.nz)[0]
            X[zi, a:a + n] = zt[zi]
            X[nzi, a:a + n] = zt[nzi] + np.broadcast_to(L.shift, (n,))[None, :] * L.v[nzi][:, None]
            return a + n
        def flush():
            if not chunk:
                return
            single = [(k, q) for k, q in chunk if q[0] != "pair"]; pairs = [(k, q) for k, q in chunk if q[0] == "pair"]
            n1 = sum(len(q[1]) for _, q in single); nh = sum(len(q[1]) for _, q in pairs)
            X = np.empty((self.d, n1 + 2 * nh)); a = 0
            for _, q in single:
                a = place(X, q[1], a)
            for _, q in pairs:
                a = place(X, q[1], a)
            for _, q in pairs:
                a = place(X, q[2], a)
            vals, _, _ = self.vf_ind._evaluate(self.funcs, {r: [] for r in res}, self.vf_ind._inputs_from_columns(list(X)), self.num_threads)
            V = [np.asarray(vals[r]) for r in res]
            a = 0
            for key, q in single:
                b = a + len(q[1])
                out[key] = (np.column_stack([v[a:b] for v in V]) if q[0] == "fwd_all" else V[res.index(q[2])][a:b].copy())
                a = b
            if pairs:
                up, dn = slice(n1, n1 + nh), slice(n1 + nh, n1 + 2 * nh)
                F = np.empty((self.n_ind, nh), dtype=bool)
                for j in range(self.n_ind):
                    F[j] = (V[1 + j][up] >= 0.0) != (V[1 + j][dn] >= 0.0)
                own = np.concatenate([np.full(len(q[1]), q[3]) for _, q in pairs])
                oth = F.sum(axis=0) - F[own, np.arange(nh)]
                drows = np.nonzero(oth > 0)[0]
                Dt = np.empty((self.n_ind, len(drows)))
                for j in range(self.n_ind):
                    Dt[j] = np.abs(V[1 + j][up][drows] - V[1 + j][dn][drows])
                a = 0
                for key, q in pairs:
                    b = a + len(q[1]); i = q[3]; sel = (drows >= a) & (drows < b)
                    out[key] = dict(up0=V[0][up][a:b], dn0=V[0][dn][a:b], upi=V[1 + i][up][a:b], dni=V[1 + i][dn][a:b],
                                    flips=F[:, a:b].T, drows=drows[sel] - a, D=Dt[:, sel].T)
                    a = b
        for key, q in items:
            n = len(q[1]) * (2 if q[0] == "pair" else 1)
            if chunk and rows + n > self.batch_rows:
                flush(); chunk, rows = [], 0
            chunk.append((key, q)); rows += n
        flush()
        return out

    def _drive_batched(self, gens):
        """all indicator jobs in lock step: per round, their small forward requests in merged calls, the other requests
        (reverse passes: one output each, not mergeable; large forward requests) k at once with num_threads // k AADC
        threads each; the numpy work of the jobs between requests on step_threads threads"""
        results, pending = {}, {}
        def step(ia):
            """advance job i to its next request (the numpy work of the job between two requests)"""
            i, ans, first = ia
            try:
                return i, True, (next(gens[i]) if first else gens[i].send(ans))
            except StopIteration as e:
                return i, False, e.value
        def advance(args):                             # jobs are independent: their numpy work runs on the pool
            for i, live, v in (pool.map(step, args) if pool else map(step, args)):
                (pending if live else results)[i] = v
        pool = ThreadPoolExecutor(self.step_threads) if self.step_threads > 1 else None
        try:
            advance([(i, None, True) for i in gens])
            while pending:
                cur, pending = pending, {}
                fwdq = lambda q: q[0] in ("fwd", "fwd_all", "pair") and isinstance(q[1], _Line) and self._rows(q) < self.merge_below
                mg = [(i, q) for i, q in cur.items() if fwdq(q)]
                rest = [(i, q) for i, q in cur.items() if not fwdq(q)]
                ans = self._forward_merged(mg) if mg else {}
                # the other requests: k at once, num_threads AADC threads shared among them (at most num_threads cores)
                if rest:
                    k = min(len(rest), self.num_threads); vfk = self._vf_workers(max(1, self.num_threads // k))
                    ex1 = lambda q: self._exec(q, vfk)
                    qs = [q for _, q in rest]
                    outs = list(pool.map(ex1, qs)) if (pool and k > 1) else [ex1(q) for q in qs]
                    ans.update(zip([i for i, _ in rest], outs))
                advance([(i, ans[i], False) for i in cur])
        finally:
            if pool:
                pool.shutdown()
        return results

    def _pilot_directions_and_roots(self, n_pilot=64, seed=20261130):
        """Directions of the indicators flat at z = 0 from the pilot; with all_roots="auto" the indicators with several
        sign changes along their line on the pilot."""
        Zp = np.random.default_rng(seed).standard_normal((n_pilot, self.d))
        flat = [i for i, (v, n) in enumerate(self.directions) if n <= 1e-15 and i not in self.coin_skip]
        if self.pilot_directions and flat:
            _, J, _, _ = self.vf.evaluate(Zp)
            for i in flat:
                G = np.nan_to_num(J[:, 1 + i, :]); nr = np.linalg.norm(G, axis=1)
                if np.any(nr > 1e-14):
                    m = (G[nr > 1e-14] / nr[nr > 1e-14, None]).mean(0); nm = np.linalg.norm(m)
                    if nm > 1e-12:
                        self.directions[i] = (m / nm, float(np.median(nr[nr > 1e-14])))
        if self.all_roots == "auto":
            U = np.linspace(*self.root_scan[:2], int(self.root_scan[2]))
            for i, (v, n) in enumerate(self.directions):
                if n <= 1e-15 or i in self.coin_skip:
                    continue
                u0 = Zp @ v
                pts = (Zp[:, None, :] + (U[None, :] - u0[:, None])[:, :, None] * v[None, None, :]).reshape(-1, self.d)
                gv = self.vf.evaluate_forward(pts)[:, 1 + i].reshape(n_pilot, len(U))
                if ((np.sign(gv[:, 1:]) != np.sign(gv[:, :-1])).sum(1) > 1).any():
                    self.multi_root.add(i)

    def _jump_bracket(self, i, colf, rows, du, err, vdg):
        """P(z* + eps v) - P(z* - eps v) at the roots (rows, du along v_i) with the sign-change checks (see jump_eps,
        cascade_jumps). One "pair" request per try: the two points z* -+ eps v; the result carries the sign flips of
        every indicator as a boolean matrix and |g_j(+) - g_j(-)| only on the rows where another indicator flips (the
        only rows where the cascade test reads it). Returns ok, p_up, p_dn, fake, n_cascade, eps, (n_reduced, n_increased)."""
        n = len(rows); eps = np.maximum(self.jump_eps, 4.0 * err)
        ok = np.zeros(n, dtype=bool); p_up = np.zeros(n); p_dn = np.zeros(n)
        todo = np.arange(n); prev_oth = np.zeros((n, self.n_ind), dtype=bool); prev_d = np.zeros((n, self.n_ind))
        fake = np.zeros(n, dtype=bool); n_casc = 0
        reduced = np.zeros(n, dtype=bool); increased = np.zeros(n, dtype=bool)   # pairs whose eps was changed
        for _ in range(self.jump_tries):
            if len(todo) == 0:
                break
            pr = yield ("pair", colf(rows[todo], du[todo] + eps[todo]), colf(rows[todo], du[todo] - eps[todo]), i)
            flips = pr["flips"]
            own = flips[:, i]; oth = flips.copy(); oth[:, i] = False; others = oth.sum(axis=1)
            good = own & (others == 0)
            if self.cascade_jumps:
                own_d = np.abs(pr["upi"] - pr["dni"])
                cont = own_d <= 10.0 * 2.0 * eps[todo] * np.abs(vdg[todo]) + 1e-12 * (1.0 + np.abs(pr["upi"]))
                f_now = own & ~cont; fake[todo[f_now]] = True
                d = np.zeros((len(todo), self.n_ind)); d[pr["drows"]] = pr["D"]     # zero where no other flips: unused
                casc = own & cont & (others > 0) & np.all(~oth | (prev_oth[todo] & (d >= 0.5 * prev_d[todo])), axis=1)
                good = (good & cont) | casc; n_casc += int(casc.sum())
                prev_oth[todo] = oth; prev_d[todo] = d
            else:
                f_now = np.zeros(len(todo), dtype=bool)
            ok[todo[good]] = True; p_up[todo[good]] = pr["up0"][good]; p_dn[todo[good]] = pr["dn0"][good]
            shrink = ~good & ~f_now & (others > 0) & (eps[todo] / 10.0 > 2.0 * err[todo])
            grow = ~good & ~f_now & ~own & (others == 0)
            eps[todo[shrink]] /= 10.0; eps[todo[grow]] *= 10.0
            reduced[todo[shrink]] = True; increased[todo[grow]] = True
            todo = todo[shrink | grow]
        return ok, p_up, p_dn, fake, n_casc, eps, (int(reduced.sum()), int(increased.sum()))

    def _indicator_correction_all_roots(self, i, z_all, z_cols):
        """All roots of g_i along the line of every path (partition of unity along the line, one root per piece)."""
        sum_correction = np.zeros(self.n_theta)
        v_i, _ = self.directions[i]; nz_v = v_i != 0.0; M = len(z_all)
        colf = lambda rows, shift: _Line(z_cols, rows, shift, v_i, nz_v)
        u0 = z_all @ v_i
        U = np.linspace(*self.root_scan[:2], int(self.root_scan[2])); allr = np.arange(M)
        G = np.empty((M, len(U)))
        for k, Uk in enumerate(U):
            G[:, k] = yield ("fwd", colf(allr, Uk - u0), self.indicator_res[i])
        greq = lambda rows, uabs: ("fwd", colf(rows, uabs - u0[rows]), self.indicator_res[i])

        def flagged(V):
            """cells (rows of V, columns k..k+1) whose ends are within 2 typical steps of zero"""
            dV = np.abs(np.diff(V, axis=1)); m = dV.copy()
            m[:, 1:] = np.maximum(m[:, 1:], dV[:, :-1]); m[:, :-1] = np.maximum(m[:, :-1], dV[:, 1:])
            return np.minimum(np.abs(V[:, :-1]), np.abs(V[:, 1:])) <= 2.0 * m

        # level 0: (path, cell) on the uniform grid; cells are refined level by level where flagged
        P, A, Bv = np.repeat(allr, len(U) - 1), np.tile(U[:-1], M), np.tile(U[1:], M)
        GA, GB = G[:, :-1].ravel(), G[:, 1:].ravel(); FL = flagged(G).ravel()
        ivals = [(P[~FL], A[~FL], Bv[~FL], GA[~FL], GB[~FL])]
        P, A, Bv = P[FL], A[FL], Bv[FL]
        for lev, fac in enumerate(self.root_refine):
            if len(P) == 0:
                break
            fr = np.linspace(0.0, 1.0, fac + 1)
            X = A[:, None] + (Bv - A)[:, None] * fr[None, :]
            V = np.empty_like(X)
            V[:, 0] = yield greq(P, X[:, 0]); V[:, -1] = yield greq(P, X[:, -1])
            for q in range(1, fac):
                V[:, q] = yield greq(P, X[:, q])
            fl = flagged(V) if lev + 1 < len(self.root_refine) else np.zeros((len(P), fac), dtype=bool)
            Pq = np.repeat(P, fac); Aq = X[:, :-1].ravel(); Bq = X[:, 1:].ravel(); Ga = V[:, :-1].ravel(); Gb = V[:, 1:].ravel(); f = fl.ravel()
            ivals.append((Pq[~f], Aq[~f], Bq[~f], Ga[~f], Gb[~f]))
            P, A, Bv = Pq[f], Aq[f], Bq[f]
        P_, A_, B_, GA_, GB_ = (np.concatenate(z) for z in zip(*ivals))
        sc = np.sign(GA_) != np.sign(GB_)
        p, lo, hi, glo = P_[sc], A_[sc].copy(), B_[sc].copy(), GA_[sc].copy()
        if len(p) == 0:
            return sum_correction, M, 0, 0, 0, 0, 0, 0, 0, 0
        for _ in range(42):                                   # bisection to ~1e-13 in u
            mid = 0.5 * (lo + hi)
            gm = yield ("fwd", colf(p, mid - u0[p]), self.indicator_res[i])
            same = np.sign(gm) == np.sign(glo)
            lo = np.where(same, mid, lo); glo = np.where(same, gm, glo); hi = np.where(same, hi, mid)
        us = 0.5 * (lo + hi); du = us - u0[p]; err = hi - lo
        _, vdg, jt = yield ("newton", colf(p, du), self.indicator_res[i], v_i)
        ok, p_up, p_dn, fake, n_casc, _, (n_red, n_inc) = yield from self._jump_bracket(i, colf, p, du, err, vdg)
        use = ok & (np.abs(vdg) > 1e-15)
        # signed dg/du: at a root where g decreases along v the jump P(+) - P(-) has the opposite sign (Leibniz rule)
        w = np.where(use, phi_normal_vec(us) / np.where(use, vdg, 1.0), 0.0)
        if self.indicator_types[i] == 'jump' and jt is not None:
            for t in range(self.n_theta):
                sum_correction[t] += float(np.sum((p_up - p_dn) * w * jt[:, t]))
        n_unres = int(len(p) - ok.sum() - fake.sum())
        return sum_correction, M, n_unres, 0, 0, n_casc, int(fake.sum()), int(use.sum()), n_red, n_inc

    def _indicator_correction(self, i, z_all, z_cols, g_all, vdg_all):
        """Correction sums (n_theta,) and the number of active paths for indicator i; None if inactive."""
        sum_correction = np.zeros(self.n_theta)
        v_i, norm_i = self.directions[i]
        if norm_i < 1e-15 or i in self.coin_skip:          # coin comparisons: integrated exactly in run()
            return None
        if i in self.multi_root:
            return (yield from self._indicator_correction_all_roots(i, z_all, z_cols))

        g_i = g_all[:, i]
        if self.skip_sigma is None:                 # default: no screening (see skip_sigma in __init__)
            near_idx = np.arange(len(g_i))
        else:
            near_idx = np.where(np.abs(g_i) / norm_i < self.skip_sigma)[0]
        n_near = len(near_idx)
        if n_near == 0:
            return None

        M = z_all.shape[0]
        z_near = z_all if n_near == M else z_all[near_idx]          # all paths near: no copy
        u1_orig = z_near @ v_i
        vdg = vdg_all[near_idx, i]                     # v_i . grad_z g_i at the path points

        ok = np.abs(vdg) > 1e-15
        if self.skip_sigma is None:
            keep = np.ones(n_near, dtype=bool)
        else:
            ratio = np.full(n_near, np.inf)
            ratio[ok] = np.abs(g_i[near_idx][ok]) / np.abs(vdg[ok])
            keep = ratio < self.skip_sigma
        if not np.any(keep):
            return None

        ki = np.where(keep)[0]
        n_keep = len(ki)

        kept = near_idx[ki]                                          # rows of z_all
        all_kept = n_keep == M
        u1 = u1_orig[ki].copy()
        g_vals = g_i[near_idx[ki]]
        vdg_k = vdg[ki].copy()
        u1_orig_k = u1_orig[ki]

        if self.root_solver == "newton":               # previous solver, unchanged
            step = np.clip(g_vals / vdg_k, -3.0, 3.0)
        elif self.u_star is not None and np.isfinite(self.u_star[i]):
            step = u1 - self.u_star[i]                  # g = h(v_i . z): the boundary is u = U*_i on every path
        else:
            flat = np.abs(vdg_k) <= 1e-15             # no slope at the path point: step towards the boundary
            step = np.where(flat, np.sign(g_vals) * 3.0, g_vals / np.where(flat, 1.0, vdg_k))
            step = np.clip(step, -3.0, 3.0)
        u1 -= step
        converged = np.zeros(n_keep, dtype=bool)

        # ── Newton: selective evaluate (1 indicator only) ──────
        # One reverse pass (indicator i) per unconverged path per iteration.
        # The same pass gives dg_i/dz and dg_i/dθ, stored at convergence,
        # so no extra passes are needed at the root.
        ind_res = self.indicator_res[i]
        vdg_star = np.zeros(n_keep)
        root_err_u = np.zeros(n_keep)
        n_far = 0
        dg_dt_star = np.zeros((n_keep, self.n_theta))
        active = np.arange(n_keep)
        # The Newton points z + du*v_i are built and passed to AADC column by column from the column-major
        # copy of the paths (no (n, d) temporaries). rows: sorted subset of 0..n_keep-1; when it is all of them
        # and every path is kept, the unshifted columns are passed as views.
        nz_v = v_i != 0.0

        def columns(rows, shift):
            if all_kept and len(rows) == n_keep and rows[0] == 0 and rows[-1] == n_keep - 1 and np.all(np.diff(rows) == 1):
                return _Line(z_cols, None, shift, v_i, nz_v)
            return _Line(z_cols, kept[rows], shift, v_i, nz_v)

        if self.root_solver == "newton":
            # previous solver (plain Newton, unclipped after the first step), kept for comparison
            for newton_iter in range(self.max_newton):
                du = u1[active] - u1_orig_k[active]
                g_at, vdg_new, jt_n = yield ("newton", columns(active, du), ind_res, v_i)
                g_abs = np.abs(g_at)
                last_step = newton_iter == self.max_newton - 1
                newly_converged = (g_abs < 1e-8) & ((g_abs <= self.root_tol_u * np.abs(vdg_new)) | last_step)
                done = active[newly_converged]
                converged[done] = True
                vdg_star[done] = vdg_new[newly_converged]
                root_err_u[done] = g_abs[newly_converged] / np.maximum(np.abs(vdg_new[newly_converged]), 1e-300)
                if jt_n is not None:
                    dg_dt_star[done] = jt_n[newly_converged]
                active = active[~newly_converged]
                if len(active) == 0:
                    break
                g_at = g_at[~newly_converged]
                vdg_new = vdg_new[~newly_converged]
                good = np.abs(vdg_new) > 1e-15
                u1[active[good]] -= g_at[good] / vdg_new[good]
        else:
            n_far = yield from self._solve_rtsafe(active, u1, u1_orig_k, columns, ind_res, v_i,
                                       converged, vdg_star, dg_dt_star, root_err_u)

        # ── Jump for converged ───────────────────────────────
        conv = np.where(converged)[0]
        n_conv = len(conv)
        n_unconv = n_keep - n_conv                     # Newton did not converge: no contribution (counted)
        if n_conv == 0:
            return sum_correction, n_keep, 0, n_unconv - n_far, n_far

        du_conv = u1[conv] - u1_orig_k[conv]

        vdg_final = vdg_star[conv]
        dg_dt_final = dg_dt_star[conv]

        good_vdg = np.abs(vdg_final) > 1e-15
        if not np.any(good_vdg):
            return sum_correction, n_keep, 0, n_unconv - n_far, n_far

        phi_vals = phi_normal_vec(u1[conv]) / np.where(good_vdg, vdg_final, 1.0)   # signed dg/du (Leibniz rule)

        # Bracket the boundary: z* +- eps v must differ in the sign of indicator i only.
        err = root_err_u[conv]
        ok, p_up, p_dn, fake, n_casc, eps, (n_red, n_inc) = yield from self._jump_bracket(
            i, columns, conv, du_conv, err, vdg_final)
        n_unres = int(n_conv - ok.sum() - fake.sum())
        use = good_vdg & ok

        if self.indicator_types[i] == 'jump':
            # JUMP: discontinuity in payoff VALUE, jump = V(z*+eps v) - V(z*-eps v)
            jump = p_up - p_dn
            for k in range(self.n_theta):
                contrib = jump * phi_vals * dg_dt_final[:, k]
                contrib[~use] = 0.0
                sum_correction[k] += contrib.sum()

        else:  # kink
            # KINK: discontinuity in payoff DERIVATIVE (slope)
            # slope_jump_k = dV/dθ_k(z*+εv) - dV/dθ_k(z*-εv), reverse for the payoff only
            z_star_conv = z_all[kept[conv]] + du_conv[:, None] * v_i[None, :]
            z_above = z_star_conv + eps[:, None] * v_i[None, :]
            z_below = z_star_conv - eps[:, None] * v_i[None, :]
            _, _, jt_above, _ = yield ("theta", z_above)
            _, _, jt_below, _ = yield ("theta", z_below)
            if jt_above is not None and jt_below is not None:
                slope_jump = jt_above[:, 0, :] - jt_below[:, 0, :]  # (n_conv, n_theta)
                for k in range(self.n_theta):
                    # For kink: no dg/dθ factor — the slope jump IS the correction integrand
                    contrib = slope_jump[:, k] * np.abs(phi_vals)          # (kink branch unchanged)
                    contrib[~use] = 0.0
                    sum_correction[k] += contrib.sum()

        return sum_correction, n_keep, n_unres, n_unconv - n_far, n_far, n_casc, int(fake.sum()), 0, n_red, n_inc

    def _solve_rtsafe(self, active, u1, u1_orig_k, columns, ind_res, v_i, converged, vdg_star, dg_dt_star, root_err_u):
        """Root of g_i along v_i for every active pair (in place). Newton (one forward + reverse per step, steps
        clipped to +-STEP_CLIP) while it converges; once the root is bracketed (g < 0 and g > 0 seen) a Newton step that
        leaves the bracket or shrinks by less than half switches the pair to the Illinois method on the bracket
        (forward passes only; one forward + reverse at the root). Exits: root located to root_tol_u along v
        (converged), |u| > U_FAR (phi(u) = 0 exactly: dropped, returned count), max_newton (left unconverged).
        If Newton stalls without a bracket (it can cycle in a valley of g that does not reach 0), the pair searches
        for a sign change at centre -+ 0.25, 0.5, 1, ... (forward passes); none within 80: no root with phi > 0.
        Returns the number of pairs dropped (|u| > U_FAR, or no sign change found)."""
        n = len(u1)
        mode = np.zeros(n, dtype=np.int8)                # 0 Newton, 1 Illinois on the bracket
        u_neg = np.full(n, np.nan); g_neg = np.full(n, np.nan)
        u_pos = np.full(n, np.nan); g_pos = np.full(n, np.nan)
        prev_step = np.full(n, np.inf); side_last = np.zeros(n, dtype=np.int8)
        w_hist = np.full((n, 2), np.inf)                 # bracket widths after the last two bracket steps
        stall = np.zeros(n, dtype=np.int8)               # Newton steps in a row without progress
        g_best = np.full(n, np.inf)                      # smallest |g| seen in Newton mode
        g_last = np.full(n, np.inf); step_sign = np.zeros(n, dtype=np.int8)   # previous |g| and Newton step direction
        s_c = np.zeros(n); s_g = np.zeros(n); s_r = np.zeros(n)   # search mode: centre, g(centre), radius
        n_noroot = 0
        last_move = np.full(n, np.inf)                   # size of the last bracket-mode move
        need_final = np.zeros(n, dtype=bool)
        n_far = 0
        tol = self.root_tol_u
        for it in range(self.max_newton):
            if len(active) == 0:
                break
            a_n = active[mode[active] == 0]; a_b = active[mode[active] == 1]; a_s = active[mode[active] == 2]
            # --- all forward-only points of this iteration in ONE call: bracket points, search centre -+ radius
            if len(a_b) or len(a_s):
                rows_f = np.concatenate([a_b, a_s, a_s])
                shift_f = np.concatenate([u1[a_b], s_c[a_s] - s_r[a_s], s_c[a_s] + s_r[a_s]]) - u1_orig_k[rows_f]
                g_f = yield ("fwd", columns(rows_f, shift_f), ind_res)
                nb, ns_ = len(a_b), len(a_s)
                g_b_all, g_lo, g_hi = g_f[:nb], g_f[nb:nb + ns_], g_f[nb + ns_:]
            # --- search mode: a sign change against g(centre) gives the bracket
            if len(a_s):
                sg = np.sign(s_g[a_s])
                left = np.sign(g_lo) != sg; right = (np.sign(g_hi) != sg) & ~left
                for side_mask, x_other, g_other in ((left, s_c[a_s] - s_r[a_s], g_lo), (right, s_c[a_s] + s_r[a_s], g_hi)):
                    r_ = a_s[side_mask]
                    if len(r_) == 0:
                        continue
                    xo, go, gc, xc = x_other[side_mask], g_other[side_mask], s_g[r_], s_c[r_]
                    negc = gc < 0
                    u_neg[r_] = np.where(negc, xc, xo); g_neg[r_] = np.where(negc, gc, go)
                    u_pos[r_] = np.where(negc, xo, xc); g_pos[r_] = np.where(negc, go, gc)
                    mode[r_] = 1; side_last[r_] = 0; u1[r_] = 0.5 * (xc + xo)
                none = ~(left | right)
                r_ = a_s[none]; s_r[r_] *= 2.0
                gone = r_[s_r[r_] > 2 * U_FAR]               # no sign change within |u - centre| <= 80: no root with phi > 0
                n_noroot += len(gone)
                active = np.setdiff1d(active, gone, assume_unique=True)
            # --- evaluate
            if len(a_n):
                g_n, vdg_n, jt_n = yield ("newton", columns(a_n, u1[a_n] - u1_orig_k[a_n]), ind_res, v_i)
            if len(a_b):
                g_b = g_b_all                    # a_b: bracket pairs at the start of this iteration, evaluated above
            # --- bracket update (Illinois: the side kept twice in a row has its g halved)
            for rows, g in ((a_n, g_n if len(a_n) else None), (a_b, g_b if len(a_b) else None)):
                if g is None or len(rows) == 0:
                    continue
                neg, pos = g < 0, g > 0
                r = rows[neg]; again = side_last[r] == -1; g_pos[r[again]] *= 0.5
                u_neg[r] = u1[r]; g_neg[r] = g[neg]; side_last[r] = -1
                r = rows[pos]; again = side_last[r] == 1; g_neg[r[again]] *= 0.5
                u_pos[r] = u1[r]; g_pos[r] = g[pos]; side_last[r] = 1
            width = np.abs(u_pos - u_neg)                 # nan where not bracketed
            done_rows = []
            # --- Newton pairs
            if len(a_n):
                g_abs = np.abs(g_n)
                conv = ((g_abs < 1e-8) & (g_abs <= tol * np.abs(vdg_n))) | (width[a_n] < tol) | (g_n == 0.0)
                d = a_n[conv]
                converged[d] = True; vdg_star[d] = vdg_n[conv]
                if jt_n is not None:
                    dg_dt_star[d] = jt_n[conv]
                root_err_u[d] = np.fmin(g_abs[conv] / np.maximum(np.abs(vdg_n[conv]), 1e-300), np.nan_to_num(width[d], nan=np.inf))
                done_rows.append(d)
                rest = ~conv; r = a_n[rest]; g = g_n[rest]; dv = vdg_n[rest]
                flat = np.abs(dv) <= 1e-15
                step = np.clip(np.where(flat, np.sign(g) * STEP_CLIP, g / np.where(flat, 1.0, dv)), -STEP_CLIP, STEP_CLIP)
                cand = u1[r] - step
                br = np.isfinite(width[r])
                lo = np.fmin(u_neg[r], u_pos[r]); hi = np.fmax(u_neg[r], u_pos[r])
                # progress = |g| falls below 0.9 x the best |g| so far (monotone convergence always does;
                # cycling, e.g. in a valley of g that does not reach 0, does not)
                # no progress = |g| not below 0.9 x its best AND (the step reversed direction or |g| grew):
                # cycling does that; a monotone march towards a far root with |g| falling slowly does not
                sgn = np.sign(step).astype(np.int8)
                reversed_ = (step_sign[r] != 0) & (sgn != step_sign[r])
                no_progress = (np.abs(g) > 0.9 * g_best[r]) & (reversed_ | (np.abs(g) >= g_last[r]))
                g_best[r] = np.minimum(g_best[r], np.abs(g)); g_last[r] = np.abs(g); step_sign[r] = sgn
                stall[r] = np.where(no_progress, stall[r] + 1, 0)
                # bracketed: leave Newton if its step leaves the bracket or it stalled twice in a row;
                # not bracketed and stalled twice (e.g. cycling in a valley of g that does not reach 0): search
                switch = br & ((cand <= lo) | (cand >= hi) | (stall[r] >= 2))
                mode[r[switch]] = 1
                to_search = ~br & (stall[r] >= 2)
                rs = r[to_search]
                mode[rs] = 2; s_c[rs] = u1[rs]; s_g[rs] = g[to_search]; s_r[rs] = 0.25
                switch = switch | to_search
                keep_n = ~switch
                u1[r[keep_n]] = cand[keep_n]; prev_step[r[keep_n]] = np.abs(step[keep_n])
            # --- bracket pairs: converged when the bracket is narrow; the root needs one Newton evaluation
            if len(a_b):
                fin = (width[a_b] < tol) | (g_b == 0.0) | (last_move[a_b] < tol)    # narrow bracket or the point stopped
                need_final[a_b[fin]] = True
                done_rows.append(a_b[fin])
            done = np.concatenate(done_rows) if done_rows else np.zeros(0, dtype=int)
            active = np.setdiff1d(active, done, assume_unique=True)
            # --- next point of the pairs in bracket mode: Illinois (regula falsi with halving), midpoint if unsafe
            r = active[mode[active] == 1]
            if len(r):
                lo = np.fmin(u_neg[r], u_pos[r]); hi = np.fmax(u_neg[r], u_pos[r])
                den = g_pos[r] - g_neg[r]
                x = np.where(den != 0.0, (u_neg[r] * g_pos[r] - u_pos[r] * g_neg[r]) / np.where(den != 0.0, den, 1.0), 0.5 * (lo + hi))
                bad = ~((x > lo) & (x < hi))
                # bisect when the bracket did not halve over the last two bracket steps (one-sided false position)
                w_now = hi - lo
                slow = w_now > 0.5 * w_hist[r, 0]
                w_hist[r, 0] = w_hist[r, 1]; w_hist[r, 1] = w_now
                x = np.where(bad | slow, 0.5 * (lo + hi), x)
                last_move[r] = np.abs(x - u1[r])
                u1[r] = x
            # --- exit: |u| > U_FAR (Newton pairs without a bracket; bracket entirely beyond U_FAR)
            far = (np.abs(u1[active]) > U_FAR) & (mode[active] != 2)
            if np.any(far):
                n_far += int(far.sum()); active = active[~far]
        # pairs located by the bracket: one forward + reverse at the root for dg/du and dg/dtheta
        fin = np.where(need_final)[0]
        if len(fin):
            g_f, vdg_f, jt_f = yield ("newton", columns(fin, u1[fin] - u1_orig_k[fin]), ind_res, v_i)
            converged[fin] = True; vdg_star[fin] = vdg_f
            if jt_f is not None:
                dg_dt_star[fin] = jt_f
            root_err_u[fin] = np.minimum(np.nan_to_num(np.abs(u_pos[fin] - u_neg[fin]), nan=np.inf),
                                         np.maximum(np.abs(g_f) / np.maximum(np.abs(vdg_f), 1e-300), np.where(np.isfinite(last_move[fin]), last_move[fin], 0.0)))
        return n_far + n_noroot
