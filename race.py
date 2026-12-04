"""race.py -- choose the fastest method for the requested accuracy by a short calibration race.

Candidates (each with MC and with scrambled Sobol, option B rotation, its pilot included):
  delta        the delta-correction (CorrectionDriverVec2: coins, cascades, all crossings where needed) -- unbiased;
  smoothing    the payoff with every indicator replaced by a logistic of width eps (a grid of eps) -- biased;
  bump         central differences with common random numbers, the step chosen per Greek (few Greeks only) -- biased;
  event time   the Kovalov-Naumann event-time correction (2nd order, 1-D quadrature), if the product declares events.
Measurement, per candidate and source: the Greeks on B batches (MC: B independent batches of n paths; Sobol: B
scramblings of n and of 4n points) and the time per path; n is chosen so that a candidate costs about `budget` seconds.
Bias of a biased candidate: the paired difference with the referee on the same MC batches. The referee is the
delta-correction (unbiased) when it fits the budget, else the bump extrapolated by Richardson (g(h) - (g(2h)-g(h))/3).
Forecast: per Greek, the paths N for RMSE^2 = s(N)^2 + b^2 <= target^2 with b^2 = max(m^2 - se^2, 0), m the paired mean
difference and se its standard error (the noise of the comparison removed from the squared bias);
MC s(N) = s(n) sqrt(n/N); Sobol s(N) = s(4n) (4n/N)^a with a measured from n and 4n (clipped to [1/2, 1]).
Time = time per path x max_k N_k (one run gives all Greeks), for the bump the sum over the Greeks; the fastest wins.
"""
import io, time, math, contextlib, warnings
import numpy as np


def _quiet(f, *a, **k):
    with contextlib.redirect_stdout(io.StringIO()), warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return f(*a, **k)


class Candidate:
    """est(Z) -> Greeks (K,), biased flag, setup time; per_greek: the bump (its Greeks run separately)"""
    def __init__(self, name, est, biased, setup=0.0, per_greek=None):
        self.name, self.est, self.biased, self.setup, self.per_greek = name, est, biased, setup, per_greek


def race(cands, d, K, target_rel=0.01, B=8, Bs=32, budget=10.0, sobol_Q=None, sobol_pilot=0.0, seed=20261204, referee=None,
         log=print):
    """cands: list of Candidate; d inputs per path; K Greeks. sobol_Q: rotation (d, d) for the Sobol variants or None.
    referee: name of the unbiased candidate (default 'delta'). Returns (best, table)."""
    from rqmc import sobol_normals
    rng = np.random.default_rng(seed)
    def mc(n, b):
        return np.random.default_rng(seed + 1000 * b + n).standard_normal((n, d))
    def sb(n, r):
        return sobol_normals(n, d, 7000 + r, 10) @ sobol_Q.T
    table = []; probe_n = 8; skipped = []
    # 1) time per path and the batch size per candidate; a candidate whose smallest calibration (B batches of 32 paths,
    #    MC and Sobol) would cost more than 10 budgets is not calibrated: reported with its time per path only
    keep = []
    for c in cands:
        t0 = time.perf_counter(); _quiet(c.est, mc(8, 99)); t8 = time.perf_counter() - t0
        if t8 > 10 * budget:                                      # even 8 paths cost ten budgets: per path ~ t8 / 8
            c.tpp, c.t0 = t8 / 8, 0.0
        else:                                                     # time = fixed cost per call + per path
            t0 = time.perf_counter(); _quiet(c.est, mc(64, 98)); t64 = time.perf_counter() - t0
            c.tpp = max((t64 - t8) / 56, t64 / 64 * 0.05); c.t0 = max(t8 - 8 * c.tpp, 0.0)
        mult = B + (5 * Bs if sobol_Q is not None else 0); bud = budget * (3 if c.name == (referee or "delta") else 1)
        if c.tpp * 32 * mult > 10 * bud:
            table.append(dict(method=c.name, source="-", time=float("inf"), t_path=c.tpp, calib=0.0, setup=c.setup,
                              note=f"too expensive to calibrate ({c.tpp:.3g} s per path)"))
            log(f"  {c.name}: {c.tpp:.3g} s per path -- too expensive to calibrate, excluded"); continue
        n_fit = (bud - mult * c.t0) / (c.tpp * mult)
        c.n = int(2 ** np.clip(np.floor(np.log2(max(n_fit, 1))), 5, 12)); keep.append(c)
    cands = keep
    # 2) MC batches: Greeks per batch (common batch seeds -> paired differences)
    for c in cands:
        t0 = t_start = time.perf_counter()
        c.mc = np.array([_quiet(c.est, mc(c.n, b)) for b in range(B)])
        c.t_mc = (time.perf_counter() - t0) / (B * c.n)
        if sobol_Q is not None:
            t0 = time.perf_counter()
            c.s1 = np.array([_quiet(c.est, sb(c.n, r)) for r in range(Bs)])      # Sobol: Bs scramblings (heavy tails:
            c.s2 = np.array([_quiet(c.est, sb(4 * c.n, r)) for r in range(Bs)])  # 8 underestimate the std ~2x)
            c.t_sb = (time.perf_counter() - t0) / (5 * Bs * c.n)
        c.calib = time.perf_counter() - t_start
    ref = next((c for c in cands if c.name == (referee or "delta")), None)
    G = ref.mc.mean(0) if ref is not None else np.median([c.mc.mean(0) for c in cands], axis=0)
    tgt = target_rel * np.abs(G)
    # the referee to a third of the target: Sobol scramblings, doubling the points (at most 30 budgets)
    ref_pts = None
    if ref is not None and sobol_Q is not None:
        n, t_spent, hist = 4 * ref.n, 0.0, []
        while True:
            t0 = time.perf_counter(); RV = np.array([_quiet(ref.est, sb(n, r)) for r in range(Bs)]); dt_ = time.perf_counter() - t0; t_spent += dt_
            hist.append((n, RV.std(0, ddof=1), dt_ / (Bs * n)))
            G = RV.mean(0); tgt = target_rel * np.abs(G)
            if np.all(RV.std(0, ddof=1) / math.sqrt(Bs) <= tgt / 3) or t_spent > 30 * budget or n >= 1 << 17:
                break
            n *= 2
        ref.calib += t_spent; ref_pts, ref_vals = n, RV; ref.hist = hist
        log(f"  referee {ref.name}: Sobol {n} points x {Bs} scramblings, s.e./|G| " +
            " ".join(f"{x:.2%}" for x in RV.std(0, ddof=1) / math.sqrt(Bs) / np.abs(G)) + f" ({t_spent:.1f} s)")
    for c in cands:
        if c.biased and ref is not None:
            # paired with the referee: the same B batches of ref.n paths (cheap for smoothing and the bump)
            t0 = time.perf_counter()
            if ref_pts is not None:                                    # the same Sobol points as the referee
                CV = np.array([_quiet(c.est, sb(ref_pts, r)) for r in range(Bs)]); D = CV - ref_vals
                if ref_pts > 4 * c.n:                                  # its Sobol rate from 4n to the referee's points
                    c.hist = [(4 * c.n, c.s2.std(0, ddof=1), c.t_sb), (ref_pts, CV.std(0, ddof=1), c.t_sb)]
            else:
                pm = c.mc if c.n == ref.n else np.array([_quiet(c.est, mc(ref.n, b)) for b in range(B)])
                D = pm - ref.mc
            c.calib += time.perf_counter() - t0
            m_, se_ = D.mean(0), D.std(0, ddof=1) / math.sqrt(len(D))
            bias = np.sqrt(np.maximum(m_ ** 2 - se_ ** 2, 0.0))       # unbiased estimate of bias^2 (noise removed)
        else:
            bias = np.zeros(K)
        if ref is not None and c is ref and c.name != "delta":
            continue                                                   # a biased referee only referees
        room = tgt ** 2 - bias ** 2
        def n_mc(sd_n, n):                                             # sd of one estimate of n paths
            return np.where(room > 0, n * sd_n ** 2 / np.maximum(room, 1e-300), np.inf)
        N_mc = n_mc(c.mc.std(0, ddof=1), c.n)
        rows = [("MC", N_mc, c.t_mc, 0.0)]
        if sobol_Q is not None:
            s1, s2, n2, t_sb = c.s1.std(0, ddof=1), c.s2.std(0, ddof=1), 4 * c.n, c.t_sb
            a = np.clip(np.log(np.maximum(s1, 1e-300) / np.maximum(s2, 1e-300)) / math.log(4.0), 0.5, 1.0)
            if getattr(c, "hist", None) and len(c.hist) >= 2:          # the referee: its own larger Sobol runs
                (na, sa, _), (nb, sbv, tb) = c.hist[-2], c.hist[-1]
                a = np.clip(np.log(np.maximum(sa, 1e-300) / np.maximum(sbv, 1e-300)) / math.log(nb / na), 0.5, 1.0)
                s2, n2, t_sb = sbv, nb, tb
            N_sb = np.where(room > 0, n2 * (s2 / np.sqrt(np.maximum(room, 1e-300))) ** (1.0 / a), np.inf)
            N_sb = np.maximum(N_sb, 1.0)
            rows.append(("Sobol", N_sb, t_sb, sobol_pilot))
        for src, N, tpp, extra in rows:
            if c.per_greek:                                            # bump: Greek k costs its own share of the passes
                T = float(np.sum(N * tpp / K)) + extra
            else:
                T = float(np.max(N) * tpp) + extra
            table.append(dict(method=c.name, source=src, time=T, N=N.tolist(), bias_rel=(bias / np.abs(G)).tolist(),
                              t_path=tpp, calib=c.calib, setup=c.setup))
            log(f"  {c.name:26s} {src:5s}: n={c.n:5d}  forecast {T:10.3g} s   bias/|G| " + " ".join(f"{x:.2%}" for x in bias / np.abs(G))
                + f"   (calibration {c.calib:.1f} s)")
    best = min(table, key=lambda r: r["time"])
    return best, table, G
