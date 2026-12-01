"""
example_cva_csa.py -- Greeks of the CVA of a collateralised swap portfolio: discontinuities that depend on the path.

Model: one-factor Gaussian short rate (Vasicek / Hull-White with constant parameters), exact step on a monthly grid,
dr = a (b - r) dt + sigma dW, zero bonds in closed form. Portfolio: payer and receiver swaps, annual fixed payments.
CSA: margin call on every monthly date -- collateral moves only when the call exceeds the minimum transfer amount
(MTA) beyond the thresholds:
    call_up = max(V - C - TH_up, 0);   C += call_up  if call_up >= MTA
    call_dn = min(V - C - TH_dn, 0);   C += call_dn  if call_dn <= -MTA
written with aadc.iif, so each MTA test is a discontinuity on the tape. CVA = (1 - R) sum_k D_k max(V_k - C_k, 0)
(Q_{k-1} - Q_k) with the pathwise discount D_k and a flat hazard rate h.

Why this is a hard case for the correction: the collateral carries the outcome of every earlier MTA test, so
  * crossing one boundary makes the later switch functions JUMP (cascades) -- part of the same payoff jump;
  * along a line u -> g(z + u v) a switch function crosses zero several times;
  * a switch function g = max(x, 0) - MTA is flat at z = 0 where the call is zero (no default direction).
The driver handles them with cascade_jumps (default), pilot_directions (default) and all_roots (here True: every
root on the line, a partition of unity along the line with one root per piece).

Greeks dV/dsigma, dV/dr0, dV/db, dV/dh by the correction (one root per pair vs all roots) against a central bump with
common random numbers (steps h and 2h).
Usage: OPENBLAS_NUM_THREADS=1 python examples/example_cva_csa.py     (THREADS=10, R=8, N=1024, M_BUMP=262144)
Result (4 x 1024 paths; bump 262144 paths): all roots -- every Greek within 0.9 s.e. of the bump; one root per pair --
4-14 sd off on sigma, r0, b (dV/dh has no discontinuity). Time per estimate (10 threads): 39 s one root, 220 s all roots.
"""
import sys, os, io, math, time, contextlib
import numpy as np
import aadc
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from correction_driver_vec2 import CorrectionDriverVec2
from aadc_extensions import compile_tape

THREADS, R, N = int(os.environ.get("THREADS", "10")), int(os.environ.get("R", "8")), int(os.environ.get("N", "1024"))
M_BUMP = int(os.environ.get("M_BUMP", str(1 << 18)))
A, B, SIG, R0, HAZ, REC = 0.05, 0.03, 0.01, 0.03, 0.02, 0.4           # model (r0 = b: no deterministic drift), hazard, recovery
YEARS, STEPS_PER_YEAR = 10, 12
TH_UP, TH_DN, MTA = 0.10, -0.10, 0.02                                  # CSA (portfolio notional ~2)
_SW = [(+1.0, 10), (+0.6, 5), (-0.3, 3), (+0.4, 8), (+0.5, 7)]       # (notional: + payer, years): net payer, at the money
# Greeks chosen to be material against the CVA: per 1 vol point dV/dsigma ~ +45% of the CVA, per 1% of r0 ~ -18%,
# per 0.02 of the hazard rate ~ +90% (the mean-reversion level b moves the CVA by only ~4% per 1% and is not reported).


def _par(T):
    """fixed rate of a swap at the money at t = 0 (annual payments, Vasicek bonds)"""
    p = [bond(R0, float(j), A, B, SIG) for j in range(1, T + 1)]
    return (1.0 - p[-1]) / sum(p)


SWAPS = None                                                            # (notional, fixed rate, years), set below
c = aadc.idouble


def bond(r, tau, a, b, s):
    """Vasicek zero bond P(t, t + tau) given r(t)"""
    Bt = (1.0 - math.exp(-a * tau)) / a
    lnA = (b - s * s / (2.0 * a * a)) * (Bt - tau) - s * s * Bt * Bt / (4.0 * a)
    return aadc.math.exp(lnA - Bt * r) if isinstance(r, aadc.idouble) else math.exp(lnA - Bt * r)


def bond_a(r, tau, b, s):
    """the same with the active parameters b, sigma (a fixed)"""
    Bt = (1.0 - math.exp(-A * tau)) / A
    lnA = (b - s * s * (1.0 / (2.0 * A * A))) * (Bt - tau) - s * s * (Bt * Bt / (4.0 * A))
    return aadc.math.exp(lnA - r * Bt)


def _swaps():
    global SWAPS
    if SWAPS is None:
        SWAPS = [(nt, _par(T), T) for nt, T in _SW]
    return SWAPS


def portfolio(r, t, b, s):
    """value at time t of the remaining swaps (floating leg: a period that started before t is valued from t)"""
    v = c(0.0)
    for nt, k, T in _swaps():
        for j in range(1, T + 1):
            tj = float(j)
            if tj <= t + 1e-12:
                continue
            ts = max(tj - 1.0, t)
            p_s = bond_a(r, ts - t, b, s) if ts > t + 1e-12 else c(1.0)
            p_e = bond_a(r, tj - t, b, s)
            v = v + nt * (p_s - p_e - k * 1.0 * p_e)
    return v


def record(smooth=None):
    """the tape; smooth=eps: every MTA test replaced by a logistic of width eps x MTA (the smoothing baseline)"""
    fn = aadc.Functions(); fn.start_recording(register_switches=None if smooth else aadc.SWITCH_JUMP)
    sig = lambda x: 1.0 / (1.0 + aadc.math.exp(-x * (1.0 / (smooth * MTA))))
    s = c(SIG); a_s = s.mark_as_input()
    r = c(R0); a_r = r.mark_as_input()
    b = c(B); a_b = b.mark_as_input()
    h = c(HAZ); a_h = h.mark_as_input()
    n = YEARS * STEPS_PER_YEAR; dt = 1.0 / STEPS_PER_YEAR
    z = [c(0.0) for _ in range(n)]; za = [q.mark_as_input() for q in z]
    e1 = math.exp(-A * dt); sd = math.sqrt((1.0 - e1 * e1) / (2.0 * A))
    coll, disc_int, cva = c(0.0), c(0.0), c(0.0)
    q_prev = c(1.0)
    for k in range(n):
        disc_int = disc_int + r * dt
        r = r * e1 + b * (1.0 - e1) + s * sd * z[k]
        t = (k + 1) * dt
        v = portfolio(r, t, b, s)
        up = aadc.math.max(v - coll - TH_UP, c(0.0))
        coll = coll + (up * sig(up - MTA) if smooth else aadc.iif(up < MTA, c(0.0), up))
        dn = aadc.math.min(v - coll - TH_DN, c(0.0))
        coll = coll + (dn * sig(-MTA - dn) if smooth else aadc.iif(dn > -MTA, c(0.0), dn))
        q = aadc.math.exp(-h * t)
        cva = cva + (1.0 - REC) * aadc.math.exp(-disc_int) * aadc.math.max(v - coll, c(0.0)) * (q_prev - q)
        q_prev = q
    rC = cva.mark_as_output(); fn.stop_recording()
    th = [a_s, a_r, a_b, a_h]
    return fn, rC, za, th, {a_s: SIG, a_r: R0, a_b: B, a_h: HAZ}


NAMES = ["dV/dsigma", "dV/dr0", "dV/db", "dV/dh"]


def tape(smooth=None):
    """the benchmark interface of benchmarks/*_paths*.py"""
    fn, rC, za, th, thv = record(smooth)
    return dict(fn=fn, rP=rC, za=za, th=th, thv=thv, names=NAMES, defaults=[])


if __name__ == "__main__":
    names = ["dV/dsigma", "dV/dr0", "dV/db", "dV/dh"]
    fn, rC, za, th, thv = record()
    print(f"tape: {len(za)} normals, {len(fn.cmp_switches())} MTA tests on the tape", flush=True)
    res = {}
    for label, kw in (("correction, one root per pair", dict(all_roots=None)), ("correction, all roots", dict(all_roots=True))):
        d = CorrectionDriverVec2(fn, rC, za, th, num_threads=THREADS, **kw)
        with contextlib.redirect_stdout(io.StringIO()):
            d.precompute_directions(thv)
        est, tt, cnt = [], 0.0, []
        for k in range(R):
            Z = np.random.default_rng(100 + k).standard_normal((N, len(za)))
            t0 = time.perf_counter()
            with contextlib.redirect_stdout(io.StringIO()):
                o = d.run(Z)
            tt += time.perf_counter() - t0; est.append(np.asarray(o["total"]))
            cnt.append([o["jump_cascade"], o["fake_root"], o["jump_unresolved"], o.get("roots_found", 0)])
        est = np.array(est); res[label] = (est.mean(0), est.std(0, ddof=1) / math.sqrt(R), tt / R, np.mean(cnt, 0),
                                          sum(n > 1e-15 for _, n in d.directions))
    compile_tape(fn)
    H = {th[0]: 0.0005, th[1]: 0.0005, th[2]: 0.0005, th[3]: 0.0005}
    rng = np.random.default_rng(20261130); acc = {(a, s): [0.0, 0.0] for a in th for s in (1, 2)}; n = 0
    while n < M_BUMP:
        Zb = rng.standard_normal((65536, len(za))); base = {a: np.ascontiguousarray(Zb[:, j]) for j, a in enumerate(za)}
        for a in th:
            for s in (1, 2):
                v = []
                for sg in (1, -1):
                    inp = dict(base); inp.update(thv); inp[a] = thv[a] + sg * s * H[a]
                    v.append(np.asarray(aadc.evaluate(funcs=fn, request={rC: []}, inputs=inp, workers=THREADS)[0][rC]))
                g = (v[0] - v[1]) / (2 * s * H[a]); acc[(a, s)][0] += g.sum(); acc[(a, s)][1] += (g * g).sum()
        n += len(Zb)
    print(f"\nCVA of a collateralised swap portfolio, {R} x {N} paths; CRN central bump on {n} paths (steps h, 2h)")
    for k, a in enumerate(th):
        bm = [(acc[(a, s)][0] / n, math.sqrt((acc[(a, s)][1] / n - (acc[(a, s)][0] / n) ** 2) / n)) for s in (1, 2)]
        line = f"{names[k]:10s} bump {bm[0][0]:+.5f}±{bm[0][1]:.5f} / {bm[1][0]:+.5f}±{bm[1][1]:.5f}"
        for label, (m, se, _, _, _) in res.items():
            line += f" | {label}: {m[k]:+.5f}±{se[k]:.5f} ({(m[k] - bm[0][0]) / math.hypot(se[k], bm[0][1]):+.1f}σ)"
        print(line)
    for label, (_, _, t, cn, nd) in res.items():
        print(f"{label}: {t:.1f}s per estimate; indicators with a direction {nd}; per estimate: cascades {cn[0]:.0f}, "
              f"fake roots {cn[1]:.0f}, unresolved {cn[2]:.0f}, roots (all-roots mode) {cn[3]:.0f}")
