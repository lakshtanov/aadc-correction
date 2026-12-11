"""
example_cancellable_swap.py -- a swap with the right to cancel is the full swap plus a Bermudan swaption into the
opposite swap; the two give the same price and the same Greeks, and the exercise boundary needs no correction.

Product: payer swap, notional 1, fixed rate K (at the money at t = 0), annual payments, 10 years; the payer may cancel
on every coupon date T_1..T_9 (the flows after T_i stop).
    A  the cancellable swap itself: the swap flows on every path until the cancellation;
    B  the full payer swap (closed form) + a Bermudan RECEIVER swaption, strike K, exercise T_i into the swap T_i..T_10.
Entering the receiver swap at tau cancels the rest of the payer swap, so on every path and for every exercise rule the
cash flows of A and B coincide: the prices agree in any model, and so does the optimal exercise rule.

Model: one-factor Gaussian short rate (Vasicek / Hull-White with constant parameters), dr = a (b - r) dt + sigma dW.
The pair (r_{T+1}, integral of r over [T, T+1]) is Gaussian and simulated exactly (two normals per year): no time
discretisation, so the closed-form swap of B and the simulated flows of A refer to the same model.
Exercise rule: Longstaff-Schwartz on separate policy paths (basis 1, V, ..., V^DEG, DEG = 3 by default, with V the closed-form
value of the remaining payer swap), then frozen; the pricing paths are independent (the price is that of the frozen rule).
On the tape each decision is an aadc.iif, a discontinuity for the correction driver.

Greeks dV/dr0 and dV/dsigma:
    pathwise AAD with the frozen rule; the δ-correction (boundary term of every exercise decision); and a central bump
    with common random numbers in which the rule is RE-ESTIMATED at the bumped parameters (the Greek of the price as a
    practitioner computes it). Envelope theorem: at the optimal rule the value is continuous across the boundary, so
    the boundary term vanishes; the δ-correction measures how close the estimated rule is to that.
Result (results/examples/example_cancellable_swap*.json/.log; prices on 2^20 paths, Greeks 8 x 2^14, bump 2^20):
    price A 0.046150 ± 0.000062, B 0.046070 ± 0.000048, A - B +0.8e-4 ± 1.0e-4 (B: 25% lower standard error);
    frozen rule, pathwise + correction: dV/dr0 A 4.2575 ± 0.0034, B 4.2569 ± 0.0051; dV/dsigma A 3.672 ± 0.009,
    B 3.651 ± 0.015 -- the identity holds for the Greeks too.
    The correction measures how far the estimated rule is from the optimal one (envelope theorem): degree 3, 2^17
    policy paths: A -0.062 / +0.081 (1.4% / 2.2% of the Greek), B -0.021 / +0.029; degree 5, 2^19 policy paths:
    A -0.027 / +0.033, B -0.0003 ± 0.004 / -0.0001 ± 0.006 -- zero: there the pathwise Greek alone is exact.
    The bump with the rule re-estimated: dV/dr0 4.26-4.28 (agrees), dV/dsigma 3.60-3.61 in every run, 0.6-1% below
    the frozen-rule Greek (2-3 s.e.): the regression rule moves with sigma -- the Greek of an estimator, not of the price.
Usage: OPENBLAS_NUM_THREADS=1 python examples/example_cancellable_swap.py   (THREADS=10, N_POL=2^17, N=2^14, R=8,
       N_BUMP=2^20, DEG=3)
"""
import sys, os, io, json, math, time, contextlib
import numpy as np
import aadc
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from correction_driver_vec2 import CorrectionDriverVec2
from aadc_extensions import compile_tape

THREADS, R, N = int(os.environ.get("THREADS", "10")), int(os.environ.get("R", "8")), int(os.environ.get("N", str(1 << 14)))
N_POL, N_BUMP = int(os.environ.get("N_POL", str(1 << 17))), int(os.environ.get("N_BUMP", str(1 << 20)))
A, B, SIG, R0 = 0.05, 0.03, 0.01, 0.03
NY = 10                                                    # years; exercise after the coupons of years 1..NY-1
H = {"r0": 0.0005, "sigma": 0.0005}                        # bump steps
c = aadc.idouble


def _exp(x):
    return aadc.math.exp(x) if isinstance(x, aadc.idouble) else np.exp(x)


def bond(r, tau, s):
    """Vasicek zero bond P(t, t + tau) given r(t); s = sigma (float, array or idouble)"""
    Bt = (1.0 - math.exp(-A * tau)) / A
    lnA = (B - s * s / (2.0 * A * A)) * (Bt - tau) - s * s * Bt * Bt / (4.0 * A)
    return _exp(lnA - Bt * r)


def swap_rem(r, i, K, s):
    """value at T_i of the remaining payer swap T_i..T_NY (floating leg = 1 - P(T_i, T_NY))"""
    v = 1.0 - bond(r, float(NY - i), s)
    for j in range(i + 1, NY + 1):
        v = v - K * bond(r, float(j - i), s)
    return v


def par_rate(r0, s):
    p = [bond(r0, float(j), s) for j in range(1, NY + 1)]
    return (1.0 - p[-1]) / sum(p)


K = par_rate(R0, SIG)


def step_coeffs(s):
    """exact one-year step of (r, integral r): r1 = b + (r - b) e + sr z1; I = b + (r - b) Bt + noise"""
    e = math.exp(-A); Bt = (1.0 - e) / A
    vr = s * s * (1.0 - e * e) / (2.0 * A)
    vi = s * s / (A * A) * (1.0 - 2.0 * Bt + (1.0 - e * e) / (2.0 * A))
    cv = s * s * (1.0 - e) ** 2 / (2.0 * A * A)
    return e, Bt, vr, vi, cv


def paths(Z, r0, s):
    """numpy: rates r_1..r_NY at the year ends and one-year integrals I_0..I_{NY-1}; Z (n, 2 NY)"""
    e, Bt, vr, vi, cv = step_coeffs(s)
    sr = math.sqrt(vr); rho = cv / math.sqrt(vr * vi); si = math.sqrt(vi)
    n = Z.shape[0]; r = np.full(n, r0); rs, Is = [], []
    for k in range(NY):
        z1, z2 = Z[:, 2 * k], Z[:, 2 * k + 1]
        I = B + (r - B) * Bt + si * (rho * z1 + math.sqrt(1.0 - rho * rho) * z2)
        r = B + (r - B) * e + sr * z1
        rs.append(r); Is.append(I)
    return rs, Is


DEG = int(os.environ.get("DEG", "3"))                      # degree of the Longstaff-Schwartz polynomial in V


def basis(v):
    return np.stack([v ** k for k in range(DEG + 1)], 1)


def lsm_policy(r0, s, Z):
    """Longstaff-Schwartz coefficients per exercise date for A (continuation of the cancellable swap) and B
    (continuation of the receiver swaption, regressed on in-the-money paths)"""
    rs, Is = paths(Z, r0, s)
    flow = [None] + [1.0 / bond(rs[j - 2] if j >= 2 else np.full(len(Z), r0), 1.0, s) - 1.0 - K for j in range(1, NY + 1)]
    V = [None] + [swap_rem(rs[i - 1], i, K, s) for i in range(1, NY)]
    # A: Y = value at T_i of the flows after T_i up to the cancellation
    yA = flow[NY] * np.exp(-Is[NY - 1]); betaA = {}
    for i in range(NY - 1, 0, -1):
        X = basis(V[i]); betaA[i] = np.linalg.lstsq(X, yA, rcond=None)[0]
        cont = X @ betaA[i]
        yA = np.where(cont < 0.0, 0.0, yA)                                  # cancelled: no flows after T_i
        yA = (flow[i] + yA) * np.exp(-Is[i - 1])                            # to T_{i-1}
    # B: option cash flow on exercise, -V(T_i)
    yB = np.zeros(len(Z)); betaB = {}
    for i in range(NY - 1, 0, -1):
        if i < NY - 1:
            yB = yB * np.exp(-Is[i])                                        # from T_{i+1} to T_i
        itm = -V[i] > 0.0; X = basis(V[i])
        betaB[i] = np.linalg.lstsq(X[itm], yB[itm], rcond=None)[0]
        ex = itm & (-V[i] > X @ betaB[i])
        yB = np.where(ex, -V[i], yB)
    return betaA, betaB


def price_np(r0, s, Z, betaA, betaB):
    """per-path values of A and B with the frozen rules (numpy); also the share of paths whose decisions differ"""
    rs, Is = paths(Z, r0, s); n = len(Z)
    D = np.ones(n); aliveA = np.ones(n); aliveB = np.ones(n); vA = np.zeros(n); opt = np.zeros(n); differ = np.zeros(n, bool)
    for j in range(1, NY + 1):
        rprev = rs[j - 2] if j >= 2 else np.full(n, r0)
        D = D * np.exp(-Is[j - 1])
        vA += aliveA * D * (1.0 / bond(rprev, 1.0, s) - 1.0 - K)
        if j < NY:
            V = swap_rem(rs[j - 1], j, K, s); X = basis(V)
            canc = (X @ betaA[j]) < 0.0
            ex = (-V > 0.0) & (-V > X @ betaB[j])
            differ |= (aliveA > 0) & (canc != ex)
            opt += aliveB * ex * D * (-V)
            aliveA = aliveA * (~canc); aliveB = aliveB * (~ex)
    swap0 = swap_rem(r0, 0, K, s)
    return vA, swap0 + opt, differ.mean()


def tape(betaA, betaB, which):
    """one path of A or B on the tape; inputs: 2 NY normals; parameters r0, sigma; decisions as aadc.iif"""
    fn = aadc.Functions(); fn.start_recording(register_switches=aadc.SWITCH_JUMP)
    r0 = c(R0); ar = r0.mark_as_input(); s = c(SIG); asg = s.mark_as_input()
    Z = [c(0.0) for _ in range(2 * NY)]; za = [z.mark_as_input() for z in Z]
    e = math.exp(-A); Bt = (1.0 - e) / A
    vr = s * s * c((1.0 - e * e) / (2.0 * A)); vi = s * s * c((1.0 - 2.0 * Bt + (1.0 - e * e) / (2.0 * A)) / (A * A))
    cv = s * s * c((1.0 - e) ** 2 / (2.0 * A * A))
    sr = aadc.math.sqrt(vr); si = aadc.math.sqrt(vi); rho = cv / (sr * si); rho2 = aadc.math.sqrt(c(1.0) - rho * rho)
    r = r0; D = c(1.0); alive = c(1.0); val = c(0.0) if which == "A" else swap_rem(r0, 0, K, s)
    for j in range(1, NY + 1):
        z1, z2 = Z[2 * (j - 1)], Z[2 * (j - 1) + 1]
        I = c(B) + (r - c(B)) * c(Bt) + si * (rho * z1 + rho2 * z2)
        flow = c(1.0) / bond(r, 1.0, s) - c(1.0 + K)                       # rate fixed at T_{j-1}, paid at T_j
        r = c(B) + (r - c(B)) * c(e) + sr * z1
        D = D * aadc.math.exp(-I)
        if which == "A":
            val = val + alive * D * flow
        if j < NY:
            V = swap_rem(r, j, K, s); bas = [c(1.0)]
            for _ in range(DEG):
                bas.append(bas[-1] * V)
            if which == "A":
                cont = sum((c(float(b)) * x for b, x in zip(betaA[j], bas)), c(0.0))
                alive = alive * aadc.iif(cont < c(0.0), c(0.0), c(1.0))
            else:
                cont = sum((c(float(b)) * x for b, x in zip(betaB[j], bas)), c(0.0))
                ex = aadc.iif(-V > c(0.0), aadc.iif(-V - cont > c(0.0), c(1.0), c(0.0)), c(0.0))
                val = val + alive * ex * D * (-V)
                alive = alive * (c(1.0) - ex)
    rP = val.mark_as_output(); fn.stop_recording()
    return dict(fn=fn, rP=rP, za=za, th=[ar, asg], thv={ar: R0, asg: SIG})


def main():
    out = dict(K=K, model=dict(a=A, b=B, sigma=SIG, r0=R0), years=NY)
    Zpol = np.random.default_rng(1).standard_normal((N_POL, 2 * NY))
    betaA, betaB = lsm_policy(R0, SIG, Zpol)
    Zb = np.random.default_rng(2).standard_normal((N_BUMP, 2 * NY))
    vA, vB, differ = price_np(R0, SIG, Zb, betaA, betaB)
    pr = {k: (float(v.mean()), float(v.std(ddof=1) / math.sqrt(len(v)))) for k, v in (("A", vA), ("B", vB))}
    d = vA - vB; out["price"] = dict(A=pr["A"], B=pr["B"], A_minus_B=(float(d.mean()), float(d.std(ddof=1) / math.sqrt(len(d)))),
                                     share_paths_decisions_differ=float(differ), swap_closed_form=float(swap_rem(R0, 0, K, SIG)))
    print(f"K = {K:.6f}; price on {N_BUMP:,} paths: A {pr['A'][0]:.6f} ± {pr['A'][1]:.6f}   B {pr['B'][0]:.6f} ± {pr['B'][1]:.6f}   "
          f"A − B {d.mean():+.2e} ± {d.std(ddof=1)/math.sqrt(len(d)):.1e}; decisions differ on {100*differ:.2f}% of paths", flush=True)
    # bump with the rule re-estimated at the bumped parameters (same policy and pricing normals)
    bump = {}
    for name, h in H.items():
        vals = []
        for sg in (1, -1):
            r0, s = (R0 + sg * h, SIG) if name == "r0" else (R0, SIG + sg * h)
            bA, bB = lsm_policy(r0, s, Zpol); a_, b_, _ = price_np(r0, s, Zb, bA, bB); vals.append((a_, b_))
        for k, idx in (("A", 0), ("B", 1)):
            g = (vals[0][idx] - vals[1][idx]) / (2 * h); bump[(name, k)] = (float(g.mean()), float(g.std(ddof=1) / math.sqrt(len(g))))
    out["bump_reestimated"] = {f"{n} {k}": v for (n, k), v in bump.items()}
    # pathwise + δ-correction on the tape, frozen rule
    for which in ("A", "B"):
        t = tape(betaA, betaB, which); compile_tape(t["fn"])
        with contextlib.redirect_stdout(io.StringIO()):
            drv = CorrectionDriverVec2(t["fn"], t["rP"], t["za"], t["th"], num_threads=THREADS, defaults=[])
            drv.precompute_directions(t["thv"])
        rows = []; t0 = time.perf_counter()
        for rr in range(R):
            Z = np.random.default_rng(100 + rr).standard_normal((N, 2 * NY))
            with contextlib.redirect_stdout(io.StringIO()):
                o = drv.run(Z)
            rows.append(dict(price=float(np.mean(o["price"])), pathwise=np.asarray(o["pathwise"]).tolist(),
                             correction=np.asarray(o["correction"]).tolist(), total=np.asarray(o["total"]).tolist()))
        el = (time.perf_counter() - t0) / R
        res = {}
        for key in ("pathwise", "correction", "total"):
            a = np.array([x[key] for x in rows]); res[key] = (a.mean(0).tolist(), (a.std(0, ddof=1) / math.sqrt(R)).tolist())
        pv = np.array([x["price"] for x in rows]); res["price"] = (float(pv.mean()), float(pv.std(ddof=1) / math.sqrt(R)))
        res["time_per_estimate"] = el; res["n_switches"] = drv.n_ind; out[f"tape_{which}"] = res
        print(f"\n{which}: price {res['price'][0]:.6f} ± {res['price'][1]:.6f} ({R} x {N:,} paths, {drv.n_ind} switches, {el:.1f} s per estimate)", flush=True)
        for k, name in enumerate(("dV/dr0", "dV/dsigma")):
            pw, cr, tt = (res[x][0][k] for x in ("pathwise", "correction", "total")); se = res["total"][1][k]; bm = bump[(list(H)[k], which)]
            print(f"  {name:10s} pathwise {pw:+.5f}  correction {cr:+.5f} ± {res['correction'][1][k]:.5f}  total {tt:+.5f} ± {se:.5f}   "
                  f"bump (rule re-estimated) {bm[0]:+.5f} ± {bm[1]:.5f}", flush=True)
    json.dump(out, open(os.environ.get("OUT", "example_cancellable_swap.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
