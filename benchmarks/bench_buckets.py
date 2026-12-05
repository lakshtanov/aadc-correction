"""bench_buckets.py -- bucketed versions of benchmarks 1 and 2: many Greeks, as a risk report has them.

  b1b  the down-and-out call of benchmark 1 (GBM, 50 dates) with a term structure of volatility: sigma_b on 10 buckets
       of 5 steps each; Greeks: delta and the 10 bucket vegas (11).
  b2b  the 3-asset Phoenix of benchmark 2 (Heston, Alfonsi scheme): the full Heston risk of every asset -- S, v0, theta,
       kappa, xi, rho of each of the 3 assets (18 Greeks).
Each tape: dict(fn, rP, za, th, thv, names, groups, h, bridge_factors) as in bench_slides_benchmarks; `groups[k]` names
the risk group of Greek k. Accuracy target of a bucketed Greek: a fraction of the size of its group (the sum of |Greek|
over the group: the parallel risk), not of the bucket itself -- a bucket vega within 1% of the total vega.
smooth=eps: every indicator replaced by a logistic of width eps x the natural scale (the smoothing baseline)."""
import math
import numpy as np
import aadc
from bench_slides_benchmarks import _step

c = aadc.idouble


def tape_b1b(smooth=None):
    S0, K, B, SIG, r, T, N, NB = 100.0, 90.0, 80.0, 0.25, 0.05, 1.0, 50, 10
    dt = T / N; per = N // NB
    H = _step(smooth, S0 * SIG * math.sqrt(dt))
    fn = aadc.Functions(); fn.start_recording(register_switches=aadc.SWITCH_JUMP)
    S = c(S0); aS = S.mark_as_input()
    vols = [c(SIG) for _ in range(NB)]; av = [v.mark_as_input() for v in vols]
    Z = [c(0.0) for _ in range(N)]; za = [z.mark_as_input() for z in Z]
    logS, alive = aadc.math.log(S), c(1.0)
    for j in range(N):
        vol = vols[j // per]
        logS = logS + (c(r) - c(0.5) * vol * vol) * c(dt) + vol * c(math.sqrt(dt)) * Z[j]
        alive = alive * H(aadc.math.exp(logS) - c(B))
    P = alive * aadc.math.max(aadc.math.exp(logS) - c(K), c(0.0)) * c(math.exp(-r * T))
    rP = P.mark_as_output(); fn.stop_recording()
    th = [aS] + av
    thv = {aS: S0}; thv.update({a: SIG for a in av})
    names = ["dV/dS0"] + [f"dV/dsigma_{b + 1}" for b in range(NB)]
    groups = ["delta"] + ["vega"] * NB
    h = [(0.5, 1.0)] + [(0.0025, 0.005)] * NB
    return dict(fn=fn, rP=rP, za=za, th=th, thv=thv, names=names, groups=groups, h=h, bridge_factors=[list(range(N))])


def tape_b2b(smooth=None):
    NA, S0, VOL = 3, [100.0] * 3, [0.20, 0.25, 0.22]
    V0 = [v * v for v in VOL]; THETA = list(V0); KAPPA = [2.0] * 3; XI = [0.3, 0.35, 0.32]
    RHO_SV = [-0.7, -0.65, -0.7]; CORR, R, T, NOBS = 0.5, 0.03, 2.0, 8
    CB, AB, CR, NOT = 0.70, 1.00, 0.05, 100.0
    dt = T / NOBS
    H = _step(smooth, VOL[0] * math.sqrt(dt))
    L = np.linalg.cholesky(np.full((NA, NA), CORR) + (1 - CORR) * np.eye(NA))
    fn = aadc.Functions(); fn.start_recording(register_switches=aadc.SWITCH_JUMP)
    par = {}
    def inp(name, v):
        x = c(v); par[name] = (x.mark_as_input(), v); return x
    S = [inp(f"S{a + 1}", S0[a]) for a in range(NA)]
    v0 = [inp(f"v0_{a + 1}", V0[a]) for a in range(NA)]
    th_ = [inp(f"theta_{a + 1}", THETA[a]) for a in range(NA)]
    ka_ = [inp(f"kappa_{a + 1}", KAPPA[a]) for a in range(NA)]
    xi_ = [inp(f"xi_{a + 1}", XI[a]) for a in range(NA)]
    rh_ = [inp(f"rho_{a + 1}", RHO_SV[a]) for a in range(NA)]
    Z = [c(0.0) for _ in range(2 * NA * NOBS)]; za = [z.mark_as_input() for z in Z]
    logS = [aadc.math.log(s) for s in S]
    y = [aadc.math.sqrt(v) for v in v0]
    payoff, alive = c(0.0), c(1.0)
    for d in range(NOBS):
        zs_ind = [Z[2 * NA * d + 2 * a] for a in range(NA)]
        zv = [Z[2 * NA * d + 2 * a + 1] for a in range(NA)]
        zs = []
        for a in range(NA):
            q = c(0.0)
            for b in range(a + 1):
                q = q + c(L[a, b]) * zs_ind[b]
            zs.append(q)
        for a in range(NA):
            ka, xi, rho = ka_[a], xi_[a], rh_[a]
            w = rho * zs[a] + aadc.math.sqrt(c(1.0) - rho * rho) * zv[a]
            sv, vp = y[a], y[a] * y[a]
            aa = y[a] + c(0.5 * math.sqrt(dt)) * xi * w
            cc = c(1.0) + c(0.5 * dt) * ka
            y[a] = (aa + aadc.math.sqrt(aa * aa + c(4.0 * dt) * cc * (c(0.5) * th_[a] * ka - c(0.125) * xi * xi))) / (c(2.0) * cc)
            logS[a] = logS[a] + (c(R) - c(0.5) * vp) * c(dt) + sv * c(math.sqrt(dt)) * zs[a]
        perf = [aadc.math.exp(logS[a]) / c(S0[a]) for a in range(NA)]       # fixing = S0, a contract constant
        worst = perf[0]
        for a in range(1, NA):
            worst = aadc.iif(perf[a] < worst, perf[a], worst)
        df = math.exp(-R * (d + 1) * dt)
        payoff = payoff + alive * H(worst - c(CB)) * c(CR * NOT * df)
        if d < NOBS - 1:
            ac = H(worst - c(AB))
            payoff = payoff + alive * ac * c(NOT * df)
            alive = alive * (c(1.0) - ac)
    payoff = payoff + alive * c(NOT * math.exp(-R * T))
    rP = payoff.mark_as_output(); fn.stop_recording()
    keys = list(par)
    th = [par[k][0] for k in keys]; thv = {par[k][0]: par[k][1] for k in keys}
    names = [f"dV/d{k}" for k in keys]
    groups = ["S" if k.startswith("S") else k.split("_")[0] for k in keys]
    rel = {"S": 0.005, "v0": 0.01, "theta": 0.01, "kappa": 0.01, "xi": 0.01, "rho": 0.01}
    h = [(rel[g] * abs(par[k][1]), 2 * rel[g] * abs(par[k][1])) for k, g in zip(keys, groups)]
    bridge_factors = [[2 * NA * d + 2 * a + k for d in range(NOBS)] for a in range(NA) for k in (0, 1)]
    return dict(fn=fn, rP=rP, za=za, th=th, thv=thv, names=names, groups=groups, h=h, bridge_factors=bridge_factors)


# ── B5b: the range accrual of benchmark 5 with a bucketed initial forward curve ────────────────────────────────────────
NB5 = 15                                         # monthly forward buckets on [0, 1.25]: the 3M rate looks to t + 0.25


def _bucket_weights(t0, t1):
    """overlap of [t0, t1] with the monthly buckets [b/12, (b+1)/12): int_t0^t1 f = sum_b w_b f_b"""
    w = np.zeros(NB5)
    for b in range(NB5):
        lo, hi = b / 12.0, (b + 1) / 12.0
        w[b] = max(0.0, min(t1, hi) - max(t0, lo))
    return w


def tape_b5b(markup=True, smooth=None, event=False, declare=False):
    """benchmark 5 with f(0, t) = f_b on monthly buckets (all = R0 by default). Inputs: f_1..f_15, sigma_r, lambda0,
    sigma_lambda, then the normals z_r (N), z_lambda (N), z_E. markup: CoxDefault (coins) as benchmark 5; event: the
    default declared as an AccumulatorEvent (the hybrid δ + event time, bench_event_time.record_lgm), declare: with
    its threshold normal. Greeks: the 15 curve buckets, sigma_r, lambda0."""
    import bench_lgm_range_accrual as LGM
    from coins import CoxDefault
    N, dt, DATE_STEPS, QUARTER = LGM.N, LGM.dt, LGM.DATE_STEPS, LGM.QUARTER
    R0, A_MR, SIG_R, TAU, LAM0, KAP_L, THE_L, RHO_RL, SIG_L = LGM.R0, LGM.A_MR, LGM.SIG_R, LGM.TAU, LGM.LAM0, LGM.KAP_L, LGM.THE_L, LGM.RHO_RL, LGM.SIG_L
    REC, NOTIONAL, CPN_Q, LO, HI = LGM.REC, LGM.NOTIONAL, LGM.CPN_Q, LGM.LO, LGM.HI
    H_def, H_r = LGM.step_fn(smooth, "default"), LGM.step_fn(smooth, "rate")
    fn = aadc.Functions(); fn.start_recording(register_switches=None if smooth else aadc.SWITCH_JUMP)
    f = [c(R0) for _ in range(NB5)]; af = [x.mark_as_input() for x in f]
    sr = c(SIG_R); a_sr = sr.mark_as_input()
    l0 = c(LAM0); a_l0 = l0.mark_as_input()
    sl = c(SIG_L); a_sl = sl.mark_as_input()
    z = [c(0.0) for _ in range(2 * N + 1)]; za = [q.mark_as_input() for q in z]
    zr, zl, zE = z[:N], z[N:2 * N], z[2 * N]
    one, zero = c(1.0), c(0.0)
    a = A_MR
    E = -aadc.math.log(aadc.math.cdf_normal(-zE))
    ea, B = math.exp(-a * dt), (1 - math.exp(-a * TAU)) / a
    ou_sd = math.sqrt((1 - math.exp(-2 * a * dt)) / (2 * a))
    x, logD, y, Lam, alive, P, acc = zero, zero, aadc.math.sqrt(l0), zero, one, zero, zero
    rl, cA = math.sqrt(1 - RHO_RL ** 2), 1.0 + 0.5 * KAP_L * dt
    dflt = CoxDefault() if (markup and not event) else None
    if event:
        from event_time import AccumulatorEvent
        ev = AccumulatorEvent("default", threshold_normal=za[2 * N] if declare else None)
    def lin(w):                                   # sum_b w_b f_b over the nonzero weights
        s = zero
        for b in np.nonzero(w)[0]:
            s = s + c(float(w[b])) * f[b]
        return s
    for k in range(1, N + 1):
        t_prev, t = (k - 1) * dt, k * dt
        f_prev = f[min(int(t_prev * 12 + 1e-12), NB5 - 1)]                    # f(0, t_prev): its monthly bucket
        r_prev = f_prev + sr * sr / c(2 * a * a) * c((1 - math.exp(-a * t_prev)) ** 2) + x
        logD = logD - r_prev * c(dt)
        lam = y * y
        w = c(0.5 * math.sqrt(dt)) * sl * (c(RHO_RL) * zr[k - 1] + c(rl) * zl[k - 1])
        yy = y + w
        y = (yy + aadc.math.sqrt(yy * yy + c(4.0 * cA * dt) * (c(0.5 * KAP_L * THE_L) - c(0.125) * sl * sl))) / c(2.0 * cA)
        x = x * c(ea) + sr * c(ou_sd) * zr[k - 1]
        D = aadc.math.exp(logD)
        pay_k = c(REC * NOTIONAL) * D
        if event:
            hit, first = ev.step(k, A_prev=Lam, rate=lam, dt=dt, threshold=E, alive=alive, pay=pay_k,
                                 normals=[za[k - 1], za[N + k - 1]], on_date=(k in DATE_STEPS),
                                 pay_prev=c(REC * NOTIONAL) if k == 1 else None)
            P = P + first * pay_k
        else:
            hit = (dflt.step(k, A_prev=Lam, rate=lam, dt=dt, threshold=E, alive=alive, pay=pay_k, on_date=(k in DATE_STEPS))
                   if markup else H_def(Lam + lam * c(dt) - E))
            P = P + alive * hit * pay_k
        alive = alive * (one - hit)
        Lam = Lam + lam * c(dt)
        V = sr * sr * c((1 - math.exp(-2 * a * t)) / (2 * a))
        logP = -lin(_bucket_weights(t, t + TAU)) - c(B) * x - c(0.5 * B * B) * V - c(B / (2 * a * a) * (1 - math.exp(-a * t)) ** 2) * sr * sr
        L = (aadc.math.exp(-logP) - one) / c(TAU)
        if event:
            acc = acc + aadc.iif(L > c(LO), one, zero) * aadc.iif(L < c(HI), one, zero)
        else:
            acc = acc + H_r(L - c(LO)) * H_r(c(HI) - L)
        if k in DATE_STEPS:
            P = P + alive * c(CPN_Q * NOTIONAL / QUARTER) * acc * D
            acc = zero
    P = P + alive * c(NOTIONAL) * aadc.math.exp(logD)
    if dflt is not None:
        dflt.finalize()
    if event:
        ev.finalize()
    rP = P.mark_as_output(); fn.stop_recording()
    th = af + [a_sr, a_l0]
    thv = {a_: R0 for a_ in af}; thv.update({a_sr: SIG_R, a_l0: LAM0, a_sl: SIG_L})
    if dflt is not None:
        thv.update(dflt.zero_inputs())
    names = [f"dV/df_{b + 1}" for b in range(NB5)] + ["dV/dsigma_r", "dV/dlambda0"]
    groups = ["curve"] * NB5 + ["sigma_r", "lambda0"]
    h = [(0.0005, 0.001)] * NB5 + [(0.0005, 0.001), (0.004, 0.008)]
    out = dict(fn=fn, rP=rP, za=za, th=th, thv=thv, names=names, groups=groups, h=h, defaults=[dflt] if dflt is not None else [])
    if event:
        out["ev"] = ev
    return out
