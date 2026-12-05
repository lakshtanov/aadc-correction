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
