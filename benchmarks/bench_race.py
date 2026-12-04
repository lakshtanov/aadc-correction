"""bench_race.py -- the calibration race (race.py) on benchmarks 1-6: which method it picks for an RMSE of TARGET on
all Greeks, its forecast, the calibration cost. Env: PRODUCTS (b1,b2,b3,credit,lgm,cva_csa), TARGET (0.01), BUDGET (10),
OUT (race_<target>.json)."""
import os, sys, io, time, json, math, contextlib, warnings
import numpy as np, aadc
D_ = os.path.dirname(os.path.abspath(__file__)); sys.path[:0] = [os.path.join(D_, ".."), D_, os.path.join(D_, "..", "examples")]
from correction_driver_vec2 import CorrectionDriverVec2
from aadc_extensions import compile_tape
from rqmc import active_subspace_rotation
from race import Candidate, race, _quiet
TARGET = float(os.environ.get("TARGET", "0.01")); BUDGET = float(os.environ.get("BUDGET", "10"))
PRODS = os.environ.get("PRODUCTS", "b1,b2,b3,credit,lgm,cva_csa").split(",")


def product(p):
    """tape, its smooth versions, Greek selection, delta options, eps grid, event-time driver factory"""
    if p in ("b1", "b2", "b3"):
        import bench_slides_benchmarks as SB
        mk = lambda smooth=None: getattr(SB, f"tape_{p}")(smooth=smooth)
        t = mk(); sel = list(range(len(t["names"]))); return t, mk, sel, {}, (0.01, 0.03, 0.1, 0.3, 1.0), None
    if p == "credit":
        import bench_cox_coins as P
        t = P.record(True); t["names"] = P.NAMES
        return t, (lambda smooth=None: P.record(False, smooth=smooth)), [2, 3, 0], dict(coins="auto"), (0.05, 0.1, 0.2, 0.5), "credit"
    if p == "lgm":
        import bench_lgm_range_accrual as P
        t = P.record(True); t["names"] = P.NAMES
        return t, (lambda smooth=None: P.record(False, smooth=smooth)), [0, 1, 2], dict(coins="auto", indicator_threads=8), (0.3, 1.0, 2.0, 5.0), "lgm"
    import example_cva_csa as X
    t = X.tape(); t["names"] = X.NAMES
    return t, (lambda smooth=None: X.tape(smooth=smooth)), [0, 1, 3], dict(all_roots=True), (0.1, 0.3, 1.0), None


def inputs(t, Z):
    inp = {a: np.ascontiguousarray(Z[:, j]) for j, a in enumerate(t["za"])}; inp.update(t["thv"]); return inp


results = {}
for p in PRODS:
    t, mk, sel, dkw, eps_grid, ev = product(p)
    compile_tape(t["fn"]); th = [t["th"][k] for k in sel]; names = [t["names"][k] for k in sel]; d = len(t["za"])
    print(f"\n=== {p}: {len(t['za'])} inputs, Greeks {names}, target {TARGET:.1%}", flush=True)
    cands = []
    # delta
    t0 = time.perf_counter()
    drv = CorrectionDriverVec2(t["fn"], t["rP"], t["za"], t["th"], num_threads=10, defaults=t.get("defaults", []), **dkw)
    _quiet(drv.precompute_directions, t["thv"])
    cands.append(Candidate("delta", lambda Z, drv=drv: np.asarray(drv.run(Z)["total"])[sel], False, time.perf_counter() - t0))
    # smoothing
    for e in eps_grid:
        ts = mk(smooth=e); compile_tape(ts["fn"]); ths = [ts["th"][k] for k in sel]
        def est_s(Z, ts=ts, ths=ths):
            _, dd, _ = aadc.evaluate(funcs=ts["fn"], request={ts["rP"]: ths}, inputs=inputs(ts, Z), workers=10)
            return np.array([np.mean(dd[ts["rP"]][a]) for a in ths])
        cands.append(Candidate(f"smoothing eps={e:g}", est_s, True))
    # bump: one candidate per relative step (the forecast takes the best step per Greek afterwards)
    if len(sel) <= 4:
        def fwd(Z, a, val):
            inp = inputs(t, Z); inp[a] = val
            return np.asarray(aadc.evaluate(funcs=t["fn"], request={t["rP"]: []}, inputs=inp, workers=10)[0][t["rP"]]).mean()
        for r in (0.003, 0.01, 0.03, 0.1):
            def est_b(Z, r=r):
                out = []
                for a in th:
                    x = t["thv"][a]; h = r * (abs(x) if x != 0 else 1e-2)
                    out.append((fwd(Z, a, x + h) - fwd(Z, a, x - h)) / (2 * h))
                return np.array(out)
            cands.append(Candidate(f"bump r={r:g}", est_b, True, per_greek=True))
        def est_rich(Z):
            out = []
            for a in th:
                x = t["thv"][a]; h = 0.01 * (abs(x) if x != 0 else 1e-2)
                g1 = (fwd(Z, a, x + h) - fwd(Z, a, x - h)) / (2 * h); g2 = (fwd(Z, a, x + 2 * h) - fwd(Z, a, x - 2 * h)) / (4 * h)
                out.append(g1 - (g2 - g1) / 3)
            return np.array(out)
        cands.append(Candidate("bump, Richardson (referee if delta is too costly)", est_rich, True, per_greek=True))
    # event time (Kovalov-Naumann), on the event tape of the same product (same inputs)
    if ev:
        import bench_kn_paths as KN
        th_, hd = _quiet(KN.event_methods, ev)
        if len(th_["za"]) == d:
            h = hd["event-time 2nd order (quadrature)"]; idx = [th_["names"].index(n) for n in names]
            cands.append(Candidate("event time (Kovalov-Naumann), 2nd order", lambda Z, h=h, idx=idx: np.asarray(h.run(Z)["total"])[idx], True))
        else:
            print(f"  event tape has {len(th_['za'])} inputs, the main tape {d}: event time not raced", flush=True)
    # Sobol rotation (option B), its pilot cost
    t0 = time.perf_counter(); Q, _ = _quiet(active_subspace_rotation, t["fn"], t["rP"], t["za"], t["th"], t["thv"], n_pilot=512, num_threads=10)
    pilot = time.perf_counter() - t0
    tr = time.perf_counter()
    referee = "delta"
    best, table, G = race(cands, d, len(sel), TARGET, budget=BUDGET, sobol_Q=Q, sobol_pilot=pilot, referee=referee)
    if not any(r["method"] == "delta" and r["source"] != "-" for r in table):     # delta not calibrated: Richardson bump referee
        print("  delta too costly: re-running the race with the Richardson bump as the referee", flush=True)
        best, table, G = race([c for c in cands if c.name != "delta"], d, len(sel), TARGET, budget=BUDGET, sobol_Q=Q,
                              sobol_pilot=pilot, referee="bump, Richardson (referee if delta is too costly)")
        table += [dict(method="delta", source="-", time=float("inf"), note="too expensive to calibrate")]
    # bump: the best step per Greek (a Greek's own pair of replays); smoothing: the best eps per Greek costs one run
    # per eps used -- bounded by the sum over the Greeks of their runs
    K = len(sel)
    for src in ("MC", "Sobol"):
        extra = pilot if src == "Sobol" else 0.0
        rows = [r for r in table if r["method"].startswith("bump r=") and r["source"] == src]
        if rows:
            T = sum(min(r["N"][k] * r["t_path"] / K for r in rows) for k in range(K)) + extra
            table.append(dict(method="bump, step per Greek", source=src, time=T))
        rows = [r for r in table if r["method"].startswith("smoothing eps") and r["source"] == src and "N" in r]
        if rows:
            pick = [min(rows, key=lambda r: r["N"][k] * r["t_path"]) for k in range(K)]
            used = {}
            for k, r in enumerate(pick):
                used[r["method"]] = max(used.get(r["method"], 0.0), r["N"][k] * r["t_path"])
            table.append(dict(method="smoothing, eps per Greek", source=src, time=sum(used.values()) + extra,
                              eps=[r["method"].split("=")[1] for r in pick]))
    calib = time.perf_counter() - tr
    best = min((r for r in table if not r["method"].startswith("bump r=") and "Richardson" not in r["method"]), key=lambda r: r["time"])
    per_method = {}
    for r in table:
        if "Richardson" in r["method"]:
            continue
        m = "smoothing" if r["method"].startswith("smoothing") else "bump" if r["method"].startswith("bump") else r["method"]
        if r["time"] < per_method.get(m, (float("inf"), ""))[0]:
            per_method[m] = (r["time"], f"{r['method']}, {r['source']}")
    print(f"  -> picks {best['method']} ({best['source']}): forecast {best['time']:.3g} s; calibration {calib:.1f} s + Sobol pilot {pilot:.1f} s", flush=True)
    for m, (tt, lab) in sorted(per_method.items(), key=lambda kv: kv[1][0]):
        print(f"     {m:42s} {tt:10.3g} s  ({lab})", flush=True)
    results[p] = dict(names=names, G=G.tolist(), best=best, per_method={m: v for m, v in per_method.items()}, calibration=calib, pilot=pilot, table=table)
json.dump(results, open(os.environ.get("OUT", f"race_{TARGET:g}.json"), "w"), indent=1, default=float)
