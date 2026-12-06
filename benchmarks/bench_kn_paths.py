"""
bench_kn_paths.py -- the Kovalov-Naumann methods on the accuracy grids of benchmarks 1-5, for the tables "paths and time
to a given accuracy" (benchmarks/make_accuracy_tables.py). For every product and method: N = 2^M_LO .. 2^M_HI, R
repetitions, MC and Sobol (option B, 512 pilot paths); mean / std / time per estimate. RMSE (incl. bias) is formed by
the table builder against the reference paths_<product>.json of benchmarks/bench_paths_for_accuracy.py (REF_DIR).

Methods: GVA-local (gva_drivers.GVALocal; s grid S_FRACS -- the best s per Greek and target is an oracle in its favour,
its calibration cost is reported), GVA-integral (slice along a coordinate axis); benchmarks 4 and 5 also the event-time
correction (event_time.EventTimeDriver, monitoring="continuous"): 1st order (drift surrogate), 2nd order by Stein, 2nd
order by 1-D quadrature, each with the delta correction on the other discontinuities.
Output: OUT_DIR/kn_<product><OUT_SUFFIX>.json (rows keyed "<method> + MC|Sobol"; GVA-local rows carry eps = s).

Usage: OPENBLAS_NUM_THREADS=1 REF_DIR=<folder> python benchmarks/bench_kn_paths.py
       (CASES=b1,b2,b3,credit,lgm; S_FRACS=0.01,0.03,0.1,0.3; SKIP_EVENT=1; GRID=b1:10:17:16,... to override)
"""
import os, sys, io, json, time, traceback, contextlib, warnings
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..")); sys.path.insert(0, os.path.dirname(__file__))
import numpy as np
from rqmc import CorrectionDriverRQMC
from gva_drivers import GVALocal, gva_integral

REF_DIR = os.environ.get("REF_DIR", "."); OUT_DIR = os.environ.get("OUT_DIR", ".")
S_FRACS = [float(x) for x in os.environ.get("S_FRACS", "0.01,0.03,0.1,0.3").split(",")]
GRID = {"b5b": (8, 10, 8), "b1b": (10, 17, 16), "b2b": (10, 17, 16), "b1": (10, 17, 16), "b2": (10, 17, 16), "b3": (10, 17, 16), "credit": (10, 15, 16), "lgm": (8, 10, 8)}
for g in filter(None, os.environ.get("GRID", "").split(",")):
    p, a, b, r = g.split(":"); GRID[p] = (int(a), int(b), int(r))


def tape(prod):
    if prod in ("b1b", "b2b"):
        import bench_buckets as BK
        return getattr(BK, f"tape_{prod}")()
    if prod == "b5b":
        import bench_buckets as BK
        return BK.tape_b5b(markup=False)
    if prod in ("b1", "b2", "b3"):
        import bench_slides_benchmarks as SB
        return getattr(SB, f"tape_{prod}")()
    if prod == "credit":
        import bench_cox_coins as C
        return dict(C.record(False), names=C.NAMES)
    import bench_lgm_range_accrual as L
    return dict(L.record(False), names=L.NAMES)


def event_methods(prod):
    """the event-time correction (1st / 2nd order) on the event tapes of benchmarks 4 and 5 (bench_event_time.py)"""
    from event_time import EventTimeDriver
    import bench_event_time as BE
    if prod == "b5b":
        import bench_buckets as BK
        tb = BK.tape_b5b(event=True); fn, rP, za, th, thv, ev, names = tb["fn"], tb["rP"], tb["za"], tb["th"], tb["thv"], tb["ev"], tb["names"]
    elif prod == "credit":
        fn, rP, za, th, thv, ev = BE.record_credit(); names = BE.CA.NAMES
    else:
        fn, rP, za, th, thv, ev = BE.record_lgm(); names = BE.LGM.NAMES
    out = {}
    for nm, gen in (("event-time 1st order (drift)", "drift"), ("event-time 2nd order (Stein)", "stein"),
                    ("event-time 2nd order (quadrature)", "quadrature1d")):
        h = EventTimeDriver(fn, rP, za, th, events=[ev], monitoring="continuous", generator=gen, indicator_threads=8)
        with contextlib.redirect_stdout(io.StringIO()):
            h.precompute_directions(thv)
        out[nm] = h
    t = dict(fn=fn, rP=rP, za=za, th=th, thv=dict(out[list(out)[0]].theta_values), names=names)
    return t, out


def grid_rows(t, drivers, q, idx, mlo, mhi, R, label_eps=None):
    rows = {}
    for m, d in drivers.items():
        for src in ("MC", "Sobol"):
            key = f"{m} + {src}"; rows[key] = []
            for e in range(mlo, mhi + 1):
                N = 2 ** e; est, tt = [], 0.0
                for r in range(R):
                    Z = np.random.default_rng(10_000 * e + r).standard_normal((N, len(t["za"]))) if src == "MC" else q.sample(N, r)
                    t0 = time.perf_counter()
                    with contextlib.redirect_stdout(io.StringIO()), warnings.catch_warnings():
                        warnings.simplefilter("ignore"); o = d.run(Z)
                    tt += time.perf_counter() - t0; est.append(np.asarray(o["total"])[idx])
                est = np.array(est)
                row = dict(N=N, mean=est.mean(0).tolist(), std=est.std(0, ddof=1).tolist(), time=tt / R, R=R)
                if label_eps is not None and m in label_eps:
                    row["eps"] = label_eps[m]
                rows[key].append(row)
                print(f"  {key} N=2^{e}: mean " + " ".join(f"{x:+.5g}" for x in est.mean(0)) + "  std " +
                      " ".join(f"{x:.3g}" for x in est.std(0, ddof=1)) + f"  {tt/R:.2f}s", flush=True)
    return rows


if __name__ == "__main__":
    only = os.environ.get("CASES")
    for prod in ("b1", "b3", "b2", "credit", "lgm", "b1b", "b2b", "b5b"):
        if only and prod not in only.split(","):
            continue
        try:
            ref = json.load(open(os.path.join(REF_DIR, f"paths_{prod}.json"))); mlo, mhi, R = GRID[prod]
            t = tape(prod); idx = [t["names"].index(nm) for nm in ref["names"]]
            gs = [sw.g for sw in t["fn"].cmp_switches()]
            q = CorrectionDriverRQMC(t["fn"], t["rP"], t["za"], t["th"], num_threads=10, pilot_seed=999, n_pilot=512, coins="off")
            with contextlib.redirect_stdout(io.StringIO()):
                q.precompute_directions(t["thv"])
            drv, epsmap = {}, {}
            for sf in ([] if os.environ.get("SKIP_GVA") else S_FRACS):          # SKIP_GVA=1: the event-time rows only
                g = GVALocal(t["fn"], t["rP"], gs, t["za"], t["th"], s_frac=sf, num_threads=10); g.precompute_directions(t["thv"])
                drv[f"GVA-local s={sf}"] = g; epsmap[f"GVA-local s={sf}"] = sf
            with contextlib.redirect_stdout(io.StringIO()):
                if not os.environ.get("SKIP_GVA"):
                    drv["GVA-integral (axis)"] = gva_integral(t["fn"], t["rP"], t["za"], t["th"], t["thv"], num_threads=10)
            print(f"\n=== {prod}: GVA, N=2^{mlo}..2^{mhi}, R={R}", flush=True)
            rows = grid_rows(t, drv, q, idx, mlo, mhi, R, epsmap)
            extra = {}
            if prod in ("credit", "lgm", "b5b") and not os.environ.get("SKIP_EVENT"):
                th_, hdrv = event_methods(prod)
                idx_h = [th_["names"].index(nm) for nm in ref["names"]]
                qh = CorrectionDriverRQMC(th_["fn"], th_["rP"], th_["za"], th_["th"], num_threads=10, pilot_seed=999, n_pilot=512)
                with contextlib.redirect_stdout(io.StringIO()):
                    qh.precompute_directions(th_["thv"])
                print(f"\n=== {prod}: event-time (Kovalov-Naumann), N=2^{mlo}..2^{mhi}, R={R}", flush=True)
                rows.update(grid_rows(th_, hdrv, qh, idx_h, mlo, mhi, R))
                extra["pilot_time_event"] = qh.rotation_time            # the rotation of the event tape (hybrid rows)
            from provenance import provenance
            json.dump(dict(product=prod, names=ref["names"], ref=ref["greek"], R=R, rows=rows, pilot_time=q.rotation_time,
                           provenance=provenance(), **extra),
                      open(os.path.join(OUT_DIR, f"kn_{prod}{os.environ.get('OUT_SUFFIX', '')}.json"), "w"), indent=1)
        except Exception:
            print(f"\n=== {prod}: FAILED\n" + traceback.format_exc(), flush=True)
