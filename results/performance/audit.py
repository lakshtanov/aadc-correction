"""Audit of the timings: per benchmark and method, one estimate on N paths after a warm-up: wall time, CPU time of the
process (all threads), effective cores = CPU / wall, and the cost per path against a plain forward and a plain
forward+reverse (AAD) of the same tape. Env: PRODUCTS (b1,b2,b3,credit,lgm,cva_csa,timer)."""
import os, sys, io, time, json, contextlib, warnings
H = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."); sys.path[:0] = [H, H + "/benchmarks", H + "/examples"]
import numpy as np, aadc
from aadc_extensions import compile_tape
from correction_driver_vec2 import CorrectionDriverVec2
from gva_drivers import GVALocal, gva_integral
from event_time import EventTimeDriver
OUT = {}

def clock(f, *a):
    with contextlib.redirect_stdout(io.StringIO()), warnings.catch_warnings():
        warnings.simplefilter("ignore"); f(*a)                     # warm-up
        runs = []
        for _ in range(int(os.environ.get("REPS", "3"))):             # the median of 3 timed runs (shared machine)
            c0 = os.times(); w0 = time.perf_counter(); f(*a); w = time.perf_counter() - w0; c1 = os.times()
            runs.append((w, (c1.user - c0.user) + (c1.system - c0.system)))
    runs.sort(); return runs[len(runs) // 2]

def report(prod, name, N, w, cpu, base):
    rec = dict(N=N, wall=w, cpu=cpu, cores=cpu / w, wall_us_path=1e6 * w / N, cpu_us_path=1e6 * cpu / N,
               x_aad_cpu=(cpu / N) / base if base else None)
    OUT.setdefault(prod, {})[name] = rec
    print(f"{prod:8s} {name:44s} N={N:6d} wall {w:8.3f}s  cpu {cpu:8.2f}s  cores {cpu/w:5.1f}  "
          f"cpu/path {1e6*cpu/N:9.1f}us" + (f"  x{(cpu/N)/base:7.1f} AAD" if base else ""), flush=True)

def base_rows(prod, t, N, d, th):
    compile_tape(t["fn"]); Z = np.random.default_rng(1).standard_normal((N, d))
    inp = {a: np.ascontiguousarray(Z[:, j]) for j, a in enumerate(t["za"])}; inp.update(t["thv"])
    w, c = clock(lambda: aadc.evaluate(funcs=t["fn"], request={t["rP"]: []}, inputs=inp, workers=10)); report(prod, "forward only (10 workers)", N, w, c, None)
    w, c = clock(lambda: aadc.evaluate(funcs=t["fn"], request={t["rP"]: th}, inputs=inp, workers=10)); report(prod, "forward + reverse = AAD (10 workers)", N, w, c, None)
    return c / N, Z

def drv_row(prod, name, d, Z, base):
    w, c = clock(d.run, Z); report(prod, name, len(Z), w, c, base)

PRODS = os.environ.get("PRODUCTS", "b1,b3,b2,credit,lgm,cva_csa,timer").split(",")
NS = dict(b1=1 << 14, b2=1 << 13, b3=1 << 14, credit=1 << 13, lgm=1 << 9, cva_csa=1 << 8, timer=1 << 13)
for prod in PRODS:
    N = NS[prod]
    if prod in ("b1", "b2", "b3", "credit", "lgm"):
        if prod in ("b1", "b2", "b3"):
            import bench_slides_benchmarks as SB; mk = lambda smooth=None: getattr(SB, f"tape_{prod}")(smooth=smooth)
            t = mk(); kw = {}; eps = {"b1": 0.1, "b2": 0.3, "b3": 0.1}[prod]
        elif prod == "credit":
            import bench_cox_coins as P; t = P.record(True); kw = dict(coins="auto"); mk = lambda smooth=None: P.record(False, smooth=smooth); eps = 0.2
        else:
            import bench_lgm_range_accrual as P; t = P.record(True); kw = dict(coins="auto", indicator_threads=8); mk = lambda smooth=None: P.record(False, smooth=smooth); eps = 2.0
        t.setdefault("defaults", [])
        base, Z = base_rows(prod, t, N, len(t["za"]), t["th"])
        it0 = kw.get("indicator_threads", 3)
        for it in sorted({it0, 1}, reverse=True):
            d = CorrectionDriverVec2(t["fn"], t["rP"], t["za"], t["th"], num_threads=10, defaults=t["defaults"], **dict(kw, indicator_threads=it))
            with contextlib.redirect_stdout(io.StringIO()): d.precompute_directions(t["thv"])
            drv_row(prod, f"delta-correction, indicator_threads={it}" + (" (tables)" if it == it0 else ""), d, Z, base)
        ts = mk(smooth=eps); compile_tape(ts["fn"])
        inp = {a: np.ascontiguousarray(Z[:, j]) for j, a in enumerate(ts["za"])}; inp.update(ts["thv"])
        w, c = clock(lambda: aadc.evaluate(funcs=ts["fn"], request={ts["rP"]: ts["th"]}, inputs=inp, workers=10)); report(prod, f"smoothing eps={eps} (AAD on the smooth tape)", N, w, c, base)
        import bench_kn_paths as KN
        tk = KN.tape(prod); gs = [sw.g for sw in tk["fn"].cmp_switches()]
        g = GVALocal(tk["fn"], tk["rP"], gs, tk["za"], tk["th"], s_frac=0.1, num_threads=10); g.precompute_directions(tk["thv"])
        drv_row(prod, "GVA-local s=0.1 (Naumann)", g, Z, base)
        with contextlib.redirect_stdout(io.StringIO()):
            gi = gva_integral(tk["fn"], tk["rP"], tk["za"], tk["th"], tk["thv"], num_threads=10)
        drv_row(prod, "GVA-integral axis (Naumann)", gi, Z, base)
        if prod in ("credit", "lgm"):
            th_, hd = KN.event_methods(prod)
            for nm, h in hd.items():
                drv_row(prod, nm + " (Kovalov-Naumann)", h, Z, base)
            h1 = EventTimeDriver(th_["fn"], th_["rP"], th_["za"], th_["th"], events=hd[list(hd)[-1]].events, monitoring="continuous", generator="quadrature1d", indicator_threads=1)
            with contextlib.redirect_stdout(io.StringIO()): h1.precompute_directions(th_["thv"])
            drv_row(prod, "event-time 2nd order (quadrature), indicator_threads=1", h1, Z, base)
    elif prod == "cva_csa":
        import example_cva_csa as X; t = X.tape(); th = [t["th"][k] for k in (0, 1, 3)]
        base, Z = base_rows(prod, t, N, len(t["za"]), t["th"])
        for it in (3, 1):
            d = CorrectionDriverVec2(t["fn"], t["rP"], t["za"], t["th"], num_threads=10, all_roots=True, indicator_threads=it)
            with contextlib.redirect_stdout(io.StringIO()): d.precompute_directions(t["thv"])
            drv_row(prod, f"delta-correction all roots, indicator_threads={it}" + (" (tables)" if it == 3 else ""), d, Z, base)
        Zb = np.random.default_rng(2).standard_normal((1 << 14, len(t["za"])))
        from auto_select import AutoSelectDriver as AutoHybridDriver
        hy = AutoHybridDriver(t["fn"], t["rP"], t["za"], t["th"], num_threads=10, smooth_tape=lambda e: X.tape(smooth=e))
        with contextlib.redirect_stdout(io.StringIO()): hy.precompute_directions(t["thv"])
        print("  hybrid choice:", hy.choice, flush=True)
        drv_row(prod, "hybrid = CRN bump, 4 Greeks", hy, Zb, base)
        ts = X.tape(smooth=0.3); compile_tape(ts["fn"])
        inp = {a: np.ascontiguousarray(Zb[:, j]) for j, a in enumerate(ts["za"])}; inp.update(ts["thv"])
        w, c = clock(lambda: aadc.evaluate(funcs=ts["fn"], request={ts["rP"]: ts["th"]}, inputs=inp, workers=10)); report(prod, "smoothing eps=0.3 (AAD on the smooth tape)", len(Zb), w, c, base)
    else:
        import bench_event_time as BE
        fn, rP, za, th, thv, ev = BE.record_timer(); t = dict(fn=fn, rP=rP, za=za, th=th, thv=thv)
        base, Z = base_rows(prod, t, N, len(za), th)
        d = CorrectionDriverVec2(fn, rP, za, th, num_threads=10, coins="off")
        with contextlib.redirect_stdout(io.StringIO()): d.precompute_directions(thv)
        drv_row(prod, "delta-correction (grid), indicator_threads=3 (tables)", d, Z, base)
        for it in (8, 1):
            e = EventTimeDriver(fn, rP, za, th, events=[ev], monitoring="continuous", generator="quadrature1d", indicator_threads=it)
            with contextlib.redirect_stdout(io.StringIO()): e.precompute_directions(thv)
            drv_row(prod, f"event-time 2nd order, indicator_threads={it}", e, Z, base)
json.dump(OUT, open((f"audit_{'_'.join(PRODS)}.json"), "w"), indent=1)
