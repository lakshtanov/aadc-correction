"""B5 and B6: old (independent indicator jobs) vs batched mode per N: wall, CPU, cores; bitwise check."""
import os, sys, io, time, contextlib, warnings
H = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."); sys.path[:0] = [H, H + "/benchmarks", H + "/examples"]
import numpy as np
from correction_driver_vec2 import CorrectionDriverVec2
P = os.environ.get("PRODUCT", "lgm")
if P == "lgm":
    import bench_lgm_range_accrual as M; t = M.record(True); kw = dict(coins="auto", indicator_threads=8); NS = (512, 1024, 2048, 4096)
elif P == "cva_csa":
    import example_cva_csa as X; t = X.tape(); t["defaults"] = []; kw = dict(all_roots=True); NS = (64, 256)
elif P == "credit":
    import bench_cox_coins as M; t = M.record(True); kw = dict(coins="auto"); NS = (2048, 16384)
else:
    import bench_slides_benchmarks as SB; t = getattr(SB, f"tape_{P}")(); kw = {}; NS = (1024, 16384)
t.setdefault("defaults", [])
for N in NS:
    Z = np.random.default_rng(N).standard_normal((N, len(t["za"]))); out = {}
    it0 = kw.get("indicator_threads", 3)
    for mode, it, iw in ((False, it0, None), (False, it0, max(1, 10 // it0)), (False, 1, None), (True, it0, None)):
        d = CorrectionDriverVec2(t["fn"], t["rP"], t["za"], t["th"], num_threads=10, defaults=t["defaults"], **dict(kw, indicator_threads=it, indicator_workers=iw, batch_indicators=mode))
        with contextlib.redirect_stdout(io.StringIO()), warnings.catch_warnings():
            warnings.simplefilter("ignore"); d.precompute_directions(t["thv"])
            c0 = os.times(); w0 = time.perf_counter(); o = d.run(Z); w = time.perf_counter() - w0; c1 = os.times()
        cpu = c1.user - c0.user + c1.system - c0.system; out[(mode, it, iw)] = np.asarray(o["total"])
        print(f"{P} N={N:5d} {'batched' if mode else 'independent'} indicator_threads={it} aadc_threads={iw or 10}: wall {w:7.2f}s cpu {cpu:7.1f}s cores {cpu/w:4.1f}", flush=True)
    v = list(out.values()); print(f"  bitwise equal: {all(np.array_equal(v[0], x) for x in v)}", flush=True)
