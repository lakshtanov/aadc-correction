import os, sys, time
H = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."); sys.path[:0] = [H, H + "/benchmarks"]
import numpy as np, aadc_extensions as AE
from concurrent.futures import ThreadPoolExecutor
import bench_lgm_range_accrual as M
t = M.record(True); kind = AE.compile_tape(t["fn"]); sw = [s.g for s in t["fn"].cmp_switches()]; d = len(t["za"])
for n in (512, 4096):
    Z = np.random.default_rng(1).standard_normal((n, d)); inp = {a: np.ascontiguousarray(Z[:, j]) for j, a in enumerate(t["za"])}; inp.update(t["thv"])
    for name, req in (("fwd 1 out", {sw[0]: []}), ("newton", {sw[0]: list(t["za"]) + list(t["th"])})):
        f = lambda _: AE._evaluate_core(t["fn"], req, inp, 1, kind)
        f(0); K = 40
        w0 = time.perf_counter(); [f(0) for _ in range(K)]; ws = time.perf_counter() - w0
        with ThreadPoolExecutor(10) as ex:
            list(ex.map(f, range(10)))
            c0 = os.times(); w0 = time.perf_counter(); list(ex.map(f, range(K))); wp = time.perf_counter() - w0; c = os.times().user - c0.user
        print(f"n={n} {name:10s}: {K} calls sequential {ws:.3f}s, 10 threads {wp:.3f}s -> speed-up {ws/wp:.1f}x, cores {c/wp:.1f}", flush=True)
