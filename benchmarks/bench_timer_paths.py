"""bench_timer_paths.py -- timer option (variance budget, fixed threshold; bench_event_time.record_timer): paths and time to an RMSE of 1% /
0.5% for pure delta (grid-model target), pure event-time term 2nd order (continuous target), and AutoSelectDriver with each
target. MC and Sobol (option B, 512 pilot paths). References: the same method at the largest N with Sobol (each target
its own). Env: XI (0.5), NSTEP (52), R (16), M_LO (10), M_HI (15), KINDS (";"-separated subset), OUT."""
import os, sys, io, time, json, contextlib, warnings, numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..")); sys.path.insert(0, os.path.dirname(__file__))
import bench_event_time as BE
from event_time import EventTimeDriver
from correction_driver_vec2 import CorrectionDriverVec2
from rqmc import CorrectionDriverRQMC
from auto_select import AutoSelectDriver as AutoHybrid
R = int(os.environ.get("R", "16")); MLO, MHI = int(os.environ.get("M_LO", "10")), int(os.environ.get("M_HI", "15"))
fn, rP, za, th, thv, ev = BE.record_timer(); names = BE.TB.NAMES
def mk(kind):
    if kind == "delta (grid)":
        d = CorrectionDriverVec2(fn, rP, za, th, num_threads=10, coins="off")
    elif kind == "event-time 2nd order (continuous)":
        d = EventTimeDriver(fn, rP, za, th, events=[ev], monitoring="continuous", generator="quadrature1d", indicator_threads=8)
    elif kind == "auto, target grid":
        d = AutoHybrid(fn, rP, za, th, events=[ev], target="discrete")
    else:
        d = AutoHybrid(fn, rP, za, th, events=[ev], target="continuous")
    with contextlib.redirect_stdout(io.StringIO()):
        d.precompute_directions(thv)
    return d
q = CorrectionDriverRQMC(fn, rP, za, th, num_threads=10, pilot_seed=999, n_pilot=512, coins="off")
with contextlib.redirect_stdout(io.StringIO()):
    q.precompute_directions(thv)
out = dict(names=names, xi=BE.TB.XI, nstep=BE.TB.N, R=R, pilot=q.rotation_time, rows={})
KINDS = os.environ.get("KINDS", "delta (grid);event-time 2nd order (continuous);auto, target grid;auto, target continuous").split(";")
for kind in KINDS:
    d = mk(kind); ch = getattr(d, "choice", None)
    for src in ("MC", "Sobol"):
        rows = []
        for m in range(MLO, MHI + 1):
            N = 2 ** m; est = []; tt = 0.0
            for r in range(R):
                Z = np.random.default_rng(10_000 * m + r).standard_normal((N, len(za))) if src == "MC" else q.sample(N, r)
                t0 = time.perf_counter()
                with contextlib.redirect_stdout(io.StringIO()), warnings.catch_warnings():
                    warnings.simplefilter("ignore"); o = d.run(Z)
                tt += time.perf_counter() - t0; est.append(np.asarray(o["total"]))
            est = np.array(est); rows.append(dict(N=N, mean=est.mean(0).tolist(), std=est.std(0, ddof=1).tolist(), time=tt / R))
            print(f"  {kind:36s} {src:5s} N=2^{m}: mean " + " ".join(f"{x:+.5g}" for x in est.mean(0)) + "  std " + " ".join(f"{x:.3g}" for x in est.std(0, ddof=1)) + f"  {tt/R:.2f}s" + (f"  [{ch}]" if ch and m == MLO and src == "MC" else ""), flush=True)
        out["rows"][f"{kind} + {src}"] = rows
json.dump(out, open(os.environ.get("OUT", f"timer_paths_xi{BE.TB.XI}_N{BE.TB.N}.json"), "w"), indent=1)
