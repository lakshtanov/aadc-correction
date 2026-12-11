"""
bench_hybrid_check.py -- the automatic selection (auto_select.AutoSelectDriver) on the benchmarks: the families of
discontinuities it finds, the method it chooses, and a bitwise check that it reproduces the chosen driver of the
accuracy runs (bench_paths_for_accuracy.py / bench_kn_paths.py) on the same paths, MC and Sobol option B, at N = 2^M.
Then the accuracy tables (make_accuracy_tables.py) print the hybrid row from the run of the chosen driver.
Output: OUT_DIR/hybrid_<product>.json = {product, target, families (sizes), choice, row (key of the chosen row in the
paths/kn JSON), bitwise (bool)}.
Usage: OPENBLAS_NUM_THREADS=1 OUT_DIR=. python benchmarks/bench_hybrid_check.py    (CASES=b1,b2,b3,credit,lgm,cva_csa; M=10)
"""
import os, sys, io, json, contextlib, warnings
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..")); sys.path.insert(0, os.path.dirname(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "examples"))
import numpy as np
from auto_select import AutoSelectDriver as AutoHybridDriver
from correction_driver_vec2 import CorrectionDriverVec2
from rqmc import CorrectionDriverRQMC

OUT_DIR = os.environ.get("OUT_DIR", "."); M = int(os.environ.get("M", "10"))


def tape(prod):
    if prod in ("b1", "b2", "b3"):
        import bench_slides_benchmarks as SB
        t = getattr(SB, f"tape_{prod}")(); t["defaults"] = []; return t
    if prod == "credit":
        import bench_cox_coins as C
        return dict(C.record(True), names=C.NAMES)
    if prod == "lgm":
        import bench_lgm_range_accrual as L
        return dict(L.record(True), names=L.NAMES)
    import example_cva_csa as X
    return X.tape()


# the chosen driver of the accuracy runs, with their options, and the row key in the paths JSON
REF = {"b1": (dict(), "correction"), "b2": (dict(), "correction"), "b3": (dict(), "correction"),
       "credit": (dict(coins="auto"), "correction, coin"), "lgm": (dict(coins="auto", indicator_threads=8), "correction, coin"),
       "cva_csa": (dict(all_roots=True), "correction, all roots")}

for prod in [c for c in os.environ.get("CASES", "b1,b2,b3,credit,lgm,cva_csa").split(",") if c]:
    t = tape(prod); kw, key = REF[prod]
    smooth = None
    if prod == "cva_csa":
        import example_cva_csa as X
        smooth = lambda e: X.tape(smooth=e)
    hyb = AutoHybridDriver(t["fn"], t["rP"], t["za"], t["th"], target="discrete", defaults=t.get("defaults"), num_threads=10,
                           smooth_tape=smooth, **({"indicator_threads": 8} if prod == "lgm" else {}))
    hyb.precompute_directions(t["thv"])
    if hyb.mode in ("smoothing", "bump"):                         # a method of its own: its rows come from its own run
        fam = {k: (len(v) if k != "chain_long" else [len(c) for c in v]) for k, v in hyb.families.items()}
        print(f"{prod:8s} families {fam} -> {hyb.choice} (own run, no bitwise check)", flush=True)
        json.dump(dict(product=prod, target="discrete", families=fam, choice=hyb.choice, row="hybrid (auto)", bitwise=None,
                       calibration=getattr(hyb, "calibration", None), calibration_time=getattr(hyb, "calibration_time", None)),
                  open(os.path.join(OUT_DIR, f"hybrid_{prod}.json"), "w"), indent=1)
        continue
    ref = CorrectionDriverVec2(t["fn"], t["rP"], t["za"], t["th"], num_threads=10, defaults=t.get("defaults", []), **kw)
    q = CorrectionDriverRQMC(t["fn"], t["rP"], t["za"], t["th"], num_threads=10, pilot_seed=999, n_pilot=512)
    with contextlib.redirect_stdout(io.StringIO()):
        ref.precompute_directions(t["thv"]); q.precompute_directions(t["thv"])
    same = True
    for src in ("MC", "Sobol"):
        Z = np.random.default_rng(10_000 * M).standard_normal((2 ** M, len(t["za"]))) if src == "MC" else q.sample(2 ** M, 0)
        with contextlib.redirect_stdout(io.StringIO()), warnings.catch_warnings():
            warnings.simplefilter("ignore"); a = np.asarray(hyb.run(Z)["total"]); b = np.asarray(ref.run(Z)["total"])
        same &= bool(np.array_equal(a, b))
    fam = {k: (len(v) if k != "chain_long" else [len(c) for c in v]) for k, v in hyb.families.items()}
    print(f"{prod:8s} families {fam} -> {hyb.choice}; bitwise equal to '{key}': {same}", flush=True)
    json.dump(dict(product=prod, target="discrete", families=fam, choice=hyb.choice, row=key, bitwise=same),
              open(os.path.join(OUT_DIR, f"hybrid_{prod}.json"), "w"), indent=1)
