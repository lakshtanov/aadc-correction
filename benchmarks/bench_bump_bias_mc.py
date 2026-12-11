"""bench_bump_bias_mc.py -- the bias of the fixed-step CRN bump of the fastest-method table (benchmarks 1-5), measured
precisely: the expectation of the central difference at the step h of the table (and at 2h) on a large number of MC
paths, against the δ-correction reference of results/accuracy (the Sobol mean at the largest N, its s.e. from the
scramblings). The bump on the same Sobol points as δ (bench_bump_bias.py) does not resolve the bias: the per-path
variance of a bump across a discontinuity is large and Sobol barely reduces it; plain MC with 10^8-10^9 paths does.

Env: PRODUCT (b1 | b2 | b3 | credit | lgm), SE_TARGET (relative s.e. per Greek, 0.001), BUDGET (seconds per Greek and
step, 450), BATCH (paths per batch, 2^20 / 2^17 for large tapes), OUT.
"""
import os, sys, json, math, time
import numpy as np, aadc
D_ = os.path.dirname(os.path.abspath(__file__)); sys.path[:0] = [os.path.join(D_, ".."), D_]
from aadc_extensions import compile_tape
from provenance import provenance

P = os.environ.get("PRODUCT", "b1"); SE = float(os.environ.get("SE_TARGET", "0.001"))
BUDGET = float(os.environ.get("BUDGET", "450")); ROOT = os.path.join(D_, "..")
if P in ("b1", "b2", "b3"):
    import bench_slides_benchmarks as S
    t = getattr(S, f"tape_{P}")(); GREEKS = list(range(len(t["th"]))); H = list(t["h"][0]); names = t["names"]
elif P == "credit":
    import bench_cox_coins as S
    t = S.record(True); GREEKS = [2, 3, 0]; H = list(S.H_REF); names = S.NAMES
else:
    import bench_lgm_range_accrual as S
    t = S.record(True); GREEKS = [0, 1, 2]; H = [0.0005, 0.0005, 0.004, 0.02]; names = S.NAMES
compile_tape(t["fn"])
d = len(t["za"]); BATCH = int(os.environ.get("BATCH", str(1 << (20 if d <= 120 else 17))))
acc = json.load(open(os.path.join(ROOT, "results", "accuracy", f"paths_{P}.json")))
key = [k for k in acc["rows"] if k.endswith("+ Sobol") and ("coin" in k or k == "correction + Sobol")][0]
last = acc["rows"][key][-1]; R_ref = last.get("R") or acc["R"]
ref = dict(method=key, N=last["N"], R=R_ref, mean=last["mean"], se=[s / math.sqrt(R_ref) for s in last["std"]])
assert len(ref["mean"]) == len(GREEKS), "reference and Greeks differ"


def batch_diff(Z, k, h):
    base = {a: np.ascontiguousarray(Z[:, j]) for j, a in enumerate(t["za"])}; v = []
    for sg in (1, -1):
        inp = dict(base); inp.update(t["thv"]); a = t["th"][k]; inp[a] = t["thv"][a] + sg * h
        v.append(np.asarray(aadc.evaluate(funcs=t["fn"], request={t["rP"]: []}, inputs=inp, workers=10)[0][t["rP"]]))
    return (v[0] - v[1]) / (2 * h)


out = dict(product=P, names=[names[k] for k in GREEKS], reference=ref, se_target=SE, budget=BUDGET, batch=BATCH, greeks=[])
rng = np.random.default_rng(20261206)
for i, k in enumerate(GREEKS):
    g_ref = ref["mean"][i]; row = dict(name=names[k], ref=g_ref, ref_se=ref["se"][i])
    for lab, h in (("h", H[k]), ("2h", 2 * H[k])):
        s1 = s2 = 0.0; n = 0; t0 = time.perf_counter()
        while True:
            x = batch_diff(rng.standard_normal((BATCH, d)), k, h); s1 += x.sum(); s2 += (x * x).sum(); n += x.size
            m = s1 / n; se = math.sqrt(max(s2 / n - m * m, 0.0) / n); el = time.perf_counter() - t0
            if se <= SE * abs(g_ref) or el >= BUDGET:
                break
        b = m - g_ref; bse = math.hypot(se, ref["se"][i])
        row[lab] = dict(step=h, N=n, mean=m, se=se, bias=b, bias_se=bse, bias_pct=100 * b / abs(g_ref),
                        bias_se_pct=100 * bse / abs(g_ref), time=el)
        print(f"{P:6s} {names[k]:16s} {lab:2s} (step {h:g}): bump {m:+.5f} ± {se:.5f} ({n:.2e} paths, {el:.0f}s) − δ {g_ref:+.5f} ± "
              f"{ref['se'][i]:.5f} = {100*b/abs(g_ref):+.3f}% ± {100*bse/abs(g_ref):.3f}% of the Greek", flush=True)
    out["greeks"].append(row)
out["provenance"] = provenance()
json.dump(out, open(os.environ.get("OUT", f"bump_bias_mc_{P}.json"), "w"), indent=1)
