"""bench_bump_bias.py -- the bias of the fixed-step CRN bump of a bucketed benchmark, against the unbiased δ-correction on the
same scrambled Sobol points (option B): per scrambling the difference bump(h) - δ, its mean and standard error, for the
steps h and 2h of the tape. Env: PRODUCT (b5b), R (16), N (4096), OUT."""
import os, sys, io, json, math, time, contextlib
import numpy as np, aadc
D_ = os.path.dirname(os.path.abspath(__file__)); sys.path[:0] = [os.path.join(D_, ".."), D_]
from rqmc import CorrectionDriverRQMC
from aadc_extensions import compile_tape
import bench_buckets as BK
from provenance import provenance
P = os.environ.get("PRODUCT", "b5b"); R = int(os.environ.get("R", "16")); N = int(os.environ.get("N", "4096"))
t = BK.tape_b5b(markup=True) if P == "b5b" else getattr(BK, f"tape_{P}")()
compile_tape(t["fn"])
kw = dict(coins="auto", indicator_threads=8) if P == "b5b" else {}
q = CorrectionDriverRQMC(t["fn"], t["rP"], t["za"], t["th"], num_threads=10, pilot_seed=999, n_pilot=512, defaults=t.get("defaults", []), **kw)
with contextlib.redirect_stdout(io.StringIO()):
    q.precompute_directions(t["thv"])
K = len(t["th"]); steps = t["h"]
def bump(Z, k, h):
    base = {a: np.ascontiguousarray(Z[:, j]) for j, a in enumerate(t["za"])}; v = []
    for sg in (1, -1):
        inp = dict(base); inp.update(t["thv"]); a = t["th"][k]; inp[a] = t["thv"][a] + sg * h
        v.append(np.asarray(aadc.evaluate(funcs=t["fn"], request={t["rP"]: []}, inputs=inp, workers=10)[0][t["rP"]]).mean())
    return (v[0] - v[1]) / (2 * h)
rows = []
for r in range(R):
    Z = q.sample(N, r)
    with contextlib.redirect_stdout(io.StringIO()):
        g = np.asarray(q.driver.run(Z)["total"])
    b1 = np.array([bump(Z, k, steps[k][0]) for k in range(K)]); b2 = np.array([bump(Z, k, steps[k][1]) for k in range(K)])
    rows.append(dict(delta=g.tolist(), bump_h=b1.tolist(), bump_2h=b2.tolist())); print(f"  scrambling {r}", flush=True)
G = np.mean([x["delta"] for x in rows], 0)
out = dict(product=P, names=t["names"], groups=t.get("groups"), R=R, N=N, steps=steps, greek=G.tolist(), provenance=provenance())
for key in ("bump_h", "bump_2h"):
    Dd = np.array([np.array(x[key]) - np.array(x["delta"]) for x in rows])
    out[key] = dict(bias=Dd.mean(0).tolist(), se=(Dd.std(0, ddof=1) / math.sqrt(R)).tolist())
json.dump(out, open(os.environ.get("OUT", f"bump_bias_{P}.json"), "w"), indent=1)
grp = t.get("groups") or [None] * K
tot = {g_: sum(abs(G[j]) for j in range(K) if grp[j] == g_) for g_ in set(grp)}
for k, n in enumerate(t["names"]):
    b, s = out["bump_h"]["bias"][k], out["bump_h"]["se"][k]
    print(f"{n:16s} δ {G[k]:+.5f}  bump(h={steps[k][0]:g}) − δ {b:+.5f} ± {s:.5f}  = {100*b/abs(G[k]):+.2f}% of itself, {100*b/tot[grp[k]]:+.3f}% of its group", flush=True)
