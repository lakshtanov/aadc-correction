"""bench_cva_csa_bump_ref.py -- reference Greeks of the CVA-CSA example: central bump with common random numbers, steps h and 2h, 2^23 paths;
Richardson f(h) - (f(2h) - f(h)) / 3. Output: OUT (default bump_ref_cva_csa.json) and the REF_GREEK string (sigma, r0, h)."""
import sys, json, math, numpy as np, aadc
import os
D = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(D, "..", "examples")); sys.path.insert(0, os.path.join(D, ".."))
import example_cva_csa as X
from aadc_extensions import compile_tape
t = X.tape(); compile_tape(t["fn"]); G = [0, 1, 3]; H = 0.00025
acc = {(k, s): [0.0, 0.0] for k in G for s in (1, 2)}; n = 0; rng = np.random.default_rng(20261202)
while n < (1 << 23):
    Z = rng.standard_normal((1 << 17, len(t["za"]))); base = {a: np.ascontiguousarray(Z[:, j]) for j, a in enumerate(t["za"])}
    for k in G:
        a = t["th"][k]
        for s in (1, 2):
            v = []
            for sg in (1, -1):
                inp = dict(base); inp.update(t["thv"]); inp[a] = t["thv"][a] + sg * s * H
                v.append(np.asarray(aadc.evaluate(funcs=t["fn"], request={t["rP"]: []}, inputs=inp, workers=10)[0][t["rP"]]))
            g = (v[0] - v[1]) / (2 * s * H); acc[(k, s)][0] += g.sum(); acc[(k, s)][1] += (g * g).sum()
    n += 1 << 17
out = {}
for k in G:
    m = {s: acc[(k, s)][0] / n for s in (1, 2)}; se = {s: math.sqrt((acc[(k, s)][1] / n - m[s] ** 2) / n) for s in (1, 2)}
    out[X.NAMES[k]] = dict(h=m[1], h_se=se[1], h2=m[2], h2_se=se[2], richardson=m[1] - (m[2] - m[1]) / 3)
    print(f"{X.NAMES[k]:10s} h {m[1]:+.6f}±{se[1]:.6f}  2h {m[2]:+.6f}±{se[2]:.6f}  Richardson {out[X.NAMES[k]]['richardson']:+.6f}", flush=True)
json.dump(out, open(os.environ.get("OUT", "bump_ref_cva_csa.json"), "w"), indent=1)
print("REF_GREEK=" + ",".join(f"{out[X.NAMES[k]]['richardson']:.8g}" for k in G))
