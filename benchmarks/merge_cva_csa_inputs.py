"""merge_cva_csa_inputs.py -- inputs of the benchmark-6 table for make_accuracy_tables.py: the correction rows
(paths_cva_csa.json), the hybrid rows (paths_cva_csa_hybrid.json) and, as the reference, the CRN bump of
bench_cva_csa_bump_ref.py (2^23 paths, Richardson; its standard error enters every significance test).

    python benchmarks/merge_cva_csa_inputs.py paths_cva_csa.json paths_cva_csa_hybrid.json bump_ref_cva_csa.json OUT_DIR
"""
import json, sys, os
corr, hyb, ref, out = sys.argv[1:5]
P = json.load(open(corr)); H = json.load(open(hyb)); R = json.load(open(ref))
names = P["names"]
P["greek"] = [R[n]["richardson"] for n in names]
P["greek_se"] = [R[n]["h_se"] for n in names]
P["rows"].update(H["rows"]); P["hybrid"] = H.get("hybrid")
os.makedirs(out, exist_ok=True)
json.dump(P, open(os.path.join(out, "paths_cva_csa.json"), "w"), indent=1)
