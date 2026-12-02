"""make_timer_tables.py -- timer tables, two targets: grid model (reference: delta + Sobol at the largest N) and continuous event time
(reference: event-time term + Sobol at the largest N). Rows of each target are compared with their own reference
(both unbiased for it), and the other target's rows are shown for the gap. Markdown on stdout."""
import json, sys, math
import os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import make_accuracy_tables as M
for f in sys.argv[1:]:
    d = json.load(open(f)); names = d["names"]; rows = d["rows"]
    refs = {"grid": rows["delta (grid) + Sobol"][-1], "continuous": rows["event-time 2nd order (continuous) + Sobol"][-1]}
    print(f"### Timer option, xi = {d['xi']}, {d['nstep']} steps\n")
    for tgt_name, ref in refs.items():
        G = ref["mean"]; M.REF_SE = [s / math.sqrt(ref.get("R", d["R"])) for s in ref["std"]]
        print(f"Target: **{tgt_name}** (reference " + ", ".join(f"{n} {g:+.4f}" for n, g in zip(names, G)) + ")\n")
        print("| | " + " | ".join(names) + " |"); print("|---" * (len(names) + 1) + "|")
        for t in (0.01, 0.005):
            print(f"| ***RMSE ≤ {t*100:g}%*** |" + " |" * len(names))
            for key, rr in sorted(rows.items(), key=lambda kv: (not kv[0].startswith("auto"), kv[0])):
                own = ("grid" in key) == (tgt_name == "grid") or (key.startswith("event") and tgt_name == "continuous")
                if key.startswith("delta") and tgt_name == "continuous": own = False
                if not own:
                    continue
                extra = d["pilot"] if key.endswith("+ Sobol") else 0.0
                lab = key.replace("auto, target grid", "**hybrid (auto)**").replace("auto, target continuous", "**hybrid (auto)**")
                cells = [M.cell_corr(rr, i, t * abs(G[i]), extra) for i in range(len(names))]
                print(f"| {lab} | " + " | ".join(cells) + " |")
        print()
