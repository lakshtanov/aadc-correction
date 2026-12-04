"""make_timer_tables.py -- timer tables, two targets: the grid model (reference: delta + Sobol at the largest N) and the
continuous event time (reference: event-time term + Sobol at the largest N). Each method is compared with the reference
of its own target (both are unbiased for it). The hybrid with target "continuous" either uses the event-time term
(continuous table) or, when the event-time tails are too heavy, falls back to delta, i.e. to the grid-model derivative
(grid table; the continuous table says so). Markdown on stdout.

    python benchmarks/make_timer_tables.py results/timer/hybrid_choice.json results/timer/timer_paths_xi*_N*.json
"""
import json, sys, math, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import make_accuracy_tables as M
CH = json.load(open(sys.argv[1]))
for f in sys.argv[2:]:
    d = json.load(open(f)); names = d["names"]; rows = d["rows"]
    ch = CH[f"xi{d['xi']}_N{d['nstep']}"]; fallback = ch["choice"].startswith("delta")
    refs = {"grid": rows["delta (grid) + Sobol"][-1], "continuous": rows["event-time 2nd order (continuous) + Sobol"][-1]}
    print(f"### Timer option, xi = {d['xi']}, {d['nstep']} steps\n")
    print(f"Automatic selection, target continuous: Hill index of the event-time term {ch['hill']:.2f} -> **{ch['choice']}**.\n")
    for tgt_name, ref in refs.items():
        G = ref["mean"]; M.REF_SE = [s / math.sqrt(ref.get("R", d["R"])) for s in ref["std"]]
        print(f"Target: **{tgt_name}** (reference " + ", ".join(f"{n} {g:+.4f}" for n, g in zip(names, G)) + ")\n")
        print("| | " + " | ".join(names) + " |"); print("|---" * (len(names) + 1) + "|")
        for t in (0.01, 0.005):
            print(f"| ***RMSE ≤ {t * 100:g}%*** |" + " |" * len(names))
            for src in ("MC", "Sobol"):
                extra = d["pilot"] if src == "Sobol" else 0.0
                if tgt_name == "grid":
                    lab, rr = "**auto-select, target grid**", rows[f"auto, target grid + {src}"]
                elif fallback:
                    print(f"| **auto-select, target continuous** + {src} | " +
                          " | ".join(["tails too heavy: falls back to δ (grid target, table above)"] * len(names)) + " |")
                    continue
                else:
                    lab, rr = "**auto-select, target continuous**", rows[f"auto, target continuous + {src}"]
                print(f"| {lab} + {src} | " + " | ".join(M.cell_corr(rr, i, t * abs(G[i]), extra) for i in range(len(names))) + " |")
            if tgt_name == "grid" and fallback:
                for src in ("MC", "Sobol"):
                    extra = d["pilot"] if src == "Sobol" else 0.0
                    rr = rows[f"delta (grid) + {src}"]          # bitwise the hybrid's rows (hybrid_choice.json)
                    print(f"| **auto-select, target continuous → δ** + {src} | " +
                          " | ".join(M.cell_corr(rr, i, t * abs(G[i]), extra) for i in range(len(names))) + " |")
            key = "delta (grid)" if tgt_name == "grid" else "event-time 2nd order (continuous)"
            for src in ("MC", "Sobol"):
                extra = d["pilot"] if src == "Sobol" else 0.0
                lab = "δ-correction" if tgt_name == "grid" else "hybrid: δ + event time (Kovalov–Naumann), 2nd order (1-D quadrature)"
                print(f"| {lab} + {src} | " + " | ".join(M.cell_corr(rows[f'{key} + {src}'], i, t * abs(G[i]), extra)
                                                      for i in range(len(names))) + " |")
        print()
