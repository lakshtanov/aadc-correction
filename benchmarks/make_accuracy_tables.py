"""
make_accuracy_tables.py -- the tables "paths and time per estimate to reach an RMSE of 1% and of 0.5% of each Greek"
(Markdown) from the JSON outputs of
  benchmarks/bench_paths_for_accuracy.py   paths_<product>.json    the correction (MC, Sobol option B, option A)
  benchmarks/bench_smoothing_paths.py      smooth_<product>*.json  smoothing, eps grids (several files are merged)
  benchmarks/bench_kn_paths.py             kn_<product>*.json      Kovalov-Naumann: GVA-local, GVA-integral, event time
Rules: every cell carries a number.
  * correction (unbiased): the smallest N of the grid whose std over the repetitions is <= target; beyond the grid
    "~N" extrapolated with std ~ N^-1/2 from the largest N; Sobol option B: time without / with the one-off pilot.
  * smoothing, GVA-local: RMSE including the bias against the corrected reference; the best eps (s) of the grid per
    Greek and target (an oracle in their favour) and the calibration cost = one estimate per eps at that N. Never
    reached: extrapolated from RMSE^2 = std^2 N_big/N + bias^2 if possible; "unreachable: bias >= x%" when the bias at
    the largest N exceeds the target at 2 s.e.; "not reached by N (|mean-ref| ~ x%, not significantly above the target)" otherwise.
  * GVA-integral, event time: the same RMSE rule (they are biased or noisy in general).
Usage: python benchmarks/make_accuracy_tables.py <folder with the JSON files> [b1 b2 b3 credit lgm] > accuracy_tables.md
"""
import json, glob, sys, math, os

TITLE = {"b1": "Benchmark 1: down-and-out call (GBM, 50 dates)", "b2": "Benchmark 2: 3-asset Phoenix autocallable (Heston)",
         "b3": "Benchmark 3: down-and-out call (GBM + Hull–White)", "credit": "Benchmark 4: credit-linked autocallable (σλ = 0.10)",
         "lgm": "Benchmark 5: range accrual on a 3M LGM rate (252 days)",
         "cva_csa": "Benchmark 6: CVA with a CSA (examples/example_cva_csa.py; path-dependent discontinuities)"}


def fmt_n(n):
    if n >= 1 << 20:
        return f"{n / (1 << 20):.1f}M" if n % (1 << 20) else f"{n >> 20}M"
    if n >= 1 << 10:
        return f"{n >> 10}K" if n % 1024 == 0 else f"{n / 1024:.0f}K"
    return str(n)


def fmt_big(n):
    return f"{n / 1e9:.1f}G" if n >= 1e9 else (f"{n / 1e6:.1f}M" if n >= 1e6 else (f"{n / 1e3:.0f}K" if n >= 1e3 else f"{n:.0f}"))


def ftime(x):
    return f"{x:.2f} s" if x < 1 else (f"{x:.1f} s" if x < 600 else (f"{x/60:.0f} min" if x < 7200 else f"{x/3600:.1f} h"))


def cell_corr(rows, i, tgt, extra=0.0):
    for j, r in enumerate(rows):
        if r["std"][i] <= tgt:
            tm = ftime(r["time"]) if extra == 0 else f"{ftime(r['time'])} / {ftime(r['time'] + extra)}"
            return ("≤" if j == 0 else "") + f"{fmt_n(r['N'])} ({tm})"
    r = rows[-1]; n_need = r["N"] * (r["std"][i] / tgt) ** 2
    rate = min(x["time"] / x["N"] for x in rows[-3:])          # per path: the best of the largest three N (load spikes)
    return f"≈{fmt_big(n_need)} (≈{ftime(rate * n_need + extra)})"


SMOOTH_BRIDGE = {"b1", "b2", "b3"}     # products whose smoothing + Sobol used the Brownian bridge (bench_smoothing_paths.py)
REF_SE = None          # standard errors of the reference Greeks (set per table): part of every significance test


def ok_rows(rows, i, tgt, ref):
    """rows of a biased method whose RMSE <= tgt, the bias of each eps taken from its largest N minus the noise of that
    mean (the least noisy estimate). With each cell's own mean, a bias close to the target lets the cheapest passing
    cell be the one whose noise happened to lower the bias -- a selection effect in favour of the biased method."""
    bias_e = {}
    for r in rows:
        e = r.get("eps", 0.0)
        if e not in bias_e or r["N"] > bias_e[e][0]:
            d2 = (r["mean"][i] - ref[i]) ** 2 - r["std"][i] ** 2 / r.get("R", 16)
            bias_e[e] = (r["N"], math.sqrt(max(d2, 0.0)))
    return [r for r in rows if math.hypot(r["std"][i], bias_e[r.get("eps", 0.0)][1]) <= tgt]


def cell_rmse(rows, i, tgt, ref, calib_label):
    ok = ok_rows(rows, i, tgt, ref)
    if ok:
        b = min(ok, key=lambda r: (r["N"], r["time"]))
        calib = sum({r.get("eps"): r["time"] for r in rows if r["N"] == b["N"]}.values())   # one run per distinct eps
        lab = f"; {calib_label} {ftime(calib)}" if len({r.get("eps") for r in rows}) > 1 else ""
        return ("≤" if b["N"] == min(r["N"] for r in rows) else "") + f"{fmt_n(b['N'])} ({ftime(b['time'] + b.get('pilot', 0.0))}{lab})"
    best, floors, weak = None, [], []
    for e in sorted({r.get("eps", 0.0) for r in rows}):
        big = max((r for r in rows if r.get("eps", 0.0) == e), key=lambda r: r["N"])
        bias, sd = abs(big["mean"][i] - ref[i]), big["std"][i]
        err = math.sqrt(sd ** 2 / big["R"] + (REF_SE[i] ** 2 if REF_SE else 0.0))   # method and reference
        if bias - 2 * err > tgt:
            floors.append(bias - 2 * err); continue
        room = tgt ** 2 - bias ** 2
        if room <= 0:
            weak.append(bias); continue
        same = sorted((r for r in rows if r.get("eps", 0.0) == e), key=lambda r: r["N"])[-3:]
        n_need = big["N"] * sd ** 2 / room; t_need = min(r["time"] / r["N"] for r in same) * n_need + big.get("pilot", 0.0)
        if best is None or t_need < best[1]:
            best = (n_need, t_need)
    if best is not None:
        return f"≈{fmt_big(best[0])} (≈{ftime(best[1])})"
    nmax = max(r["N"] for r in rows)
    tmax = min(r["time"] + r.get("pilot", 0.0) for r in rows if r["N"] == nmax)          # time of one estimate at the largest N measured
    if weak:                                                       # some eps not proven biased: no claim of a floor
        return (f"not reached by {fmt_n(nmax)} ({ftime(tmax)} at {fmt_n(nmax)}; \\|mean−ref\\| ≈ "
                f"{100 * min(weak) / abs(ref[i]):.2f}%, not significantly above the target)")
    pct = 100 * min(floors) / abs(ref[i])
    return (f"unreachable: bias ≥ {pct:.2f}%" if pct < 2 else f"unreachable: bias ≥ {pct:.0f}%") + f" ({ftime(tmax)} at {fmt_n(nmax)})"


def group_scale(G, groups=None):
    """the size against which a Greek's error is measured: |Greek|, or for a bucketed Greek the sum of |Greek| over its
    group (the parallel risk: a bucket vega within 1% of the total vega)"""
    G = [abs(g) for g in G]
    if not groups:
        return G
    return [sum(G[j] for j, g in enumerate(groups) if g == groups[k]) for k in range(len(G))]


def load_paths(folder, prod):
    """paths_<p>.json (the reference Greek and the correction rows), with the rows of paths_<p>_r<R>.json reruns merged
    in: for the same (row, N) the run with the larger R is kept"""
    pf = next(p for p in (os.path.join(folder, f"paths_{prod}.json"), os.path.join(folder, f"paths_{prod}_v2.json")) if os.path.exists(p))
    P = json.load(open(pf))
    for f in sorted(glob.glob(os.path.join(folder, f"paths_{prod}_r[0-9]*.json"))):
        d = json.load(open(f))
        for k, rows in d["rows"].items():
            old = {r["N"]: r for r in P["rows"].get(k, [])}
            for r in rows:
                r = dict(r, R=r.get("R", d.get("R")))
                if r["N"] not in old or old[r["N"]].get("R", P.get("R", 0)) < r["R"]:
                    old[r["N"]] = r
            P["rows"][k] = [old[n] for n in sorted(old)]
    return pf, P


def with_rmse(r, R, G):
    r = dict(r, R=r.get("R", R))
    r["rmse"] = [math.sqrt(sd ** 2 * (r["R"] - 1) / r["R"] + (m - g) ** 2) for sd, m, g in zip(r["std"], r["mean"], G)]
    return r


def kn_groups(folder, prod, G):
    """Kovalov-Naumann rows from kn_<p>*.json; several GVA-local s are merged (the oracle picks)"""
    out = {}
    for f in sorted(glob.glob(os.path.join(folder, f"kn_{prod}*.json"))):
        d = json.load(open(f))
        for key, rows in d["rows"].items():
            meth, src = key.rsplit(" + ", 1)
            if not meth.startswith("GVA-local") and f.endswith("_s001.json"):
                continue                                   # a file with extra s values only adds GVA-local rows
            lab = ("GVA-local (Naumann)" if meth.startswith("GVA-local") else "GVA-integral, axis (Naumann)" if meth.startswith("GVA-integral")
                   else meth.replace("event-time", "hybrid: δ + event time (Kovalov–Naumann),")) + f" + {src}"
            # Sobol: the one-off pilot of the rotation is part of the time, as for the correction (GVA: the rotation of
            # the product's tape; the hybrid: the rotation of its event tape, measured separately)
            pilot = (d.get("pilot_time_event", d.get("pilot_time", 0.0)) if meth.startswith("event") else d.get("pilot_time", 0.0)) if src == "Sobol" else 0.0
            for r in rows:
                r = with_rmse(dict(r, pilot=pilot), d["R"], G); r.setdefault("eps", float(meth.split("s=")[1]) if "s=" in meth else 0.0)
                same = [x for x in out.get(lab, []) if x["eps"] == r["eps"] and x["N"] == r["N"]]   # a rerun: keep the larger R
                if same and same[0]["R"] >= r["R"]:
                    continue
                out[lab] = [x for x in out.get(lab, []) if x not in same] + [r]
    return out


def table(folder, prod):
    pf, P = load_paths(folder, prod); names, G = P["names"], P["greek"]
    global REF_SE
    if P.get("greek_se"):                                              # an external reference with its error
        REF_SE = P["greek_se"]
    else:                                                              # the reference row: last N of the corrected Sobol run
        key = [k for k in P["rows"] if ("coin" in k or "all roots" in k or prod.startswith("b")) and k.endswith("+ Sobol")]
        last = P["rows"][key[0]][-1] if key else None
        REF_SE = [s_ / math.sqrt(last["R"]) for s_ in last["std"]] if last else None
    P["rows"] = {k: v for k, v in P["rows"].items() if "default directions" not in k}
    SC = group_scale(G, P.get("groups"))
    rot = P["rotation_time_option_B"]
    S = {"smoothing + MC": [], "smoothing + Sobol": []}
    # smoothing's Sobol ordering (bench_smoothing_paths.py): the Brownian bridge where the layout is known (B1-B3, no
    # pilot), else option B -- whose one-off pilot is then part of its time, as for the correction
    pilot_s = 0.0 if prod in SMOOTH_BRIDGE else rot
    seen = {}
    for f in sorted(glob.glob(os.path.join(folder, f"smooth_{prod}*.json"))):
        d = json.load(open(f)); assert d["names"] == names, f
        for k in S:
            for x in d["rows"][k]:
                key = (k, x.get("eps"), x["N"])                      # the same (eps, N) in two files: keep the larger R
                if key in seen and seen[key] >= d["R"]:
                    continue
                if key in seen:
                    S[k] = [y for y in S[k] if (y.get("eps"), y["N"]) != key[1:]]
                seen[key] = d["R"]
                S[k].append(with_rmse(dict(x, pilot=(pilot_s if k.endswith("Sobol") else 0.0)), d["R"], G))
    KN = kn_groups(folder, prod, G)
    hf = os.path.join(folder, f"hybrid_{prod}.json")
    HY = json.load(open(hf)) if os.path.exists(hf) else None          # bench_hybrid_check.py: choice + bitwise check
    lines = [f"### {TITLE[prod]}", ""]
    if HY:
        how = (f"bitwise equal to the run of '{HY['row']}' on the same paths: {HY['bitwise']}" if HY["bitwise"] is not None
               else "its rows are its own run (below)")
        lines += [f"Automatic selection (auto_select.py, target {HY['target']}): families {HY['families']} -> **{HY['choice']}**; {how}.", ""]
    lines += ["| | " + " | ".join(names) + " |", "|---" * (len(names) + 1) + "|"]
    for tgt in (0.01, 0.005):
        lines.append(f"| ***RMSE ≤ {tgt * 100:g}%*** |" + " |" * len(names))
        # 1) the automatic selection first: its own run, or the run of the method it chose (bitwise checked)
        for k, rows in P["rows"].items():
            if k.startswith("hybrid"):
                rr = [with_rmse(x, x.get("R", P.get("R", 8)), G) for x in rows]
                setup = (P.get("hybrid") or {}).get("setup", 0.0) + (rot if k.endswith("+ Sobol") else 0.0)
                lines.append(f"| **{k.replace('hybrid (auto)', 'auto-select')}** (setup {ftime(setup)}) | " +
                             " | ".join(f"**{cell_rmse(rr, i, tgt * SC[i], G, 'ε')}**" for i in range(len(names))) + " |")
        if HY and HY["bitwise"]:
            for src, extra in (("MC", 0.0), ("Sobol", rot)):
                rows = P["rows"].get(f"{HY['row']} + {src}")
                if rows:
                    lines.append(f"| **auto-select + {src}{', option B' if src == 'Sobol' else ''}** | " +
                                 " | ".join(f"**{cell_corr(rows, i, tgt * SC[i], extra)}**" for i in range(len(names))) + " |")
        # 2) smoothing, 3) the correction, 4) Kovalov-Naumann
        for k, rows in S.items():
            if rows:
                lines.append(f"| {k} | " + " | ".join(cell_rmse(rows, i, tgt * SC[i], G, "ε") for i in range(len(names))) + " |")
        for k, rows in P["rows"].items():
            if k.startswith("hybrid"):
                continue
            sob = k.endswith("+ Sobol")
            lab = k + (", option B" if sob else "").replace(", option A", ", option A (model layout)")
            lab = f"**{lab}**" if sob else lab.replace(", option A", ", option A (model layout)")
            lines.append(f"| {lab} | " + " | ".join(cell_corr(rows, i, tgt * SC[i], rot if sob else 0.0) for i in range(len(names))) + " |")
        for lab, rows in KN.items():
            lines.append(f"| {lab} | " + " | ".join(cell_rmse(rows, i, tgt * SC[i], G, "s") for i in range(len(names))) + " |")
    return "\n".join(lines)


if __name__ == "__main__":
    folder = sys.argv[1]; prods = sys.argv[2:] or [p for p in ["b1", "b2", "b3", "credit", "lgm", "cva_csa"]
                                                   if glob.glob(os.path.join(folder, f"paths_{p}*.json"))]
    print("\n\n".join(table(folder, p) for p in prods))
