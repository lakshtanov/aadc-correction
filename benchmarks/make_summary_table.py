"""make_summary_table.py -- the README summary: per benchmark, the time to reach an RMSE of 1% on ALL Greeks of its
table, per method, and the number of Greeks at which the correction becomes cheaper than a bump.
  correction / smoothing / Kovalov-Naumann: one run gives every Greek -> the largest N over the Greeks (its time);
  smoothing: the best eps per Greek (oracle, in its favour); the best Kovalov-Naumann variant for all Greeks;
  CRN bump: one Greek per pair of replays -> the sum over the Greeks (B1-B5: per-path s.d. and time of the bump run of
  bench_paths_for_accuracy.py, its step bias not counted; B6: the hybrid's bump with steps tuned per Greek).
Break-even: the correction's cost does not depend on the number of Greeks K, the bump's grows like K; K* = (time of
the correction for all Greeks) / (mean bump time per Greek).
    python benchmarks/make_summary_table.py <folder of make_accuracy_tables.py inputs>
"""
import json, glob, math, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import make_accuracy_tables as M
INF = float("inf")


def t_unbiased(rows, i, tgt):
    """(N, time) of the first row with std <= tgt, else extrapolated (std ~ N^-1/2, time ~ N)"""
    for r in rows:
        if r["std"][i] <= tgt:
            return r["N"], r["time"]
    r = rows[-1]; n = r["N"] * (r["std"][i] / tgt) ** 2
    return n, r["time"] * n / r["N"]


def t_biased(rows, i, tgt, ref):
    """cheapest (N, time) over eps / N with RMSE <= tgt; else extrapolated per eps; inf if unreachable"""
    ok = [r for r in rows if r["rmse"][i] <= tgt]
    if ok:
        b = min(ok, key=lambda r: r["time"]); return b["N"], b["time"]
    best = (INF, INF)
    for e in sorted({r.get("eps", 0.0) for r in rows}):
        big = max((r for r in rows if r.get("eps", 0.0) == e), key=lambda r: r["N"])
        bias, sd = abs(big["mean"][i] - ref[i]), big["std"][i]
        room = tgt ** 2 - bias ** 2
        if room > 0:
            n = big["N"] * sd ** 2 / room; t = big["time"] * n / big["N"]
            if t < best[1]:
                best = (n, t)
    return best


def fmt(t):
    return "—" if t is None else ("not reached" if t == INF else M.ftime(t))


def summary(folder, prod, target=0.01):
    P = json.load(open(os.path.join(folder, f"paths_{prod}.json"))); names, G = P["names"], P["greek"]
    K = len(names); rot = P.get("rotation_time_option_B", 0.0); tg = [target * abs(g) for g in G]
    out = dict(prod=prod, K=K)
    corr = {k: v for k, v in P["rows"].items() if not k.startswith("hybrid") and "option A" not in k}
    mc = [v for k, v in corr.items() if k.endswith("+ MC")][0]; sb = [v for k, v in corr.items() if k.endswith("+ Sobol")][0]
    out["corr_mc"] = max(t_unbiased(mc, i, tg[i])[1] for i in range(K))
    out["corr_sobol"] = max(t_unbiased(sb, i, tg[i])[1] for i in range(K)) + rot
    S = {"smoothing + MC": [], "smoothing + Sobol": []}
    for f in sorted(glob.glob(os.path.join(folder, f"smooth_{prod}*.json"))):
        d = json.load(open(f))
        for k in S:
            S[k] += [M.with_rmse(dict(r, eps=r.get("eps")), d["R"], G) for r in d["rows"][k]]
    out["smooth_mc"] = max(t_biased(S["smoothing + MC"], i, tg[i], G)[1] for i in range(K)) if S["smoothing + MC"] else None
    out["smooth_sobol"] = max(t_biased(S["smoothing + Sobol"], i, tg[i], G)[1] for i in range(K)) if S["smoothing + Sobol"] else None
    KN = M.kn_groups(folder, prod, G) if glob.glob(os.path.join(folder, f"kn_{prod}*.json")) else {}
    for key, pick in (("hybrid", lambda lab: lab.startswith("hybrid")), ("gva", lambda lab: lab.startswith("GVA"))):
        best = (None, INF)
        for lab, rows in KN.items():
            if pick(lab):
                t = max(t_biased(rows, i, tg[i], G)[1] for i in range(K))
                if t < best[1]:
                    best = (lab, t)
        out[key] = best if any(pick(l) for l in KN) else None
    hyb_bump = (P.get("hybrid") or {}).get("choice", "").startswith("central bump")
    if not hyb_bump:                                   # B1-B5: per-Greek CRN bump
        b = P["bump"]; per = [(b["sd"][i] / tg[i]) ** 2 * b["time_per_path"][i] for i in range(K)]
        out["bump_all"], out["bump_per_greek"], out["bump_src"] = sum(per), sum(per) / K, "MC"
    else:                                              # B6: the hybrid's bump, steps tuned per Greek (RMSE incl. step bias)
        tb = []
        for k_, v in P["rows"].items():                # MC and Sobol: the better of the two
            if k_.startswith("hybrid"):
                hb = [M.with_rmse(r, r.get("R", P.get("R", 8)), G) for r in v]
                tb.append((max(t_biased(hb, i, tg[i], G)[1] for i in range(K)), k_.rsplit(" + ", 1)[1]))
        out["bump_all"], out["bump_src"] = min(tb); out["bump_per_greek"] = out["bump_all"] / K
    c = min(out["corr_mc"], out["corr_sobol"])
    out["break_even"] = c / out["bump_per_greek"]
    return out


NAME = {"b1": "B1 barrier (GBM)", "b2": "B2 Phoenix (Heston)", "b3": "B3 barrier (GBM + Hull–White)", "credit": "B4 credit autocallable",
        "lgm": "B5 range accrual (LGM)", "cva_csa": "B6 CVA with a CSA"}


def ft(t):
    if t == INF:
        return "not reached"
    return f"{t:.2f} s" if t < 1 else f"{t:.1f} s" if t < 60 else f"{t / 60:.0f} min" if t < 3600 else f"{t / 3600:.1f} h"


def markdown(folder, picks=None):
    """the table 'which method is fastest' at 1% and 0.5%; picks: {product: (method, time)} of the automatic selection"""
    short = lambda lab: (lab.replace("hybrid: δ + event time (Kovalov–Naumann), ", "").replace(" (Naumann)", "").replace(", axis", "")
                         .replace(" + Sobol", ", Sobol").replace(" + MC", ", MC"))
    L = ["| benchmark (Greeks) | accuracy | δ-correction (+ coin on B4, B5) | hybrid: δ + event time | smoothing (best ε) | GVA (Naumann) | CRN bump | **fastest** |"
         + (" automatic selection |" if picks else ""), "|---" * (8 + bool(picks)) + "|"]
    for p in NAME:
        if not os.path.exists(os.path.join(folder, f"paths_{p}.json")):
            continue
        for tgt in (0.01, 0.005):
            r = summary(folder, p, tgt)
            coin = p in ("credit", "lgm")                       # the default threshold integrated over the coin
            src_c = "Sobol" if r["corr_sobol"] < r["corr_mc"] else "MC"
            cells = {"δ-correction": (min(r["corr_mc"], r["corr_sobol"]), ("δ + coin, " if coin else "") + src_c),
                     "smoothing": (min(r["smooth_mc"] or INF, r["smooth_sobol"] or INF), "Sobol" if (r["smooth_sobol"] or INF) < (r["smooth_mc"] or INF) else "MC"),
                     "bump": (r["bump_all"], r.get("bump_src", "MC"))}
            for key, nm in (("hybrid", "hybrid"), ("gva", "GVA")):
                cells[nm] = (r[key][1], short(r[key][0] or "")) if r[key] else (None, "")
            best = min((m for m in cells if cells[m][0] is not None), key=lambda m: cells[m][0])
            best_lab = "δ + coin" if (best == "δ-correction" and coin) else best
            def cell(m):
                t, v = cells[m]
                if t is None:
                    return "n/a" if m == "hybrid" else "not run"
                txt = ft(t) + ("" if t == INF else f" ({v})")
                return f"**{txt}**" if m == best else txt
            row = (f"| {NAME[p] + f' ({r[chr(75)]})' if tgt == 0.01 else ''} | {tgt:.1%} | {cell('δ-correction')} | {cell('hybrid')} | "
                   f"{cell('smoothing')} | {cell('GVA')} | {cell('bump')} | **{best_lab}** |")
            if picks:
                m, t = picks.get((p, tgt), ("", None))
                row += f" {m}" + (f": {ft(t)}" if t is not None else "") + " |"
            L.append(row.replace("1.0%", "1%"))
    return "\n".join(L)


if __name__ == "__main__":
    folder = sys.argv[1]
    if len(sys.argv) > 2 and sys.argv[2] == "markdown":
        print(markdown(folder))
    else:
        target = float(sys.argv[2]) if len(sys.argv) > 2 else 0.01
        rows = [summary(folder, p, target) for p in NAME if os.path.exists(os.path.join(folder, f"paths_{p}.json"))]
        json.dump(rows, sys.stdout, indent=1, default=str)
