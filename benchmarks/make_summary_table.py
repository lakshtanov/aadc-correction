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
    best = (None, INF)
    for lab, rows in KN.items():
        t = max(t_biased(rows, i, tg[i], G)[1] for i in range(K))
        if t < best[1]:
            best = (lab, t)
    out["kn"] = best if KN else None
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


if __name__ == "__main__":
    folder = sys.argv[1]
    target = float(sys.argv[2]) if len(sys.argv) > 2 else 0.01
    rows = [summary(folder, p, target) for p in ("b1", "b2", "b3", "credit", "lgm", "cva_csa") if os.path.exists(os.path.join(folder, f"paths_{p}.json"))]
    json.dump(rows, sys.stdout, indent=1, default=str)
