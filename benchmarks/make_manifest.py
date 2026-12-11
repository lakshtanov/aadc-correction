"""make_manifest.py -- results/MANIFEST.md: for every file under results/, the script that produced it, the code it was
produced with, and where it is used. The code commit comes from the file's 'provenance' (written by the benchmark
scripts since the bucket-risk runs); for older files it is not recorded, and the commit that added the file to the
repository is given instead (the code was at that commit or earlier).

    python benchmarks/make_manifest.py > results/MANIFEST.md
"""
import os, json, glob, fnmatch, subprocess

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
# (pattern relative to results/, producing script, used in)
RULES = [
    ("accuracy/paths_*", "benchmarks/bench_paths_for_accuracy.py", "docs/accuracy_tables.md B1-B5; README 'Which method is fastest'"),
    ("accuracy/smooth_*", "benchmarks/bench_smoothing_paths.py", "docs/accuracy_tables.md B1-B5 (smoothing rows); README"),
    ("accuracy/kn_*", "benchmarks/bench_kn_paths.py", "docs/accuracy_tables.md B1-B5 (GVA, hybrid rows); README"),
    ("bump_bias/bump_bias_mc_*", "benchmarks/bench_bump_bias_mc.py (PRODUCT=b1|b2|b3|credit|lgm)", "README 'Which method is fastest' (the bias of the fixed-step bump, B1-B5)"),
    ("bump_bias/bump_bias_*", "benchmarks/bench_bump_bias.py (PRODUCT=b1|b2|b3|credit|lgm; R=32 N=4096)", "README 'Which method is fastest' (bump vs δ on the same Sobol points: does not resolve the bias)"),
    ("buckets/bump_bias_*", "benchmarks/bench_bump_bias.py (PRODUCT=b5b)", "README 'Bucket risks' (the bias of the fixed-step bump on B5b)"),
    ("buckets/paths_*", "benchmarks/bench_paths_for_accuracy.py (PRODUCT=b1b|b2b|b5b)", "README 'Bucket risks'"),
    ("buckets/smooth_*", "benchmarks/bench_smoothing_paths.py (PRODUCT=b1b|b2b|b5b)", "README 'Bucket risks'"),
    ("buckets/kn_*", "benchmarks/bench_kn_paths.py (CASES=b1b,b2b|b5b)", "README 'Bucket risks'"),
    ("cva_csa/bump_ref_*", "benchmarks/bench_cva_csa_bump_ref.py", "B6 reference: docs/accuracy_tables.md, docs/methodology.md"),
    ("cva_csa/paths_cva_csa_hybrid*", "benchmarks/bench_paths_for_accuracy.py (PRODUCT=cva_csa MODES=hybrid)", "docs/accuracy_tables.md B6 (bump rows); README"),
    ("cva_csa/paths_*", "benchmarks/bench_paths_for_accuracy.py (PRODUCT=cva_csa)", "docs/accuracy_tables.md B6; README"),
    ("cva_csa/smooth_*", "benchmarks/bench_smoothing_paths.py (PRODUCT=cva_csa)", "docs/accuracy_tables.md B6; README"),
    ("timer/hybrid_fallback_check_*", "benchmarks/bench_timer_paths.py (KINDS='auto, target continuous')", "the bitwise check of the timer fallback (results/README.md section 8)"),
    ("timer/hybrid_choice.json", "auto_select.AutoSelectDriver choice and Hill index (recorded by hand from its run)", "docs/accuracy_tables.md timer tables"),
    ("timer/timer_paths_*", "benchmarks/bench_timer_paths.py", "docs/accuracy_tables.md timer tables; docs/hybrid.md"),
    ("hybrid/*", "benchmarks/bench_hybrid_check.py", "docs/accuracy_tables.md (selection line above each table)"),
    ("race/pilot_event.json", "Sobol pilot on the event tapes (median of 3; results/README.md section 10)", "the Sobol times of the hybrid rows (kn_<credit,lgm>.json)"),
    ("race/*", "benchmarks/bench_race.py", "README 'Which method is fastest' (last column); docs/auto_select.md"),
    ("performance/audit*", "results/performance/audit.py", "docs/performance.md section 1"),
    ("performance/sweep*", "results/performance/sweep.py", "docs/performance.md section 2"),
    ("performance/*.py", "the audit scripts themselves", "docs/performance.md"),
    ("kovalov_naumann/*", "benchmarks/bench_event_time.py", "docs/comparison_kovalov_naumann.md"),
    ("heston_qmc/*", "benchmarks/bench_slides_qmc.py", "README Quasi-Monte Carlo; paper draft"),
    ("lgm_sobol/*", "benchmarks/bench_lgm_range_accrual.py (SOBOL=1)", "paper draft (LGM Sobol gains)"),
    ("examples/example_cancellable_swap*", "examples/example_cancellable_swap.py (DEG=3 N_POL=2^17; _deg5: DEG=5 N_POL=2^19)", "README Examples (cancellable swap = swap + Bermudan swaption)"),
    ("examples/example_cva_csa*", "examples/example_cva_csa.py", "docs/correction_details.md (CVA with a CSA)"),
    ("examples/example_barrier_hw_ql*", "examples/example_barrier_hw_ql.py", "README Examples / QuantLib"),
]


def added_in(path):
    r = subprocess.run(["git", "-C", ROOT, "log", "--diff-filter=A", "--format=%h", "--", path], capture_output=True, text=True)
    return (r.stdout.strip().splitlines() or ["(not committed)"])[-1]


def main():
    base = os.path.join(ROOT, "results")
    files = sorted(p for p in glob.glob(os.path.join(base, "**", "*"), recursive=True)
                   if os.path.isfile(p) and not p.endswith(("README.md", "MANIFEST.md")))
    lines = ["# Results — manifest", "",
             "Every file under `results/`: the script that produced it, the code it was produced with, and where it is used.",
             "Code: the commit recorded in the file's `provenance` (with `+` if the working tree had uncommitted changes);",
             "for files written before provenance was recorded, *added in* the commit that added the file (the code was at",
             "that commit or earlier). Commands: [results/README.md](README.md). Rebuild: `python benchmarks/make_manifest.py > results/MANIFEST.md`.",
             "", "| file | produced by | code | used in |", "|---|---|---|---|"]
    for p in files:
        rel = os.path.relpath(p, base)
        rule = next(((s, u) for pat, s, u in RULES if fnmatch.fnmatch(rel, pat)), None)
        if rule is None:
            raise SystemExit(f"no rule for results/{rel}: add one to RULES")
        code = None
        if p.endswith(".json"):
            try:
                d = json.load(open(p))
                pv = d.get("provenance") if isinstance(d, dict) else None
                if pv is None and isinstance(d, dict) and len(d) == 1 and isinstance(next(iter(d.values())), dict):
                    pv = next(iter(d.values())).get("provenance")
                if pv and pv.get("commit"):
                    code = f"`{pv['commit'][:7]}`" + ("+" if pv.get("dirty") else "")
            except Exception:
                pass
        if code is None:
            code = f"added in `{added_in(os.path.join('results', rel))}`"
        lines.append(f"| `{rel}` | {rule[0]} | {code} | {rule[1]} |")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
