# Results — catalogue

**Manifest:** [MANIFEST.md](MANIFEST.md) — every file, the script and the code commit that produced it, and where it is used
(rebuild: `python benchmarks/make_manifest.py > results/MANIFEST.md`). Since the bucket-risk runs every JSON also carries a
`provenance` field (code commit, uncommitted changes, script, settings: `benchmarks/provenance.py`).

Raw outputs (JSON and logs) behind every number published in this repository and in the paper draft. For each result:
the file, the script and command that produced it, and where it is used. All runs: 10 threads, `OPENBLAS_NUM_THREADS=1`,
compiled tapes; times are machine-dependent. Logs are the scripts' standard output (AADC licence banners removed).

## 1. Paths and time to a given accuracy — benchmarks 1–5 (`accuracy/`)
Used in: [docs/accuracy_tables.md](../docs/accuracy_tables.md) (built by `benchmarks/make_accuracy_tables.py accuracy`),
README section "Paths and time for a given accuracy", paper draft v20 Tables 8, 10, 12, 15, 18.

| files | what | produced by |
|---|---|---|
| `paths_<p>.json/.log`, p = b1, b2, b3, credit, lgm | the correction: MC, Sobol option B (512 pilot paths), option A; the reference Greek | `benchmarks/bench_paths_for_accuracy.py` (commands below) |
| `smooth_<p>*.json/.log` | smoothing, ε grid, MC and Sobol | `benchmarks/bench_smoothing_paths.py` |
| `kn_<p>.json`, `kn_<credit,lgm>_s001.json` | Kovalov–Naumann: GVA-local (s grid), GVA-integral, event time 1st/2nd order | `benchmarks/bench_kn_paths.py` (bitwise equal to these runs, checked on benchmarks 1 and 4) |

```
C="R=32 R_HI=16 M_RSWITCH=15 STOP_TARGET=0.005 N_PILOT=512 M_LO=8"
env $C PRODUCT=b1 M_HI=20 OUT=paths_b1.json python benchmarks/bench_paths_for_accuracy.py
env $C PRODUCT=b3 M_HI=20 OUT=paths_b3.json python benchmarks/bench_paths_for_accuracy.py
env $C PRODUCT=b2 M_HI=20 NO_OPTION_A=1 OUT=paths_b2.json python benchmarks/bench_paths_for_accuracy.py
env $C PRODUCT=credit M_HI=19 MODES=coin OUT=paths_credit.json python benchmarks/bench_paths_for_accuracy.py
R=16 STOP_TARGET=0.005 N_PILOT=512 M_LO=8 PRODUCT=lgm M_HI=11 OUT=paths_lgm.json python benchmarks/bench_paths_for_accuracy.py
PRODUCT=<b1|b2|b3> REF_JSON=paths_<p>.json EPS=0.01,0.03,0.1,0.3,1,3,10 M_LO=10 M_HI=21 R=16 OUT=smooth_<p>.json python benchmarks/bench_smoothing_paths.py
PRODUCT=b1 REF_JSON=paths_b1.json EPS=0.01,0.03,0.1,0.3,1,3,10 M_LO=10 M_HI=21 R=32 OUT=smooth_b1_r32.json python benchmarks/bench_smoothing_paths.py   # 32 repetitions (6.12); merged, the larger R kept
PRODUCT=<b1|b2|b3> REF_JSON=paths_<p>.json EPS=0.01,0.03,0.1,0.3 M_LO=21 M_HI=23 R=8 OUT=smooth_<p>_big.json python benchmarks/bench_smoothing_paths.py
PRODUCT=credit REF_JSON=paths_credit.json EPS=0.02,0.05,0.1,0.2,0.5,1,2 M_LO=10 M_HI=20 R=16 OUT=smooth_credit.json python benchmarks/bench_smoothing_paths.py
PRODUCT=lgm REF_JSON=paths_lgm.json EPS=0.1,0.3,1,2,5,10,20 M_LO=10 M_HI=18 R=16 OUT=smooth_lgm.json python benchmarks/bench_smoothing_paths.py
REF_DIR=. S_FRACS=0.03,0.1,0.3 python benchmarks/bench_kn_paths.py
REF_DIR=. CASES=credit,lgm S_FRACS=0.01 SKIP_EVENT=1 OUT_SUFFIX=_s001 python benchmarks/bench_kn_paths.py
```

## 2. Heston digital: quasi-Monte Carlo (`heston_qmc/`)
`fix_qmc_heston.json/.log` — Sobol gain by variance scheme, options A and B (512 pilot paths), equal-time RMSE and paths
to 1% / 0.5% against smoothing. Command: `N_PILOT=512 OUT=fix_qmc_heston.json python benchmarks/bench_slides_qmc.py`;
figures: `FROM_JSON=fix_qmc_heston.json PLOTS=1 python benchmarks/bench_slides_qmc.py`.
Used in: README (Heston equal-time gain 9–31×), paper draft v20 Section 5 (Tables 3, `qmc_paths`, `qmc_time`, `qmc_ab`,
Figures 1–2).

## 3. LGM range accrual: Sobol gain (`lgm_sobol/`)
`fix_lgm_sobol_R32.log` — 32 × 4096 paths, MC vs Sobol option B: gains 3.3× / 15.9× / 69× / 35×.
Command: `SOBOL=1 R=32 N=4096 N_PILOT=512 python benchmarks/bench_lgm_range_accrual.py`. Used in: paper draft v20 (`lgm_res`).

## 4. Event-time correction of Kovalov–Naumann (`kovalov_naumann/`)
`kn_event_<credit|lgm|timer_*>.json/.log` — the event-time correction (1st order, 2nd order Stein / quadrature) against
the correction of this repository on the same paths. Used in: [docs/comparison_kovalov_naumann.md](../docs/comparison_kovalov_naumann.md).
```
PRODUCT=credit R=16 NPATH=8192 OUT=kn_event_credit.json python benchmarks/bench_event_time.py
PRODUCT=lgm R=8 NPATH=1024 OUT=kn_event_lgm.json python benchmarks/bench_event_time.py
PRODUCT=timer XI=<0.3|0.5> NSTEP=<52|208> R=16 NPATH=16384 OUT=kn_event_timer_xi<XI>_N<NSTEP>.json python benchmarks/bench_event_time.py
```

## 5. Examples (`examples/`)
| file | example | result |
|---|---|---|
| `example_barrier_hw_ql_R32.log` | `examples/example_barrier_hw_ql.py` (QuantLib processes and call payoff; `R=32`) | Sobol reduces the error 5.1×; Greeks within 2 s.e. of MC and of the CRN bump; frozen-branch check |
| `example_barrier_hw_ql_R32_v1.log` | the same, version before the QuantLib payoff (#30) | bitwise the same Greeks |
| `example_cva_csa.log` | `examples/example_cva_csa.py` (`R=4`; PR #35) | all roots: every Greek within 0.9 s.e. of the bump; one root per pair 4–14 s.e. off (signed dg/du, material Greeks) |

## 6. The hybrid: families, choice, bitwise check (`hybrid/`)
`hybrid_<p>.json`, p = b1, b2, b3, credit, lgm, cva_csa — the families of discontinuities found on the tape, the method
`AutoSelectDriver` chose, and whether its run is bitwise equal to the chosen driver's on the same paths (B1–B5: yes;
B6: it chose a CRN bump, its rows are its own run). Logs: `hybrid_check.log`, `hybrid_check_cva.log`.
Command: `OPENBLAS_NUM_THREADS=1 OUT_DIR=hybrid python benchmarks/bench_hybrid_check.py` (`CASES=cva_csa` for B6).
Used in: [docs/accuracy_tables.md](../docs/accuracy_tables.md) (the hybrid rows of B1–B5), README summary table.

## 7. Benchmark 6: CVA with a CSA (`cva_csa/`)
| file | what | produced by |
|---|---|---|
| `bump_ref_cva_csa.json/.log` | the reference: CRN central bump, 2^23 paths, steps h and 2h, Richardson | `python benchmarks/bench_cva_csa_bump_ref.py` |
| `paths_cva_csa.json/.log` | the δ-correction with every crossing, MC and Sobol option B, 8 repetitions | `PRODUCT=cva_csa R=8 M_LO=8 M_HI=11 N_PILOT=512 BUMP_M=131072 python benchmarks/bench_paths_for_accuracy.py` |
| `paths_cva_csa_hybrid.json/.log` | the hybrid (it chose the CRN bump, steps per Greek), MC and Sobol, with its setup time | `PRODUCT=cva_csa MODES=hybrid REF_GREEK=0.13087833,-0.051197543,0.12894759 R=8 M_LO=10 M_HI=17 N_PILOT=512 BUMP_M=131072 python benchmarks/bench_paths_for_accuracy.py` |
| `smooth_cva_csa.json/.log` | smoothing, ε ∈ {0.1, 0.3, 1, 3} × MTA, MC and Sobol | `PRODUCT=cva_csa REF_JSON=paths_cva_csa.json EPS=0.1,0.3,1,3 M_LO=10 M_HI=18 R=8 python benchmarks/bench_smoothing_paths.py` |
| `smooth_cva_csa_r32.json/.log` | the same with 32 repetitions and ε = 0.03 added (6.12); merged with the above, the larger R kept | `PRODUCT=cva_csa REF_JSON=paths_cva_csa.json EPS=0.03,0.1,0.3,1,3 M_LO=10 M_HI=18 R=32 OUT=smooth_cva_csa_r32.json python benchmarks/bench_smoothing_paths.py` |

The table: `benchmarks/merge_cva_csa_inputs.py` (the reference replaces the correction's own estimate), then
`benchmarks/make_accuracy_tables.py` (commands in [docs/accuracy_tables.md](../docs/accuracy_tables.md)).
The correction check against the bump with all four Greeks: `examples/example_cva_csa.log` (section 5).

## 8. Timer option (`timer/`)
`timer_paths_xi<0.3|0.5>_N<52|208>.json/.log` — δ (grid target), the event-time term of Kovalov–Naumann 2nd order
(continuous target), the hybrid with either target; MC and Sobol option B, 16 repetitions.
Command: `XI=<ξ> NSTEP=<N> R=16 M_LO=10 M_HI=<15 for 52 steps, 14 for 208> python benchmarks/bench_timer_paths.py`.
`hybrid_choice.json` — the choice of the hybrid with the continuous target and the Hill index of the event-time term.
The ξ = 0.5 runs were made before the tail check was added to the hybrid; their rows "auto, target continuous" are
stale and unused. With the current code the hybrid falls back to δ there: `hybrid_fallback_check_xi0.5_N<52|208>.json`
(`KINDS="auto, target continuous" M_HI=11`) are bitwise equal to the "delta (grid)" rows of the same files.
Tables: `python benchmarks/make_timer_tables.py results/timer/hybrid_choice.json results/timer/timer_paths_xi*_N*.json`.

## 9. Performance audit (`performance/`)
`audit.py` (cores used, CPU time, cost against one AAD pass, per method and benchmark; `audit_*.json`), `sweep.py`
(`sweep.log`: independent vs batched indicator jobs per number of paths, bitwise check), `gil.py` (parallel efficiency
of AADC calls from Python threads). Used in: [docs/performance.md](../docs/performance.md).
Benchmark 5 was re-timed with the batched driver (`accuracy/paths_lgm.*`, the event-time rows of `accuracy/kn_lgm.json`;
same commands as section 1): means and standard deviations bitwise equal to the previous run, times 1.2–3x lower; the
pilot of option B keeps its previous measurement (see the `note` in `paths_lgm.json`).

## 10. Automatic selection: the race (`race/`)
`race_<p>.json` (all forecasts per candidate and source, the referee, the pick, the calibration cost), `race_1pct.log`;
`pilot_event.json`: the one-off Sobol pilot on the event tapes of benchmarks 4 and 5 (median of 3), added to the Sobol
times of the hybrid rows (`accuracy/kn_<credit,lgm>.json`, field `pilot_time_event`).
Command: `PRODUCTS=<p> BUDGET=5 OUT=race_<p>.json python benchmarks/bench_race.py`. Used in: README "Which method is
fastest", [docs/auto_select.md](../docs/auto_select.md).

## 11. Bucket risks (`buckets/`)
Benchmarks 1 and 2 with bucketed parameters (`benchmarks/bench_buckets.py`): `paths_b1b/b2b` (the correction, MC and Sobol,
and the per-Greek CRN bump), `smooth_b1b/b2b`, `kn_b1b/b2b` (GVA). The paths runs stop when every Greek is within 0.5% of
its group's total (target A). Commands:
```
C="R=32 R_HI=16 M_RSWITCH=15 STOP_TARGET=0.005 N_PILOT=512 M_LO=8"
env $C PRODUCT=b1b M_HI=20 OUT=paths_b1b.json python benchmarks/bench_paths_for_accuracy.py
env $C NO_OPTION_A=1 PRODUCT=b2b M_HI=20 OUT=paths_b2b.json python benchmarks/bench_paths_for_accuracy.py
PRODUCT=<b1b|b2b> REF_JSON=paths_<p>.json EPS=0.01,0.03,0.1,0.3,1,3 M_LO=10 M_HI=21 R=16 OUT=smooth_<p>.json python benchmarks/bench_smoothing_paths.py
REF_DIR=. OUT_DIR=. CASES=b1b,b2b S_FRACS=0.03,0.1,0.3 python benchmarks/bench_kn_paths.py
python benchmarks/make_summary_table.py . buckets
```
Used in: README "Bucket risks".
