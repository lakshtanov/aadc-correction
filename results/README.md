# Results — catalogue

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
