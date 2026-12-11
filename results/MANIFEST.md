# Results — manifest

Every file under `results/`: the script that produced it, the code it was produced with, and where it is used.
Code: the commit recorded in the file's `provenance` (with `+` if the working tree had uncommitted changes);
for files written before provenance was recorded, *added in* the commit that added the file (the code was at
that commit or earlier). Commands: [results/README.md](README.md). Rebuild: `python benchmarks/make_manifest.py > results/MANIFEST.md`.

| file | produced by | code | used in |
|---|---|---|---|
| `accuracy/kn_b1.json` | benchmarks/bench_kn_paths.py | added in `868c403` | docs/accuracy_tables.md B1-B5 (GVA, hybrid rows); README |
| `accuracy/kn_b2.json` | benchmarks/bench_kn_paths.py | added in `868c403` | docs/accuracy_tables.md B1-B5 (GVA, hybrid rows); README |
| `accuracy/kn_b3.json` | benchmarks/bench_kn_paths.py | added in `868c403` | docs/accuracy_tables.md B1-B5 (GVA, hybrid rows); README |
| `accuracy/kn_credit.json` | benchmarks/bench_kn_paths.py | added in `868c403` | docs/accuracy_tables.md B1-B5 (GVA, hybrid rows); README |
| `accuracy/kn_credit_s001.json` | benchmarks/bench_kn_paths.py | added in `868c403` | docs/accuracy_tables.md B1-B5 (GVA, hybrid rows); README |
| `accuracy/kn_lgm.json` | benchmarks/bench_kn_paths.py | added in `868c403` | docs/accuracy_tables.md B1-B5 (GVA, hybrid rows); README |
| `accuracy/kn_lgm_s001.json` | benchmarks/bench_kn_paths.py | added in `868c403` | docs/accuracy_tables.md B1-B5 (GVA, hybrid rows); README |
| `accuracy/paths_b1.json` | benchmarks/bench_paths_for_accuracy.py | added in `868c403` | docs/accuracy_tables.md B1-B5; README 'Which method is fastest' |
| `accuracy/paths_b1.log` | benchmarks/bench_paths_for_accuracy.py | added in `868c403` | docs/accuracy_tables.md B1-B5; README 'Which method is fastest' |
| `accuracy/paths_b2.json` | benchmarks/bench_paths_for_accuracy.py | added in `868c403` | docs/accuracy_tables.md B1-B5; README 'Which method is fastest' |
| `accuracy/paths_b2.log` | benchmarks/bench_paths_for_accuracy.py | added in `868c403` | docs/accuracy_tables.md B1-B5; README 'Which method is fastest' |
| `accuracy/paths_b3.json` | benchmarks/bench_paths_for_accuracy.py | added in `868c403` | docs/accuracy_tables.md B1-B5; README 'Which method is fastest' |
| `accuracy/paths_b3.log` | benchmarks/bench_paths_for_accuracy.py | added in `868c403` | docs/accuracy_tables.md B1-B5; README 'Which method is fastest' |
| `accuracy/paths_credit.json` | benchmarks/bench_paths_for_accuracy.py | added in `868c403` | docs/accuracy_tables.md B1-B5; README 'Which method is fastest' |
| `accuracy/paths_credit.log` | benchmarks/bench_paths_for_accuracy.py | added in `868c403` | docs/accuracy_tables.md B1-B5; README 'Which method is fastest' |
| `accuracy/paths_lgm.json` | benchmarks/bench_paths_for_accuracy.py | added in `868c403` | docs/accuracy_tables.md B1-B5; README 'Which method is fastest' |
| `accuracy/paths_lgm.log` | benchmarks/bench_paths_for_accuracy.py | added in `868c403` | docs/accuracy_tables.md B1-B5; README 'Which method is fastest' |
| `accuracy/smooth_b1.json` | benchmarks/bench_smoothing_paths.py | added in `868c403` | docs/accuracy_tables.md B1-B5 (smoothing rows); README |
| `accuracy/smooth_b1.log` | benchmarks/bench_smoothing_paths.py | added in `868c403` | docs/accuracy_tables.md B1-B5 (smoothing rows); README |
| `accuracy/smooth_b1_big.json` | benchmarks/bench_smoothing_paths.py | added in `868c403` | docs/accuracy_tables.md B1-B5 (smoothing rows); README |
| `accuracy/smooth_b1_big.log` | benchmarks/bench_smoothing_paths.py | added in `868c403` | docs/accuracy_tables.md B1-B5 (smoothing rows); README |
| `accuracy/smooth_b1_r32.json` | benchmarks/bench_smoothing_paths.py | `f5cda4a` | docs/accuracy_tables.md B1-B5 (smoothing rows); README |
| `accuracy/smooth_b1_r32.log` | benchmarks/bench_smoothing_paths.py | added in `ec7d821` | docs/accuracy_tables.md B1-B5 (smoothing rows); README |
| `accuracy/smooth_b2.json` | benchmarks/bench_smoothing_paths.py | added in `868c403` | docs/accuracy_tables.md B1-B5 (smoothing rows); README |
| `accuracy/smooth_b2.log` | benchmarks/bench_smoothing_paths.py | added in `868c403` | docs/accuracy_tables.md B1-B5 (smoothing rows); README |
| `accuracy/smooth_b2_big.json` | benchmarks/bench_smoothing_paths.py | added in `868c403` | docs/accuracy_tables.md B1-B5 (smoothing rows); README |
| `accuracy/smooth_b2_big.log` | benchmarks/bench_smoothing_paths.py | added in `868c403` | docs/accuracy_tables.md B1-B5 (smoothing rows); README |
| `accuracy/smooth_b3.json` | benchmarks/bench_smoothing_paths.py | added in `868c403` | docs/accuracy_tables.md B1-B5 (smoothing rows); README |
| `accuracy/smooth_b3.log` | benchmarks/bench_smoothing_paths.py | added in `868c403` | docs/accuracy_tables.md B1-B5 (smoothing rows); README |
| `accuracy/smooth_b3_big.json` | benchmarks/bench_smoothing_paths.py | added in `868c403` | docs/accuracy_tables.md B1-B5 (smoothing rows); README |
| `accuracy/smooth_b3_big.log` | benchmarks/bench_smoothing_paths.py | added in `868c403` | docs/accuracy_tables.md B1-B5 (smoothing rows); README |
| `accuracy/smooth_credit.json` | benchmarks/bench_smoothing_paths.py | added in `868c403` | docs/accuracy_tables.md B1-B5 (smoothing rows); README |
| `accuracy/smooth_credit.log` | benchmarks/bench_smoothing_paths.py | added in `868c403` | docs/accuracy_tables.md B1-B5 (smoothing rows); README |
| `accuracy/smooth_lgm.json` | benchmarks/bench_smoothing_paths.py | added in `868c403` | docs/accuracy_tables.md B1-B5 (smoothing rows); README |
| `accuracy/smooth_lgm.log` | benchmarks/bench_smoothing_paths.py | added in `868c403` | docs/accuracy_tables.md B1-B5 (smoothing rows); README |
| `buckets/bump_bias_b5b.json` | benchmarks/bench_bump_bias.py (PRODUCT=b5b) | `c0acab0`+ | README 'Bucket risks' (the bias of the fixed-step bump on B5b) |
| `buckets/bump_bias_b5b.log` | benchmarks/bench_bump_bias.py (PRODUCT=b5b) | added in `a5c548e` | README 'Bucket risks' (the bias of the fixed-step bump on B5b) |
| `buckets/kn_b1b.json` | benchmarks/bench_kn_paths.py (CASES=b1b,b2b|b5b) | added in `448b456` | README 'Bucket risks' |
| `buckets/kn_b2b.json` | benchmarks/bench_kn_paths.py (CASES=b1b,b2b|b5b) | added in `448b456` | README 'Bucket risks' |
| `buckets/kn_b5b.json` | benchmarks/bench_kn_paths.py (CASES=b1b,b2b|b5b) | `c0acab0`+ | README 'Bucket risks' |
| `buckets/kn_b5b.log` | benchmarks/bench_kn_paths.py (CASES=b1b,b2b|b5b) | added in `a5c548e` | README 'Bucket risks' |
| `buckets/kn_buckets.log` | benchmarks/bench_kn_paths.py (CASES=b1b,b2b|b5b) | added in `448b456` | README 'Bucket risks' |
| `buckets/paths_b1b.json` | benchmarks/bench_paths_for_accuracy.py (PRODUCT=b1b|b2b|b5b) | added in `448b456` | README 'Bucket risks' |
| `buckets/paths_b1b.log` | benchmarks/bench_paths_for_accuracy.py (PRODUCT=b1b|b2b|b5b) | added in `448b456` | README 'Bucket risks' |
| `buckets/paths_b2b.json` | benchmarks/bench_paths_for_accuracy.py (PRODUCT=b1b|b2b|b5b) | added in `448b456` | README 'Bucket risks' |
| `buckets/paths_b2b.log` | benchmarks/bench_paths_for_accuracy.py (PRODUCT=b1b|b2b|b5b) | added in `448b456` | README 'Bucket risks' |
| `buckets/paths_b5b.json` | benchmarks/bench_paths_for_accuracy.py (PRODUCT=b1b|b2b|b5b) | `c0acab0` | README 'Bucket risks' |
| `buckets/paths_b5b.log` | benchmarks/bench_paths_for_accuracy.py (PRODUCT=b1b|b2b|b5b) | added in `a5c548e` | README 'Bucket risks' |
| `buckets/smooth_b1b.json` | benchmarks/bench_smoothing_paths.py (PRODUCT=b1b|b2b|b5b) | added in `448b456` | README 'Bucket risks' |
| `buckets/smooth_b1b.log` | benchmarks/bench_smoothing_paths.py (PRODUCT=b1b|b2b|b5b) | added in `448b456` | README 'Bucket risks' |
| `buckets/smooth_b2b.json` | benchmarks/bench_smoothing_paths.py (PRODUCT=b1b|b2b|b5b) | added in `448b456` | README 'Bucket risks' |
| `buckets/smooth_b2b.log` | benchmarks/bench_smoothing_paths.py (PRODUCT=b1b|b2b|b5b) | added in `448b456` | README 'Bucket risks' |
| `buckets/smooth_b5b.json` | benchmarks/bench_smoothing_paths.py (PRODUCT=b1b|b2b|b5b) | `c0acab0` | README 'Bucket risks' |
| `buckets/smooth_b5b.log` | benchmarks/bench_smoothing_paths.py (PRODUCT=b1b|b2b|b5b) | added in `a5c548e` | README 'Bucket risks' |
| `bump_bias/bump_bias_b1.json` | benchmarks/bench_bump_bias.py (PRODUCT=b1|b2|b3|credit|lgm; R=32 N=4096) | `3c793bf`+ | README 'Which method is fastest' (bump vs δ on the same Sobol points: does not resolve the bias) |
| `bump_bias/bump_bias_b1.log` | benchmarks/bench_bump_bias.py (PRODUCT=b1|b2|b3|credit|lgm; R=32 N=4096) | added in `f5cda4a` | README 'Which method is fastest' (bump vs δ on the same Sobol points: does not resolve the bias) |
| `bump_bias/bump_bias_b2.json` | benchmarks/bench_bump_bias.py (PRODUCT=b1|b2|b3|credit|lgm; R=32 N=4096) | `3c793bf`+ | README 'Which method is fastest' (bump vs δ on the same Sobol points: does not resolve the bias) |
| `bump_bias/bump_bias_b2.log` | benchmarks/bench_bump_bias.py (PRODUCT=b1|b2|b3|credit|lgm; R=32 N=4096) | added in `f5cda4a` | README 'Which method is fastest' (bump vs δ on the same Sobol points: does not resolve the bias) |
| `bump_bias/bump_bias_b3.json` | benchmarks/bench_bump_bias.py (PRODUCT=b1|b2|b3|credit|lgm; R=32 N=4096) | `3c793bf`+ | README 'Which method is fastest' (bump vs δ on the same Sobol points: does not resolve the bias) |
| `bump_bias/bump_bias_b3.log` | benchmarks/bench_bump_bias.py (PRODUCT=b1|b2|b3|credit|lgm; R=32 N=4096) | added in `f5cda4a` | README 'Which method is fastest' (bump vs δ on the same Sobol points: does not resolve the bias) |
| `bump_bias/bump_bias_credit.json` | benchmarks/bench_bump_bias.py (PRODUCT=b1|b2|b3|credit|lgm; R=32 N=4096) | `3c793bf`+ | README 'Which method is fastest' (bump vs δ on the same Sobol points: does not resolve the bias) |
| `bump_bias/bump_bias_credit.log` | benchmarks/bench_bump_bias.py (PRODUCT=b1|b2|b3|credit|lgm; R=32 N=4096) | added in `f5cda4a` | README 'Which method is fastest' (bump vs δ on the same Sobol points: does not resolve the bias) |
| `bump_bias/bump_bias_lgm.json` | benchmarks/bench_bump_bias.py (PRODUCT=b1|b2|b3|credit|lgm; R=32 N=4096) | `3c793bf`+ | README 'Which method is fastest' (bump vs δ on the same Sobol points: does not resolve the bias) |
| `bump_bias/bump_bias_lgm.log` | benchmarks/bench_bump_bias.py (PRODUCT=b1|b2|b3|credit|lgm; R=32 N=4096) | added in `f5cda4a` | README 'Which method is fastest' (bump vs δ on the same Sobol points: does not resolve the bias) |
| `bump_bias/bump_bias_mc_b1.json` | benchmarks/bench_bump_bias_mc.py (PRODUCT=b1|b2|b3|credit|lgm) | `3c793bf`+ | README 'Which method is fastest' (the bias of the fixed-step bump, B1-B5) |
| `bump_bias/bump_bias_mc_b1.log` | benchmarks/bench_bump_bias_mc.py (PRODUCT=b1|b2|b3|credit|lgm) | added in `f5cda4a` | README 'Which method is fastest' (the bias of the fixed-step bump, B1-B5) |
| `bump_bias/bump_bias_mc_b2.json` | benchmarks/bench_bump_bias_mc.py (PRODUCT=b1|b2|b3|credit|lgm) | `3c793bf`+ | README 'Which method is fastest' (the bias of the fixed-step bump, B1-B5) |
| `bump_bias/bump_bias_mc_b2.log` | benchmarks/bench_bump_bias_mc.py (PRODUCT=b1|b2|b3|credit|lgm) | added in `f5cda4a` | README 'Which method is fastest' (the bias of the fixed-step bump, B1-B5) |
| `bump_bias/bump_bias_mc_b3.json` | benchmarks/bench_bump_bias_mc.py (PRODUCT=b1|b2|b3|credit|lgm) | `3c793bf`+ | README 'Which method is fastest' (the bias of the fixed-step bump, B1-B5) |
| `bump_bias/bump_bias_mc_b3.log` | benchmarks/bench_bump_bias_mc.py (PRODUCT=b1|b2|b3|credit|lgm) | added in `f5cda4a` | README 'Which method is fastest' (the bias of the fixed-step bump, B1-B5) |
| `bump_bias/bump_bias_mc_credit.json` | benchmarks/bench_bump_bias_mc.py (PRODUCT=b1|b2|b3|credit|lgm) | `3c793bf`+ | README 'Which method is fastest' (the bias of the fixed-step bump, B1-B5) |
| `bump_bias/bump_bias_mc_credit.log` | benchmarks/bench_bump_bias_mc.py (PRODUCT=b1|b2|b3|credit|lgm) | added in `f5cda4a` | README 'Which method is fastest' (the bias of the fixed-step bump, B1-B5) |
| `bump_bias/bump_bias_mc_lgm.json` | benchmarks/bench_bump_bias_mc.py (PRODUCT=b1|b2|b3|credit|lgm) | `3c793bf`+ | README 'Which method is fastest' (the bias of the fixed-step bump, B1-B5) |
| `bump_bias/bump_bias_mc_lgm.log` | benchmarks/bench_bump_bias_mc.py (PRODUCT=b1|b2|b3|credit|lgm) | added in `f5cda4a` | README 'Which method is fastest' (the bias of the fixed-step bump, B1-B5) |
| `cva_csa/bump_ref_cva_csa.json` | benchmarks/bench_cva_csa_bump_ref.py | added in `44137e9` | B6 reference: docs/accuracy_tables.md, docs/methodology.md |
| `cva_csa/bump_ref_cva_csa.log` | benchmarks/bench_cva_csa_bump_ref.py | added in `44137e9` | B6 reference: docs/accuracy_tables.md, docs/methodology.md |
| `cva_csa/paths_cva_csa.json` | benchmarks/bench_paths_for_accuracy.py (PRODUCT=cva_csa) | added in `44137e9` | docs/accuracy_tables.md B6; README |
| `cva_csa/paths_cva_csa.log` | benchmarks/bench_paths_for_accuracy.py (PRODUCT=cva_csa) | added in `44137e9` | docs/accuracy_tables.md B6; README |
| `cva_csa/paths_cva_csa_hybrid.json` | benchmarks/bench_paths_for_accuracy.py (PRODUCT=cva_csa MODES=hybrid) | added in `44137e9` | docs/accuracy_tables.md B6 (bump rows); README |
| `cva_csa/paths_cva_csa_hybrid.log` | benchmarks/bench_paths_for_accuracy.py (PRODUCT=cva_csa MODES=hybrid) | added in `44137e9` | docs/accuracy_tables.md B6 (bump rows); README |
| `cva_csa/smooth_cva_csa.json` | benchmarks/bench_smoothing_paths.py (PRODUCT=cva_csa) | added in `44137e9` | docs/accuracy_tables.md B6; README |
| `cva_csa/smooth_cva_csa.log` | benchmarks/bench_smoothing_paths.py (PRODUCT=cva_csa) | added in `44137e9` | docs/accuracy_tables.md B6; README |
| `cva_csa/smooth_cva_csa_r32.json` | benchmarks/bench_smoothing_paths.py (PRODUCT=cva_csa) | `f5cda4a`+ | docs/accuracy_tables.md B6; README |
| `cva_csa/smooth_cva_csa_r32.log` | benchmarks/bench_smoothing_paths.py (PRODUCT=cva_csa) | added in `ec7d821` | docs/accuracy_tables.md B6; README |
| `examples/example_barrier_hw_ql_R32.log` | examples/example_barrier_hw_ql.py | added in `868c403` | README Examples / QuantLib |
| `examples/example_barrier_hw_ql_R32_v1.log` | examples/example_barrier_hw_ql.py | added in `868c403` | README Examples / QuantLib |
| `examples/example_cancellable_swap.json` | examples/example_cancellable_swap.py (DEG=3 N_POL=2^17; _deg5: DEG=5 N_POL=2^19) | added in `(not committed)` | README Examples (cancellable swap = swap + Bermudan swaption) |
| `examples/example_cancellable_swap.log` | examples/example_cancellable_swap.py (DEG=3 N_POL=2^17; _deg5: DEG=5 N_POL=2^19) | added in `(not committed)` | README Examples (cancellable swap = swap + Bermudan swaption) |
| `examples/example_cancellable_swap_deg5.json` | examples/example_cancellable_swap.py (DEG=3 N_POL=2^17; _deg5: DEG=5 N_POL=2^19) | added in `(not committed)` | README Examples (cancellable swap = swap + Bermudan swaption) |
| `examples/example_cancellable_swap_deg5.log` | examples/example_cancellable_swap.py (DEG=3 N_POL=2^17; _deg5: DEG=5 N_POL=2^19) | added in `(not committed)` | README Examples (cancellable swap = swap + Bermudan swaption) |
| `examples/example_cva_csa.log` | examples/example_cva_csa.py | added in `868c403` | docs/correction_details.md (CVA with a CSA) |
| `heston_qmc/fix_qmc_heston.json` | benchmarks/bench_slides_qmc.py | added in `868c403` | README Quasi-Monte Carlo; paper draft |
| `heston_qmc/fix_qmc_heston.log` | benchmarks/bench_slides_qmc.py | added in `868c403` | README Quasi-Monte Carlo; paper draft |
| `hybrid/hybrid_b1.json` | benchmarks/bench_hybrid_check.py | added in `44137e9` | docs/accuracy_tables.md (selection line above each table) |
| `hybrid/hybrid_b2.json` | benchmarks/bench_hybrid_check.py | added in `44137e9` | docs/accuracy_tables.md (selection line above each table) |
| `hybrid/hybrid_b3.json` | benchmarks/bench_hybrid_check.py | added in `44137e9` | docs/accuracy_tables.md (selection line above each table) |
| `hybrid/hybrid_check.log` | benchmarks/bench_hybrid_check.py | added in `44137e9` | docs/accuracy_tables.md (selection line above each table) |
| `hybrid/hybrid_check_cva.log` | benchmarks/bench_hybrid_check.py | added in `44137e9` | docs/accuracy_tables.md (selection line above each table) |
| `hybrid/hybrid_credit.json` | benchmarks/bench_hybrid_check.py | added in `44137e9` | docs/accuracy_tables.md (selection line above each table) |
| `hybrid/hybrid_cva_csa.json` | benchmarks/bench_hybrid_check.py | added in `44137e9` | docs/accuracy_tables.md (selection line above each table) |
| `hybrid/hybrid_lgm.json` | benchmarks/bench_hybrid_check.py | added in `44137e9` | docs/accuracy_tables.md (selection line above each table) |
| `kovalov_naumann/kn_event_credit.json` | benchmarks/bench_event_time.py | added in `868c403` | docs/comparison_kovalov_naumann.md |
| `kovalov_naumann/kn_event_credit.log` | benchmarks/bench_event_time.py | added in `868c403` | docs/comparison_kovalov_naumann.md |
| `kovalov_naumann/kn_event_lgm.json` | benchmarks/bench_event_time.py | added in `868c403` | docs/comparison_kovalov_naumann.md |
| `kovalov_naumann/kn_event_lgm.log` | benchmarks/bench_event_time.py | added in `868c403` | docs/comparison_kovalov_naumann.md |
| `kovalov_naumann/kn_event_timer_xi0.3_N208.json` | benchmarks/bench_event_time.py | added in `868c403` | docs/comparison_kovalov_naumann.md |
| `kovalov_naumann/kn_event_timer_xi0.3_N208.log` | benchmarks/bench_event_time.py | added in `868c403` | docs/comparison_kovalov_naumann.md |
| `kovalov_naumann/kn_event_timer_xi0.3_N52.json` | benchmarks/bench_event_time.py | added in `868c403` | docs/comparison_kovalov_naumann.md |
| `kovalov_naumann/kn_event_timer_xi0.3_N52.log` | benchmarks/bench_event_time.py | added in `868c403` | docs/comparison_kovalov_naumann.md |
| `kovalov_naumann/kn_event_timer_xi0.5_N208.json` | benchmarks/bench_event_time.py | added in `868c403` | docs/comparison_kovalov_naumann.md |
| `kovalov_naumann/kn_event_timer_xi0.5_N208.log` | benchmarks/bench_event_time.py | added in `868c403` | docs/comparison_kovalov_naumann.md |
| `kovalov_naumann/kn_event_timer_xi0.5_N52.json` | benchmarks/bench_event_time.py | added in `868c403` | docs/comparison_kovalov_naumann.md |
| `kovalov_naumann/kn_event_timer_xi0.5_N52.log` | benchmarks/bench_event_time.py | added in `868c403` | docs/comparison_kovalov_naumann.md |
| `lgm_sobol/fix_lgm_sobol_R32.log` | benchmarks/bench_lgm_range_accrual.py (SOBOL=1) | added in `868c403` | paper draft (LGM Sobol gains) |
| `performance/audit.py` | results/performance/audit.py | added in `aec2e56` | docs/performance.md section 1 |
| `performance/audit_b1.json` | results/performance/audit.py | added in `aec2e56` | docs/performance.md section 1 |
| `performance/audit_b3_b2_credit_lgm_cva_csa_timer.json` | results/performance/audit.py | added in `aec2e56` | docs/performance.md section 1 |
| `performance/gil.py` | the audit scripts themselves | added in `aec2e56` | docs/performance.md |
| `performance/sweep.log` | results/performance/sweep.py | added in `aec2e56` | docs/performance.md section 2 |
| `performance/sweep.py` | results/performance/sweep.py | added in `aec2e56` | docs/performance.md section 2 |
| `race/pilot_event.json` | Sobol pilot on the event tapes (median of 3; results/README.md section 10) | added in `6d960db` | the Sobol times of the hybrid rows (kn_<credit,lgm>.json) |
| `race/race_1pct.log` | benchmarks/bench_race.py | added in `6d960db` | README 'Which method is fastest' (last column); docs/auto_select.md |
| `race/race_b1.json` | benchmarks/bench_race.py | added in `6d960db` | README 'Which method is fastest' (last column); docs/auto_select.md |
| `race/race_b2.json` | benchmarks/bench_race.py | added in `6d960db` | README 'Which method is fastest' (last column); docs/auto_select.md |
| `race/race_b3.json` | benchmarks/bench_race.py | added in `6d960db` | README 'Which method is fastest' (last column); docs/auto_select.md |
| `race/race_credit.json` | benchmarks/bench_race.py | added in `6d960db` | README 'Which method is fastest' (last column); docs/auto_select.md |
| `race/race_cva_csa.json` | benchmarks/bench_race.py | added in `6d960db` | README 'Which method is fastest' (last column); docs/auto_select.md |
| `race/race_lgm.json` | benchmarks/bench_race.py | added in `6d960db` | README 'Which method is fastest' (last column); docs/auto_select.md |
| `timer/hybrid_choice.json` | auto_select.AutoSelectDriver choice and Hill index (recorded by hand from its run) | added in `44137e9` | docs/accuracy_tables.md timer tables |
| `timer/hybrid_fallback_check_xi0.5_N208.json` | benchmarks/bench_timer_paths.py (KINDS='auto, target continuous') | added in `44137e9` | the bitwise check of the timer fallback (results/README.md section 8) |
| `timer/hybrid_fallback_check_xi0.5_N52.json` | benchmarks/bench_timer_paths.py (KINDS='auto, target continuous') | added in `44137e9` | the bitwise check of the timer fallback (results/README.md section 8) |
| `timer/timer_paths_xi0.3_N208.json` | benchmarks/bench_timer_paths.py | added in `44137e9` | docs/accuracy_tables.md timer tables; docs/hybrid.md |
| `timer/timer_paths_xi0.3_N208.log` | benchmarks/bench_timer_paths.py | added in `44137e9` | docs/accuracy_tables.md timer tables; docs/hybrid.md |
| `timer/timer_paths_xi0.3_N52.json` | benchmarks/bench_timer_paths.py | added in `44137e9` | docs/accuracy_tables.md timer tables; docs/hybrid.md |
| `timer/timer_paths_xi0.3_N52.log` | benchmarks/bench_timer_paths.py | added in `44137e9` | docs/accuracy_tables.md timer tables; docs/hybrid.md |
| `timer/timer_paths_xi0.5_N208.json` | benchmarks/bench_timer_paths.py | added in `44137e9` | docs/accuracy_tables.md timer tables; docs/hybrid.md |
| `timer/timer_paths_xi0.5_N208.log` | benchmarks/bench_timer_paths.py | added in `44137e9` | docs/accuracy_tables.md timer tables; docs/hybrid.md |
| `timer/timer_paths_xi0.5_N52.json` | benchmarks/bench_timer_paths.py | added in `44137e9` | docs/accuracy_tables.md timer tables; docs/hybrid.md |
| `timer/timer_paths_xi0.5_N52.log` | benchmarks/bench_timer_paths.py | added in `44137e9` | docs/accuracy_tables.md timer tables; docs/hybrid.md |
