# Performance: vectorisation, threads, and what the timings measure

Every timing in the tables is the wall time of one estimate on a 40-core machine shared with other users, with at most
10 cores per method (AADC `workers=10`; the drivers' own thread pools share them, see below). Random inputs are
generated outside the timed region. This page checks that each method is implemented reasonably, so that the
comparisons measure the methods and not the code.

## 1. Audit: cores used and cost against one AAD pass

One estimate after a warm-up. "Cores" = CPU time of all threads / wall time. "×AAD" = CPU time per path / CPU time per
path of one forward + reverse pass of the same tape (10 workers). Driver as published in the tables (before the
change of section 2). Script: `results/performance/audit.py` (outputs `audit_*.json`); section 2: `sweep.py`
(`sweep.log`); the threading test of the AADC binding: `gil.py`.

| benchmark (paths) | δ-correction | event time, Kovalov–Naumann | GVA-local / GVA-integral (Naumann) | smoothing (one AAD pass) | CRN bump |
|---|---|---|---|---|---|
| B1 (16K) | 2.8–6.6 cores, ×226 | — | 1.0 / 3.1 cores, ×126 / ×400 | 2.9 cores, ×1.4 | — |
| B2 (8K) | 6.9, ×330 | — | 2.2 / 5.8, ×160 / ×443 | 6.5, ×2.0 | — |
| B3 (16K) | 6.7, ×241 | — | 3.7 / 8.3, ×173 / ×438 | 7.6, ×1.1 | — |
| B4 (8K) | 5.6, ×190 | 10.4, ×312 | 3.2 / 9.1, ×805 / ×1339 | 6.7, ×1.4 | — |
| B5 (512) | 2.6, ×1981 | 2.8, ×1849 | 0.7 / 2.2, ×2149 / ×5119 | 1.2, ×1.0 | — |
| B6 (256; bump 16K) | 10.0, ×52 884 (all crossings) | — | — | 8.2, ×0.8 | 7.6, ×2.7 |
| timer (8K) | 8.6, ×387 | 4.8, ×8 | — | — | — |

Reading it:
- **Vectorised everywhere.** No method loops over paths in Python; every AADC call takes all active paths of a
  request at once.
- **The ×200–400 of the δ-correction is the algorithm**, not overhead: without screening every (path, switch) pair is
  solved, a Newton step is one forward + reverse of the whole tape, the jump two more forwards. The ×2000 on B5 is
  756 switches per path; the ×52 884 on B6 the scan of every line for every crossing.
- **Parallel efficiency is the weak point** where a call has few rows: B5 has 512 paths, so one AADC call per switch
  gives each of 10 threads ~50 rows, and the Python binding of a tape with 505 inputs and 757 outputs costs ~2.5 ms per
  call (measured: 10 Python threads calling AADC on 512 rows run only 2.2× faster than one). The same holds for the
  event-time correction (its δ part) and for GVA-local (0.7 cores on B5).
- **The first B1 measurement (2.8 cores) was a cold run**; repeated runs give 4.7–6.6.
- The nominal budget is 10 AADC threads; measured use stays at or slightly above it (event-time correction on B4:
  10.1–10.5 cores, its nested thread pool).

## 2. Batched driver for many switches and few paths

`CorrectionDriverVec2(batch_indicators="auto")`: the job of every switch yields its AADC requests; with ≥ 500 switches
and ≤ 1024 paths the jobs advance in lock step, their small forward requests are merged into large AADC calls, and the
jump test gets the sign flips of all switches as a bit mask (|g(+) − g(−)| only on the rows where another switch flips —
the only rows the cascade test reads). The Greeks are **bitwise identical** in both modes (checked on B1–B6 and the
timer). Measured (wall time of one estimate; old = independent jobs, as before):

| | old | batched |
|---|---|---|
| B5, 512 paths | 38.5 s | **17.3 s** |
| B5, 1024 paths | 36.6 s | **26.9 s** |
| B5, 2048 paths | **32.4 s** | 48.4 s |
| B5, 4096 paths | **48.8 s** | 244 s |
| B6, 64 paths | 93.1 s | **37.5 s** |
| B6, 256 paths | **107 s** | 118 s |
| B4 (2K / 16K paths) | **1.21 s / 4.84 s** | 2.09 s / 6.97 s |
| B1, B2 (1K and 16K paths) | within the noise of the shared machine | |

Hence the rule (≥ 500 switches and ≤ 1024 paths): only B5 at small N uses the batched mode; the event-time correction
of Kovalov–Naumann on B5 uses it too (its δ part is this driver); GVA-integral keeps the old mode (slower batched).
The B5 rows of the tables were re-timed with it; every other row is unchanged.

## 3. What remains

- B5: about 4 cores of 10 and ~2× the CPU time of the algorithmic floor (Python glue per switch).
- GVA-local (Naumann) has its own implementation, ~1 core on B5: its B5 times are pessimistic.
- Smoothing and the bump are one large AADC call: 6–8 cores. Their wall-time advantage on small calls is partly the
  better parallel efficiency of a single call.

A cost measure independent of parallel efficiency is the CPU time; the audit gives it per method (`results/performance/`).
