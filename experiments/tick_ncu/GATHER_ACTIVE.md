# DIRTY `gatherActiveTiles` optimization (2026-12-03)

The write-up in the template format is `report/gatherActiveTiles_PerfOpt.docx` in the Windows checkout. This file keeps the raw numbers, commands and paths.

## Setup
- **Hardware and code:** RTX 2070, commit `8d2f112` plus this change (uncommitted).
- **Build flags:** `FEATURES=LIGHTING,TRANSPARENCY,FACEMASK,DYNAMIC_SCAN,DIRTY` (row-major, no AGE).
- **World:** `elem_spheres` rescaled to N×200×N, `src/worlds/elem_spheres_{N}x200x{N}.bin`. Same rescale rule as `gen_worlds.py`, with y fixed at 200.
- **Timing:** `tick_bench`, 1000 ticks, 3 interleaved reps, median. Results in `results/gather/timing_gather.csv`, per tick in `results/gather/per_tick/`.
- **NCU:** `--set full`, ticks 200–207 at 500×200×500. Reports are in `results/ncu_matrix/`:
  - `dirty_tm0_a0_p0_d1_*` is the baseline;
  - `gather_s{1,2,3}_*` are the stages.
  - NCU locks clocks (SM 1.46 GHz), so its durations read longer than uninstrumented runs.
- **Binaries:** `bin/matrix/tick_bench_tm0_a0_p0_d1` (S0) and `bin/gather/tick_bench_s{1,2,3}`. Source snapshots are `bin/gather/src/state_s{0,2,3}.cu`; S1 = S0 plus the S1 diff in the docx.

## Cause (baseline)
- **Per-tick split at 500×200×500:** even ticks (gather + x-update) 0.273 ms GPU, odd ticks (z-update) 0.084 ms. So the gather is about 0.19 ms every other tick, roughly half the 0.184 ms base+DIRTY tick.
- **NCU, gather launch 0:**
  - 342 µs;
  - DRAM 2.8% of peak; L1/L2 hit 91%/90%;
  - issue slots busy 48%; 0.91 eligible of 7.04 active warps per scheduler;
  - 14.6 cycles per issued instruction, 8.6 of them long-scoreboard (58.9%);
  - 33.4 M instructions (about 168 per warp); 1.79 M load requests (9 per warp);
  - NCU estimated speedup 51.8% (scheduler) and 30.5% (warp state).
  - Latency-bound, not memory-bound.
- **SASS findings:**
  1. An early-exit `return true` per neighbor produces 9 `LDG → LOP3 → @P BRA` chains: 9 serialized L1 round trips per thread.
  2. `tileCoords` does two runtime u32 divides (`I2F/MUFU.RCP/IMAD.HI`, about 50 instructions).
  3. One thread per tile (6.36 M) each tests 1 bit with 9 word loads.

## Stages
| stage | change | gather NCU µs | instructions | warp cyc/inst | long scoreboard | load requests |
|---|---|---|---|---|---|---|
| S0 | original | 342.3 | 33.41 M | 14.60 | 8.60 | 1.79 M |
| S1 | all 9 loads issued, then OR (`__restrict__`/`__ldg`, no early return) | 205.6 | 30.82 M | 9.44 | 2.09 | 1.79 M |
| S2 | + `FastDiv` (host multiply-shift reciprocal) instead of runtime divides | 165.0 | 23.27 M | 9.10 | 2.41 | 1.79 M |
| S3 | one thread per bitmap word: 4 neighbor rows × ≤ 2 words, `w \| w>>1` z-dilation | **18.0** | 2.12 M | 10.73 | 3.15 | 0.105 M |

- S1 fell short of its 2–3× prediction (1.67×). Once the latency was overlapped, the kernel became issue-bound: issue slots went from 48% to 73% busy.
- That also explains why S2 helped more than predicted.
- S3 replaces the per-tile kernel with a word-per-thread kernel: 777 blocks instead of 24 856.

## Base+DIRTY tick, row-major (GPU ms / host ms)
| N | 100 | 200 | 300 | 400 | 500 |
|---|---|---|---|---|---|
| S0 GPU | 0.0118 | 0.0483 | 0.1006 | 0.1645 | 0.1838 |
| S1 GPU | 0.0108 | 0.0422 | 0.0741 | 0.0970 | 0.1488 |
| S2 GPU | 0.0149 | 0.0383 | 0.0658 | 0.0859 | 0.1316 |
| S3 GPU | 0.0120 | 0.0257 | 0.0418 | 0.0531 | **0.0802** |
| S0 host | 0.086 | 0.127 | 0.183 | 0.253 | 0.273 |
| S3 host | 0.114 | 0.103 | 0.133 | 0.133 | **0.160** |

- **At 500:** GPU 2.29×, host 1.71×. Even ticks went 0.273 → 0.077 ms, while odd ticks stayed at 0.083 ms.
- **Against no-DIRTY:** base+DIRTY is now 2.6× faster than a full update (0.205 ms GPU), up from 1.1×.
- **At 100:** the tick is launch- and sync-bound, so the change is within noise there.
- **Correctness:** `last_active_fraction` is identical to S0 at every size.

## Verification
- Every stage passes:
  - `world_dirty` in `DIRTY` and `TILEMAJOR,DIRTY` (bit-exact `d_active` vs the CPU reference every tick);
  - `world_age` in `AGE,DIRTY` and `AGE,TILEMAJOR,DIRTY`.
- No warnings, and no `STL`/`LDL` in the gather SASS.
- `FastDiv` was checked exhaustively on the host for every divisor below 70 000, at the edge numerators up to 2^31−1.
- `world_dirty` sizes now include `7×5×75` and `4×6×130` (tiles_z ≥ 32 and not a multiple of 32, so words straddle rows). Both pass on S2 and S3.

## What's left
- The gather is now at most about 0.009 ms per tick (11% of the tick) and small and latency-bound (NCU estimated speedup 23%). Shrinking it further gains little.
- The remaining DIRTY cost is the per-tile `updateTile` launches (see HANDOFF to-do item 2).
