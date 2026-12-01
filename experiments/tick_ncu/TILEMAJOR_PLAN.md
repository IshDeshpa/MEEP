# Tile-major world layout with fused phase gather (`MEEP_FEATURE_TILEMAJOR`)

## Context

NCU on `updateTile` (full_500, RTX 2070) reports excess sectors per request: byte loads average 2.7 sectors per request, stores 3.0, and L2 sees 1.8× the ideal write sectors. The cause is the row-major padded layout: each tile is four 2-byte z-pairs in four different rows, accessed with eight 1-byte loads and stores.

DRAM traffic is already close to ideal (128 MB read and 126 MB written per tick for a 126 MB world, about 67% of peak). The plan therefore must not add a full pass over the world. We chose the **fused gather**:

- Each tile phase `p` gets its own buffer in **tile-major** layout: tile `t`'s 8 cells sit at bytes `[8t, 8t+8)`.
- **Tick A** of a phase (`face_phase == 0`, x faces) gathers each p-tile's 8 cells from the other phase's buffer, transitions them, and writes 8 contiguous bytes into `buf[p]`.
- **Tick B** (`face_phase == 1`, z faces) runs **in place** on `buf[p]` with one 64-bit load and one 64-bit store per tile, fully coalesced.
- DRAM traffic per tick stays where it is today. Tick B becomes ideal, and tick A's writes become ideal.

Expected result: in full mode, a gain bounded by 67% → ~90% of DRAM peak. In dirty mode, a much larger gain (next section).

### Why inactive tiles can skip both ticks (dirty mode)

Today, dirty mode is *slower* than full mode (1.41 ms vs 0.89 ms at 500³). The reason is double buffering: `next` must still receive a copy of every sleeping tile, or it would hold state from two ticks ago. Sleeping tiles therefore still cost a full read and write.

With this design:
- **Tick B (in place):** a sleeping tile's cells in `buf[p]` are already correct. Return without reading or writing.
- **Tick A (gather):** a tile is inactive only when its own change bit *and* the change bits of all 8 overlapping previous-phase tiles are clear. This is exactly what `gatherTileActivity` computes (`state/state.cu:425`).
  - Clear bits mean none of its cells changed during the previous phase's two ticks.
  - So `buf[p]` still holds the values this tile had at the end of phase `p`'s last pair. Proof by induction: both buffers start from the host upload, and every tile either rewrote itself or was already valid.
  - So skip: no gather and no write.

At 500³ the active fraction is 0.07%, so dirty ticks reduce to roughly the cost of `gatherActiveTiles` plus the kernel launch.

**Caveat:** `CubeTile::operator==` compares element IDs only. The skip is exact as long as transitions never change state bits. That holds today: `stateTransition` copies them through, and the LUT writes only elements. If state bits ever become live, dirty detection must compare full bytes.

## Can it be `#ifdef`'d? Yes

All world access already goes through `DeviceWorldView` (`index`, `readCell`, `readTile`, `writeTile`). The renderer uses only `dwv.readCell(Coord)` (`renderGL/build_visible.cu:70,88`, `renderGL/cube.cu:69`, `render/cell.cu:21`, `render/state_to_world.cu:94,108`). So:

- **The renderer needs no changes.** Only the body of `readCell` changes under the flag.
- The `main.cpp` and `tests/tick_bench.cu` call sequence (`updateActiveTiles → updateWorld → waitForTick → swapBuffers`) stays as it is. Under the flag, `swapBuffers` *publishes* the live phase instead of swapping pointers.
- Add the flag with `FEATURES=...,TILEMAJOR` (Makefile line 40 machinery). It must work with and without `DIRTY`.

## Layout definitions

- Tile grid for phase `p`: `tiles_{x,y,z}(p) = (dim_pad - p) / 2` and `tile_id = (tx*tiles_y + ty)*tiles_z + tz` (the existing formulas).
- Cell code inside a tile: `c = (lx<<2)|(ly<<1)|lz`, the same order `CubeTile`, `packFace` and `stateTransition` use, so the transition code does not change.
- Padded coordinate `P` lies in phase `q` iff `P >= q` and `(P-q)/2 < tiles(q)`. Then `t = (P-q)/2` and `l = (P-q)&1`.
- Every interior cell is in exactly one tile of each phase (checked: p0 covers `[0, 2⌊n_pad/2⌋)` and p1 covers `[1, 2⌊(n_pad-1)/2⌋]`). Only padding cells can be uncovered. Those are always `BLOCK`, so a lookup of an uncovered cell returns the constant `BLOCK`.
- Gather source for p-tile `t`, local offset `l` on an axis, from phase `q = p^1`:
  - `p=0`: `l=0` maps to q-tile `t-1`, local 1 (missing when `t=0` → BLOCK); `l=1` maps to q-tile `t`, local 0.
  - `p=1`: `l=0` maps to q-tile `t`, local 1; `l=1` maps to q-tile `t+1`, local 0 (missing when out of range → BLOCK).
  - This is the same neighbor pattern as `gatherTileActivity`, so reuse its shape.

## Changes

### `state/state.hpp`
- Under `MEEP_FEATURE_TILEMAJOR`, `DeviceWorldView` replaces `curr`/`next` with `Cell* tiles[2]` (indexed by phase) and `size_t live_phase`.
- Add `MEEP_HOST_DEVICE bool tileMajorIndex(size_t phase, size_t xp, size_t yp, size_t zp, size_t& idx) const` for padded coordinates, plus a `tilesPerAxis(phase, axis)` helper. Use them everywhere so the mapping exists only once.
- `CubeTile` gets `alignas(8)` when `DIRTY || TILEMAJOR`. It is needed for the 64-bit load and store; use `memcpy`/bit-cast as `operator==` already does.
- `WorldState`, under the flag: `Cell* d_tiles[2]` instead of `d_curr`/`d_next`, plus `size_t pending_phase`.
- New layout-independent helpers, also implemented for the non-flag build:
  - `void uploadWorld()`: host `world` (row-major padded) → device buffers.
  - `void downloadWorld(std::vector<Cell>&)`: live buffer → row-major padded; uncovered cells → BLOCK.

### `state/state.cu`
- **Constructor:** allocate `tiles(p)*8` bytes per phase (about the same memory as today) and replace the two `cudaMemcpy`s with `uploadWorld()`. `uploadWorld()` builds both tile-major host arrays with `tileMajorIndex`. Update the `cudaMemGetInfo` check and the catch/destructor frees.
- **`readCell`:** padded = visible + 1, then `tileMajorIndex(live_phase, …)` into `tiles[live_phase]`. Uncovered → BLOCK.
- **`readTile`/`writeTile(Coord)`:** keep them as coordinate-based helpers built on the same mapping (host and test use). The kernel uses new tile-id paths instead.
- **`updateWorld`:** set `pending_phase = tile_phase` and launch as now.
- **`swapBuffers`:** under the flag, set `device_view.live_phase = pending_phase`. The renderer snapshots `device_view` under `world_mutex`, so it only ever sees a completed phase buffer.
- **`updateTile`**, under the flag:
  1. Compute `in_range` and `active` (`in_range && (!DIRTY || checkTileDirty)`). **Do not return before `__ballot_sync`.** Today's early `return` for out-of-range lanes before a full-mask ballot is technically UB in the last warp; fix it in this path.
  2. If `active`:
     - tick A: gather 8 cells from `tiles[p^1]`.
     - tick B: one `uint64_t` load of `tiles[p][tile_id]`.
     - Then `stateTransition` (unchanged).
  3. Write: tick A always writes when active, because the destination may be stale. Tick B writes only if `next_tile != tile`.
  4. The dirty ballot logic is unchanged (assign on face 0, OR on face 1).
  - **Gather implementation:** for each of the 4 `(lx,ly)` rows, do two 8-byte-aligned `uint64_t` loads of the source tiles and extract the needed byte with a shift. Neighboring lanes load overlapping consecutive tiles, so each load instruction is contiguous across the warp and L1 deduplicates the reuse. This is better than 8 scattered byte loads.
- `gatherActiveTiles` and `gatherTileActivity` are unchanged; they work on tile ids, not layout.

### Unchanged
`main.cpp`, `tests/tick_bench.cu`, all of `renderGL/` and `render/`, `stateTransition`, the LUT, and the dirty bitmaps.

### Tests
- `tests/world_dirty.cu`: this is the CPU-reference equivalence test, so it is the main correctness check.
  - Upload the fixture with `uploadWorld()` (copy it into `world.world` first).
  - Each tick, compare `downloadWorld()` to the reference instead of reading `d_next`.
  - Keep the poisoned-`d_next` and buffer-parity checks only in the `#ifndef MEEP_FEATURE_TILEMAJOR` path.
  - Ungate the reference simulation so it also runs in TILEMAJOR builds without DIRTY; only the bitmap checks need DIRTY.
- `tests/world_blank.cu`: same pattern. Use upload/download helpers; keep the pointer and parity assertions only in the non-flag path.
- `tests/render_test.cpp` and `tests/render_mask_lifetime.cu`: replace `cudaMemcpy(world.d_curr, world.world, …)` with `world.uploadWorld()`. Works in both builds.
- `tests/world_padding.cu`: **do not touch** (abandoned).

## Verification

Build with `-j4` at most and `CUDA_HOME=/usr/local/cuda`.

1. Build each feature combination and confirm it is warning-free:
   - `FEATURES=LIGHTING,TRANSPARENCY,FACEMASK`
   - the same plus `TILEMAJOR`
   - the same plus `DIRTY`
   - the same plus `DIRTY,TILEMAJOR`
2. `make test-world_dirty` and `world_blank` under `DIRTY,TILEMAJOR` and under plain `TILEMAJOR`. This covers 32 ticks against the CPU reference, including sleeping tiles, state nibbles, and odd and even dimensions. Also run the non-flag builds to confirm no regression.
3. Run `render_mask_lifetime` and `render_test` in the TILEMAJOR build.
4. Run the main app with `--world src/worlds/elem_spheres.bin` and compare the visuals against a non-flag build over the same ticks.
5. Performance (`experiments/tick_ncu`):
   - Build `tick_bench_tilemajor` and `tick_bench_tilemajor_dirty`, then run `run_timing.sh` and `run_ncu.sh`.
   - Expect L1 sectors per request ≈ 1 for 8-byte accesses, L2 write sectors ≈ ideal, and DRAM bytes per tick unchanged. Compare `timing_summary.csv` against the current baseline rows, especially dirty at 300–500³.

---

## Implementation notes (things learned while building)

### Baseline NCU, before the change (`results/ncu/full_500.ncu-repz`, RTX 2070, 502³ padded ≈ 126.5 M cells)

Per `updateTile` launch (one tick), from ticks 200–207:

| metric | value | note |
|---|---|---|
| `gpu__time_duration` | 827–882 µs | |
| `dram__bytes_read` / `dram__bytes_write` | ~126–129 MB / ~125–126 MB | ≈ 1× world each: DRAM traffic already ideal |
| achieved DRAM BW | ~300 GB/s ≈ 67% of 448 GB/s | headroom ≈ 1.4× at most in full mode |
| L1 global load requests / sectors | 4.94 M / 13.0–13.2 M | 2.66 sectors/req; 8 tile byte loads + 2 LUT loads per warp |
| L1 global store requests / sectors | 3.95 M / 12.07 M | 3.05 sectors/req; 8 byte stores per warp |
| L2 sectors read / written (from L1) | 4.3 M / 7.0–7.1 M | writes ≈ 1.8× ideal (partial-sector byte stores) |

Command used to extract these:
```sh
/usr/local/cuda/bin/ncu --import results/ncu/full_500.ncu-repz --page raw --csv --metrics \
  dram__bytes_read.sum,dram__bytes_write.sum,gpu__time_duration.sum,\
l1tex__t_requests_pipe_lsu_mem_global_op_ld.sum,l1tex__t_sectors_pipe_lsu_mem_global_op_ld.sum,\
l1tex__t_requests_pipe_lsu_mem_global_op_st.sum,l1tex__t_sectors_pipe_lsu_mem_global_op_st.sum,\
lts__t_sectors_srcunit_tex_op_read.sum,lts__t_sectors_srcunit_tex_op_write.sum
```

Baseline timing is in `results/timing_summary.csv` (`base` columns). Example: 500³ full is 0.886 ms GPU per tick and dirty is 1.408 ms, so dirty is slower because it still copies every sleeping tile.

### Why the separate transpose kernel was rejected
DRAM bytes are already ≈ ideal, so the NCU "excess sectors" finding is an L1/L2 request-efficiency issue, not a DRAM one. A separate transpose pass between phases would add a full read and write of the world every 2 ticks (+50% DRAM traffic). Fusing the gather into tick A keeps DRAM traffic per tick unchanged.

### Correction to the plan: padding cells covered by only one phase
The plan said uncovered cells could be synthesized as constant `BLOCK`. That is **wrong**: padding cells are ordinary tile members in the phase that covers them, and a LUT may move them. `world_dirty` mode 2 swaps `BLOCK` with neighbors. Coverage:
- padded `x=0` is covered by phase 0 only;
- padded `x=n_pad-1` is covered by phase 0 only if `n_pad` is even, by phase 1 only if odd. The same holds for y and z.

Correct rule ("newest copy"):
- **Gather (tick A of phase p):** if a cell is covered in `q=p^1`, take it from `tiles[q]`. Otherwise take it from the tile's own previous value in `tiles[p]`, which is valid because phase q never touched it. Only boundary tiles need the extra own-tile load.
- **Read (`readCell`, `downloadWorld`):** take the cell from `tiles[live_phase]` if covered there, else from `tiles[live_phase^1]`. Visible cells are always covered by both phases, so the renderer always takes the first branch.

### Other decisions
- Tick B writes only when the 8 bytes changed (full-byte compare), in both full and dirty modes.
- New kernel path does not `return` before `__ballot_sync`. Lane 0 writes its bitmap word only when it is in range. The old path still returns early, a pre-existing technicality left as is.
- `live_phase` starts at 1, as if a phase-1 pair had just finished, because tick 0 is phase 0 and gathers from `tiles[1]`.

### Correction 2: some shell cells are in no tile of either phase
Shell edges and corners where one axis is covered by phase 0 only and another by phase 1 only (for example padded `x=0` with `y=m_pad-1` and `m_pad` even) belong to no tile. The row-major code never simulates them either, so they keep their uploaded value. `downloadWorld` takes them from the host mirror, and `locate()` returns `nullptr` (so `readCell` returns BLOCK).

### Pitfalls hit while implementing (all visible in SASS / NCU)
1. **Kernel-parameter struct copied to local memory.** Passing the `DeviceWorldView` kernel parameter by `const&` into a helper, or indexing its `tiles[]` member with a runtime index (`tiles[live_phase]`), makes nvcc copy the whole 72-byte struct to local memory in *every* thread (9 `STL.64`).
   - Effect: inactive dirty tiles still wrote about 530 MB per tick to DRAM, and the first tile-major build was slower than baseline (500³ full 1.50 ms, dirty 2.28 ms).
   - Fix: pass plain values to `__forceinline__` helpers, and select buffers with ternaries (`p ? tiles[1] : tiles[0]`).
   - The same bug hit the renderer's `getFaceMasks`/`fillInstances` through `locate()`.
   - Check with: `cuobjdump -sass <bin> | awk '/Function : /{fn=$3} /\<(STL|LDL)/{c[fn]++} END{for(f in c) print c[f], f}'` (should print nothing).
2. **64-bit integer divide.** GPUs have no hardware 64-bit integer divide; `size_t` `/` and `%` compile to a long software routine.
   - Effect: the gather tick was instruction-bound at 246 M warp instructions (about 500 per thread, SM 67%, DRAM 42%).
   - Fix: switch tile decomposition and gather ids to `uint32_t`. Tick A dropped to 112–116 M instructions and became DRAM-bound (69–78%). `gatherActiveTiles` dropped from 157 M to 83 M instructions.
   - Follow-up at the user's request: all ticker indexing is now `uint32_t`, in every build. The constructor rejects padded worlds over 2³² cells.
3. **Gather index math simplified.** Per axis, p-tile `t` overlaps q-tiles `t-q` and `t+p`, and cell `c` comes from byte `7-c`. So the 8 source ids are `base + {0,qy·qz} + {0,qz} + {0,1}`. Unsigned wrap keeps this exact when the unused low source underflows.

### Results (RTX 2070, uninstrumented `tick_bench`, 1000 ticks; mean GPU ms per tick)
`results/timing_tilemajor.csv`. Variants:
- `full`/`dirty`: original binaries.
- `full32`/`dirty32`: row-major with 32-bit indexing.
- `tilemajor_*`: this change, with 32-bit indexing.

| size | full | full32 | tilemajor_full | dirty | dirty32 | tilemajor_dirty |
|---|---|---|---|---|---|---|
| 100³ | 0.0125 | 0.0118 | 0.0102 | 0.0197 | 0.0169 | 0.0120 |
| 200³ | 0.0694 | 0.0651 | 0.0565 | 0.1158 | 0.0856 | 0.0318 |
| 300³ | 0.1948 | 0.1946 | 0.1421 | 0.3036 | 0.2722 | 0.0961 |
| 400³ | 0.4540 | 0.4531 | 0.3432 | 0.7435 | 0.6533 | 0.2313 |
| 500³ | 0.8831 | 0.8815 | 0.7382 | 1.5122 | 1.3554 | 0.6737 |

Per-kernel NCU at 500³. These are single-pass quick checks with `--cache-control none`, ticks 200–203, not the full `run_ncu.sh` set.

| kernel | baseline | tile-major |
|---|---|---|
| updateTile, tick A (gather) | 0.84–0.88 ms, 128 MB R / 126 MB W | 0.94–1.06 ms, 131 MB R / 125 MB W, DRAM-bound |
| updateTile, tick B (in place) | 0.84–0.88 ms | 0.43–0.45 ms, 126 MB R / ~0 W (only changed tiles are stored) |
| updateTile, dirty (0.07% active) | 0.85–0.97 ms, ~128 MB R/W | 0.30–0.36 ms, ~2 MB |
| gatherActiveTiles | 1.15 ms, 157 M inst | 0.82 ms, 83 M inst |

### Open follow-ups
- `gatherActiveTiles` (0.82 ms every other tick) is now the largest dirty-mode cost: 15.8 M threads, each doing up to 9 scattered bitmap reads. Candidates: one thread per bitmap word, or folding the neighbor-dirty test into the bitmap words with shifts.
- Tick A: lanes `tz` and `tz+1` share a source tile per `(lx,ly)` row, so `__shfl` could halve its 64-bit loads. It is already DRAM-bound, so the gain is limited.
- The full `run_ncu.sh` before/after pass is not done yet. Use `VARIANTS="full tilemajor_full dirty tilemajor_dirty" ./run_ncu.sh`; the baseline `.ncu-repz` files already exist for `full`/`dirty`.

## Single row-major buffer (`MEEP_FEATURE_1WORLDBUF`)

Built after the tile-major work, as a separate commit.
- **Layout:** row-major padded storage, the same as default, but one buffer with tiles updated in place. Safe because a phase's tiles are disjoint, ticks are stream-ordered, and the renderer reads under `world_mutex` after `waitForTick`.
- **Skipping:** inactive (DIRTY) tiles skip the read and the write; full mode skips the store when the tile's 8 bytes are unchanged. `swapBuffers` is a no-op.
- **Flags:** combining it with `TILEMAJOR` is a compile error. `MEEP_WORLD_DOUBLE_BUFFER` is defined when neither flag is set (the default ping-pong build).
- **Costs:**
  - No render/tick overlap through double buffering. Future plan: a renderer "changed" list instead of copying world state.
  - Any rule that reads outside its own tile would need a second buffer again.

### Results: three buffer models (RTX 2070, uninstrumented `tick_bench`, 1000 ticks, mean GPU ms per tick)
`results/timing_buffer_models.csv`; all builds have 32-bit indexing.

| size | default | 1WORLDBUF | TILEMAJOR | default+DIRTY | 1WORLDBUF+DIRTY | TILEMAJOR+DIRTY |
|---|---|---|---|---|---|---|
| 81×21×81 | 0.0056 | 0.0054 | 0.0054 | 0.0073 | 0.0069 | 0.0068 |
| 100³ | 0.0118 | 0.0100 | 0.0102 | 0.0167 | 0.0122 | 0.0120 |
| 150³ | 0.0313 | 0.0223 | 0.0265 | 0.0459 | 0.0245 | 0.0242 |
| 200³ | 0.0652 | 0.0498 | 0.0560 | 0.0987 | 0.0329 | 0.0327 |
| 250³ | 0.1167 | 0.0661 | 0.0848 | 0.1603 | 0.0583 | 0.0580 |
| 300³ | 0.1952 | 0.1111 | 0.1420 | 0.2725 | 0.0961 | 0.0961 |
| 400³ | 0.4547 | 0.2692 | 0.3327 | 0.6483 | 0.2427 | 0.2351 |
| 500³ | 0.8792 | 0.5304 | 0.6746 | 1.2519 | 0.6494 | 0.6290 |

**Why 1WORLDBUF full beats TILEMAJOR full here.** The `elem_spheres` worlds are about 99.9% static (dirty active fraction 0.07% at 500³). Single-pass NCU at 500³:

| build | per-tick traffic | time |
|---|---|---|
| 1WORLDBUF full | 126 MB read, ~2 MB written | 0.61 ms every tick |
| TILEMAJOR full, tick A | 131 MB read, 125 MB written | 1.06 ms |
| TILEMAJOR full, tick B | 126 MB read, ~0 written | 0.43 ms |

The gather tick must rewrite every tile into the other phase's buffer, while in-place updates store only changed tiles. On this mostly static benchmark, that write saving outweighs tile-major's coalescing. Expect the order to flip when most tiles change every tick: 1WORLDBUF then writes everything with byte stores, and TILEMAJOR's 64-bit coalesced access wins. **A high-churn benchmark world is needed before choosing between them.**

With DIRTY, the two in-place models are tied (0.65 vs 0.63 ms at 500³): `updateTile` is 0.29–0.39 ms with about 2 MB of traffic either way. `gatherActiveTiles` (0.83 ms every other tick) dominates both.
