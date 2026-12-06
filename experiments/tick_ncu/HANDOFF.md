# World-ticker handoff (2026-12-02)

Background, measurements and lessons: `TILEMAJOR_PLAN.md`. Design summary: `docs/architecture.md`.

## State right now
- **History:**

  | commit | contents |
  |---|---|
  | `c7dd4f2` | TILEMAJOR + 32-bit ticker indexing |
  | `1c3c6e5` | 1WORLDBUF |
  | `8c01739` | merge with the age/scan/renderer branch; also includes the merge fixes, aging and lifecycles, the 4-cells-per-word `ageTile`, and `world_age` |
  | `50d3c9f` | cleanup, described below |

  The world JSONs and `src/worlds/*.bin` are deliberately untracked.
- **Since `50d3c9f`, these are device-only (`MEEP_DEVICE`):** `ageTile`, `tileSettled`, `DeviceWorldView::readCell`/`readTile`/`writeCell`/`writeTile`/`locate`/`checkTileDirty`.
  - Host code must use `WorldState::uploadWorld()` / `downloadWorld()`.
  - `world_age` keeps its own scalar references (`refAgeTile`, `refTileSettled`) and runs the device helpers through a wrapper kernel.
- **Uncommitted, done: lifecycle rules are editable ad hoc** (to-do item 0). `LIFECYCLE_RULES` in `src/state/lut.cu` is the only table: edit it and rebuild. `lut_gen.py` no longer has a `lifecycles` dict or writes `.lifecycle.bin`. Only the range check (`lifecycleRulesValid`: lifetime 1–15, IDs < 16) and "AIR never changes" constrain it. `world_age` `checkHelpers` derives every expectation from `lifecycleLifetime()`/`lifecycleNext()` (expiry at L-1 + 1, no change on non-aging ticks, every chain followed to a lifetime-0 element or a cycle). With the current table, `world_age` passes in `AGE`, `AGE,DIRTY` and `AGE,TILEMAJOR,DIRTY`.
- **Verified at `50d3c9f`**, with `FEATURES=LIGHTING,TRANSPARENCY,FACEMASK,DYNAMIC_SCAN` plus each set below: no warnings, all tests pass, no `STL`/`LDL` in SASS.
  - none
  - `DIRTY`
  - `1WORLDBUF,DIRTY`
  - `TILEMAJOR,DIRTY`
  - `AGE,1WORLDBUF,DIRTY`
  - `AGE,TILEMAJOR,DIRTY`

  (At the time, the plain `AGE` build failed only on the now-removed LAVA `static_assert`.)
- **Uncommitted, done: the two-buffer (current/next) model is gone** (to-do item 1). One row-major buffer updated in place is now the default, with no flag.
  - `d_curr`/`d_next`, `DeviceWorldView::curr/next`, `readBuffer()`/`writeBuffer()`, `MEEP_WORLD_DOUBLE_BUFFER` and the ping-pong `updateTile` are deleted. The row-major fields are `WorldState::d_world` and `DeviceWorldView::cells`.
  - `FEATURES=...,1WORLDBUF` is now an `#error`, so stale scripts fail loudly.
  - `swapBuffers()` exists only under `TILEMAJOR` (declaration, definition and every call site), where it publishes `live_phase`.
  - Verified with `FEATURES=LIGHTING,TRANSPARENCY,FACEMASK,DYNAMIC_SCAN` plus none, `DIRTY`, `TILEMAJOR`, `TILEMAJOR,DIRTY`, `AGE`, `AGE,DIRTY`, `AGE,TILEMAJOR,DIRTY`: no warnings. `world_blank` and `world_dirty` pass everywhere; `world_dirty` now also runs in the plain build. `world_age` SKIPs in non-AGE builds and passes in AGE builds (after the item 0 fix).
  - Plain and `DIRTY` `updateTile` SASS: no `STL`/`LDL`, and instruction-identical to the old `1WORLDBUF` binaries apart from kernel-parameter constant offsets.
  - Timing, back to back with the old `bin/tick_bench_1worldbuf_*` (1000 ticks, GPU ms): 300³ full 0.143 vs 0.155, dirty 0.096 vs 0.097; 500³ full 0.517 vs 0.517, dirty 0.641 vs 0.638. Absolute numbers drift ~±10% between sessions on this WSL box, so compare within one run.
- **Feature flags:** these are the world-tick features (the rendering/scan ones are separate).

  | flag | meaning |
  |---|---|
  | none | one row-major buffer updated in place (default) |
  | `TILEMAJOR` | one buffer per tile phase |
  | `DIRTY` | sleeping tiles skip work |
  | `AGE` | aging and lifecycles |
- **Tests:**
  - `world_blank`: builds without AGE.
  - `world_dirty`: CPU reference; runs in every non-AGE build (bitmap checks only with DIRTY).
  - `world_age`: AGE builds; CPU reference plus an exhaustive device-vs-host check of the aging code.
  - All pass in every combination. AGE needs `make lut FEATURES=...,AGE` first.
- Build with `-j4` at most and `CUDA_HOME=/usr/local/cuda`. Never touch `src/tests/world_padding.cu`.

## To do (rough priority)
0. ~~**Make lifecycle rules editable without breaking tests.**~~ Done. Note: the world-run fixture (64 ticks = 8 aging steps) exercises lifecycles through random initial ages; if every lifetime gets long, raise the tick count or seed ages near expiry.
1. ~~**Remove the two-world-buffer model.**~~ Done (see "State right now"). The bench variants are now `full`/`dirty` (row-major) and `tilemajor_{full,dirty}`; the old `default_*`/`1worldbuf_*` binaries in `bin/` are stale.
2. ~~**`gatherActiveTiles`**~~ Done, uncommitted (2026-12-03): now one thread per bitmap word with shift/OR over neighbor rows; `gatherTileActivity` is gone. 342 → 18 µs (NCU, 500×200×500); base+DIRTY tick 0.184 → 0.080 ms GPU. Cause, evidence, stages and numbers: `GATHER_ACTIVE.md`. `world_dirty` gained two fixtures with words straddling tile rows. (`TILEMAJOR_PLAN.md` still mentions `gatherTileActivity` historically.)
   - **Next DIRTY cost:** the two `updateTile` launches still run one thread per tile just to read an activity bit and write a ballot (NCU: 116 µs x-face, ~170 µs z-face at 500×200×500). Candidate: compact active words into a list and launch over those only.
3. **AGE LUT path in full-update mode.** `unpackAgeFace` decodes four 3-bit origins per face and uses 4-byte LUT entries. It is now most of AGE's remaining overhead: 1WORLDBUF full at 500³ runs 0.85 ms with AGE vs 0.53 without. Candidate: the same 4-cells-per-word treatment `ageTile` got.
4. **High-churn benchmark world**, where most tiles change every tick. All current numbers come from `elem_spheres`, which is about 99.9% static. That world is needed to choose between in-place row-major and TILEMAJOR: TILEMAJOR's coalesced 64-bit access should win when nearly every tile is written.
5. **Full NCU before/after pass:** `VARIANTS=... ./run_ncu.sh`. The baseline reports are in `results/ncu/`, and the quick single-pass numbers are in `TILEMAJOR_PLAN.md`.
6. **Problems inherited from the age branch's Makefile:**
   - there's no rule that builds `$(LUT)`, so `make run` on a clean tree needs `make lut` first;
   - `lut-bench` points at a missing `tests/lut_bench.cu`.
7. **DIRTY + PROBABILITY (2026-12-05): an `#error` for now, but they can work together.**
   - **History:** `810d682` supported the pair by bypassing the bitmap (`active = in_range && (PROBABILITY || checkTileDirty)`) and, in row-major only, forcing `dirty = in_range;`. The latter wasn't gated by PROBABILITY, so it silently turned off sleeping in every row-major DIRTY build (`last_active_fraction` 1.0, slower than no DIRTY). Both were removed, and `state.hpp` now refuses DIRTY+PROBABILITY.
   - **Why it's not fundamental:** in `lut_gen.py` the randomness belongs to individual LUT entries (a chance of A vs B). Faces whose outcomes are identical, such as all-air faces and static solids, are deterministic, so those tiles can still sleep.
   - **Design if needed:** one "random" bit per LUT entry (A != B). `updateTile` ORs it into `dirty` for both faces, the same way `tileSettled` keeps aging tiles awake. `active` uses the bitmap as usual. The `world_dirty` CPU reference needs the same rule.
8. **Smaller items:**
   - `world_blank`/`world_dirty` only SKIP in AGE builds; they could get AGE-aware fixtures.
   - The visual check of TILEMAJOR in the GUI app was never done.

## Tradeoffs: why the two-world-buffer model (current/next) was removed
**For removing it (all measured, RTX 2070, ms per tick):**

| at 500³ | two buffers | in place |
|---|---|---|
| full update | 0.88 | 0.53 |
| DIRTY | 1.25 | 0.65 |
| AGE, full update | 0.92 | 0.85 |
| AGE+DIRTY | 1.23 | 0.63 |

- In place never moves more memory than ping-pong. At worst every tile is written, which is what ping-pong always does, so even a high-churn world can only tie.
- Ping-pong forces DIRTY to copy sleeping tiles forward. That is why default+DIRTY is slower than default without DIRTY.
- In place uses half the world memory, and there is less code: no swaps, no carry-forward.

**What you give up / commit to:**
- **Render/tick overlap.** Two buffers would let the renderer read the previous tick while the next one computes. Today `world_mutex` serializes rendering and ticking, so nothing is lost now. The planned renderer "changed list", instead of copying world state, works with either model.
- **Tile-local rules only.** Every update may read and write only its own tile's 8 cells. Face and cube transitions, aging and lifecycles all satisfy that. A future rule that reads neighbor tiles (diffusion, lighting, heat spread) would need a snapshot or second buffer for that rule.
- **Tests:** the "poison `next` to catch missing carry-forward writes" check goes away. It only applies to ping-pong anyway.

TILEMAJOR is unaffected: its two buffers are per tile phase, which its layout requires, not a current/next pair.
