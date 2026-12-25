# World-tick timing + Nsight Compute sweep

Measures the production world ticker (`src/state/state.cu`) headless: the
`worldTick()` loop from `src/main.cpp` with no window, renderer, or input thread,
and an unpaced tick rate (0). Every tick runs
`[DIRTY, even tick] updateActiveTiles → updateWorld → waitForTick [→ swapBuffers, TILEMAJOR only]`.

- **Host ms**: wall time of that whole sequence (launch, GPU work, sync, and the TILEMAJOR phase publish).
- **GPU ms**: cudaEvent time on `world_tick_stream` around the kernel launches.
- Statistics drop the first 4 ticks (one full partition × face cycle).
  `meets_30tps_p99` is `host_p99 ≤ 33.3 ms`.
- `last_active_fraction` (dirty only) is the share of tiles marked active in the last
  sampled activity map. Sampling happens outside the timed window.

## Worlds

`src/worlds/elem_spheres.bin` (81×21×81, one sphere of each element) plus cubic
rescales from `gen_worlds.py`: the same 16 spheres and radii, with each center at
the same relative position, `(c+0.5)/old·new − 0.5`. The JSONs go in `worlds/`
and the binaries in `src/worlds/elem_spheres_NxNxN.bin`.

## Windows and Linux: bench.py

`bench.py` builds feature variants with CMake and runs the tests, timings, render
benchmark and NCU captures; see its docstring. On Windows it reuses the toolchain
settings in `src/build/glfw-windows`, so configure the game there first.

```sh
python ../../src/tests/gen_world.py --json worlds/elem_spheres_r10_100x100x100.json elem_spheres_r10_100x100x100.bin
python ../../src/tests/gen_world.py --json worlds/elem_spheres_500x200x500.json elem_spheres_500x200x500.bin
python bench.py build
python bench.py test tm1_a1_p0_d1
python bench.py timing
python bench.py render
python bench.py ncu
```

With AGE, tiles stay awake until every cell reaches max age (tick 960), so DIRTY
timings are only representative after that. Use `--ticks 2000` or more and check
the per-tick CSV.

## Reproduce (Makefile scripts, Linux)

```sh
python3 gen_worlds.py                       # default sizes 100 150 200 250 300 400 500
cd ../../src
make -j4 tick_bench CUDA_HOME=/usr/local/cuda && cp build/renderGL/tests/tick_bench ../experiments/tick_ncu/bin/tick_bench_full
make -j4 tick_bench CUDA_HOME=/usr/local/cuda FEATURES=LIGHTING,TRANSPARENCY,FACEMASK,DIRTY \
  && cp build/renderGL/tests/tick_bench ../experiments/tick_ncu/bin/tick_bench_dirty
cd ../experiments/tick_ncu
./run_timing.sh        # → results/timing_summary.csv, results/per_tick/*.csv
./run_ncu.sh           # → results/ncu/{full,dirty}_{size}.ncu-rep  (open in ncu-ui)
```

`CUDA_HOME` is needed because `/usr/bin/nvcc` is CUDA 11.5, which has no
`--std=c++20`. Use ncu 2026.4 (`/usr/local/cuda/bin/ncu`), not `/usr/bin/ncu`
(2021.3). The ncu script captures only ticks 200–207, using `cudaProfilerStart/Stop`
and `--profile-from-start off`. Override with `PROFILE_START`, `PROFILE_COUNT`,
`SET`, or `SIZES`.

On WSL, `ERR_NVGPUCTRPERM` means Windows must allow GPU performance counters:
NVIDIA Control Panel → Desktop → Enable Developer Settings, then Developer →
Manage GPU Performance Counters → "Allow access to all users".

## Buffer-model comparison

`bin/tick_bench_{full,dirty}` are the default row-major model, updated in place. `bin/tick_bench_tilemajor_{full,dirty}` are built the same way with `TILEMAJOR` added to `FEATURES` (plus `DIRTY` for `_dirty`). Choose binaries with `VARIANTS`; `run_timing.sh` also takes `SUMMARY`, and records the binary name in the `variant` column. The old `default_*` (current/next ping-pong) and `1worldbuf_*` variants no longer exist: in-place row-major is now the default, and `FEATURES=...,1WORLDBUF` is a compile error.

```sh
VARIANTS="full tilemajor_full dirty tilemajor_dirty" \
  SUMMARY=results/timing_buffer_models.csv ./run_timing.sh
```

The design, measurements and lessons are in `TILEMAJOR_PLAN.md`.
