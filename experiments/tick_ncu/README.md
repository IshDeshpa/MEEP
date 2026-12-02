# World-tick timing + Nsight Compute sweep

Measures the production world ticker (`src/state/state.cu`) headless: the
`worldTick()` loop from `src/main.cpp` with no window, renderer, or input thread,
and an unpaced tick rate (0). Every tick runs
`[DIRTY, even tick] updateActiveTiles → updateWorld → waitForTick → swapBuffers`.

- **Host ms**: wall time of that whole sequence (launch, GPU work, sync, and swap).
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

## Reproduce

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

`bin/tick_bench_{default,1worldbuf,tilemajor}_{full,dirty}` are built like the binaries above. Add `1WORLDBUF` or `TILEMAJOR` to `FEATURES`, plus `DIRTY` for the `_dirty` variants. Choose binaries with `VARIANTS`; `run_timing.sh` also takes `SUMMARY`. `run_timing.sh` records the binary name in the `variant` column.

```sh
VARIANTS="default_full 1worldbuf_full tilemajor_full default_dirty 1worldbuf_dirty tilemajor_dirty" \
  SUMMARY=results/timing_buffer_models.csv ./run_timing.sh
```

The design, measurements and lessons are in `TILEMAJOR_PLAN.md`.
