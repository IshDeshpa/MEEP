#!/usr/bin/env bash
# Nsight Compute capture of steady-state ticks, one .ncu-rep per (variant, size).
# Captures ticks PROFILE_START..PROFILE_START+PROFILE_COUNT-1 only (cudaProfilerStart/Stop),
# i.e. every partition (tile_phase 0/1) x face orientation (x/z) twice.
# Dirty runs also include the gatherActiveTiles launch on each even tick.
set -euo pipefail
cd "$(dirname "$0")"
SRC=../../src
LUT=${LUT:-$SRC/build/lut_a0_p0_s0.bin}  # Makefile names LUTs by AGE/PROBABILITY/SYMMETRY
NCU=${NCU:-/usr/local/cuda/bin/ncu}
SET=${SET:-full}
PROFILE_START=${PROFILE_START:-200}
PROFILE_COUNT=${PROFILE_COUNT:-8}
SIZES=${SIZES:-"base 100 150 200 250 300 400 500"}
OUT=results/ncu
VARIANTS=${VARIANTS:-"full dirty"}
mkdir -p "$OUT"
for size in $SIZES; do
  if [[ $size == base ]]; then world=$SRC/worlds/elem_spheres.bin; else world=$SRC/worlds/elem_spheres_${size}x${size}x${size}.bin; fi
  for variant in $VARIANTS; do
    "$NCU" --set "$SET" --profile-from-start off -f -o "$OUT/${variant}_${size}" \
      ./bin/tick_bench_$variant --world "$world" --lut "$LUT" \
      --ticks $((PROFILE_START + PROFILE_COUNT + 2)) --profile-ticks "$PROFILE_START:$PROFILE_COUNT" --label "$size"
  done
done
ls -la "$OUT"
