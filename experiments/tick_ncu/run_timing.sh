#!/usr/bin/env bash
# Uninstrumented tick timing sweep (no profiler attached). Kept separate from ncu runs.
set -euo pipefail
cd "$(dirname "$0")"
SRC=../../src
LUT=${LUT:-$SRC/build/lut_a0_p0_s0.bin}  # Makefile names LUTs by AGE/PROBABILITY/SYMMETRY
TICKS=${TICKS:-1000}
SIZES=${SIZES:-"base 100 150 200 250 300 400 500"}
OUT=results
mkdir -p "$OUT/per_tick"
SUMMARY=${SUMMARY:-"$OUT/timing_summary.csv"}
VARIANTS=${VARIANTS:-"full dirty"}
echo "tag,variant,dims,cells,ticks,host_mean_ms,host_p50_ms,host_p99_ms,host_max_ms,gpu_mean_ms,tps_unpaced,meets_30tps_p99,last_active_fraction,run_s" > "$SUMMARY"
nvidia-smi --query-gpu=name,driver_version,memory.total,memory.used --format=csv > "$OUT/gpu_before.csv"
for size in $SIZES; do
  if [[ $size == base ]]; then world=$SRC/worlds/elem_spheres.bin; else world=$SRC/worlds/elem_spheres_${size}x${size}x${size}.bin; fi
  for variant in $VARIANTS; do
    ./bin/tick_bench_$variant --world "$world" --lut "$LUT" --ticks "$TICKS" \
      --label "$size" --per-tick "$OUT/per_tick/${variant}_${size}.csv" | grep '^SUMMARY,' | cut -d, -f2- \
      | awk -F, -v OFS=, -v v="$variant" '{$2 = v; print}' >> "$SUMMARY"
  done
done
column -s, -t "$SUMMARY"
