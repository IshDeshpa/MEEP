#!/usr/bin/env bash
# AGE NCU + timing sweep over {row-major, TILEMAJOR} x {full, DIRTY} x {AGE, no AGE}.
# NCU window 192..199: tick 192 is an aging tick (AGE_TICK_PERIOD=64, tile_phase 0, x-face);
# tick 196 has the same tile/face phase without aging, so 192 vs 196 isolates ageTile.
set -euo pipefail
cd "$(dirname "$0")"
SRC=../../src
NCU=${NCU:-/usr/local/cuda/bin/ncu}
SIZES=${SIZES:-"500 1000"}
TAGS=${TAGS:-"tm0_a1_p0_d0 tm0_a1_p0_d1 tm1_a1_p0_d0 tm1_a1_p0_d1 tm0_a0_p0_d0 tm0_a0_p0_d1 tm1_a0_p0_d0 tm1_a0_p0_d1"}
MODE=${MODE:-"timing ncu"}
OUT=results/age_ncu
mkdir -p "$OUT/per_tick"
SUMMARY=$OUT/timing.csv
[[ -f $SUMMARY ]] || echo "tag,variant,dims,cells,ticks,host_mean_ms,host_p50_ms,host_p99_ms,host_max_ms,gpu_mean_ms,tps_unpaced,meets_30tps_p99,last_active_fraction,run_s" > "$SUMMARY"
for size in $SIZES; do
  world=$SRC/worlds/elem_spheres_${size}x200x${size}.bin
  for tag in $TAGS; do
    bin=./bin/age_ncu/tick_bench_$tag
    [[ -x $bin ]] || { echo "skip $tag (no binary)"; continue; }
    a=${tag#*_a}; a=${a%%_*}
    lut=$SRC/build/lut_a${a}_p0_s0.bin
    if [[ " $MODE " == *" timing "* ]]; then
      $bin --world "$world" --lut "$lut" --ticks 2000 --label "${size}x200x${size}" \
        --per-tick "$OUT/per_tick/${tag}_${size}.csv" | grep "^SUMMARY," | cut -d, -f2- \
        | awk -F, -v OFS=, -v v="$tag" "{\$2 = v; print}" >> "$SUMMARY"
    fi
    if [[ " $MODE " == *" ncu "* ]]; then
      "$NCU" --set full --profile-from-start off -f -o "$OUT/${tag}_${size}x200x${size}" \
        $bin --world "$world" --lut "$lut" --ticks 202 --profile-ticks 192:8 --label "$size" > "$OUT/${tag}_${size}.ncu.log" 2>&1 \
        || { echo "ncu FAIL $tag $size"; tail -5 "$OUT/${tag}_${size}.ncu.log"; }
      # DIRTY: all-zero initial ages keep every tile unsettled until ~tick 900, so also
      # capture a settled window; 1024 is an aging tick (tile_phase 0, x-face).
      if [[ $tag == *_d1 ]]; then
        "$NCU" --set full --profile-from-start off -f -o "$OUT/${tag}_${size}x200x${size}_late"           $bin --world "$world" --lut "$lut" --ticks 1034 --profile-ticks 1024:8 --label "$size" > "$OUT/${tag}_${size}_late.ncu.log" 2>&1           || { echo "ncu FAIL late $tag $size"; tail -5 "$OUT/${tag}_${size}_late.ncu.log"; }
      fi
    fi
  done
done
column -s, -t "$SUMMARY"
