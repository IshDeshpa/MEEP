#!/usr/bin/env bash
# After removing `dirty = in_range;`: rebuild row-major DIRTY (AGE / no AGE), test, re-measure.
# Previous binaries and results are kept with an _inrange suffix.
set -euo pipefail
cd "$(dirname "$0")"
while pgrep -f run_age_ncu.sh >/dev/null; do sleep 30; done
B=bin/age_ncu R=results/age_ncu
GL_LIBS="-L/usr/lib64 -lGL -lGLEW -lGLU -lEGL -lglfw"
for a in 1 0; do
  tag=tm0_a${a}_p0_d1
  mv $B/tick_bench_$tag $B/tick_bench_${tag}_inrange
  for f in $R/${tag}_*; do mv "$f" "${f/$tag/${tag}_inrange}"; done
  for f in $R/per_tick/${tag}_*; do mv "$f" "${f/$tag/${tag}_inrange}"; done
  F=LIGHTING,TRANSPARENCY,FACEMASK,DYNAMIC_SCAN,DIRTY; [[ $a == 1 ]] && F=$F,AGE
  (cd ../../src && make -j4 tick_bench world_dirty world_age CUDA_HOME=/usr/local/cuda FEATURES=$F GL_LIBS="$GL_LIBS") > $B/$tag.build.log 2>&1 || { echo "BUILD FAIL $tag"; tail -20 $B/$tag.build.log; exit 1; }
  echo "== $tag warnings: $(grep -ci warning $B/$tag.build.log || true)"
  cp ../../src/build/renderGL/tests/tick_bench $B/tick_bench_$tag
  (cd ../../src && ./build/renderGL/tests/world_dirty 2>&1 | tail -3; ./build/renderGL/tests/world_age --lut build/lut_a${a}_p0_s0.bin 2>&1 | tail -3) || echo "TEST FAIL $tag"
done
grep -v "tm0_a._p0_d1," $R/timing.csv > $R/timing.tmp; mv $R/timing.tmp $R/timing.csv
grep -h "^500\|^1000" $R/timing.csv >/dev/null || true
TAGS="tm0_a1_p0_d1 tm0_a0_p0_d1" ./run_age_ncu.sh
