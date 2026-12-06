#!/usr/bin/env bash
# Builds tick_bench variants {AGE, no AGE} x {row-major, TILEMAJOR} x {full, DIRTY} into bin/age_ncu/.
set -euo pipefail
cd "$(dirname "$0")/../../src"
OUT=../experiments/tick_ncu/bin/age_ncu
mkdir -p "$OUT"
# Upstream Makefile dropped -lglfw from the link line; supply it here.
GL_LIBS="-L/usr/lib64 -lGL -lGLEW -lGLU -lEGL -lglfw"
for a in ${AGES:-1 0}; do for tm in 0 1; do for d in 0 1; do
  F=LIGHTING,TRANSPARENCY,FACEMASK,DYNAMIC_SCAN
  [[ $a == 1 ]] && F=$F,AGE
  [[ $tm == 1 ]] && F=$F,TILEMAJOR
  [[ $d == 1 ]] && F=$F,DIRTY
  tag=tm${tm}_a${a}_p0_d${d}
  echo "== $tag: $F"
  if ! make -j4 tick_bench CUDA_HOME=/usr/local/cuda FEATURES=$F GL_LIBS="$GL_LIBS" > "$OUT/$tag.build.log" 2>&1; then
    echo FAIL; tail -20 "$OUT/$tag.build.log"; exit 1
  fi
  echo "warnings: $(grep -ci warning "$OUT/$tag.build.log" || true)"
  cp build/renderGL/tests/tick_bench "$OUT/tick_bench_$tag"
done; done; done
ls -la "$OUT"
