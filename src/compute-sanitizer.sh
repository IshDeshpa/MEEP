#!/usr/bin/env bash
# Build render_bench and run it on worlds/elem_spheres.bin under NVIDIA Compute
# Sanitizer. The benchmark is headless (no X or GLFW).
# Run from src/.
#   ./compute-sanitizer.sh [TOOL] [benchmark args...]
#   TOOL is memcheck (default), racecheck, synccheck, or initcheck.
#   CUDA_ARCH=86            GPU architecture (default 86, RTX 30-series)
#   CMAKE_ARGS="-D..."      extra configure options
#   BENCH=render_bench      benchmark to run: render_bench (default), headless, tick_bench
#   BUILD_DIR=build-cs      build directory
#   CS_FLAGS="..."          extra compute-sanitizer options (replaces --tool)
set -euo pipefail

cd "$(dirname "$0")"

tool=memcheck
case ${1:-} in
  memcheck|racecheck|synccheck|initcheck) tool=$1; shift ;;
esac

bench=${BENCH:-render_bench}
case $bench in
  render_bench|headless|tick_bench) ;;
  *) echo "BENCH must be render_bench, headless, or tick_bench (got: $bench)." >&2; exit 2 ;;
esac

build_dir=${BUILD_DIR:-build-cs}
cuda_arch=${CUDA_ARCH:-86}
read -r -a extra_cmake_args <<< "${CMAKE_ARGS:-}"

# Use CUDACXX if set, otherwise search the same locations as install-ubuntu.sh.
# Non-interactive SSH often leaves CUDA off PATH.
find_nvcc() {
  local candidate version
  for candidate in "${CUDACXX:-}" "$(command -v nvcc || true)" /usr/local/cuda/bin/nvcc /opt/cuda/bin/nvcc /usr/local/cuda-*/bin/nvcc; do
    [[ -n $candidate && -x $candidate ]] || continue
    version=$("$candidate" --version 2>/dev/null) || continue
    if [[ $version =~ release[[:space:]]+([0-9]+)\. ]] && (( BASH_REMATCH[1] >= 12 )); then
      readlink -f -- "$candidate"
      return 0
    fi
  done
  return 1
}

nvcc_path=""
if [[ ${CMAKE_ARGS:-} != *CMAKE_CUDA_COMPILER* ]]; then
  nvcc_path=$(find_nvcc) || {
    echo 'CUDA 12+ compiler (nvcc) not found. Set CUDACXX or CMAKE_ARGS="-DCMAKE_CUDA_COMPILER=/path/to/nvcc".' >&2
    exit 1
  }
  extra_cmake_args+=("-DCMAKE_CUDA_COMPILER=$nvcc_path")
fi

# compute-sanitizer ships next to nvcc. Locate it the same way.
if [[ -n $nvcc_path ]]; then
  compute_sanitizer="$(dirname "$nvcc_path")/compute-sanitizer"
else
  compute_sanitizer=$(command -v compute-sanitizer || true)
fi
if [[ -z $compute_sanitizer || ! -x $compute_sanitizer ]]; then
  echo 'compute-sanitizer not found next to nvcc or on PATH.' >&2
  exit 1
fi

# Release adds -lineinfo, so reports point at source lines.
cmake -S . -B "$build_dir" -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CUDA_ARCHITECTURES="$cuda_arch" \
  "${extra_cmake_args[@]}"

cmake --build "$build_dir" -j "$(nproc)" --target "$bench" lut

lut=$(compgen -G "$build_dir/lut_a*.bin" | head -n 1 || true)
if [[ -z $lut ]]; then
  echo "LUT not found in $build_dir" >&2
  exit 1
fi

# --error-exitcode makes the script fail when the sanitizer reports errors.
sanitizer_flags=(--tool "$tool" --error-exitcode 1)
if [[ -n ${CS_FLAGS:-} ]]; then
  read -r -a sanitizer_flags <<< "$CS_FLAGS"
fi

exec "$compute_sanitizer" "${sanitizer_flags[@]}" \
  "$build_dir/$bench" --world worlds/elem_spheres.bin --lut "$lut" "$@"
