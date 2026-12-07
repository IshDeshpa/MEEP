#!/usr/bin/env bash
# Build render_bench with ThreadSanitizer and run it on worlds/elem_spheres.bin
# with ASLR disabled for this process. The benchmark is headless (no X or GLFW).
# Run from src/. Arguments are passed to the selected benchmark.
#   CUDA_ARCH=86            GPU architecture (default 86, RTX 30-series)
#   CMAKE_ARGS="-D..."      extra configure options
#   BENCH=render_bench      benchmark to run: render_bench (default), headless, tick_bench
#   BUILD_DIR=build-tsan    build directory
set -euo pipefail

cd "$(dirname "$0")"

bench=${BENCH:-render_bench}
case $bench in
  render_bench|headless|tick_bench) ;;
  *) echo "BENCH must be render_bench, headless, or tick_bench (got: $bench)." >&2; exit 2 ;;
esac

build_dir=${BUILD_DIR:-build-tsan}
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

if [[ ${CMAKE_ARGS:-} != *CMAKE_CUDA_COMPILER* ]]; then
  nvcc_path=$(find_nvcc) || {
    echo 'CUDA 12+ compiler (nvcc) not found. Set CUDACXX or CMAKE_ARGS="-DCMAKE_CUDA_COMPILER=/path/to/nvcc".' >&2
    exit 1
  }
  extra_cmake_args+=("-DCMAKE_CUDA_COMPILER=$nvcc_path")
fi

cmake -S . -B "$build_dir" -G Ninja \
  -DSANITIZER=thread \
  -DCMAKE_BUILD_TYPE=Debug \
  -DCMAKE_CUDA_ARCHITECTURES="$cuda_arch" \
  "${extra_cmake_args[@]}"

cmake --build "$build_dir" -j "$(nproc)" --target "$bench" lut

lut=$(compgen -G "$build_dir/lut_a*.bin" | head -n 1 || true)
if [[ -z $lut ]]; then
  echo "LUT not found in $build_dir" >&2
  exit 1
fi

# ThreadSanitizer aborts when the kernel randomizes mappings outside the range
# it expects (e.g. "unexpected memory mapping"). setarch -R disables ASLR for
# this process only.
exec setarch "$(uname -m)" -R "$build_dir/$bench" --world worlds/elem_spheres.bin --lut "$lut" "$@"
