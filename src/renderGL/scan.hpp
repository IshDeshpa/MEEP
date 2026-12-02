#pragma once

#include "extra/device_resources.hpp"
#include <concepts>
#include <cstddef>
#include <cstdint>

#if (defined(MEEP_FEATURE_DYNAMIC_SCAN) + defined(MEEP_FEATURE_NAIVE_CPU_SCAN) + defined(MEEP_FEATURE_NAIVE_SCAN) + defined(MEEP_FEATURE_LARGE_NAIVE_SCAN) + defined(MEEP_FEATURE_LARGE_SWEEP_SCAN) + defined(MEEP_FEATURE_LARGE_SWEEP_PADDED_SCAN)) > 1
#error "Select at most one scan feature: DYNAMIC_SCAN, NAIVE_CPU_SCAN, NAIVE_SCAN, LARGE_NAIVE_SCAN, LARGE_SWEEP_SCAN, or LARGE_SWEEP_PADDED_SCAN"
#endif

namespace meep::scan {
enum class Selector : uint8_t { NAIVE, SWEEP, SWEEP_PAD };

template <typename T>
concept ScanInput = std::integral<T> && (std::same_as<T, uint8_t> || std::same_as<T, uint16_t> || std::same_as<T, uint32_t>);

// Exclusive sums of uint8_t, uint16_t, or uint32_t inputs, with uint32_t arithmetic.
// The functions synchronize the stream before returning the total.
template <ScanInput T>
unsigned naiveCPU(DeviceBuffer<T> &gpu_in, DeviceBuffer<uint32_t> &gpu_out,
                  std::size_t sz, cudaStream_t render_stream);
template <ScanInput T>
unsigned naive(DeviceBuffer<T> &gpu_in, DeviceBuffer<uint32_t> &gpu_out,
               std::size_t sz, cudaStream_t render_stream);
template <ScanInput T>
unsigned naiveImproved(DeviceBuffer<T> &gpu_in, DeviceBuffer<uint32_t> &gpu_out,
               std::size_t sz, cudaStream_t render_stream);
template <ScanInput T>
unsigned sweep(DeviceBuffer<T> &gpu_in, DeviceBuffer<uint32_t> &gpu_out,
               std::size_t sz, cudaStream_t render_stream);
template <ScanInput T>
unsigned sweepPadded(DeviceBuffer<T> &gpu_in, DeviceBuffer<uint32_t> &gpu_out,
               std::size_t sz, cudaStream_t render_stream);

template <ScanInput T>
unsigned large(DeviceBuffer<T> &gpu_in, DeviceBuffer<uint32_t> &gpu_out,
               std::size_t sz, cudaStream_t render_stream, Selector selector);

// Select the scan based on the input size.
template <ScanInput T>
unsigned dynamic(DeviceBuffer<T> &gpu_in, DeviceBuffer<uint32_t> &gpu_out,
                 std::size_t sz, cudaStream_t render_stream) {
  if (sz < (std::size_t{1} << 14))
    return naiveCPU(gpu_in, gpu_out, sz, render_stream);
  return large(gpu_in, gpu_out, sz, render_stream, Selector::SWEEP_PAD);
}

// Default to the original naive scan when no scan feature is specified.
template <ScanInput T>
unsigned selected(DeviceBuffer<T> &input, DeviceBuffer<uint32_t> &output,
                  std::size_t size, cudaStream_t stream) {
#if defined(MEEP_FEATURE_DYNAMIC_SCAN)
  return dynamic(input, output, size, stream);
#elif defined(MEEP_FEATURE_NAIVE_CPU_SCAN)
  return naiveCPU(input, output, size, stream);
#elif defined(MEEP_FEATURE_LARGE_NAIVE_SCAN)
  return large(input, output, size, stream, Selector::NAIVE);
#elif defined(MEEP_FEATURE_LARGE_SWEEP_SCAN)
  return large(input, output, size, stream, Selector::SWEEP);
#elif defined(MEEP_FEATURE_LARGE_SWEEP_PADDED_SCAN)
  return large(input, output, size, stream, Selector::SWEEP_PAD);
#else
  return naive(input, output, size, stream);
#endif
}
}
