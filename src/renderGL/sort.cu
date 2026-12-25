#include "renderGL/sort.hpp"
#include "renderGL/renderGL.hpp"
#include "extra/check.hpp"

#include <cub/device/device_radix_sort.cuh>

#include <algorithm>
#include <bit>
#include <numeric>
#include <type_traits>
#include <vector>

template <typename T>
void meep::sort::reserve(DeviceBuffer<T> &buffer, std::size_t count, cudaStream_t stream) {
  if (count <= buffer.size()) return;
  CUDA_CHECK(cudaStreamSynchronize(stream)); // Earlier work may still use the old memory.
  DeviceBuffer<T> larger(std::bit_ceil(count));
  std::swap(buffer, larger);
}

template <typename T>
static void sortCPU(const meep::sort::Key *keys, const T *values, T *out,
                    unsigned count, cudaStream_t stream) {
  std::vector<T> host_values(count), sorted(count);
  std::vector<meep::sort::Key> host_keys(count);
  CUDA_CHECK(cudaMemcpyAsync(host_values.data(), values, count * sizeof(T), cudaMemcpyDeviceToHost, stream));
  CUDA_CHECK(cudaMemcpyAsync(host_keys.data(), keys, count * sizeof(meep::sort::Key), cudaMemcpyDeviceToHost, stream));
  CUDA_CHECK(cudaStreamSynchronize(stream));

  std::vector<unsigned> order(count);
  std::iota(order.begin(), order.end(), 0u);
  std::stable_sort(order.begin(), order.end(), [&](unsigned a, unsigned b) {
    return host_keys[a] > host_keys[b];
  });
  for (unsigned i = 0; i < count; ++i) sorted[i] = host_values[order[i]];

  CUDA_CHECK(cudaMemcpyAsync(out, sorted.data(), count * sizeof(T), cudaMemcpyHostToDevice, stream));
  CUDA_CHECK(cudaStreamSynchronize(stream));
}

template <typename T>
static void sortGPU(const meep::sort::Key *keys, const T *values, T *out,
                    unsigned count, meep::sort::Scratch &scratch, cudaStream_t stream) {
  meep::sort::reserve(scratch.sorted_keys, count, stream);

  // The first call only reports how much temporary memory the sort needs.
  const auto run = [&](void *temp, std::size_t &temp_bytes) {
    CUDA_CHECK(cub::DeviceRadixSort::SortPairsDescending(
        temp, temp_bytes, keys, scratch.sorted_keys.data(), values, out, count,
        0, 8 * static_cast<int>(sizeof(meep::sort::Key)), stream));
  };
  std::size_t temp_bytes = 0;
  run(nullptr, temp_bytes);
  meep::sort::reserve(scratch.temp, temp_bytes, stream);
  run(scratch.temp.data(), temp_bytes);
}

template <typename T>
void meep::sort::sort(const Key *keys, const T *values, T *out, unsigned count,
                      Scratch &scratch, cudaStream_t stream, Selector selector) {
  static_assert(std::is_trivially_copyable_v<T>, "sort values must be trivially copyable");
  if (!count) return;
  if (selector == Selector::CPU)
    sortCPU(keys, values, out, count, stream);
  else
    sortGPU(keys, values, out, count, scratch, stream);
}

template void meep::sort::reserve<meep::sort::Key>(DeviceBuffer<Key> &, std::size_t, cudaStream_t);
template void meep::sort::sort<CellInstance>(const Key *, const CellInstance *, CellInstance *, unsigned, Scratch &, cudaStream_t, Selector);
template void meep::sort::sort<int>(const Key *, const int *, int *, unsigned, Scratch &, cudaStream_t, Selector);
