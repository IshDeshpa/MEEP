#include "renderGL/sort.hpp"
#include "renderGL/scan.hpp"
#include "renderGL/renderGL.hpp"
#include "extra/check.hpp"
#include <algorithm>
#include <bit>
#include <limits>
#include <stdexcept>
#include <type_traits>
#include <numeric>
#include <vector>

__global__ void floatToKey(const float *f, uint32_t *out, unsigned sz) {
  unsigned ind = blockIdx.x * blockDim.x + threadIdx.x;
  if (ind >= sz) return;
  uint32_t bits = std::bit_cast<uint32_t>(f[ind]);
  out[ind] = (bits & 0x80000000u) ? ~bits : bits ^ 0x80000000u;
}

__global__ void keyToFloat(const uint32_t *keys, float *out, unsigned sz) {
  unsigned ind = blockIdx.x * blockDim.x + threadIdx.x;
  if (ind >= sz) return;
  uint32_t bits = (keys[ind] & 0x80000000u) ? keys[ind] ^ 0x80000000u : ~keys[ind];
  out[ind] = std::bit_cast<float>(bits);
}

__global__ void fillFlagsForBit(const uint32_t *keys, unsigned sz, uint8_t *zero_flags,
                                uint8_t *one_flags, uint8_t bit) {
  unsigned ind = blockIdx.x * blockDim.x + threadIdx.x;
  if (ind >= sz) return;
  uint32_t k = keys[ind] & (1u << bit);
  zero_flags[ind] = (k == 0) ? 1 : 0;
  one_flags[ind] = (k > 0) ? 1 : 0;
}

template <typename T>
__global__ void stableSortWithOffsets(const uint32_t *key_in, const T *value_in,
                                      const uint8_t *zero_flags, const uint32_t *zero_offsets,
                                      const uint8_t *one_flags, const uint32_t *one_offsets,
                                      uint32_t *key_out, T *value_out, unsigned sz) {
  unsigned ind = blockIdx.x * blockDim.x + threadIdx.x;
  if (ind >= sz) return;
  unsigned one_ct = one_offsets[sz - 1] + one_flags[sz - 1];
  unsigned dest = zero_flags[ind] ? zero_offsets[ind] + one_ct : one_offsets[ind];
  key_out[dest] = key_in[ind];
  value_out[dest] = value_in[ind];
}

template <typename T>
void sortCPU(DeviceBuffer<T> &values, DeviceBuffer<float> &keys,
             unsigned count, cudaStream_t stream) {
  // Copy to CPU, sort, copy back
  std::vector<T> host_values(count), sorted(count);
  std::vector<float> host_keys(count), sorted_keys(count);
  CUDA_CHECK(cudaMemcpyAsync(host_values.data(), values.data(), values.bytes(), cudaMemcpyDeviceToHost, stream));
  CUDA_CHECK(cudaMemcpyAsync(host_keys.data(), keys.data(), keys.bytes(), cudaMemcpyDeviceToHost, stream));
  CUDA_CHECK(cudaStreamSynchronize(stream));

  std::vector<unsigned> order(count);
  std::iota(order.begin(), order.end(), 0u);
  auto keyBits = [](float value) {
    uint32_t bits = std::bit_cast<uint32_t>(value);
    return (bits & 0x80000000u) ? ~bits : bits ^ 0x80000000u;
  };
  std::sort(order.begin(), order.end(), [&](unsigned a, unsigned b) {
    uint32_t a_key = keyBits(host_keys[a]), b_key = keyBits(host_keys[b]);
    return a_key != b_key ? a_key > b_key : a < b;
  });

  for (unsigned i = 0; i < count; ++i) {
    sorted_keys[i] = host_keys[order[i]];
    sorted[i] = host_values[order[i]];
  }

  CUDA_CHECK(cudaMemcpyAsync(values.data(), sorted.data(), values.bytes(), cudaMemcpyHostToDevice, stream));
  CUDA_CHECK(cudaMemcpyAsync(keys.data(), sorted_keys.data(), keys.bytes(), cudaMemcpyHostToDevice, stream));
  CUDA_CHECK(cudaStreamSynchronize(stream));
}

template <typename T>
void sortRadix(DeviceBuffer<T> &values, DeviceBuffer<float> &keys,
               unsigned count, cudaStream_t stream) {
  const unsigned threads = 256;
  const unsigned blocks = (count - 1) / threads + 1;
  DeviceBuffer<uint32_t> key_bufs[2] = {DeviceBuffer<uint32_t>(count), DeviceBuffer<uint32_t>(count)};
  floatToKey<<<blocks, threads, 0, stream>>>(keys.data(), key_bufs[0].data(), count);
  KERNEL_CHECK_STREAM(stream);
  // Radix sort on GPU; naive
  DeviceBuffer<T> scratch(count);
  T *value_bufs[2] = {values.data(), scratch.data()};
  DeviceBuffer<uint8_t> zero_flags(count), one_flags(count);
  DeviceBuffer<uint32_t> zero_offsets(count), one_offsets(count);
  for (uint8_t i = 0; i < 32; ++i) {
    fillFlagsForBit<<<blocks, threads, 0, stream>>>(key_bufs[i % 2].data(), count, zero_flags.data(), one_flags.data(), i);
    meep::scan::selected(zero_flags, zero_offsets, count, stream);
    meep::scan::selected(one_flags, one_offsets, count, stream);
    stableSortWithOffsets<<<blocks, threads, 0, stream>>>(key_bufs[i % 2].data(), value_bufs[i % 2],
        zero_flags.data(), zero_offsets.data(), one_flags.data(), one_offsets.data(),
        key_bufs[(i + 1) % 2].data(), value_bufs[(i + 1) % 2], count);
    KERNEL_CHECK_STREAM(stream);
  }
  keyToFloat<<<blocks, threads, 0, stream>>>(key_bufs[0].data(), keys.data(), count);
  KERNEL_CHECK_STREAM(stream);
}

// template <typename T>
// __global__ sortBitonicKern(T *values, float *keys, unsigned sz){
//   unsigned ind = blockIdx.x * blockDim.x + threadIdx.x;
//
//   for(unsigned k=2; k <= sz; k *= 2){ // 
//     for(unsigned j=sz/2; k > 0; )
//   }
// }
//
// template <typename T>
// void sortBitonic(DeviceBuffer<T> &values, DeviceBuffer<uint32_t> (&key_bufs)[2],
//                unsigned count, cudaStream_t stream) {
//
// }
//
template <typename T>
void meep::sort::sort(DeviceBuffer<float> &keys, DeviceBuffer<T> &values,
                      cudaStream_t stream, Selector selector) {
  static_assert(std::is_trivially_copyable_v<T>, "sort values must be trivially copyable");
  if (keys.size() != values.size()) throw std::invalid_argument("sort: buffer sizes differ");
  if (keys.size() > std::numeric_limits<unsigned>::max()) throw std::length_error("sort: buffer too large");
  const unsigned count = static_cast<unsigned>(keys.size());
  if (!count) return;
  if (selector == Selector::CPU)
    sortCPU(values, keys, count, stream);
  else
    sortRadix(values, keys, count, stream);
}

template void meep::sort::sort<CellInstance>(DeviceBuffer<float> &, DeviceBuffer<CellInstance> &, cudaStream_t, Selector);
template void meep::sort::sort<int>(DeviceBuffer<float> &, DeviceBuffer<int> &, cudaStream_t, Selector);
