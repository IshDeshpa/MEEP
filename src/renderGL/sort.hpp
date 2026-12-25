#pragma once

#include "extra/device_resources.hpp"

#include <cstdint>

namespace meep::sort {
enum class Selector { CPU, GPU };

using Key = std::uint16_t;

// GPU memory reused between sorts, so a sort only allocates when it needs more
// than any earlier one. Use each Scratch with one stream only.
struct Scratch {
  DeviceBuffer<Key> keys{0}; // For callers that generate their keys on the GPU.
  DeviceBuffer<Key> sorted_keys{0};
  DeviceBuffer<std::uint8_t> temp{0};
};

// Makes room for at least count elements. Does not keep the contents.
template <typename T>
void reserve(DeviceBuffer<T> &buffer, std::size_t count, cudaStream_t stream);

// Stable sort from the largest key to the smallest. Leaves the input alone and
// writes the sorted values to out, which must not overlap it. The GPU version
// returns before the work on stream has finished.
// Supported value types are explicitly instantiated in sort.cu.
template <typename T>
void sort(const Key *keys, const T *values, T *out, unsigned count,
          Scratch &scratch, cudaStream_t stream, Selector selector);
}
