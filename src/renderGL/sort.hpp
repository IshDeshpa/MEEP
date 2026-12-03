#pragma once

#include "extra/device_resources.hpp"

namespace meep::sort {
enum class Selector { CPU, GPU };

// Stable descending sort. Both buffers are reordered in place.
// Supported value types are explicitly instantiated in sort.cu.
template <typename T>
void sort(DeviceBuffer<float> &keys, DeviceBuffer<T> &values,
          cudaStream_t stream, Selector selector);
}
