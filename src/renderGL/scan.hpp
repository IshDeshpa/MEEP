#pragma once

#include "extra/device_resources.hpp"
#include <cstddef>
#include <cstdint>

namespace meep::scan {
// Exclusive scan of nonzero bytes. Both functions synchronize stream before returning.
unsigned naive(DeviceBuffer<uint8_t> &input, DeviceBuffer<uint32_t> &output,
               std::size_t size, cudaStream_t stream);
unsigned small(DeviceBuffer<uint8_t> &input, DeviceBuffer<uint32_t> &output,
               std::size_t size, cudaStream_t stream);
unsigned sweep(DeviceBuffer<uint8_t> &input, DeviceBuffer<uint32_t> &output,
               std::size_t size, cudaStream_t stream);
}
