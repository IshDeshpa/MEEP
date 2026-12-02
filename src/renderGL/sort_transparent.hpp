#pragma once

#include "renderGL/renderGL.hpp"

namespace meep::transparent_sort {
enum class Selector { CPU, GPU };

// Sort in place from far to near, retaining the input order for equal depths.
void sort(DeviceBuffer<CellInstance> &instances, glm::mat4 view,
          cudaStream_t stream, Selector selector);
void radixSortTransparentNaive(DeviceBuffer<CellInstance> (&instances)[2],
                               DeviceBuffer<uint32_t> (&keys)[2], unsigned count,
                               cudaStream_t stream);
}
