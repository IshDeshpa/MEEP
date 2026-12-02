#pragma once

#include "renderGL/renderGL.hpp"
#include "renderGL/sort.hpp"

namespace meep::transparent_sort {
using Selector = meep::sort::Selector;

// Sort in place from far to near, retaining the input order for equal depths.
void sort(DeviceBuffer<CellInstance> &instances, glm::mat4 view,
          cudaStream_t stream, Selector selector);
}
