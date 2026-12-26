#pragma once

#include "renderGL/renderGL.hpp"
#include "renderGL/sort.hpp"

namespace meep::transparent_sort {
using Selector = meep::sort::Selector;

// Writes the instances to out in back-to-front drawing order for this view.
// Equally distant cells keep their input order. The GPU version returns before
// the work on stream has finished.
void sort(const CellInstance *instances, CellInstance *out, unsigned count,
          glm::mat4 view, meep::sort::Scratch &scratch, cudaStream_t stream, Selector selector);
}
