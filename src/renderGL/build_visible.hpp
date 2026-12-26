#pragma once

#include "extra/device_resources.hpp"
#include "state/state.hpp"

#include <glm/ext/vector_double3.hpp>

struct CellInstance;

namespace meep::visible {
struct Counts {
  unsigned opaque;
  unsigned transparent;
};

// GPU list that instances are appended to; those past capacity are dropped.
struct InstanceList {
  CellInstance *instances;
  unsigned capacity;
};

// Lists every exposed cell within render_distance of player_pos (x/z), in no
// particular order. Synchronizes the stream, then returns the number of cells
// found, which can exceed the capacities.
Counts build(
    DeviceWorldView dwv,
    glm::dvec3 player_pos,
    unsigned render_distance,
    InstanceList opaque,
    InstanceList transparent,
    DeviceBuffer<Counts> &counts,
    cudaStream_t stream);
}
