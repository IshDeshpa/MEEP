#include "renderGL/sort_transparent.hpp"
#include "extra/check.hpp"

#include <glm/common.hpp>
#include <glm/matrix.hpp>
#include <limits>

#if defined(MEEP_FEATURE_CPU_SORT) && defined(MEEP_FEATURE_GPU_SORT)
#error "Select at most one transparent sort feature: CPU_SORT or GPU_SORT"
#endif

namespace {
// Key: cell steps from the camera's cell, |dx| + |dy| + |dz|. A line of sight only
// ever steps away from the camera's cell, so a cell in front of another always has
// the smaller key, and cells with equal keys never cover each other.
__global__ void generateKeys(const CellInstance *instances, unsigned count,
                             meep::sort::Key *keys, Coord camera_cell) {
  const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= count) return;
  const Coord d = instances[i].coord - camera_cell;
  const unsigned steps = abs(d.x) + abs(d.y) + abs(d.z);
  constexpr unsigned max_key = std::numeric_limits<meep::sort::Key>::max();
  keys[i] = static_cast<meep::sort::Key>(steps < max_key ? steps : max_key);
}
}

void meep::transparent_sort::sort(const DeviceBuffer<CellInstance> &instances, CellInstance *out,
                                  glm::mat4 view, meep::sort::Scratch &scratch,
                                  cudaStream_t stream, Selector selector) {
  const unsigned count = static_cast<unsigned>(instances.size());
  if (!count) return;

  // Cells are centered on integer coordinates.
  const glm::vec3 camera(glm::inverse(view)[3]);
  const Coord camera_cell(glm::floor(camera + 0.5f));

  meep::sort::reserve(scratch.keys, count, stream);
  const unsigned threads = 256;
  const unsigned blocks = (count - 1) / threads + 1;
  generateKeys<<<blocks, threads, 0, stream>>>(instances.data(), count, scratch.keys.data(), camera_cell);
  CUDA_CHECK(cudaGetLastError());

  meep::sort::sort(scratch.keys.data(), instances.data(), out, count, scratch, stream, selector);
}

void RendererGL::sortTransparentCells(DeviceBufferPtr<CellInstance> transparent_instances, glm::mat4 view){
  const std::size_t count = transparent_instances->size();
  transparent_instances_sorted->setSize(0);
  if (count == 0) return;
#if defined(MEEP_FEATURE_CPU_SORT)
  constexpr auto selector = meep::transparent_sort::Selector::CPU;
#else
  constexpr auto selector = meep::transparent_sort::Selector::GPU;
#endif

  transparent_instances_sorted->map();
  transparent_instances_sorted->grow(count);
  transparent_instances_sorted->setSize(count);

  meep::transparent_sort::sort(*transparent_instances, transparent_instances_sorted->data(),
                               view, sort_scratch, render_stream, selector);

  transparent_instances_sorted->unmap();
}
