#include "renderGL/sort_transparent.hpp"
#include "extra/check.hpp"

#if defined(MEEP_FEATURE_CPU_SORT) && defined(MEEP_FEATURE_GPU_SORT)
#error "Select at most one transparent sort feature: CPU_SORT or GPU_SORT"
#endif

namespace {
__global__ void generateDepths(const CellInstance *instances, unsigned count, float *depths, glm::mat4 view) {
  unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= count) return;
  glm::vec3 pos(instances[i].coord);
  glm::vec4 camera_pos = view * glm::vec4(pos, 1.0f);
  depths[i] = -camera_pos.z;
}
}

void meep::transparent_sort::sort(DeviceBuffer<CellInstance> &instances, glm::mat4 view,
                                  cudaStream_t stream, Selector selector) {
  const unsigned count = instances.size();
  if (!count) return;
  DeviceBuffer<float> keys(count);
  const unsigned threads = 256;
  const unsigned blocks = (count - 1) / threads + 1;
  generateDepths<<<blocks, threads, 0, stream>>>(instances.data(), count, keys.data(), view);
  meep::sort::sort(keys, instances, stream, selector);
}

void RendererGL::sortTransparentCells(DeviceBufferPtr<CellInstance> transparent_instances, glm::mat4 view){
  const unsigned ti_size = transparent_instances->size();
  transparent_instances_sorted->setSize(0);
  if (ti_size == 0) return;
#if defined(MEEP_FEATURE_CPU_SORT)
  constexpr auto selector = meep::transparent_sort::Selector::CPU;
#else
  constexpr auto selector = meep::transparent_sort::Selector::GPU;
#endif
  meep::transparent_sort::sort(*transparent_instances, view, render_stream, selector);

  transparent_instances_sorted->map();
  transparent_instances_sorted->grow(ti_size);
  transparent_instances_sorted->setSize(ti_size);

  CUDA_CHECK(cudaMemcpyAsync(transparent_instances_sorted->data(), 
                        transparent_instances->data(),
                        ti_size * sizeof(CellInstance),
                        cudaMemcpyDeviceToDevice, render_stream));

  transparent_instances_sorted->unmap();
}

