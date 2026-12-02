#include "renderGL/scan.hpp"
#include "renderGL/sort_transparent.hpp"
#include "extra/check.hpp"
#include "extra/device_resources.hpp"
#include <algorithm>
#include <bit>
#include <numeric>
#include <vector>
#include <glm/ext/matrix_float4x4.hpp>
#include <renderGL/renderGL.hpp>

#if defined(MEEP_FEATURE_CPU_SORT) && defined(MEEP_FEATURE_GPU_SORT)
#error "Select at most one transparent sort feature: CPU_SORT or GPU_SORT"
#endif

__global__ void floatToKey(
  const float *f, 
  uint32_t *out, 
  unsigned sz
);

__global__ void generateDepths(
  const CellInstance *transparent_instances,
  unsigned sz,
  float *depths,
  glm::mat4 view
);

__global__ void fillFlagsForBit(
  const uint32_t *keys,
  unsigned sz,
  uint8_t *zero_flags,
  uint8_t *one_flags,
  uint8_t bit
);

__global__ void stableSortWithOffsets(
  const uint32_t *key_buf_in,
  const CellInstance *ti_buf_in,
  const uint8_t *zero_flags,
  const uint32_t *zero_offsets,
  const uint8_t *one_flags,
  const uint32_t *one_offsets,
  uint32_t *key_buf_out,
  CellInstance *ti_buf_out,
  const unsigned sz
);

void meep::transparent_sort::sort(DeviceBuffer<CellInstance> &instances, glm::mat4 view,
                                  cudaStream_t render_stream, Selector selector){
  const unsigned ti_size = instances.size();
  if (ti_size == 0) return;

  DeviceBuffer<CellInstance> ti_bufs[2] = {std::move(instances), DeviceBuffer<CellInstance>(ti_size)};
  DeviceBuffer<uint32_t> key_bufs[2] = {DeviceBuffer<uint32_t>(ti_size), DeviceBuffer<uint32_t>(ti_size)};

  const unsigned threads_per_block = 256;
  const unsigned blocks = (ti_size + threads_per_block - 1) / threads_per_block;

  DeviceBuffer<float> keys(ti_size);
  generateDepths<<<blocks, threads_per_block, 0, render_stream>>>(
    ti_bufs[0].data(),
    ti_size,
    keys.data(),
    view
  );
  KERNEL_CHECK_STREAM(render_stream);

  // convert floats to monotonically increasing by bit
  floatToKey<<<blocks, threads_per_block, 0, render_stream>>>(
    keys.data(),
    key_bufs[0].data(),
    ti_size
  );

if (selector == Selector::CPU) {
  std::vector<CellInstance> instances(ti_size);
  std::vector<uint32_t> host_keys(ti_size);
  CUDA_CHECK(cudaMemcpyAsync(instances.data(), ti_bufs[0].data(), ti_size * sizeof(CellInstance),
                             cudaMemcpyDeviceToHost, render_stream));
  CUDA_CHECK(cudaMemcpyAsync(host_keys.data(), key_bufs[0].data(), ti_size * sizeof(uint32_t),
                             cudaMemcpyDeviceToHost, render_stream));
  CUDA_CHECK(cudaStreamSynchronize(render_stream));

  std::vector<unsigned> order(ti_size);
  std::iota(order.begin(), order.end(), 0u);
  std::sort(order.begin(), order.end(), [&](unsigned a, unsigned b) {
    return host_keys[a] != host_keys[b] ? host_keys[a] > host_keys[b] : a < b;
  });
  std::vector<CellInstance> sorted;
  sorted.reserve(ti_size);
  for (unsigned index : order) sorted.push_back(instances[index]);
  CUDA_CHECK(cudaMemcpyAsync(ti_bufs[0].data(), sorted.data(), ti_size * sizeof(CellInstance),
                             cudaMemcpyHostToDevice, render_stream));
  CUDA_CHECK(cudaStreamSynchronize(render_stream));
} else {
  radixSortTransparentNaive(ti_bufs, key_bufs, ti_size, render_stream);
}
  instances = std::move(ti_bufs[0]);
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

void meep::transparent_sort::radixSortTransparentNaive(DeviceBuffer<CellInstance> (&ti_bufs)[2],
                                      DeviceBuffer<uint32_t> (&key_bufs)[2], unsigned ti_size, cudaStream_t render_stream){
  const unsigned threads_per_block = 256;
  const unsigned blocks = (ti_size + threads_per_block - 1) / threads_per_block;

  // radix sort
  DeviceBuffer<uint8_t> zero_flags(ti_size);
  DeviceBuffer<uint8_t> one_flags(ti_size);

  DeviceBuffer<uint32_t> zero_offsets(ti_size);
  DeviceBuffer<uint32_t> one_offsets(ti_size);

  for(uint8_t i=0; i<32; i++){
    // fill zero flags and one flags
    fillFlagsForBit<<<blocks, threads_per_block, 0, render_stream>>>(
      key_bufs[i%2].data(),
      ti_size,
      zero_flags.data(),
      one_flags.data(),
      i
    );

    // generate offsets
    meep::scan::selected(zero_flags, zero_offsets, ti_size, render_stream);
    meep::scan::selected(one_flags, one_offsets, ti_size, render_stream);
    
    // stable sort using offsets
    stableSortWithOffsets<<<blocks, threads_per_block, 0, render_stream>>>(
      key_bufs[i%2].data(),
      ti_bufs[i%2].data(),
      zero_flags.data(),
      zero_offsets.data(),
      one_flags.data(),
      one_offsets.data(),
      key_bufs[(i+1)%2].data(),
      ti_bufs[(i+1)%2].data(),
      ti_size
    );
    
    KERNEL_CHECK_STREAM(render_stream);
  }

}

// Make a float increase as bits increase, no matter if it's
// negative or positive. imperative for sorting by depth
__global__ void floatToKey(const float *f, uint32_t *out, unsigned sz){
  unsigned ind = blockIdx.x * blockDim.x + threadIdx.x;
  if (ind >= sz) return;

  uint32_t bits = std::bit_cast<uint32_t>(f[ind]);
  if (bits & 0x80000000u) {
    out[ind] = ~bits;
  } else {
    out[ind] = bits ^ 0x80000000u;
  }
}

__global__ void generateDepths(
  const CellInstance *transparent_instances,
  unsigned transparent_instances_ct,
  float *depths,
  glm::mat4 view
){
  unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= transparent_instances_ct) return;

  glm::vec3 pos(transparent_instances[i].coord);
  glm::vec4 camera_pos = view * glm::vec4(pos, 1.0f);

  // GLM's lookAt uses negative Z in front of the camera.
  depths[i] = -camera_pos.z;
}

__global__ void fillFlagsForBit(
  const uint32_t *keys,
  unsigned sz,
  uint8_t *zero_flags,
  uint8_t *one_flags,
  uint8_t bit
){
  unsigned ind = blockIdx.x * blockDim.x + threadIdx.x;
  if(ind >= sz) return;

  uint32_t k = keys[ind] & (1u << bit);
  zero_flags[ind] = (k == 0) ? 1 : 0;
  one_flags[ind] = (k > 0) ? 1 : 0;
}

__global__ void stableSortWithOffsets(
  const uint32_t *key_buf_in,
  const CellInstance *ti_buf_in,
  const uint8_t *zero_flags,
  const uint32_t *zero_offsets,
  const uint8_t *one_flags,
  const uint32_t *one_offsets,
  uint32_t *key_buf_out,
  CellInstance *ti_buf_out,
  const unsigned sz
){
  unsigned ind = blockIdx.x * blockDim.x + threadIdx.x;
  if(ind >= sz) return;

  unsigned one_ct = one_offsets[sz-1] + one_flags[sz-1];
  
  if(zero_flags[ind]){
    key_buf_out[zero_offsets[ind] + one_ct] = key_buf_in[ind];
    ti_buf_out[zero_offsets[ind] + one_ct] = ti_buf_in[ind];
  } else if(one_flags[ind]){
    key_buf_out[one_offsets[ind]] = key_buf_in[ind];
    ti_buf_out[one_offsets[ind]] = ti_buf_in[ind];
  }
}

