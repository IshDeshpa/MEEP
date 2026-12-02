#include "renderGL/scan.hpp"
#include "renderGL/renderGL.hpp"
#include "extra/check.hpp"
#include <cstdint>

__global__ void getOpaqueMasks(CellInstance *visible_instances, unsigned visible_ct, uint8_t *masks);
__global__ void getTransparentMasks(CellInstance *visible_instances, unsigned visible_ct, uint8_t *masks);
__global__ void splitInstances(
    CellInstance *visible_instances,
    unsigned visible_ct,
    const uint8_t *opaque_masks,
    const uint32_t *opaque_offsets,
    const uint8_t *transparent_masks,
    const uint32_t *transparent_offsets,
    CellInstance *opaque_instances,
    unsigned opaque_ct,
    CellInstance *transparent_instances,
    unsigned transparent_ct
);


DeviceBufferPtr<CellInstance>
RendererGL::splitTransparentCells(DeviceBufferPtr<CellInstance> visible_instances){
  const auto visible_ct = static_cast<unsigned>(visible_instances->size());
  const unsigned threads_per_block = 256;
  const unsigned blocks = (visible_ct + threads_per_block - 1) / threads_per_block;

  // (4)
  DeviceBuffer<uint8_t> opaque_masks(visible_ct);
  DeviceBuffer<uint8_t> transparent_masks(visible_ct);
  getOpaqueMasks<<<blocks, threads_per_block, 0, this->render_stream>>>(visible_instances->data(), visible_ct, opaque_masks.data());
  getTransparentMasks<<<blocks, threads_per_block, 0, this->render_stream>>>(visible_instances->data(), visible_ct, transparent_masks.data());
  KERNEL_CHECK_STREAM(this->render_stream);

  // (5)
  DeviceBuffer<uint32_t> opaque_offsets(visible_ct);
  DeviceBuffer<uint32_t> transparent_offsets(visible_ct);
  unsigned opaque_ct = meep::scan::selected(opaque_masks, opaque_offsets, visible_ct, render_stream);
  unsigned transparent_ct = meep::scan::selected(transparent_masks, transparent_offsets, visible_ct, render_stream);
  KERNEL_CHECK_STREAM(this->render_stream);

  DeviceBufferPtr<CellInstance> transparent_instances = makeDeviceBuffer<CellInstance>(transparent_ct);

  opaque_instances->setSize(0);
  opaque_instances->map();
  opaque_instances->grow(opaque_ct);
  opaque_instances->setSize(opaque_ct);

  splitInstances<<<blocks, threads_per_block, 0, this->render_stream>>>(
    visible_instances->data(),
    visible_ct,
    opaque_masks.data(),
    opaque_offsets.data(),
    transparent_masks.data(),
    transparent_offsets.data(),
    opaque_instances->data(),
    opaque_ct,
    transparent_instances->data(),
    transparent_ct
  );
  KERNEL_CHECK_STREAM(this->render_stream);

  opaque_instances->unmap();
  return transparent_instances;
}

__global__ void getOpaqueMasks(CellInstance *visible_instances, unsigned visible_ct, uint8_t *masks){
  unsigned ind = blockIdx.x * blockDim.x + threadIdx.x;
  if(ind >= visible_ct) return;

  masks[ind] = (visible_instances[ind].color.a == 255)?1:0;
}

__global__ void getTransparentMasks(CellInstance *visible_instances, unsigned visible_ct, uint8_t *masks){
  unsigned ind = blockIdx.x * blockDim.x + threadIdx.x;
  if(ind >= visible_ct) return;

  masks[ind] = (visible_instances[ind].color.a > 0 && visible_instances[ind].color.a < 255)?1:0;
}

__global__ void splitInstances(
    CellInstance *visible_instances,
    unsigned visible_ct,
    const uint8_t *opaque_masks,
    const uint32_t *opaque_offsets,
    const uint8_t *transparent_masks,
    const uint32_t *transparent_offsets,
    CellInstance *opaque_instances,
    unsigned opaque_ct,
    CellInstance *transparent_instances,
    unsigned transparent_ct
){
  unsigned ind = blockIdx.x * blockDim.x + threadIdx.x;
  if(ind >= visible_ct) return;

  if(opaque_masks[ind] == 1){
    opaque_instances[opaque_offsets[ind]] = visible_instances[ind];
  } else if(transparent_masks[ind] == 1){
    transparent_instances[transparent_offsets[ind]] = visible_instances[ind];
  }
}

