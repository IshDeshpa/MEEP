#include "renderGL/scan.hpp"
#include "extra/check.hpp"
#include "renderGL/renderGL.hpp"
#include "renderGL/camera.hpp"
#include "renderGL/cube.hpp"
#include "state/state.hpp"
#include "extra/device_resources.hpp"
#include "state/visual.hpp"
#include <cuda_runtime_api.h>
#include <cstdint>
#include <cmath>
#include <cstdio>
#include <limits>
#include <stdexcept>

__global__ void getFaceMasksAndVisibilityFlags(
    DeviceWorldView dwv, uint8_t *face_masks, uint8_t *flags,
    double player_x, double player_z);
__global__ void fillInstances(
    DeviceWorldView dwv, 
    const uint8_t *face_masks, 
    const uint32_t *offsets, 
    CellInstance *visible_instances, 
    unsigned world_sz
);
// One top-face cube per (x, z) in a square of side floor_side centered on the
// player (origin x0, z0), one layer below the visible world.
__global__ void fillFloorInstances(
    CellInstance *floor_instances,
    unsigned floor_ct,
    int x0,
    int z0,
    unsigned floor_side
){
  unsigned ind = blockIdx.x * blockDim.x + threadIdx.x;
  if(ind >= floor_ct) return;

  const Coord c(x0 + static_cast<int>(ind / floor_side), -1, z0 + static_cast<int>(ind % floor_side));
  const uint8_t top_face = static_cast<uint8_t>(1u << static_cast<unsigned>(Direction::Y_PLUS));
  floor_instances[ind] = {c, PADDING_FLOOR_COLOR, top_face};
}

DeviceBufferPtr<CellInstance> RendererGL::buildVisibleCells(WorldState &ws){
  // 1)
  // - Generate face masks
  // - Record in byte array
  // 2)
  // - Prefix sum; figure out new indices
  // 3)
  // - If cell is visible, store in new index in new array
  DeviceWorldView snapshot = ws.device_view;
  std::size_t world_size = snapshot.size();
  if(world_size == 0) {
    return nullptr;
  }
  
  const unsigned threads_per_block = 256;
  if (world_size > std::numeric_limits<unsigned>::max() - (threads_per_block - 1))
    throw std::length_error("renderGL world size exceeds unsigned kernel indexing capacity");
  const unsigned blocks = (world_size + threads_per_block - 1) / threads_per_block;

  // (1)
  DeviceBuffer<uint8_t> face_masks(world_size);
  DeviceBuffer<uint8_t> visibility_flags(world_size);
  const glm::dvec3 player_pos = CameraGL::instance().getPos();
  getFaceMasksAndVisibilityFlags<<<blocks, threads_per_block, 0, this->render_stream>>>(
      snapshot, face_masks.data(), visibility_flags.data(), player_pos.x, player_pos.z);
  KERNEL_CHECK_STREAM(this->render_stream);

  // (2)
  DeviceBuffer<uint32_t> offsets(world_size);
  unsigned visible_ct = meep::scan::selected(visibility_flags, offsets, world_size, render_stream);
  KERNEL_CHECK_STREAM(this->render_stream);

  // (3)
  // The floor is always drawn, so it follows the visible cells in the same buffer.
  const unsigned floor_side = 2 * RENDER_DISTANCE + 1;
  const unsigned floor_ct = floor_side * floor_side;
  auto visible_instances = std::make_unique<DeviceBuffer<CellInstance>>(visible_ct + floor_ct);
  fillInstances<<<blocks, threads_per_block, 0, this->render_stream>>>(
    snapshot,
    face_masks.data(),
    offsets.data(),
    visible_instances->data(),
    static_cast<unsigned>(world_size)
  );
  KERNEL_CHECK_STREAM(this->render_stream);

  const unsigned floor_blocks = (floor_ct + threads_per_block - 1) / threads_per_block;
  const int floor_x0 = static_cast<int>(std::floor(player_pos.x)) - static_cast<int>(RENDER_DISTANCE);
  const int floor_z0 = static_cast<int>(std::floor(player_pos.z)) - static_cast<int>(RENDER_DISTANCE);
  fillFloorInstances<<<floor_blocks, threads_per_block, 0, this->render_stream>>>(
    visible_instances->data() + visible_ct,
    floor_ct,
    floor_x0,
    floor_z0,
    floor_side
  );
  KERNEL_CHECK_STREAM(this->render_stream);

  return visible_instances;
}

__global__ void getFaceMasksAndVisibilityFlags(
    DeviceWorldView dwv, uint8_t *face_masks, uint8_t *flags,
    double player_x, double player_z){
  unsigned ind = blockIdx.x * blockDim.x + threadIdx.x;
  if(ind >= dwv.size()) return;

  Coord coords = dwv.coord(ind);
  const double dx = coords.x - player_x;
  const double dz = coords.z - player_z;
  const double radius = RENDER_DISTANCE;
  uint8_t mask = 0;
  if (dx >= -radius && dx <= radius && dz >= -radius && dz <= radius) {
    Cell cell = dwv.readCell(coords);
    mask = getFaceMask(dwv, coords, cell);
  }
  face_masks[ind] = mask;
  flags[ind] = mask != 0;
}

__global__ void fillInstances(
    DeviceWorldView dwv, 
    const uint8_t *face_masks, 
    const uint32_t *offsets, 
    CellInstance *visible_instances, 
    unsigned world_sz
){
  unsigned ind = blockIdx.x * blockDim.x + threadIdx.x;
  if(ind >= world_sz) return;
   
  if(face_masks[ind] == 0) return; // completely obscured, non-exposed

  Coord c = dwv.coord(ind);
  Cell cell = dwv.readCell(c);
  Color color = ELEMENT_COLOR_LUT[cell.elem];

  visible_instances[offsets[ind]] = {
    c,
    color,
    face_masks[ind]
  };
}

