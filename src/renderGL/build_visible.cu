#include "renderGL/scan.hpp"
#include "extra/check.hpp"
#include "renderGL/renderGL.hpp"
#include "renderGL/camera.hpp"
#include "renderGL/cube.hpp"
#include "state/state.hpp"
#include "extra/device_resources.hpp"
#include "state/visual.hpp"
#include "config.hpp"

#include <cuda_runtime_api.h>
#include <atomic>
#include <cstdint>
#include <cmath>
#include <limits>
#include <memory>
#include <stdexcept>

__global__ void getFaceMasksAndVisibilityFlags(
    DeviceWorldView dwv,
    uint8_t *face_masks,
    uint8_t *flags,
    float player_x,
    float player_z,
    unsigned render_distance);

__global__ void fillInstances(
    DeviceWorldView dwv,
    const uint8_t *face_masks,
    const uint32_t *offsets,
    CellInstance *visible_instances,
    unsigned world_sz);

// One top-face cube per (x, z), one layer below the visible world.
__global__ void fillFloorInstances(
    CellInstance *floor_instances,
    unsigned floor_ct,
    int x0,
    int z0,
    unsigned floor_side) {

  const unsigned ind =
      blockIdx.x * blockDim.x + threadIdx.x;

  if (ind >= floor_ct)
    return;

  const Coord c(
      x0 + static_cast<int>(ind / floor_side),
      -1,
      z0 + static_cast<int>(ind % floor_side));

  const uint8_t top_face = static_cast<uint8_t>(
      1u << static_cast<unsigned>(Direction::Y_PLUS));

  floor_instances[ind] = {
      c,
      PADDING_FLOOR_COLOR,
      top_face
  };
}

DeviceBufferPtr<CellInstance>
RendererGL::buildVisibleCells(WorldState &ws) {
  // 1. Generate face masks and visibility flags.
  // 2. Prefix sum to determine instance offsets.
  // 3. Build visible instances and the floor.

  DeviceWorldView snapshot = ws.device_view;
  const std::size_t world_size = snapshot.size();

  if (world_size == 0)
    return nullptr;

  constexpr unsigned threads_per_block = 256;

  if (world_size >
      std::numeric_limits<unsigned>::max() -
          (threads_per_block - 1u)) {
    throw std::length_error(
        "renderGL world size exceeds unsigned kernel indexing capacity");
  }

  const unsigned blocks = static_cast<unsigned>(
      (world_size + threads_per_block - 1u) /
      threads_per_block);

  // Snapshot the setting once so visibility and floor agree.
  const unsigned render_distance =
      RENDER_DISTANCE.load(std::memory_order_relaxed);

  const glm::dvec3 player_pos =
      CameraGL::instance().getPos();

  // GPU visibility calculations use floats.
  const float player_x = static_cast<float>(player_pos.x);
  const float player_z = static_cast<float>(player_pos.z);

  // Validate floor dimensions before narrowing or allocating.
  const std::uint64_t floor_side_wide =
      std::uint64_t{2} * render_distance + 1u;

  if (floor_side_wide >
      std::numeric_limits<unsigned>::max() / floor_side_wide) {
    throw std::length_error(
        "renderGL floor exceeds unsigned kernel indexing capacity");
  }

  const unsigned floor_side =
      static_cast<unsigned>(floor_side_wide);

  const unsigned floor_ct = static_cast<unsigned>(
      floor_side_wide * floor_side_wide);

  // (1) Face masks and visibility flags.
  DeviceBuffer<uint8_t> face_masks(world_size);
  DeviceBuffer<uint8_t> visibility_flags(world_size);

  getFaceMasksAndVisibilityFlags<<<
      blocks, threads_per_block, 0, render_stream>>>(
          snapshot,
          face_masks.data(),
          visibility_flags.data(),
          player_x,
          player_z,
          render_distance);

  KERNEL_CHECK_STREAM(render_stream);

  // (2) Prefix sum.
  DeviceBuffer<uint32_t> offsets(world_size);

  const unsigned visible_ct = meep::scan::selected(
      visibility_flags,
      offsets,
      world_size,
      render_stream);

  KERNEL_CHECK_STREAM(render_stream);

  // (3) Visible cells followed by floor instances.
  const std::size_t total_instances =
      static_cast<std::size_t>(visible_ct) +
      static_cast<std::size_t>(floor_ct);

  auto visible_instances =
      std::make_unique<DeviceBuffer<CellInstance>>(
          total_instances);

  fillInstances<<<
      blocks, threads_per_block, 0, render_stream>>>(
          snapshot,
          face_masks.data(),
          offsets.data(),
          visible_instances->data(),
          static_cast<unsigned>(world_size));

  KERNEL_CHECK_STREAM(render_stream);

  const unsigned floor_blocks =
      1u + (floor_ct - 1u) / threads_per_block;

  const int floor_x0 =
      static_cast<int>(std::floor(player_pos.x)) -
      static_cast<int>(render_distance);

  const int floor_z0 =
      static_cast<int>(std::floor(player_pos.z)) -
      static_cast<int>(render_distance);

  fillFloorInstances<<<
      floor_blocks, threads_per_block, 0, render_stream>>>(
          visible_instances->data() + visible_ct,
          floor_ct,
          floor_x0,
          floor_z0,
          floor_side);

  KERNEL_CHECK_STREAM(render_stream);

  return visible_instances;
}

__global__ void getFaceMasksAndVisibilityFlags(
    DeviceWorldView dwv,
    uint8_t *face_masks,
    uint8_t *flags,
    float player_x,
    float player_z,
    unsigned render_distance) {

  const unsigned ind =
      blockIdx.x * blockDim.x + threadIdx.x;

  if (ind >= dwv.size())
    return;

  const Coord coords = dwv.coord(ind);

  const float dx =
      static_cast<float>(coords.x) - player_x;

  const float dz =
      static_cast<float>(coords.z) - player_z;

  const float radius =
      static_cast<float>(render_distance);

  uint8_t mask = 0;

  if (dx >= -radius && dx <= radius &&
      dz >= -radius && dz <= radius) {
    const Cell cell = dwv.readCell(coords);
    mask = getFaceMask(dwv, coords, cell);
  }

  face_masks[ind] = mask;
  flags[ind] = static_cast<uint8_t>(mask != 0);
}

__global__ void fillInstances(
    DeviceWorldView dwv,
    const uint8_t *face_masks,
    const uint32_t *offsets,
    CellInstance *visible_instances,
    unsigned world_sz) {

  const unsigned ind =
      blockIdx.x * blockDim.x + threadIdx.x;

  if (ind >= world_sz)
    return;

  if (face_masks[ind] == 0)
    return;

  const Coord c = dwv.coord(ind);
  const Cell cell = dwv.readCell(c);
  const Color color = ELEMENT_COLOR_LUT[cell.elem];

  visible_instances[offsets[ind]] = {
      c,
      color,
      face_masks[ind]
  };
}