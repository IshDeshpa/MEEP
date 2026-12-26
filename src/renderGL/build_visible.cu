#include "renderGL/build_visible.hpp"
#include "extra/check.hpp"
#include "renderGL/cube.hpp"
#include "renderGL/renderGL.hpp"
#include "state/state.hpp"
#include "state/visual.hpp"

#include <cstdint>

__global__ void appendVisibleCells(
    DeviceWorldView dwv,
    float player_x,
    float player_z,
    float render_distance,
    meep::visible::InstanceList opaque,
    meep::visible::InstanceList transparent,
    meep::visible::Counts *counts);

void RendererGL::buildVisibleCells(
    WorldState &ws,
    std::mutex &world_mutex,
    glm::dvec3 player_pos,
    unsigned render_distance) {
  // 1. Map the OpenGL buffer, which can wait for the previous frame.
  // 2. List the visible cells. Only this step needs the world.
  // 3. If they did not fit, grow the lists and repeat.

  opaque_instances->setSize(0);
  opaque_instances->map();

  while (true) {
    meep::visible::Counts counts;
    {
      std::lock_guard lock(world_mutex);
      counts = meep::visible::build(
          ws.device_view,
          player_pos,
          render_distance,
          {opaque_instances->data(), static_cast<unsigned>(opaque_instances->capacity())},
          {transparent_instances.data(), static_cast<unsigned>(transparent_instances.size())},
          visible_counts,
          render_stream);
    }

    if (counts.opaque <= opaque_instances->capacity() &&
        counts.transparent <= transparent_instances.size()) {
      opaque_instances->setSize(counts.opaque);
      transparent_ct = counts.transparent;
      break;
    }

    opaque_instances->grow(counts.opaque);
    transparent_instances.reserve(counts.transparent, render_stream);
  }

  opaque_instances->unmap();
}

meep::visible::Counts meep::visible::build(
    DeviceWorldView dwv,
    glm::dvec3 player_pos,
    unsigned render_distance,
    InstanceList opaque,
    InstanceList transparent,
    DeviceBuffer<Counts> &counts,
    cudaStream_t stream) {
  const unsigned tile_ct = dwv.tileCount(dwv.livePhase());
  const unsigned threads_per_block = 256;
  const unsigned blocks = (tile_ct + threads_per_block - 1) / threads_per_block;

  CUDA_CHECK(cudaMemsetAsync(counts.data(), 0, sizeof(Counts), stream));

  // GPU visibility calculations use floats.
  appendVisibleCells<<<blocks, threads_per_block, 0, stream>>>(
      dwv,
      static_cast<float>(player_pos.x),
      static_cast<float>(player_pos.z),
      static_cast<float>(render_distance),
      opaque,
      transparent,
      counts.data());
  CUDA_CHECK(cudaGetLastError());

  Counts found;
  CUDA_CHECK(cudaMemcpyAsync(&found, counts.data(), sizeof(Counts), cudaMemcpyDeviceToHost, stream));
  CUDA_CHECK(cudaStreamSynchronize(stream));
  return found;
}

__device__ static Coord cellCoord(Coord tile_origin, unsigned c) {
  return tile_origin + Coord((c >> 2) & 1, (c >> 1) & 1, c & 1);
}

// One thread per tile, so that empty space costs one 8-byte read per 8 cells.
__global__ void appendVisibleCells(
    DeviceWorldView dwv,
    float player_x,
    float player_z,
    float render_distance,
    meep::visible::InstanceList opaque,
    meep::visible::InstanceList transparent,
    meep::visible::Counts *counts) {
  const unsigned phase = dwv.livePhase();
  const unsigned tile_id = blockIdx.x * blockDim.x + threadIdx.x;
  if (tile_id >= dwv.tileCount(phase)) return;

  const CubeTile tile = dwv.readTile(phase, tile_id);
  if (tile.isAir()) return;

  const Coord origin = dwv.tileOrigin(phase, tile_id);

  uint8_t face_masks[8];
  unsigned opaque_ct = 0;
  unsigned transparent_ct = 0;

  for (unsigned c = 0; c < 8; ++c) {
    const Coord coords = cellCoord(origin, c);
    const Cell cell = tile.cells[c];
    const uint8_t alpha = ELEMENT_COLOR_LUT[cell.elem].a;
    face_masks[c] = 0;

    if (alpha == 0 || !dwv.isVisible(coords) ||
        fabsf(coords.x - player_x) > render_distance ||
        fabsf(coords.z - player_z) > render_distance)
      continue;

    face_masks[c] = getFaceMask(dwv, coords, cell);
    if (face_masks[c] == 0) continue;

    if (alpha == 255) ++opaque_ct;
    else ++transparent_ct;
  }

  unsigned opaque_ind = opaque_ct ? atomicAdd(&counts->opaque, opaque_ct) : 0;
  unsigned transparent_ind = transparent_ct ? atomicAdd(&counts->transparent, transparent_ct) : 0;

  for (unsigned c = 0; c < 8; ++c) {
    if (face_masks[c] == 0) continue;

    const Color color = ELEMENT_COLOR_LUT[tile.cells[c].elem];
    const meep::visible::InstanceList &list = color.a == 255 ? opaque : transparent;
    const unsigned ind = color.a == 255 ? opaque_ind++ : transparent_ind++;

    if (ind < list.capacity)
      list.instances[ind] = {
          cellCoord(origin, c),
          color,
          face_masks[c]
      };
  }
}
