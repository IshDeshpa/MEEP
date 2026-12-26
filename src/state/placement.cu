#include "state/placement.hpp"

#include "config.hpp"
#include "extra/check.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <glm/common.hpp>
#include <glm/geometric.hpp>

// One thread per cell of the box size cells wide at corner, which must lie inside
// the visible world. Radius 1 is a single cell.
__global__ static void fillSphere(DeviceWorldView buffers, Coord corner, Coord size,
                                  Coord center, float radius, Cell cell) {
    const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= static_cast<uint32_t>(size.x * size.y * size.z)) return;
    const Coord c = corner + Coord(i / (size.y * size.z), i / size.z % size.y, i % size.z);
    const Coord d = c - center;
    const float reach = radius - 0.5f;
    if (d.x * d.x + d.y * d.y + d.z * d.z > reach * reach) return;

#ifdef MEEP_FEATURE_TILEMAJOR
    // Both copies, so it survives whichever phase runs next.
    uint32_t idx;
    if (buffers.tileMajorIndex(0, c.x + 1, c.y + 1, c.z + 1, idx)) buffers.tiles[0][idx] = cell;
    if (buffers.tileMajorIndex(1, c.x + 1, c.y + 1, c.z + 1, idx)) buffers.tiles[1][idx] = cell;
#else
    buffers.writeCell(c, cell);
#endif
}

#ifdef MEEP_FEATURE_DIRTY
// The unchanged tiles go back to sleep after one visit.
static void wakeAllTiles(WorldState& world) {
    const auto wake = [&](uint32_t* bitmap, uint32_t tile_phase) {
        const size_t words = (size_t{world.device_view.tileCount(tile_phase)} + 31) / 32;
        CUDA_CHECK(cudaMemsetAsync(bitmap, 0xff, words * sizeof(uint32_t), world.world_tick_stream));
    };
    wake(world.d_active, 0); // Phase 0 has at least as many tiles as phase 1.
    wake(world.d_phase0_dirty_next, 0);
    wake(world.d_phase1_dirty_next, 1);
}
#endif

const char* placeSphere(WorldState& world, glm::dvec3 origin, glm::dvec3 direction,
                        int radius, Element material) {
    const double length = glm::length(direction);
    if (!std::isfinite(length) || length < 1e-12) return "Invalid camera direction";
    const glm::dvec3 ray = direction / length;

    // Cells are centered on integer coordinates, so the world spans [-0.5, size - 0.5).
    const Coord last(world.n - 1, world.m - 1, world.k - 1);
    for (int axis = 0; axis < 3; ++axis)
        if (!(origin[axis] >= -0.5 && origin[axis] < last[axis] + 0.5))
            return "Move inside the world to place";

    // Stop where the ray leaves the world, so a sphere always lands inside it.
    double distance = PLACEMENT_GAP + radius;
    for (int axis = 0; axis < 3; ++axis)
        if (ray[axis] != 0)
            distance = std::min(distance, ((ray[axis] > 0 ? last[axis] + 0.5 : -0.5) - origin[axis]) / ray[axis]);
    const Coord center = glm::clamp(Coord(glm::floor(origin + ray * distance + 0.5)), Coord(0), last);

    const Coord corner = glm::max(center - (radius - 1), Coord(0));
    const Coord size = glm::min(center + (radius - 1), last) - corner + 1;
    const uint32_t cells = size.x * size.y * size.z;
    const uint32_t blocks = 1 + (cells - 1) / THREADS_PER_BLOCK;
    fillSphere<<<blocks, THREADS_PER_BLOCK, 0, world.world_tick_stream>>>(
        world.device_view, corner, size, center, static_cast<float>(radius), Cell{material, 0});
    CUDA_CHECK(cudaGetLastError());
#ifdef MEEP_FEATURE_DIRTY
    wakeAllTiles(world);
#endif
    world.waitForTick();
    return "Placed";
}

std::optional<Coord> findOpenCell(const WorldState& world) {
    const Coord middle(world.n / 2, 0, world.k / 2);
    for (int y = static_cast<int>(world.m) - 1; y >= 0; --y)
        for (int dx = -1; dx <= 1; ++dx)
            for (int dz = -1; dz <= 1; ++dz) {
                const Coord c = middle + Coord(dx, y, dz);
                if (!world.device_view.isVisible(c)) continue;
                const Element elem = world(c).elem;
                if (elem == Element::AIR || elem == Element::STEAM || elem == Element::HOTAIR)
                    return c;
            }
    return std::nullopt;
}
