#include "state/placement.hpp"

#include <cuda_runtime.h>

#include <cmath>
#include <glm/common.hpp>
#include <glm/geometric.hpp>
#include <limits>
#include <stdexcept>

namespace {

void check(cudaError_t error) {
  if (error != cudaSuccess)
    throw std::runtime_error(cudaGetErrorString(error));
}

bool isOpen(Element element) {
  return element == Element::AIR || element == Element::STEAM ||
         element == Element::HOTAIR;
}

bool isInside(const WorldState& world, const Coord& c) {
  return c.x >= 0 && c.y >= 0 && c.z >= 0 &&
         static_cast<dim>(c.x) < world.n &&
         static_cast<dim>(c.y) < world.m &&
         static_cast<dim>(c.z) < world.k;
}

// Device address of a cell in one buffer; nullptr if that phase has no copy.
Cell* cellAddress(const WorldState& world, const Coord& c, unsigned phase) {
#ifdef MEEP_FEATURE_TILEMAJOR
  std::uint32_t index;
  if (!world.device_view.tileMajorIndex(phase, c.x + 1, c.y + 1, c.z + 1, index))
    return nullptr;
  return world.d_tiles[phase] + index;
#else
  (void)phase;
  return world.d_world + world.index(c);
#endif
}

Element readElement(const WorldState& world, const Coord& c) {
#ifdef MEEP_FEATURE_TILEMAJOR
  const unsigned live = world.device_view.live_phase;
  const Cell* address = cellAddress(world, c, live);
  if (!address) address = cellAddress(world, c, live ^ 1u);
#else
  const Cell* address = cellAddress(world, c, 0);
#endif
  if (!address) return Element::BLOCK;

  Cell cell;
  check(cudaMemcpy(&cell, address, sizeof(cell), cudaMemcpyDeviceToHost));
  return cell.elem;
}

void writeElement(WorldState& world, const Coord& c, Element material) {
  const Cell cell{material, 0};

#ifdef MEEP_FEATURE_TILEMAJOR
  // Both copies, so it survives whichever phase runs next.
  for (unsigned phase = 0; phase < 2; ++phase)
#else
  constexpr unsigned phase = 0;
#endif
    if (Cell* address = cellAddress(world, c, phase))
      check(cudaMemcpy(address, &cell, sizeof(cell), cudaMemcpyHostToDevice));

#ifdef MEEP_FEATURE_DIRTY
  // Wake every tile; the unchanged ones go back to sleep after one visit.
  const auto wake = [&](std::uint32_t* bitmap, unsigned tile_phase) {
    const std::size_t words =
        (std::size_t{world.device_view.tileCount(tile_phase)} + 31) / 32;
    check(cudaMemset(bitmap, 0xff, words * sizeof(std::uint32_t)));
  };
  wake(world.d_active, 0); // Phase 0 has at least as many tiles as phase 1.
  wake(world.d_phase0_dirty_next, 0);
  wake(world.d_phase1_dirty_next, 1);
#endif

  // cudaMemset, and small host-to-device copies, may return before they finish.
  check(cudaDeviceSynchronize());
}

} // namespace

const char* placeAlongRay(WorldState& world, glm::dvec3 origin,
                          glm::dvec3 direction, Element material) {
  const double length = glm::length(direction);
  if (!std::isfinite(length) || length < 1e-12) return "Invalid camera direction";
  const glm::dvec3 ray = direction / length;

  // Cells are drawn centered on their integer coordinates; shift by half a cell
  // so that cell c covers [c, c + 1).
  origin += glm::dvec3(0.5);
  for (int axis = 0; axis < 3; ++axis)
    if (!std::isfinite(origin[axis]) || std::abs(origin[axis]) > 1e9)
      return "Invalid camera position";

  // Grid traversal: next/delta are ray distances to and between cell boundaries.
  Coord cell(glm::floor(origin));
  Coord step(0);
  glm::dvec3 next(std::numeric_limits<double>::infinity());
  glm::dvec3 delta(std::numeric_limits<double>::infinity());
  for (int axis = 0; axis < 3; ++axis) {
    if (ray[axis] == 0) continue;
    step[axis] = ray[axis] > 0 ? 1 : -1;
    const double boundary = cell[axis] + (step[axis] > 0 ? 1.0 : 0.0);
    next[axis] = (boundary - origin[axis]) / ray[axis];
    delta[axis] = std::abs(1.0 / ray[axis]);
  }

  if (!isInside(world, cell)) return "Move inside the world to place";
  if (!isOpen(readElement(world, cell))) return "Camera is inside a solid or liquid cell";

  std::optional<Coord> target;
  while (true) {
    int axis = next.x <= next.y ? 0 : 1;
    if (next.z < next[axis]) axis = 2;
    if (next[axis] > PLACEMENT_REACH) break;

    cell[axis] += step[axis];
    next[axis] += delta[axis];
    if (!isInside(world, cell) || !isOpen(readElement(world, cell))) break;
    target = cell;
  }

  if (!target) return "Blocked: no open cell within reach";
  writeElement(world, *target, material);
  return "Placed";
}

std::optional<Coord> findOpenCell(const WorldState& world) {
  const int cx = static_cast<int>(world.n / 2);
  const int cz = static_cast<int>(world.k / 2);

  for (int y = static_cast<int>(world.m) - 1; y >= 0; --y)
    for (int dx = -1; dx <= 1; ++dx)
      for (int dz = -1; dz <= 1; ++dz) {
        const Coord c(cx + dx, y, cz + dz);
        if (isInside(world, c) && isOpen(world(c).elem)) return c;
      }
  return std::nullopt;
}
