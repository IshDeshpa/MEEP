#pragma once

#include "state/state.hpp"

#include <glm/vec3.hpp>
#include <optional>

// Player edits to the world from host code.

inline constexpr double PLACEMENT_REACH = 2.0; // Cells.

// Places material in the farthest open (gas) cell along the ray within reach and
// returns a status message (string literal). The caller must hold the world mutex
// with no tick in flight. Throws on CUDA errors.
const char* placeAlongRay(WorldState& world, glm::dvec3 origin,
                          glm::dvec3 direction, Element material);

// Highest open cell near the world's vertical center line. Reads the host mirror,
// so it is only valid before the first tick.
std::optional<Coord> findOpenCell(const WorldState& world);
