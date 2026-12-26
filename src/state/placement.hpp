#pragma once

#include "state/state.hpp"

#include <glm/vec3.hpp>
#include <optional>

// Player edits to the world from host code.

inline constexpr int MAX_PLACEMENT_RADIUS = 20;
inline constexpr double PLACEMENT_GAP = 2.0; // Cells between the camera and a sphere.

// Replaces a sphere of cells in front of origin with material and returns a status
// message (string literal). origin must be inside the world; radius is 1 to
// MAX_PLACEMENT_RADIUS. The caller must hold the world mutex with no tick in
// flight. Throws on CUDA errors.
const char* placeSphere(WorldState& world, glm::dvec3 origin, glm::dvec3 direction,
                        int radius, Element material);

// Highest open cell near the world's vertical center line. Reads the host mirror,
// so it is only valid before the first tick.
std::optional<Coord> findOpenCell(const WorldState& world);
