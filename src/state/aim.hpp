#pragma once

#include <algorithm>
#include <cmath>
#include <optional>

#include <glm/common.hpp>
#include <glm/geometric.hpp>
#include <glm/vec3.hpp>

inline constexpr int MAX_PLACEMENT_RADIUS = 20;
inline constexpr double PLACEMENT_GAP = 2.0; // Cells between the camera and a sphere.

// Center cell of a sphere in front of origin, always inside the world of the given
// size; nullopt if origin is outside it.
inline std::optional<glm::ivec3> aimSphere(glm::ivec3 world_size, glm::dvec3 origin,
                                           glm::dvec3 direction, int radius) {
    const double length = glm::length(direction);
    if (!std::isfinite(length) || length < 1e-12) return std::nullopt;
    const glm::dvec3 ray = direction / length;

    // Cells are centered on integer coordinates, so the world spans [-0.5, size - 0.5).
    const glm::ivec3 last = world_size - 1;
    for (int axis = 0; axis < 3; ++axis)
        if (!(origin[axis] >= -0.5 && origin[axis] < last[axis] + 0.5)) return std::nullopt;

    // Stop where the ray leaves the world.
    double distance = PLACEMENT_GAP + radius;
    for (int axis = 0; axis < 3; ++axis)
        if (ray[axis] != 0)
            distance = std::min(distance, ((ray[axis] > 0 ? last[axis] + 0.5 : -0.5) - origin[axis]) / ray[axis]);
    return glm::clamp(glm::ivec3(glm::floor(origin + ray * distance + 0.5)), glm::ivec3(0), last);
}
