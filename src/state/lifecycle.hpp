#pragma once

#include <cstdint>

// Cell lifecycles: the single source, edit freely (lifetime 1-15, rebuild).
// Unlisted elements never change; AIR must not get a lifecycle.
// Plain C++, shared by the CUDA and WebGPU ticks.

// Probability codes 0-3: 12.5%, 25%, 50%, 75%. ALWAYS_TRANSITION preserves
// deterministic transitions.
inline constexpr std::uint8_t ALWAYS_TRANSITION = 4;
struct LifecycleRule {
    std::uint8_t element, next, lifetime, probability;
};
inline constexpr LifecycleRule LIFECYCLE_RULES[] = {
    {3 /* LAVA */,      2 /* EARTH */, 15, 0},
    {5 /* STEAM */,     1 /* WATER */,  8, 1},
    {6 /* FIRE */,      9 /* HOTAIR */, 4, 2},
    {8 /* ICE */,       1 /* WATER */, 15, 1},
    {9 /* HOTAIR */,    0 /* AIR */,    8, 1},
    {10 /* EXPLOSION */, 6 /* FIRE */,  2, 1}, // Faster beat: EXPLOSION_TICK_PERIOD.
};
