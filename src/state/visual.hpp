#pragma once

#include "state/element.hpp"

#include <cstdint>

struct Color {
  std::uint8_t r, g, b, a;
};

// By element.
inline constexpr Color ELEMENT_COLORS[ELEMENT_COUNT] = {
    {  0,   0,   0,   0}, // AIR
    { 30, 140, 255,  76}, // WATER
    {110,  70,  50, 255}, // EARTH
    {255,  69,   0, 255}, // LAVA
    { 35, 175,  60, 255}, // NATURE
    {220, 230, 240,  45}, // STEAM
    {255, 105,  15, 150}, // FIRE
    {175, 255,   0, 150}, // ACID
    {110, 240, 255, 128}, // ICE
    {255, 205, 150,  20}, // HOTAIR
    {255, 202,  21, 240}, // EXPLOSION
    {220, 200, 150, 255}, // SAND
    {65, 65, 75, 255}, // BOMB
    {100, 100, 110, 255}, // BLOCK
    {210, 210, 200, 255}, // EMITTER
    { 110, 25, 160, 255}, // VOID
};

// Floor drawn one layer below the visible world, out to render distance.
inline constexpr Color PADDING_FLOOR_COLOR{100, 100, 100, 255};
