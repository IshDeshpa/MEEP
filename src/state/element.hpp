#pragma once

#include <cstddef>
#include <cstdint>

enum class Element : std::uint8_t {
  AIR = 0, WATER = 1, EARTH = 2, LAVA = 3,
  NATURE = 4, STEAM = 5, FIRE = 6, ACID = 7,
  ICE = 8, HOTAIR = 9, EXPLOSION = 10, SAND = 11,
  BOMB = 12, BLOCK = 13, EMITTER = 14, VOID = 15
};
inline constexpr std::size_t ELEMENT_COUNT = 16;

inline constexpr const char* ELEMENT_NAMES[ELEMENT_COUNT] = {
  "AIR", "WATER", "EARTH", "LAVA", "NATURE", "STEAM", "FIRE", "ACID",
  "ICE", "HOTAIR", "EXPLOSION", "SAND", "BOMB", "BLOCK", "EMITTER", "VOID"};
