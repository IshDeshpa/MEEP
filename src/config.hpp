#pragma once

#include <glm/ext/vector_float3.hpp>

constexpr float CAMERA_Z_NEAR = 0.1F;
constexpr float CAMERA_Z_FAR = 1000.0F;
constexpr float CAMERA_FOV_DEG = 60.0F;

constexpr int SCREEN_WIDTH = 1920;
constexpr int SCREEN_HEIGHT = 1080;

constexpr int MAX_WORLD_TICK_RATE = 500; // Slider limit.
constexpr double PLAYER_SPEED = 22.0;    // Blocks per second.
constexpr unsigned RENDER_DISTANCE = 500;
constexpr double MOUSE_SENSITIVITY = 0.005; // Radians per GLFW cursor movement unit.

// Every cell that can expire ages by one on ticks where tick % AGE_TICK_PERIOD == 0.
constexpr unsigned AGE_TICK_PERIOD = 64;

// Explosions age on their own faster beat, and stop growing at EXPLOSION_GROWTH_AGE.
constexpr unsigned EXPLOSION_TICK_PERIOD = 8;
constexpr unsigned EXPLOSION_GROWTH_AGE = 8;
static_assert(AGE_TICK_PERIOD % EXPLOSION_TICK_PERIOD == 0);

constexpr float LIGHT_SOURCE_AMBIENT = 0.3F;
constexpr float LIGHT_SOURCE_INTENSITY = 0.65F;
constexpr glm::vec3 LIGHT_SOURCE_POS = glm::vec3(-4.0f, 25.0f, 4.0f);
