#pragma once

#include <atomic>
#include <glm/ext/vector_float3.hpp>
#include <glm/ext/vector_double3.hpp>

constexpr int THREADS_PER_BLOCK = 256;
constexpr bool FACE_TRANSITION = true;
constexpr bool CUBE_TRANSITION = false;

constexpr float CAMERA_Z_NEAR = 0.1F;
constexpr float CAMERA_Z_FAR = 1000.0F;
constexpr float CAMERA_FOV_DEG = 60.0F;

constexpr int SCREEN_WIDTH = 1920;
constexpr int SCREEN_HEIGHT = 1080;

constexpr float WORLD_TICK_RATE = 0.0F;
constexpr int MAX_WORLD_TICK_RATE = 500; // Slider limit.
constexpr float RENDER_TICK_RATE = 1000000.0F;
constexpr float INPUT_TICK_RATE = 30.0F;
constexpr double PLAYER_SPEED = 22.0; // Blocks per second.

#if defined(MEEP_FEATURE_AGE) && MEEP_FEATURE_AGE
// Every cell ages by one on ticks where tick % AGE_TICK_PERIOD == 0.
constexpr unsigned AGE_TICK_PERIOD = 64;
static_assert(AGE_TICK_PERIOD > 0);

// PROBABILITY builds: explosions age on their own faster beat, and stop growing
// at EXPLOSION_GROWTH_AGE.
constexpr unsigned EXPLOSION_TICK_PERIOD = 8;
constexpr unsigned EXPLOSION_GROWTH_AGE = 8;
static_assert(AGE_TICK_PERIOD % EXPLOSION_TICK_PERIOD == 0);
#endif

constexpr float LIGHT_SOURCE_AMBIENT = 0.3F;
constexpr float LIGHT_SOURCE_INTENSITY = 0.65F;
constexpr glm::vec3 LIGHT_SOURCE_POS = glm::vec3(-4.0f, 25.0f, 4.0f);

// Read once per frame on the CPU, then pass to the renderer.
inline std::atomic<unsigned> RENDER_DISTANCE{500u};

// Radians per GLFW cursor movement unit.
constexpr double MOUSE_SENSITIVITY = 0.005;