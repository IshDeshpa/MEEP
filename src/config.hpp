#pragma once
#include <glm/ext/vector_float3.hpp>
#include <glm/ext/vector_double3.hpp>

constexpr int THREADS_PER_BLOCK = 256;
constexpr bool FACE_TRANSITION = true;
constexpr bool CUBE_TRANSITION = false;

constexpr float CAMERA_Z_NEAR = 0.1F;
constexpr float CAMERA_Z_FAR = 1000.0F;
constexpr float CAMERA_FOV_DEG = 60.0F;
constexpr glm::dvec3 ELEM_SPHERES_CAMERA_TARGET{40.0, 10.0, 40.0};
constexpr glm::dvec3 ELEM_SPHERES_CAMERA_POSITION{40.0, 155.0, -60.0};

constexpr int SCREEN_WIDTH = 1920;
constexpr int SCREEN_HEIGHT = 1080;

constexpr float WORLD_TICK_RATE = 0.0F;
constexpr float RENDER_TICK_RATE = 1000000.0F;
constexpr float INPUT_TICK_RATE = 30.0F;
constexpr float PLAYER_SPEED = 0.75F;

#if defined(MEEP_FEATURE_AGE) && MEEP_FEATURE_AGE
// Every cell ages by one on ticks where tick % AGE_TICK_PERIOD == 0.
constexpr unsigned AGE_TICK_PERIOD = 64;
static_assert(AGE_TICK_PERIOD > 0);
#endif

constexpr float LIGHT_SOURCE_AMBIENT = 0.3F;
constexpr float LIGHT_SOURCE_INTENSITY = 0.7F;
constexpr glm::vec3 LIGHT_SOURCE_POS = glm::vec3(-4.0f, 10.0f, 4.0f);

constexpr unsigned RENDER_DISTANCE = 100;

// 0: X11 relative input; 1: WSL absolute-pointer workaround; 2: Xpra.
#ifndef MEEP_MOUSE_MODE
#define MEEP_MOUSE_MODE 0
#endif

#if MEEP_MOUSE_MODE < 0 || MEEP_MOUSE_MODE > 2
#error "MEEP_MOUSE_MODE must be 0 (X11), 1 (WSL), or 2 (Xpra)"
#endif

#if MEEP_MOUSE_MODE == 0 || MEEP_MOUSE_MODE == 2
constexpr double MOUSE_SENSITIVITY = 0.002;
#endif

#if MEEP_MOUSE_MODE == 1
constexpr double MOUSE_SENSITIVITY = 0.06;
#endif

