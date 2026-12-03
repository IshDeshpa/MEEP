#include "config.hpp"
#include "state/state.hpp"
#include "state/lut.hpp"
#include "tick/tick.hpp"

#ifdef MEEP_ENABLE_GL_INTEROP
#include "renderGL/renderGL.hpp"
#include "renderGL/window.hpp"
#include "renderGL/camera.hpp"
using Camera = CameraGL;
#else
#include "render/render.hpp"
#include "render/window.hpp"
#endif

#include <algorithm>
#include <atomic>
#include <charconv>
#include <chrono>
#include <cmath>
#include <exception>
#include <future>
#include <glm/geometric.hpp>
#include <iostream>
#include <limits>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string_view>
#include <thread>

TickSource world_tick{WORLD_TICK_RATE, "world"};
TickSource render_tick{RENDER_TICK_RATE, "render"};
TickSource input_tick{INPUT_TICK_RATE, "input"};

#ifdef MEEP_ENABLE_GL_INTEROP
std::atomic<int> world_tick_speed{
    static_cast<int>(
        std::clamp(WORLD_TICK_RATE, 0.0f, 100.0f)
    )
};
#endif

std::unique_ptr<WorldState> world;
std::unique_ptr<LUT> lut;

// Held through completion of GPU access.
std::mutex world_mutex;

#ifdef MEEP_ENABLE_GL_INTEROP

static int selected_material = 1;

static void placementCuda(cudaError_t error) {
  if (error != cudaSuccess)
    throw std::runtime_error(cudaGetErrorString(error));
}

static bool placementGas(Element element) {
  return element == Element::AIR ||
         element == Element::STEAM ||
         element == Element::HOTAIR;
}

static bool placementInside(const Coord& c) {
  return c.x >= 0 && c.y >= 0 && c.z >= 0 &&
         static_cast<size_t>(c.x) < world->n &&
         static_cast<size_t>(c.y) < world->m &&
         static_cast<size_t>(c.z) < world->k;
}

static Cell* placementAddress(
    const Coord& c,
    unsigned phase
) {
#ifdef MEEP_FEATURE_TILEMAJOR
  uint32_t index;

  if (!world->device_view.tileMajorIndex(
          phase,
          c.x + 1,
          c.y + 1,
          c.z + 1,
          index
      )) {
    return nullptr;
  }

  return world->d_tiles[phase] + index;
#else
  (void)phase;
  return world->d_world + world->index(c);
#endif
}

static Cell placementRead(const Coord& c) {
  unsigned phase = 0;

#ifdef MEEP_FEATURE_TILEMAJOR
  phase = world->device_view.live_phase;
#endif

  Cell* address = placementAddress(c, phase);

#ifdef MEEP_FEATURE_TILEMAJOR
  if (!address)
    address = placementAddress(c, phase ^ 1u);
#endif

  if (!address)
    return Cell{Element::BLOCK, 0};

  Cell cell;

  placementCuda(cudaMemcpy(
      &cell,
      address,
      sizeof(cell),
      cudaMemcpyDeviceToHost
  ));

  return cell;
}

static void placementWrite(
    const Coord& c,
    Element material
) {
  const Cell cell{material, 0};

#ifdef MEEP_FEATURE_TILEMAJOR
  for (unsigned phase = 0; phase < 2; ++phase) {
    if (Cell* address = placementAddress(c, phase)) {
      placementCuda(cudaMemcpy(
          address,
          &cell,
          sizeof(cell),
          cudaMemcpyHostToDevice
      ));
    }
  }
#else
  placementCuda(cudaMemcpy(
      placementAddress(c, 0),
      &cell,
      sizeof(cell),
      cudaMemcpyHostToDevice
  ));
#endif

  (*world)(c) = cell;

#ifdef MEEP_FEATURE_DIRTY
  const size_t bytes0 =
      ((size_t(world->device_view.tileCount(0)) + 31) / 32)
      * sizeof(uint32_t);

  const size_t bytes1 =
      ((size_t(world->device_view.tileCount(1)) + 31) / 32)
      * sizeof(uint32_t);

  placementCuda(cudaMemset(
      world->d_active, 0xff, bytes0
  ));

  placementCuda(cudaMemset(
      world->d_phase0_dirty_next, 0xff, bytes0
  ));

  placementCuda(cudaMemset(
      world->d_phase1_dirty_next, 0xff, bytes1
  ));
#endif

  placementCuda(cudaDeviceSynchronize());
}

static const char* placeSelected(Camera& camera) {
  const auto [origin, direction] = camera.getPose();

  const double length = glm::length(direction);

  if (!std::isfinite(length) || length < 1e-12)
    return "Invalid camera direction";

  const glm::dvec3 ray = direction / length;

  for (int axis = 0; axis < 3; ++axis) {
    if (
        !std::isfinite(origin[axis]) ||
        std::abs(origin[axis]) > 1000000000.0
    ) {
      return "Invalid camera position";
    }
  }

  Coord cell(glm::floor(origin));
  Coord step(0);

  glm::dvec3 next(
      std::numeric_limits<double>::infinity()
  );

  glm::dvec3 delta(
      std::numeric_limits<double>::infinity()
  );

  for (int axis = 0; axis < 3; ++axis) {
    if (ray[axis] == 0)
      continue;

    step[axis] = ray[axis] > 0 ? 1 : -1;

    const double boundary =
        cell[axis] + (step[axis] > 0 ? 1.0 : 0.0);

    next[axis] =
        (boundary - origin[axis]) / ray[axis];

    delta[axis] = std::abs(1.0 / ray[axis]);
  }

  std::lock_guard lock(world_mutex);
  world->waitForTick();

  if (!placementInside(cell))
    return "Move inside the world to place (WASD / Ctrl)";

  if (!placementGas(placementRead(cell).elem))
    return "Camera is inside a non-gas cell; move into air";

  Coord target(0);
  bool have_target = false;

  for (int crossing = 0; crossing < 16; ++crossing) {
    int axis = next.x <= next.y ? 0 : 1;

    if (next.z < next[axis])
      axis = 2;

    if (next[axis] > 2.0)
      break;

    cell[axis] += step[axis];
    next[axis] += delta[axis];

    if (!placementInside(cell))
      break;

    if (!placementGas(placementRead(cell).elem))
      break;

    target = cell;
    have_target = true;
  }

  if (!have_target)
    return "Blocked: no free cell within 2 blocks";

  placementWrite(
      target,
      static_cast<Element>(selected_material)
  );

  return "Placed! Scroll to select another material";
}

#endif

void inputUpdate(
    GameWindow& window,
    Camera& camera,
    double mouse_sensitivity
) {
  std::bitset<256> keys = window.pressedKeys();

  const auto [dx, dy] = window.consumeMouseMove();
  const auto [left, right] = window.consumeMouseClicks();

  (void)right;

  camera.rotateLookDir(dx, dy, mouse_sensitivity);

  if (window.isPressed('w', keys))
    camera.moveForward(PLAYER_SPEED);

  if (window.isPressed('a', keys))
    camera.moveRight(PLAYER_SPEED);

  if (window.isPressed('s', keys))
    camera.moveForward(-PLAYER_SPEED);

  if (window.isPressed('d', keys))
    camera.moveRight(-PLAYER_SPEED);

  const bool ctrl_down =
      keys.test(18) || keys.test(19);

  if (
      ctrl_down ||
      window.isPressed(' ', keys, true)
  ) {
    camera.moveUp(-PLAYER_SPEED);
  } else if (window.isPressed(' ', keys)) {
    camera.moveUp(PLAYER_SPEED);
  }

#ifdef MEEP_ENABLE_GL_INTEROP
  const int scroll = window.consumeScroll();

  if (scroll != 0) {
    selected_material =
        ((selected_material - 1 + scroll) % 15 + 15)
        % 15 + 1;

    window.setSelectedMaterial(selected_material);

    window.setPlacementStatus(
        "Left click: place within 2 blocks"
    );
  }

  if (left) {
    try {
      window.setPlacementStatus(
          placeSelected(camera)
      );
    } catch (const std::exception& error) {
      window.setPlacementStatus(
          "Placement failed: see console for GPU error"
      );

      std::cerr
          << "Placement failed: "
          << error.what()
          << '\n';
    }
  }
#else
  (void)left;
#endif
}

void inputTick(
    std::stop_token stop_token,
    GameWindow& window,
    Camera& camera,
    double mouse_sensitivity
) {
  while (!stop_token.stop_requested()) {
    const time_point start = Clock::now();

    if (INPUT_TICK_RATE <= 0.0F) {
      std::this_thread::sleep_for(
          std::chrono::milliseconds(100)
      );
      continue;
    }

    inputUpdate(window, camera, mouse_sensitivity);
    input_tick.incAndWait(start);
  }
}

void worldTick(std::stop_token stop_token) {
  while (!stop_token.stop_requested()) {
#ifdef MEEP_ENABLE_GL_INTEROP
    const TickRate rate =
        static_cast<TickRate>(world_tick_speed.load());
#else
    const TickRate rate = WORLD_TICK_RATE;
#endif

    if (rate <= 0.0F) {
      std::this_thread::sleep_for(
          std::chrono::milliseconds(100)
      );
      continue;
    }

    world_tick.setRate(rate);
    const time_point start = Clock::now();

    {
      std::lock_guard lock(world_mutex);

#ifdef MEEP_FEATURE_DIRTY
      if ((world_tick.counter & 1) == 0)
        world->updateActiveTiles(world_tick.counter);
#endif

      world->updateWorld(world_tick.counter, *lut);
      world->waitForTick();

#ifdef MEEP_FEATURE_TILEMAJOR
      world->swapBuffers();
#endif
    }

    world_tick.incAndWait(start);
  }
}

int main(int argc, char* argv[]) {
  size_t n = 100;
  size_t m = 100;
  size_t k = 100;

  const char* world_path = nullptr;
  const char* lut_path = DEFAULT_LUT_PATH;

  double mouse_sensitivity = MOUSE_SENSITIVITY;

  bool dimensions_given = false;
  bool raw_mouse_motion = true;
  bool center_mouse = false;

  for (int i = 1; i < argc; ++i) {
    const std::string_view option = argv[i];

    if (option == "--help" || option == "-h") {
      std::cout
          << "Usage: " << argv[0]
          << " [--lut FILE]"
          << " [--mouse-sensitivity VALUE]"
          << " [--no-raw-mouse|--center-mouse|--raw-mouse]"
          << " ([-n N] [-m M] [-k K] | --world FILE)\n"
          << "Default world: blank AIR interior, 100x100x100.\n"
          << "Dimensions apply to constructed worlds; "
          << "--world uses the file dimensions.\n"
          << "Default LUT: " << DEFAULT_LUT_PATH << '\n'
          << "Mouse sensitivity: radians per input unit "
          << "(default " << MOUSE_SENSITIVITY << ").\n"
          << "Aliases: -x for -n, -y for -m, -z for -k.\n"
          << "Storage adds one BLOCK cell on each side.\n"
          << "Scroll selects material; left click places.\n"
          << "Ctrl or Shift+Space descends; Space ascends.\n";

      return 0;
    }

    if (
        option == "--no-raw-mouse" ||
        option == "--raw-mouse" ||
        option == "--center-mouse"
    ) {
      raw_mouse_motion = option == "--raw-mouse";
      center_mouse = option == "--center-mouse";
      continue;
    }

    if (option == "--mouse-sensitivity") {
      if (++i == argc) {
        std::cerr
            << "Missing value for " << option << '\n';
        return 1;
      }

      const std::string_view value = argv[i];

      const auto result = std::from_chars(
          value.data(),
          value.data() + value.size(),
          mouse_sensitivity
      );

      if (
          result.ec != std::errc{} ||
          result.ptr != value.data() + value.size() ||
          !std::isfinite(mouse_sensitivity) ||
          mouse_sensitivity < 0.0
      ) {
        std::cerr
            << "Invalid mouse sensitivity: " << value
            << " (expected a finite nonnegative number)\n";

        return 1;
      }

      continue;
    }

    if (option == "--world" || option == "--lut") {
      if (++i == argc) {
        std::cerr
            << "Missing value for " << option << '\n';
        return 1;
      }

      if (option == "--world")
        world_path = argv[i];
      else
        lut_path = argv[i];

      continue;
    }

    size_t* dimension = nullptr;

    if (option == "-n" || option == "-x")
      dimension = &n;
    else if (option == "-m" || option == "-y")
      dimension = &m;
    else if (option == "-k" || option == "-z")
      dimension = &k;
    else {
      std::cerr
          << "Unknown option: " << option << '\n';
      return 1;
    }

    if (++i == argc) {
      std::cerr
          << "Missing value for " << option << '\n';
      return 1;
    }

    const std::string_view value = argv[i];
    size_t parsed = 0;

    const auto result = std::from_chars(
        value.data(),
        value.data() + value.size(),
        parsed
    );

    if (
        result.ec != std::errc{} ||
        result.ptr != value.data() + value.size() ||
        parsed == 0
    ) {
      std::cerr
          << "Invalid dimension for " << option
          << ": " << value
          << " (expected a positive integer)\n";

      return 1;
    }

    *dimension = parsed;
    dimensions_given = true;
  }

  if (world_path && dimensions_given) {
    std::cerr
        << "Use either --world FILE or dimension options; "
        << "file worlds contain their own dimensions.\n";

    return 1;
  }

  try {
    std::cout
        << "Loading LUT: " << lut_path << std::endl;

    lut = std::make_unique<LUT>(lut_path);

    if (world_path) {
      std::cout
          << "Loading world: " << world_path << std::endl;

      world = std::make_unique<WorldState>(world_path);
    } else {
      world = std::make_unique<WorldState>(n, m, k);
      std::cout << "Constructed blank AIR world";
    }

    std::cout
        << " (" << world->n
        << 'x' << world->m
        << 'x' << world->k
        << ", plus BLOCK shell)"
        << std::endl;

    GameWindow& window = GameWindow::instance();

#ifdef MEEP_ENABLE_GL_INTEROP
    window.setMouseMode(raw_mouse_motion, center_mouse);

    window.initSlider(
        world_tick_speed,
        0,
        100,
        "Ticks per second"
    );

    window.initSlider(
        RENDER_DISTANCE,
        1u,
        500u,
        "Render distance"
    );
#else
    Renderer& renderer = Renderer::instance();
#endif

    Camera& camera = Camera::instance();

    const glm::dvec3 center(
        (world->n - 1) * 0.5,
        (world->m - 1) * 0.5,
        (world->k - 1) * 0.5
    );

    const double offset = std::clamp(
        0.75 * static_cast<double>(
            std::max(world->n, world->k)
        ),
        10.0,
        0.75 * RENDER_DISTANCE
    );

    const double height = std::max(
        offset,
        0.5 * static_cast<double>(world->m) + 5.0
    );

    const glm::dvec3 position =
        center + glm::dvec3(0.0, height, -offset);

    camera.setPose(position, center - position);

#ifdef MEEP_ENABLE_GL_INTEROP
    // Start inside gas so placement is within reach.
    {
      std::lock_guard lock(world_mutex);

      const int cx = static_cast<int>(world->n / 2);
      const int cz = static_cast<int>(world->k / 2);

      bool found = false;

      for (
          int y = static_cast<int>(world->m) - 1;
          y >= 0 && !found;
          --y
      ) {
        for (int dx = -1; dx <= 1 && !found; ++dx) {
          for (int dz = -1; dz <= 1 && !found; ++dz) {
            const Coord c(cx + dx, y, cz + dz);

            if (
                placementInside(c) &&
                placementGas(placementRead(c).elem)
            ) {
              camera.setPose(
                  glm::dvec3(c) + glm::dvec3(0.5),
                  glm::dvec3(0, -0.25, 1)
              );

              found = true;
            }
          }
        }
      }
    }
#endif

    std::jthread t1{worldTick};

#ifdef MEEP_ENABLE_GL_INTEROP
    std::promise<void> render_ready;
    auto render_startup = render_ready.get_future();

    std::jthread t2{
        [&](std::stop_token stop_token) {
          bool context_initialized = false;
          bool ready = false;

          try {
            window.initGL();
            context_initialized = true;

            RendererGL& renderer =
                RendererGL::instance();

            render_ready.set_value();
            ready = true;

            renderTick(
                stop_token,
                window,
                renderer,
                *world,
                world_mutex,
                render_tick
            );
          } catch (...) {
            if (!ready) {
              render_ready.set_exception(
                  std::current_exception()
              );
            } else {
              try {
                throw;
              } catch (const std::exception& error) {
                std::cerr
                    << "Render thread failed: "
                    << error.what()
                    << '\n';
              }
            }
          }

          if (context_initialized) {
            RendererGL::shutdown();
            window.shutdownGL();
          }
        }
    };

    render_startup.get();
#else
    std::jthread t2{
        [&](std::stop_token stop_token) {
          renderTick(
              stop_token,
              window,
              renderer,
              camera,
              *world,
              world_mutex,
              render_tick
          );
        }
    };
#endif

    std::jthread t3{
        [&](std::stop_token stop_token) {
          inputTick(
              stop_token,
              window,
              camera,
              mouse_sensitivity
          );
        }
    };

#ifdef MEEP_DEBUG
    std::jthread t4{
        [&](std::stop_token stop_token) {
          while (!stop_token.stop_requested()) {
            printf(
                "%s %.2f TPS\n",
                world_tick.name.c_str(),
                world_tick.averageTPS(10)
            );

            printf(
                "%s %.2f TPS\n",
                render_tick.name.c_str(),
                render_tick.averageTPS(10)
            );

            printf(
                "%s %.2f TPS\n",
                input_tick.name.c_str(),
                input_tick.averageTPS(10)
            );

            printf(
                "Max FPS achievable = %.2f\n",
                render_tick.maxTPS(10)
            );

            fflush(stdout);

            std::this_thread::sleep_for(
                std::chrono::seconds(1)
            );
          }
        }
    };
#endif

    window.join();

    t1.request_stop();
    t2.request_stop();
    t3.request_stop();

#ifdef MEEP_DEBUG
    t4.request_stop();
#endif

    t1.join();
    t2.join();
    t3.join();

#ifdef MEEP_DEBUG
    t4.join();
#endif

  } catch (const std::exception& error) {
    std::cerr
        << "Could not create world: "
        << error.what()
        << '\n';

    return 1;
  }

  return 0;
}