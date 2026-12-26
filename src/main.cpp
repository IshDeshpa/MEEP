#include "config.hpp"
#include "state/state.hpp"
#include "state/lut.hpp"
#include "tick/tick.hpp"
#ifdef MEEP_ENABLE_GL_INTEROP
#include "renderGL/renderGL.hpp"
#include "renderGL/window.hpp"
#include "renderGL/camera.hpp"
#include "state/placement.hpp"
using Camera = CameraGL;
#else
#include "render/render.hpp"
#include "render/window.hpp"
#endif

#include <algorithm>
#include <charconv>
#include <cmath>
#include <exception>
#include <functional>
#include <future>
#include <glm/geometric.hpp>
#include <iostream>
#include <memory>
#include <mutex>
#include <string_view>
#include <chrono>
#include <thread>

TickSource world_tick{WORLD_TICK_RATE, "world"};
TickSource render_tick{RENDER_TICK_RATE, "render"};
TickSource input_tick{INPUT_TICK_RATE, "input"};
#ifdef MEEP_ENABLE_GL_INTEROP
std::atomic<int> world_tick_speed{static_cast<int>(std::clamp(WORLD_TICK_RATE, 0.0f, static_cast<float>(MAX_WORLD_TICK_RATE)))};
#endif

std::unique_ptr<WorldState> world;
std::unique_ptr<LUT> lut;

// Protect world buffers and device_view through completion of GPU access.
std::mutex world_mutex;

#ifdef MEEP_ENABLE_GL_INTEROP
// Scroll picks a material, Shift+scroll a radius, and left click places the sphere.
static void placementUpdate(GameWindow& window, Camera& camera, bool place) {
  static int material = 1; // Input thread only. Elements 1-15; AIR is not placeable.

  static int radius = 1;

  const auto [scroll, shift_scroll] = window.consumeScroll();
  if (scroll != 0) {
    material = ((material - 1 + scroll) % 15 + 15) % 15 + 1;
    window.setSelectedMaterial(material);
  }
  if (shift_scroll != 0) {
    radius = std::clamp(radius + shift_scroll, 1, MAX_PLACEMENT_RADIUS);
    window.setPlacementRadius(radius);
  }
  if (scroll != 0 || shift_scroll != 0) window.setPlacementStatus("Left click: place");

  if (!place) return;

  try {
    const auto [origin, direction] = camera.getPose();
    std::lock_guard lock(world_mutex);
    world->waitForTick();
    window.setPlacementStatus(
        placeSphere(*world, origin, direction, radius, static_cast<Element>(material)));
  } catch (const std::exception& error) {
    window.setPlacementStatus("Placement failed: see console");
    std::cerr << "Placement failed: " << error.what() << '\n';
  }
}
#endif

// Turns and moves the camera by the input since the last call. The distance depends
// on the elapsed time, so speed is the same at any call rate.
static void moveCamera(GameWindow& window, Camera& camera, double mouse_sensitivity,
                       double seconds) {
  const std::bitset<256> keys = window.pressedKeys();
  const auto [dx, dy] = window.consumeMouseMove();
  camera.rotateLookDir(dx, dy, mouse_sensitivity);

  const double distance = PLAYER_SPEED * seconds;
  const int forward = window.isPressed('w', keys) - window.isPressed('s', keys);
  const int left = window.isPressed('a', keys) - window.isPressed('d', keys);
  // Diagonals cover the same distance as straight lines.
  const double step = forward && left ? distance / std::sqrt(2.0) : distance;
  camera.moveForward(forward * step);
  camera.moveRight(left * step); // Positive is left.

  const bool ctrl_down = keys.test(18) || keys.test(19);

  if (ctrl_down || window.isPressed(' ', keys, true)) {
    // Ctrl or Shift+Space goes down.
    camera.moveUp(-distance);
  } else if (window.isPressed(' ', keys)) {
    camera.moveUp(distance);
  }
}

void inputTick(std::stop_token stop_token, const std::function<void()>& update) {
  while (!stop_token.stop_requested()) {
    const time_point start = Clock::now();

    if (INPUT_TICK_RATE <= 0.0F) {
      std::this_thread::sleep_for(std::chrono::milliseconds(100));
      continue;
    }

    update();
    input_tick.incAndWait(start);
  }
}

void worldTick(std::stop_token stop_token) {
  while (!stop_token.stop_requested()) {
#ifdef MEEP_ENABLE_GL_INTEROP
    const TickRate rate = static_cast<TickRate>(world_tick_speed.load());
#else
    const TickRate rate = WORLD_TICK_RATE;
#endif
    if (rate <= 0.0F) {
      std::this_thread::sleep_for(std::chrono::milliseconds(100));
      continue;
    }
    world_tick.setRate(rate);
    time_point start = Clock::now();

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

int main(int argc, char* argv[]){
  size_t n = 100, m = 100, k = 100;
  const char* world_path = nullptr;
  const char* lut_path = DEFAULT_LUT_PATH;
  double mouse_sensitivity = MOUSE_SENSITIVITY;
  bool dimensions_given = false;
  bool raw_mouse_motion = true;
  bool center_mouse = false;

  for (int i = 1; i < argc; ++i) {
    std::string_view option = argv[i];
    if (option == "--help" || option == "-h") {
      std::cout << "Usage: " << argv[0]
                << " [--lut FILE] [--mouse-sensitivity VALUE] [--no-raw-mouse|--center-mouse|--raw-mouse] ([-n N] [-m M] [-k K] | --world FILE)\n"
                << "Default world: blank AIR interior, 100x100x100.\n"
                << "Dimensions apply to constructed worlds; --world uses the file dimensions.\n"
                << "Default LUT: " << DEFAULT_LUT_PATH << '\n'
                << "Mouse input: GLFW; --no-raw-mouse uses bounded motion, --center-mouse recenters it.\n"
                << "Mouse sensitivity: radians per input unit (default " << MOUSE_SENSITIVITY
                << "; --mouse-sensitivity overrides this; 0 disables mouse look).\n"
                << "Scroll selects a material, Shift+scroll its radius; left click places a sphere.\n"
                << "Aliases: -x for -n, -y for -m, -z for -k.\n"
                << "Storage adds one BLOCK cell on each side (+2 per dimension).\n";
      return 0;
    }

    if (option == "--no-raw-mouse" || option == "--raw-mouse" || option == "--center-mouse") {
      raw_mouse_motion = option == "--raw-mouse";
      center_mouse = option == "--center-mouse";
      continue;
    }

    if (option == "--mouse-sensitivity") {
      if (++i == argc) {
        std::cerr << "Missing value for " << option << '\n';
        return 1;
      }
      const std::string_view value = argv[i];
      const auto result = std::from_chars(value.data(), value.data() + value.size(), mouse_sensitivity);
      if (result.ec != std::errc{} || result.ptr != value.data() + value.size() ||
          !std::isfinite(mouse_sensitivity) || mouse_sensitivity < 0.0) {
        std::cerr << "Invalid mouse sensitivity: " << value
                  << " (expected a finite nonnegative number)\n";
        return 1;
      }
      continue;
    }

    if (option == "--world" || option == "--lut") {
      if (++i == argc) {
        std::cerr << "Missing value for " << option << '\n';
        return 1;
      }
      if (option == "--world") {
        world_path = argv[i];
      } else {
        lut_path = argv[i];
      }
      continue;
    }

    size_t* dimension = nullptr;
    if (option == "-n" || option == "-x") {
      dimension = &n;
    } else if (option == "-m" || option == "-y") {
      dimension = &m;
    } else if (option == "-k" || option == "-z") {
      dimension = &k;
    } else {
      std::cerr << "Unknown option: " << option << '\n';
      return 1;
    }

    if (++i == argc) {
      std::cerr << "Missing value for " << option << '\n';
      return 1;
    }
    const std::string_view value = argv[i];
    size_t parsed = 0;
    const auto result = std::from_chars(value.data(), value.data() + value.size(), parsed);
    if (result.ec != std::errc{} || result.ptr != value.data() + value.size() || parsed == 0) {
      std::cerr << "Invalid dimension for " << option << ": " << value
                << " (expected a positive integer)\n";
      return 1;
    }
    *dimension = parsed;
    dimensions_given = true;
  }

  if (world_path && dimensions_given) {
    std::cerr << "Use either --world FILE or dimension options; file worlds contain their own dimensions.\n";
    return 1;
  }

  try {
    std::cout << "Loading LUT: " << lut_path << std::endl;
    lut = std::make_unique<LUT>(lut_path);
    if (world_path) {
      std::cout << "Loading world: " << world_path << std::endl;
      world = std::make_unique<WorldState>(world_path);
    } else {
      world = std::make_unique<WorldState>(n, m, k);
      std::cout << "Constructed blank AIR world";
    }
    std::cout << " (" << world->n << 'x' << world->m << 'x' << world->k
              << ", plus BLOCK shell)" << std::endl;

    GameWindow& window = GameWindow::instance();
#ifdef MEEP_ENABLE_GL_INTEROP
    window.setMouseMode(raw_mouse_motion, center_mouse);
#endif
#ifdef MEEP_ENABLE_GL_INTEROP
    window.initStepSlider(world_tick_speed, MAX_WORLD_TICK_RATE, 10, "Ticks per second");
    window.initSlider(RENDER_DISTANCE, 1u, 500u, "Render distance");
    // Not atomic: the render thread both draws the sliders and moves the camera.
    window.initSlider(mouse_sensitivity, 0.0005, 0.02, "Mouse sensitivity", "%.4f");
#endif
#ifndef MEEP_ENABLE_GL_INTEROP
    Renderer& renderer = Renderer::instance();
#endif
    Camera& camera = Camera::instance();
    // Aim at the geometric center of the visible world, excluding its padded shell.
    const glm::dvec3 center((world->n - 1) * 0.5, (world->m - 1) * 0.5,
                            (world->k - 1) * 0.5);
    // Keep the target within the horizontal render distance, even for large worlds.
    const double offset = std::clamp(0.75 * static_cast<double>(std::max(world->n, world->k)),
                                     10.0, 0.75 * RENDER_DISTANCE);
    const double height = std::max(offset, 0.5 * static_cast<double>(world->m) + 5.0);
    const glm::dvec3 position = center + glm::dvec3(0.0, height, -offset);
    camera.setPose(position, center - position);
#ifdef MEEP_ENABLE_GL_INTEROP
    // Start inside the world, within reach of open cells; keep the overhead
    // view if the middle of the world is solid.
    if (const auto start = findOpenCell(*world))
      camera.setPose(glm::dvec3(*start), glm::dvec3(0.0, -0.25, 1.0));
#endif

    // start world running function
    //    needs to take tick rate, which can be changed by user during runtime, into account. 
    //    needs to maybe sync with rendering? 
    //    needs to be able to take in input from user modifying world (maybe not because state mem is unifed, maybe some flag to keep sync?)
    // function to contain world ticking loop, which calls the individual tick cuda kernel, which is global,
    //    which calls all the tile update functions for all tiles computed in that tick, which is host/device? 
    //    which cells are in which tile depends on phase, which is tick_counter & b'0010 (phase changes every 2 ticks)
    //    which 2 of 4 faces are computed depends on tick_counter & b'0001 (x faces then z faces then repeat)

    auto move_camera = [&, last = Clock::now()]() mutable {
      const auto now = Clock::now();
      const double seconds = std::chrono::duration<double>(now - last).count();
      last = now;
      // The cap keeps a long stall from turning into a big jump.
      moveCamera(window, camera, mouse_sensitivity, std::min(seconds, 0.1));
    };

    std::jthread t1{worldTick};
#ifdef MEEP_ENABLE_GL_INTEROP
    std::promise<void> render_ready;
    auto render_startup = render_ready.get_future();
    std::jthread t2{[&](std::stop_token stop_token) {
      bool context_initialized = false;
      bool ready = false;
      try {
        window.initGL();
        context_initialized = true;
        RendererGL &renderer = RendererGL::instance();
        render_ready.set_value();
        ready = true;
        renderTick(stop_token, window, renderer, *world, world_mutex, render_tick,
                   move_camera);
      } catch (...) {
        if (!ready) render_ready.set_exception(std::current_exception());
        else {
          try { throw; }
          catch (const std::exception &error) {
            std::cerr << "Render thread failed: " << error.what() << '\n';
          }
        }
      }
      if (context_initialized) {
        RendererGL::shutdown();
        window.shutdownGL();
      }
    }};
    render_startup.get();
#else
    std::jthread t2{[&](std::stop_token stop_token) {
      renderTick(stop_token, window, renderer, camera, *world, world_mutex, render_tick);
    }};
#endif
    std::jthread t3{[&](std::stop_token stop_token) {
#ifdef MEEP_ENABLE_GL_INTEROP
      // The render thread moves the camera, once per frame.
      inputTick(stop_token, [&] {
        placementUpdate(window, camera, window.consumeMouseClicks().first);
      });
#else
      inputTick(stop_token, move_camera);
#endif
    }};

    // diagnostic thread; put whatever prints in here
#ifdef MEEP_DEBUG
    std::jthread t4{[&](std::stop_token stop_token){
      while(!stop_token.stop_requested()){
        printf("%s %.2f TPS\n", world_tick.name.c_str(), world_tick.averageTPS(10));
        printf("%s %.2f FPS\n", render_tick.name.c_str(), render_tick.averageTPS(10));
        printf("%s %.2f TPS\n", input_tick.name.c_str(), input_tick.averageTPS(10));
        printf("Max FPS achievable = %.2f\n", render_tick.maxTPS(10));
        fflush(stdout);
        std::this_thread::sleep_for(std::chrono::seconds(1));
      }
    }};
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
    std::cerr << "Could not create world: " << error.what() << '\n';
    return 1;
  }
}
