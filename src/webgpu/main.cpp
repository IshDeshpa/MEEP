// The game on WebGPU. One thread: each frame reads the input, runs the ticks that are
// due, and draws.

#include "camera.hpp"
#include "gpu.hpp"
#include "menu.hpp"
#include "renderer.hpp"
#include "state/aim.hpp"
#include "window.hpp"
#include "world.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <iostream>
#include <optional>
#include <stdexcept>
#include <string>
#include <thread>

struct Options {
  std::string world_path, lut_path = MEEP_LUT_PATH;
  glm::uvec3 size{100};
  WGPUBackendType backend = WGPUBackendType_Undefined;
  bool vsync = true, dirty = false, help = false;
};

static Options parseOptions(int argc, char* argv[]) {
  Options options;
  bool size_given = false;
  for (int i = 1; i < argc; ++i) {
    const std::string option = argv[i];
    const auto value = [&]() -> std::string {
      if (++i == argc) throw std::runtime_error("Missing value for " + option);
      return argv[i];
    };
    const auto dimension = [&] {
      size_given = true;
      const std::string text = value();
      if (text.empty() || text.size() > 4 || text.find_first_not_of("0123456789") != std::string::npos)
        throw std::runtime_error("Invalid size for " + option + ": " + text);
      return static_cast<unsigned>(std::stoul(text));
    };
    if (option == "--help" || option == "-h") options.help = true;
    else if (option == "--world") options.world_path = value();
    else if (option == "--lut") options.lut_path = value();
    else if (option == "--no-vsync") options.vsync = false;
    else if (option == "--dirty") options.dirty = true;
    else if (option == "-x") options.size.x = dimension();
    else if (option == "-y") options.size.y = dimension();
    else if (option == "-z") options.size.z = dimension();
    else if (option == "--backend") {
      const std::string name = value();
      if (name == "vulkan") options.backend = WGPUBackendType_Vulkan;
      else if (name == "d3d12") options.backend = WGPUBackendType_D3D12;
      else if (name == "metal") options.backend = WGPUBackendType_Metal;
      else throw std::runtime_error("Unknown backend: " + name);
    } else throw std::runtime_error("Unknown option: " + option);
  }
  if (size_given && !options.world_path.empty())
    throw std::runtime_error("World files have their own size: use --world or -x -y -z, not both");
  return options;
}

// Highest open cell in the 3x3 columns at the middle of the world.
static std::optional<glm::ivec3> findOpenCell(const WorldData& world) {
  const glm::ivec3 size(world.size);
  for (int y = size.y - 1; y >= 0; --y)
    for (int x = std::max(size.x / 2 - 1, 0); x <= std::min(size.x / 2 + 1, size.x - 1); ++x)
      for (int z = std::max(size.z / 2 - 1, 0); z <= std::min(size.z / 2 + 1, size.z - 1); ++z) {
        const Element element = world.at({x, y, z});
        if (element == Element::AIR || element == Element::STEAM || element == Element::HOTAIR)
          return glm::ivec3(x, y, z);
      }
  return std::nullopt;
}

// Starts inside the world, or above it if the middle is solid.
static void setStartPose(Camera& camera, const WorldData& world) {
  if (const auto open = findOpenCell(world)) {
    camera.setPose(glm::dvec3(*open), glm::dvec3(0.0, -0.25, 1.0));
    return;
  }
  const glm::dvec3 size(world.size), center = (size - 1.0) * 0.5;
  const double offset = std::clamp(0.75 * std::max(size.x, size.z), 10.0, 0.75 * RENDER_DISTANCE);
  const glm::dvec3 above(0.0, std::max(offset, 0.5 * size.y + 5.0), -offset);
  camera.setPose(center + above, -above);
}

static void moveCamera(Camera& camera, const Input& input, double sensitivity, double seconds) {
  camera.turn(input.turn_x * sensitivity, input.turn_y * sensitivity);
  const double distance = PLAYER_SPEED * seconds;
  // Diagonals cover the same distance as straight lines.
  const double step = input.forward && input.left ? distance / std::sqrt(2.0) : distance;
  camera.move(input.forward * step, input.left * step, input.up * distance);
}

static void selectPlacement(Settings& settings, const Input& input) {
  if (input.scroll == 0 && input.shift_scroll == 0) return;
  // Elements 1 to 15: AIR cannot be placed.
  const int element = static_cast<int>(settings.element) - 1 + input.scroll;
  settings.element = static_cast<Element>((element % 15 + 15) % 15 + 1);
  settings.radius = std::clamp(settings.radius + input.shift_scroll, 1, MAX_PLACEMENT_RADIUS);
  settings.status = "Left click: place";
}

static void place(WGPUCommandEncoder encoder, World& world, const Camera& camera,
                  Settings& settings) {
  const auto center = aimSphere(glm::ivec3(world.size()), camera.getPosition(),
                                camera.getDirection(), settings.radius);
  if (center) world.placeSphere(encoder, *center, settings.radius, settings.element);
  settings.status = center ? "Placed" : "Move inside the world to place";
}

// How many ticks to run each frame to keep a steady rate.
class TickClock {
public:
  std::uint32_t due(int ticks_per_second, double seconds) {
    // After a stall, slow down instead of catching up.
    constexpr double MAX_CATCH_UP = 0.05;
    owed += std::min(seconds, MAX_CATCH_UP) * ticks_per_second;
    if (ticks_per_second == 0) owed = 0;
    const auto ticks = static_cast<std::uint32_t>(owed);
    owed -= ticks;
    return ticks;
  }

private:
  double owed = 0;
};
static_assert(MAX_WORLD_TICK_RATE * 0.05 < World::MAX_TICKS_PER_SUBMIT);

static void run(const Options& options) {
  const WorldData data = options.world_path.empty() ? WorldData::blank(options.size)
                                                    : WorldData::load(options.world_path);
  Window window;
  Gpu gpu(options.backend, [&](WGPUInstance instance) { return window.createSurface(instance); });
  std::cout << gpu.name << ", world " << data.size.x << 'x' << data.size.y << 'x' << data.size.z
            << std::endl;
  window.configureSurface(gpu, options.vsync);
  World world(gpu, data, options.lut_path, options.dirty);
  Renderer renderer(gpu, world, window.surfaceFormat());
  Menu menu(gpu, window);
  Camera camera;
  setStartPose(camera, data);

  Settings settings;
  TickClock tick_clock;
  using Clock = std::chrono::steady_clock;
  Clock::time_point last = Clock::now();

  while (!window.shouldClose()) {
    // Waits for the display, so it goes before reading the input.
    WGPUTexture texture = window.acquire();
    if (!texture) std::this_thread::sleep_for(std::chrono::milliseconds(10));

    const Input input = window.poll();
    const Clock::time_point now = Clock::now();
    const double seconds = std::chrono::duration<double>(now - last).count();
    last = now;
    moveCamera(camera, input, settings.mouse_sensitivity, std::min(seconds, 0.1));
    selectPlacement(settings, input);

    WGPUCommandEncoder encoder = gpu.createEncoder();
    const std::uint32_t ticks = tick_clock.due(settings.ticks_per_second, seconds);
    world.update(encoder, ticks);
    if (input.place) place(encoder, world, camera, settings);

    if (!texture) {
      gpu.submit(encoder);
      renderer.finishFrame();
      continue;
    }
    WGPUTextureView target = wgpuTextureCreateView(texture, nullptr);
    renderer.render(encoder, target, window.width(), window.height(), camera,
                    settings.render_distance);
    menu.render(encoder, target, settings);
    gpu.submit(encoder);
    window.present();
    wgpuTextureViewRelease(target);
    renderer.finishFrame();
  }
  gpu.wait();
}

int main(int argc, char* argv[]) {
  try {
    const Options options = parseOptions(argc, argv);
    if (options.help) {
      std::cout << "Usage: " << argv[0] << " [--world FILE | -x X -y Y -z Z] [--no-vsync]\n"
                << "       [--backend vulkan|d3d12|metal] [--lut FILE] [--dirty]\n"
                << "The default world is empty, 100x100x100.\n"
                << "--dirty skips tiles that cannot change: faster for mostly still worlds.\n";
      return 0;
    }
    run(options);
  } catch (const std::exception& error) {
    std::cerr << "Error: " << error.what() << '\n';
    return 1;
  }
}
