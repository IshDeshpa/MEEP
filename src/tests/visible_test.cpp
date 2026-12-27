// Checks the renderer's cell lists against a CPU search of every cell, and the order of
// the transparent ones.
// Usage: visible_test LUT_FILE

#include "state/visual.hpp"
#include "webgpu/renderer.hpp"

#include <algorithm>
#include <cmath>
#include <iostream>
#include <random>
#include <stdexcept>
#include <string>
#include <tuple>

static void require(bool ok, const std::string& what) {
  if (!ok) throw std::runtime_error(what);
}

static bool less(glm::uvec2 a, glm::uvec2 b) { return std::tie(a.x, a.y) < std::tie(b.x, b.y); }

static Renderer::Cells expectedCells(const World& world, glm::dvec3 player, double distance) {
  static constexpr glm::ivec3 DIRECTIONS[] = {{1, 0, 0}, {-1, 0, 0}, {0, 1, 0},
                                              {0, -1, 0}, {0, 0, 1}, {0, 0, -1}};
  const glm::ivec3 size(world.size());
  const std::vector<std::uint8_t> cells = world.download();
  const auto at = [&](glm::ivec3 c) {
    return cells[(std::size_t(c.x + 1) * (size.y + 2) + (c.y + 1)) * (size.z + 2) + (c.z + 1)] & 15u;
  };
  const auto isVisible = [&](glm::ivec3 c) {
    return c.x >= 0 && c.y >= 0 && c.z >= 0 && c.x < size.x && c.y < size.y && c.z < size.z;
  };

  Renderer::Cells expected;
  for (int x = 0; x < size.x; ++x)
    for (int y = 0; y < size.y; ++y)
      for (int z = 0; z < size.z; ++z) {
        const unsigned element = at({x, y, z});
        if (element == 0 || std::abs(x - player.x) > distance || std::abs(z - player.z) > distance)
          continue;
        unsigned faces = 0;
        for (int d = 0; d < 6; ++d) {
          const glm::ivec3 next = glm::ivec3(x, y, z) + DIRECTIONS[d];
          bool exposed = next.y >= 0; // The floor hides bottom faces.
          if (isVisible(next)) exposed = at(next) != element && ELEMENT_COLORS[at(next)].a < 255;
          faces |= unsigned{exposed} << d;
        }
        if (faces == 0) continue;
        auto& list = ELEMENT_COLORS[element].a == 255 ? expected.opaque : expected.transparent;
        list.push_back({x | y << 12 | element << 24, z | faces << 12});
      }
  std::sort(expected.opaque.begin(), expected.opaque.end(), less);
  std::sort(expected.transparent.begin(), expected.transparent.end(), less);
  return expected;
}

static int steps(glm::uvec2 cell, glm::ivec3 camera) {
  const glm::ivec3 d = glm::ivec3(cell.x & 4095, cell.x >> 12 & 4095, cell.y & 4095) - camera;
  return std::abs(d.x) + std::abs(d.y) + std::abs(d.z);
}

static void testWorld(Gpu& gpu, WGPUTextureView target, const std::string& lut, glm::uvec3 size,
                      unsigned air_percent, std::mt19937& random) {
  WorldData data = WorldData::blank(size);
  for (std::uint8_t& cell : data.cells)
    if (random() % 100 >= air_percent) cell = static_cast<std::uint8_t>(random() % ELEMENT_COUNT);
  World world(gpu, data, lut);
  Renderer renderer(gpu, world, WGPUTextureFormat_RGBA8Unorm);

  Camera camera;
  const glm::dvec3 position(size.x * 0.5 + 0.25, size.y * 0.75, size.z * 0.25);
  camera.setPose(position, glm::dvec3(0.0, 0.0, 1.0));
  const glm::ivec3 camera_cell(glm::floor(position + 0.5));

  // Either tile phase can hold the newest world; two ticks reach the other one.
  for (int visit = 0; visit < 3; ++visit) {
    for (const unsigned distance : {1u, 3u, 500u}) {
      const std::string where = " (size " + std::to_string(size.x) + "x" + std::to_string(size.y) +
                                "x" + std::to_string(size.z) + ", air " + std::to_string(air_percent) +
                                "%, visit " + std::to_string(visit) + ", distance " +
                                std::to_string(distance) + ")";
      // Twice more than needed: the first frames may have found too little room.
      for (int i = 0; i < 4 || !renderer.complete(); ++i) {
        require(i < 20, "the lists never got big enough" + where);
        WGPUCommandEncoder encoder = gpu.createEncoder();
        renderer.render(encoder, target, 16, 16, camera, distance);
        gpu.submit(encoder);
        gpu.wait();
        renderer.finishFrame();
      }

      Renderer::Cells found = renderer.readCells();
      const Renderer::Cells expected = expectedCells(world, position, distance);
      require(std::is_sorted(found.transparent.begin(), found.transparent.end(),
                             [&](glm::uvec2 a, glm::uvec2 b) {
                               return steps(a, camera_cell) > steps(b, camera_cell);
                             }),
              "transparent cells are not back to front" + where);
      std::sort(found.opaque.begin(), found.opaque.end(), less);
      std::sort(found.transparent.begin(), found.transparent.end(), less);
      require(found.opaque == expected.opaque, "wrong opaque cells" + where);
      require(found.transparent == expected.transparent, "wrong transparent cells" + where);
    }
    WGPUCommandEncoder encoder = gpu.createEncoder();
    world.update(encoder, 2);
    gpu.submit(encoder);
  }
}

int main(int argc, char* argv[]) {
  try {
    require(argc == 2, "Usage: visible_test LUT_FILE");
    Gpu gpu;
    WGPUTextureDescriptor descriptor = WGPU_TEXTURE_DESCRIPTOR_INIT;
    descriptor.usage = WGPUTextureUsage_RenderAttachment;
    descriptor.dimension = WGPUTextureDimension_2D;
    descriptor.size = {16, 16, 1};
    descriptor.format = WGPUTextureFormat_RGBA8Unorm;
    WGPUTexture texture = wgpuDeviceCreateTexture(gpu.device, &descriptor);
    WGPUTextureView target = wgpuTextureCreateView(texture, nullptr);

    std::mt19937 random(0xDEADBEEF);
    // The last one has more cells than the lists start with.
    for (const glm::uvec3 size : {glm::uvec3(1), glm::uvec3(8), glm::uvec3(7, 9, 5),
                                  glm::uvec3(33, 20, 47), glm::uvec3(80, 60, 70)})
      for (const unsigned air_percent : {0u, 50u, 97u, 100u})
        testWorld(gpu, target, argv[1], size, air_percent, random);

    wgpuTextureViewRelease(target);
    wgpuTextureRelease(texture);
    std::cout << "PASS: visible cells match the CPU search.\n";
  } catch (const std::exception& error) {
    std::cerr << "FAIL: " << error.what() << '\n';
    return 1;
  }
}
