// Runs random worlds with and without DIRTY, placing spheres at random ticks. Both must
// stay byte-identical, and every sphere must cover exactly the right cells.
// Usage: world_test LUT_FILE

#include "webgpu/gpu.hpp"
#include "webgpu/world.hpp"

#include <iostream>
#include <random>
#include <stdexcept>
#include <string>

static void require(bool ok, const std::string& what) {
  if (!ok) throw std::runtime_error(what);
}

static WorldData randomWorld(glm::uvec3 size, unsigned air_percent, std::mt19937& random) {
  WorldData data = WorldData::blank(size);
  for (std::uint8_t& cell : data.cells)
    if (random() % 100 >= air_percent) cell = static_cast<std::uint8_t>(random() % ELEMENT_COUNT);
  return data;
}

static void placeAndCheck(Gpu& gpu, World& plain, World& dirty, std::mt19937& random) {
  const glm::ivec3 size(plain.size());
  const glm::ivec3 center(random() % size.x, random() % size.y, random() % size.z);
  const int radius = 1 + random() % 20;
  const Element element = static_cast<Element>(1 + random() % 15);

  std::vector<std::uint8_t> expected = plain.download();
  WGPUCommandEncoder encoder = gpu.createEncoder();
  plain.placeSphere(encoder, center, radius, element);
  dirty.placeSphere(encoder, center, radius, element);
  gpu.submit(encoder);

  std::size_t i = 0;
  for (int x = -1; x <= size.x; ++x)
    for (int y = -1; y <= size.y; ++y)
      for (int z = -1; z <= size.z; ++z, ++i) {
        const glm::ivec3 cell(x, y, z), d = cell - center;
        const bool visible = x >= 0 && y >= 0 && z >= 0 && x < size.x && y < size.y && z < size.z;
        // Radius 1 is a single cell: compare 4 * distance^2 to the diameter - 1, squared.
        if (visible && 4 * (d.x * d.x + d.y * d.y + d.z * d.z) <= (2 * radius - 1) * (2 * radius - 1))
          expected[i] = static_cast<std::uint8_t>(element);
      }
  require(plain.download() == expected, "wrong cells after placing a sphere");
}

static void testWorld(Gpu& gpu, const std::string& lut, glm::uvec3 size, unsigned air_percent,
                      std::mt19937& random) {
  const WorldData data = randomWorld(size, air_percent, random);
  World plain(gpu, data, lut), dirty(gpu, data, lut, true);

  for (unsigned tick = 0; tick < 1500;) {
    // Short steps first, to find errors early; both odd and even.
    const std::uint32_t count = 1 + random() % (tick < 100 ? 3 : World::MAX_TICKS_PER_SUBMIT);
    WGPUCommandEncoder encoder = gpu.createEncoder();
    plain.update(encoder, count);
    dirty.update(encoder, count);
    gpu.submit(encoder);
    tick += count;

    require(plain.download() == dirty.download(),
            "DIRTY differs at tick " + std::to_string(tick) + ", size " + std::to_string(size.x) + "x" +
                std::to_string(size.y) + "x" + std::to_string(size.z) + ", air " +
                std::to_string(air_percent) + "%");
    if (random() % 8 == 0) placeAndCheck(gpu, plain, dirty, random);
  }
}

int main(int argc, char* argv[]) {
  try {
    require(argc == 2, "Usage: world_test LUT_FILE");
    Gpu gpu;
    std::mt19937 random(0xDEADBEEF);
    for (const glm::uvec3 size : {glm::uvec3(1), glm::uvec3(8), glm::uvec3(7, 9, 5), glm::uvec3(40, 3, 1),
                                  glm::uvec3(33, 20, 47), glm::uvec3(12, 30, 131)})
      for (const unsigned air_percent : {0u, 50u, 97u, 100u})
        testWorld(gpu, argv[1], size, air_percent, random);
    std::cout << "PASS: DIRTY and plain worlds match, and spheres are placed correctly.\n";
  } catch (const std::exception& error) {
    std::cerr << "FAIL: " << error.what() << '\n';
    return 1;
  }
}
