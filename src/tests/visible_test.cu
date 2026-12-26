#include "extra/check.hpp"

#ifdef MEEP_ENABLE_GL_INTEROP
#include "renderGL/build_visible.hpp"
#include "renderGL/renderGL.hpp"
#include "state/visual.hpp"

#include <algorithm>
#include <cmath>
#include <iostream>
#include <random>
#include <stdexcept>
#include <string>
#include <tuple>
#include <vector>

using Entry = std::tuple<int, int, int, int, int, int, int, int>;

static Entry entry(const CellInstance &c) {
  return {c.coord.x, c.coord.y, c.coord.z, c.color.r, c.color.g, c.color.b, c.color.a, c.facemask};
}

// Reference: visits every cell of the host mirror and applies the face rules directly.
static void expectedCells(const WorldState &world, glm::dvec3 player, unsigned distance,
                          std::vector<Entry> &opaque, std::vector<Entry> &transparent) {
  const Coord size(world.n, world.m, world.k);
  const auto at = [&](Coord c) { return world(c); };
  const Coord steps[] = {{1, 0, 0}, {-1, 0, 0}, {0, 1, 0}, {0, -1, 0}, {0, 0, 1}, {0, 0, -1}};

  for (int x = 0; x < size.x; ++x)
    for (int y = 0; y < size.y; ++y)
      for (int z = 0; z < size.z; ++z) {
        const Coord coord(x, y, z);
        const Element elem = at(coord).elem;
        if (elem == Element::AIR || std::abs(x - player.x) > distance ||
            std::abs(z - player.z) > distance)
          continue;

        uint8_t mask = 0;
        for (int d = 0; d < 6; ++d) {
          const Coord next = coord + steps[d];
          const bool inside = next.x >= 0 && next.y >= 0 && next.z >= 0 &&
                              next.x < size.x && next.y < size.y && next.z < size.z;
          bool exposed = next.y >= 0; // The floor hides bottom faces.
          if (inside) {
            const Element other = at(next).elem;
            exposed = other != elem && ELEMENT_COLOR_LUT[other].a < 255;
          }
          mask |= static_cast<uint8_t>(exposed << d);
        }
        if (!mask) continue;
        const Color color = ELEMENT_COLOR_LUT[elem];
        (color.a == 255 ? opaque : transparent).push_back(entry({coord, color, mask}));
      }
}

static std::vector<Entry> download(const DeviceBuffer<CellInstance> &buffer, unsigned count) {
  std::vector<CellInstance> cells(count);
  CUDA_CHECK(cudaMemcpy(cells.data(), buffer.data(), count * sizeof(CellInstance), cudaMemcpyDeviceToHost));
  std::vector<Entry> entries;
  for (const CellInstance &cell : cells) entries.push_back(entry(cell));
  std::sort(entries.begin(), entries.end());
  return entries;
}

static void check(bool ok, const std::string &what) {
  if (!ok) throw std::runtime_error(what);
}

static void testWorld(Coord size, unsigned air_percent, std::mt19937 &random) {
  WorldState world(size.x, size.y, size.z);
  for (int x = 0; x < size.x; ++x)
    for (int y = 0; y < size.y; ++y)
      for (int z = 0; z < size.z; ++z) {
        const unsigned elem = random() % 100 < air_percent ? 0 : random() % ELEMENT_COUNT;
        world(Coord(x, y, z)) = Cell{static_cast<Element>(elem), static_cast<uint8_t>(random() % 16)};
      }
  world.uploadWorld();

  const unsigned cells = size.x * size.y * size.z;
  DeviceBuffer<CellInstance> opaque(cells), transparent(cells);
  DeviceBuffer<meep::visible::Counts> counts(1);
  const glm::dvec3 player(size.x * 0.5 + 0.25, 0.0, size.z * 0.25);

#ifdef MEEP_FEATURE_TILEMAJOR
  const unsigned phases = 2; // Either tile layout can hold the newest world.
#else
  const unsigned phases = 1;
#endif
  for (unsigned phase = 0; phase < phases; ++phase) {
    DeviceWorldView view = world.deviceView();
#ifdef MEEP_FEATURE_TILEMAJOR
    view.live_phase = phase;
#endif
    for (unsigned distance : {0u, 3u, 1000u}) {
      std::vector<Entry> expected_opaque, expected_transparent;
      expectedCells(world, player, distance, expected_opaque, expected_transparent);

      const auto found = meep::visible::build(
          view, player, distance, {opaque.data(), cells}, {transparent.data(), cells}, counts, nullptr);
      check(found.opaque == expected_opaque.size() && found.transparent == expected_transparent.size(),
            "expected " + std::to_string(expected_opaque.size()) + " opaque and " +
                std::to_string(expected_transparent.size()) + " transparent cells, found " +
                std::to_string(found.opaque) + " and " + std::to_string(found.transparent) +
                " (size " + std::to_string(size.x) + "x" + std::to_string(size.y) + "x" +
                std::to_string(size.z) + ", phase " + std::to_string(phase) + ", distance " +
                std::to_string(distance) + ")");
      check(download(opaque, found.opaque) == expected_opaque, "wrong opaque cells");
      check(download(transparent, found.transparent) == expected_transparent, "wrong transparent cells");

      // Full lists must still report the real counts and write nothing past their end.
      const unsigned capacity = found.opaque / 2;
      CUDA_CHECK(cudaMemset(opaque.data(), 0xff, opaque.bytes()));
      const auto limited = meep::visible::build(
          view, player, distance, {opaque.data(), capacity}, {nullptr, 0}, counts, nullptr);
      check(limited.opaque == found.opaque && limited.transparent == found.transparent,
            "counts changed when the lists were full");
      std::vector<uint8_t> tail((cells - capacity) * sizeof(CellInstance));
      CUDA_CHECK(cudaMemcpy(tail.data(), opaque.data() + capacity, tail.size(), cudaMemcpyDeviceToHost));
      check(std::all_of(tail.begin(), tail.end(), [](uint8_t b) { return b == 0xff; }),
            "wrote past the end of a full list");
    }
  }
}

int main() {
  try {
    std::mt19937 random(0xDEADBEEF);
    for (Coord size : {Coord(1, 1, 1), Coord(8, 8, 8), Coord(7, 9, 5), Coord(33, 20, 47)})
      for (unsigned air_percent : {0u, 50u, 97u, 100u}) testWorld(size, air_percent, random);
    std::cout << "Visible cells match the CPU reference.\n";
  } catch (const std::exception &error) {
    std::cerr << "visible_test: " << error.what() << '\n';
    return 1;
  }
}
#else
#include <iostream>
int main() {
  std::cerr << "visible_test requires RENDERER=GL\n";
  return 1;
}
#endif
