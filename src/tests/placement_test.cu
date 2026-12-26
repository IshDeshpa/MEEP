#include "extra/check.hpp"
#include "state/placement.hpp"

#include <algorithm>
#include <cmath>
#include <iostream>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

#include <glm/geometric.hpp>

static void check(bool ok, const std::string& what) {
    if (!ok) throw std::runtime_error(what);
}

// The world the GPU will use next, in each buffer that holds a copy.
static std::vector<std::vector<Cell>> download(WorldState& world) {
    std::vector<std::vector<Cell>> copies(1);
    world.downloadWorld(copies[0]);
#ifdef MEEP_FEATURE_TILEMAJOR
    copies.emplace_back();
    world.device_view.live_phase ^= 1;
    world.downloadWorld(copies[1]);
    world.device_view.live_phase ^= 1;
#endif
    return copies;
}

static std::string place(WorldState& world, glm::dvec3 origin, glm::dvec3 direction, int radius,
                         Element material) {
    return placeSphere(world, origin, direction, radius, material);
}

// Places a sphere and checks every cell against the expected center.
static void testSphere(Coord size, glm::dvec3 origin, glm::dvec3 direction, int radius,
                       Coord center, std::mt19937& random) {
    WorldState world(size.x, size.y, size.z);
    for (int x = 0; x < size.x; ++x)
        for (int y = 0; y < size.y; ++y)
            for (int z = 0; z < size.z; ++z)
                world(Coord(x, y, z)) = Cell{static_cast<Element>(random() % ELEMENT_COUNT),
                                             static_cast<uint8_t>(random() % 16)};
    world.uploadWorld();
    check(place(world, origin, direction, radius, Element::SAND) == "Placed", "not placed");

    unsigned placed = 0;
    for (const std::vector<Cell>& cells : download(world))
        for (int x = 0; x < size.x; ++x)
            for (int y = 0; y < size.y; ++y)
                for (int z = 0; z < size.z; ++z) {
                    const Coord c(x, y, z);
                    const bool inside = glm::distance(glm::dvec3(c), glm::dvec3(center)) <= radius - 0.5;
                    const Cell expected = inside ? Cell{Element::SAND, 0} : world(c);
                    const Cell actual = cells[world.paddedIndex(x + 1, y + 1, z + 1)];
                    placed += inside;
                    check(actual.elem == expected.elem && actual.state == expected.state,
                          "wrong cell at " + std::to_string(x) + "," + std::to_string(y) + "," +
                              std::to_string(z) + " for radius " + std::to_string(radius));
                }
    check(placed > 0, "sphere missed the world");
}

int main() {
    try {
        std::mt19937 random(0xDEADBEEF);
        const Coord size(48, 40, 55);
        const glm::dvec3 middle(24.0, 20.0, 5.0);
        const int gap = static_cast<int>(PLACEMENT_GAP);

        // Farther away as it grows; clipped at the edges once it no longer fits.
        for (int radius : {1, 2, 3, 7, MAX_PLACEMENT_RADIUS})
            testSphere(size, middle, {0, 0, 3}, radius, Coord(24, 20, 5 + gap + radius), random);

        // Facing a wall or the floor from next to it: stays inside the world.
        testSphere(size, {24, 0, 24}, {0, -1, 0}, 1, Coord(24, 0, 24), random);
        testSphere(size, {47.4, 20, 24}, {1, 0, 0}, 4, Coord(47, 20, 24), random);
        testSphere(size, {-0.5, -0.5, -0.5}, {-1, -1, -1}, 5, Coord(0, 0, 0), random);
        testSphere(Coord(1, 1, 1), {0, 0, 0}, {0, 0, 1}, MAX_PLACEMENT_RADIUS, Coord(0, 0, 0), random);

        // Outside the world nothing changes.
        WorldState world(8, 9, 10);
        const auto before = download(world);
        for (glm::dvec3 origin : {glm::dvec3(-0.6, 4, 4), glm::dvec3(4, 8.5, 4), glm::dvec3(4, 4, 50),
                                  glm::dvec3(NAN, 4, 4)})
            check(place(world, origin, {0, 0, -1}, 5, Element::SAND) != "Placed", "placed from outside");
        const auto after = download(world);
        for (std::size_t i = 0; i < before.size(); ++i)
            check(std::equal(before[i].begin(), before[i].end(), after[i].begin(),
                             [](Cell a, Cell b) { return a.elem == b.elem && a.state == b.state; }),
                  "world changed from outside");
        std::cout << "Placed spheres match the CPU reference.\n";
    } catch (const std::exception& error) {
        std::cerr << "placement_test: " << error.what() << '\n';
        return 1;
    }
}
