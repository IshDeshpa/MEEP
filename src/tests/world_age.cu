// AGE builds: cell aging, lifecycles, and the settled-aware dirty rule.
// 1. Host checks of ageTile/tileSettled against hand-worked sequences, and of
//    the hardcoded lifecycle table against lut_gen.py's .lifecycle.bin.
// 2. A mixed world run against a full-update CPU reference (every tile ages and
//    transitions every tick), comparing every cell byte and, in DIRTY builds,
//    the activity and change bitmaps. Works for every world buffer model.
#include "state/state.hpp"
#include "extra/check.hpp"

#include <cuda_runtime.h>
#include <algorithm>
#include <array>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#ifndef MEEP_SRC_DIR
#define MEEP_SRC_DIR "src"
#endif

#if MEEP_FEATURE_AGE
namespace {
void require(bool condition, const std::string& message) {
    if (!condition) throw std::runtime_error(message);
}

CubeTile filledTile(Element element, unsigned age) {
    CubeTile tile;
    for (Cell& cell : tile.cells) cell = Cell{element, static_cast<uint8_t>(age)};
    return tile;
}

void requireTile(const CubeTile& tile, Element element, unsigned age, const std::string& label) {
    for (const Cell& cell : tile.cells)
        require(cell.elem == element && cell.state == age,
                label + ": got element " + std::to_string(unsigned(cell.elem)) +
                " age " + std::to_string(unsigned(cell.state)));
}

void checkHelpers(const std::filesystem::path& lut_path) {
    // The device's 4-cells-per-word aging assumes byte = age << 4 | element.
    const Cell layout{static_cast<Element>(0xA), 0x5};
    unsigned char layout_byte;
    std::memcpy(&layout_byte, &layout, 1);
    require(layout_byte == 0x5A, "Cell byte is not age << 4 | element");

    // AIR (no lifecycle) ages 0 -> 15 one step at a time, then saturates.
    CubeTile tile = filledTile(Element::AIR, 0);
    require(!tileSettled(tile), "Fresh AIR must not be settled");
    for (unsigned step = 1; step <= 15; ++step) {
        tile = ageTile(tile, true);
        requireTile(tile, Element::AIR, step, "AIR step " + std::to_string(step));
        require(tileSettled(tile) == (step == 15), "AIR settles exactly at age 15");
    }
    tile = ageTile(tile, true);
    requireTile(tile, Element::AIR, 15, "AIR saturates");
    require(tileSettled(tile), "Saturated AIR stays settled");

    // Non-aging ticks leave ages alone.
    requireTile(ageTile(filledTile(Element::WATER, 3), false), Element::WATER, 3, "No age step");

    // LAVA (lifetime 4): age 2 -> 3 stays LAVA; age 3 -> 4 becomes EARTH at age 0.
    requireTile(ageTile(filledTile(Element::LAVA, 2), true), Element::LAVA, 3, "LAVA 2+1");
    requireTile(ageTile(filledTile(Element::LAVA, 3), true), Element::EARTH, 0, "LAVA 3+1");
    require(!tileSettled(filledTile(Element::LAVA, 15)), "Lifecycle elements never settle");

    // EXPLOSION(2) -> FIRE(3) -> HOTAIR(3) -> AIR, one aging step at a time.
    const std::pair<Element, unsigned> chain[] = {
        {Element::EXPLOSION, 1}, {Element::FIRE, 0},   {Element::FIRE, 1},
        {Element::FIRE, 2},      {Element::HOTAIR, 0}, {Element::HOTAIR, 1},
        {Element::HOTAIR, 2},    {Element::AIR, 0},    {Element::AIR, 1}};
    tile = filledTile(Element::EXPLOSION, 0);
    for (unsigned step = 0; step < std::size(chain); ++step) {
        tile = ageTile(tile, true);
        requireTile(tile, chain[step].first, chain[step].second,
                    "Lifecycle chain step " + std::to_string(step + 1));
    }

    // The hardcoded table must match the generator's lifecycle file.
    std::filesystem::path lifecycle_path = lut_path;
    lifecycle_path.replace_extension(".lifecycle.bin");
    if (std::filesystem::exists(lifecycle_path)) {
        std::ifstream file(lifecycle_path, std::ios::binary);
        std::array<unsigned char, LUT_ELEMENT_COUNT> bytes{};
        require(std::filesystem::file_size(lifecycle_path) == bytes.size() &&
                    bool(file.read(reinterpret_cast<char*>(bytes.data()), bytes.size())),
                "Unreadable lifecycle file " + lifecycle_path.string());
        for (unsigned element = 0; element < LUT_ELEMENT_COUNT; ++element)
            require(bytes[element] == lifecycleEntry(element),
                    "lut.hpp lifecycle table differs from " + lifecycle_path.string() +
                    " at element " + std::to_string(element));
        std::cout << "PASS: hardcoded lifecycle table matches " << lifecycle_path.filename() << '\n';
    } else {
        std::cout << "NOTE: " << lifecycle_path << " not found; table comparison skipped\n";
    }
    std::cout << "PASS: aging, saturation, settling, and lifecycle chain\n";
}

uint64_t tileBits(const CubeTile& tile) {
    uint64_t bits;
    std::memcpy(&bits, &tile, sizeof(bits));
    return bits;
}

__global__ void ageTilesKernel(const CubeTile* in, CubeTile* out, bool* settled,
                               unsigned count, bool age_step) {
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count) return;
    out[i] = ageTile(in[i], age_step);
    settled[i] = tileSettled(in[i]);
}

// The device path packs four cells per word; compare it with the host's
// per-cell path for every cell byte (16 elements x 16 ages) in every position.
void checkDeviceAging() {
    std::vector<CubeTile> tiles;
    for (unsigned byte = 0; byte < 256; ++byte)
        for (unsigned position = 0; position < 8; ++position) {
            uint8_t bytes[8];
            for (unsigned c = 0; c < 8; ++c)
                bytes[c] = static_cast<uint8_t>(c == position ? byte : (byte * 37 + c * 11 + 5));
            CubeTile tile;
            std::memcpy(&tile, bytes, sizeof(tile));
            tiles.push_back(tile);
        }
    for (unsigned byte = 0; byte < 256; ++byte) { // Uniform tiles hit settled == true.
        CubeTile tile;
        std::memset(&tile, int(byte), sizeof(tile));
        tiles.push_back(tile);
    }
    const unsigned count = static_cast<unsigned>(tiles.size());
    CubeTile *d_in = nullptr, *d_out = nullptr;
    bool* d_settled = nullptr;
    CUDA_CHECK(cudaMalloc(&d_in, count * sizeof(CubeTile)));
    CUDA_CHECK(cudaMalloc(&d_out, count * sizeof(CubeTile)));
    CUDA_CHECK(cudaMalloc(&d_settled, count * sizeof(bool)));
    CUDA_CHECK(cudaMemcpy(d_in, tiles.data(), count * sizeof(CubeTile), cudaMemcpyHostToDevice));
    for (bool age_step : {false, true}) {
        ageTilesKernel<<<(count + 255) / 256, 256>>>(d_in, d_out, d_settled, count, age_step);
        CUDA_CHECK(cudaGetLastError());
        std::vector<CubeTile> out(count);
        std::unique_ptr<bool[]> settled(new bool[count]);
        CUDA_CHECK(cudaMemcpy(out.data(), d_out, count * sizeof(CubeTile), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(settled.get(), d_settled, count * sizeof(bool), cudaMemcpyDeviceToHost));
        for (unsigned i = 0; i < count; ++i) {
            require(tileBits(out[i]) == tileBits(ageTile(tiles[i], age_step)),
                    "Device ageTile differs from host, tile " + std::to_string(i) +
                    (age_step ? " (aging)" : " (no aging)"));
            require(settled[i] == tileSettled(tiles[i]),
                    "Device tileSettled differs from host, tile " + std::to_string(i));
        }
    }
    cudaFree(d_in);
    cudaFree(d_out);
    cudaFree(d_settled);
    std::cout << "PASS: device 4-cell aging matches host for all " << count << " tiles\n";
}

using Grid = std::array<size_t, 3>;

size_t cellIndex(const Grid& padded, size_t x, size_t y, size_t z) {
    return (x * padded[1] + y) * padded[2] + z;
}


// Host copy of the device face transition (same face order as state.cu).
CubeTile referenceTransition(DeviceLUTView& lut, const CubeTile& tile, size_t face) {
    static constexpr unsigned faces[2][2][4] = {
        {{2, 3, 0, 1}, {6, 7, 4, 5}},  // x faces
        {{3, 7, 1, 5}, {2, 6, 0, 4}}}; // z faces
    CubeTile next = tile;
    for (const auto& f : faces[face]) {
        const FaceETile key = packFace(tile, f[0], f[1], f[2], f[3]);
        unpackAgeFace(lut.lookupAge(key), tile, next, f[0], f[1], f[2], f[3]);
    }
    return next;
}

#ifdef MEEP_FEATURE_DIRTY
bool referenceActive(const Grid& padded, size_t phase, size_t tx, size_t ty, size_t tz,
                     const std::array<std::vector<bool>, 2>& changes) {
    const Grid grid{(padded[0] - phase) / 2, (padded[1] - phase) / 2, (padded[2] - phase) / 2};
    if (changes[phase][(tx * grid[1] + ty) * grid[2] + tz]) return true;
    const size_t other = phase ^ 1;
    const Grid prev{(padded[0] - other) / 2, (padded[1] - other) / 2, (padded[2] - other) / 2};
    for (unsigned c = 0; c < 8; ++c) {
        const size_t x = 2 * tx + phase + ((c >> 2) & 1);
        const size_t y = 2 * ty + phase + ((c >> 1) & 1);
        const size_t z = 2 * tz + phase + (c & 1);
        if (x < other || y < other || z < other) continue;
        const size_t px = (x - other) / 2, py = (y - other) / 2, pz = (z - other) / 2;
        if (px >= prev[0] || py >= prev[1] || pz >= prev[2]) continue;
        if (changes[other][(px * prev[1] + py) * prev[2] + pz]) return true;
    }
    return false;
}

void checkBitmap(const uint32_t* bitmap, const std::vector<bool>& expected,
                 const std::string& label) {
    std::vector<uint32_t> words((expected.size() + 31) / 32);
    CUDA_CHECK(cudaMemcpy(words.data(), bitmap, words.size() * sizeof(uint32_t),
                          cudaMemcpyDeviceToHost));
    for (size_t i = 0; i < words.size() * 32; ++i) {
        const bool actual = (words[i >> 5] & (1u << (i & 31))) != 0;
        require(actual == (i < expected.size() && expected[i]),
                label + ": wrong flag at " + std::to_string(i));
    }
}
#endif

struct Coverage { size_t sleeping = 0, lifecycle_changes = 0; };

void checkWorld(size_t n, size_t m, size_t k, LUT& lut, DeviceLUTView& host_lut,
                Coverage& coverage) {
    constexpr size_t ticks = 64; // Eight aging steps at AGE_TICK_PERIOD 8.
    const Grid padded{n + 2, m + 2, k + 2};
    const std::array<Grid, 2> grids{{
        {padded[0] / 2, padded[1] / 2, padded[2] / 2},
        {(padded[0] - 1) / 2, (padded[1] - 1) / 2, (padded[2] - 1) / 2}}};
    const size_t cell_count = padded[0] * padded[1] * padded[2];

    WorldState world(n, m, k);
    std::vector<Cell> current(world.world, world.world + cell_count);
    // A reactive, partly aged cloud in a low corner; elsewhere settled AIR
    // (age 15), which must sleep in DIRTY builds.
    const Element cloud_elements[] = {Element::AIR,  Element::WATER, Element::LAVA,
                                      Element::STEAM, Element::FIRE, Element::ICE,
                                      Element::EXPLOSION, Element::EARTH, Element::SAND};
    for (size_t x = 1; x <= n; ++x)
        for (size_t y = 1; y <= m; ++y)
            for (size_t z = 1; z <= k; ++z) {
                const unsigned hash = unsigned((x * 73856093) ^ (y * 19349663) ^ (z * 83492791));
                const bool cloud = x <= 5 && z <= 5;
                current[cellIndex(padded, x, y, z)] = cloud
                    ? Cell{cloud_elements[hash % std::size(cloud_elements)],
                           static_cast<uint8_t>((hash >> 8) % 16)}
                    : Cell{Element::AIR, static_cast<uint8_t>(MAX_CELL_AGE)};
            }
    std::copy(current.begin(), current.end(), world.world);
    world.uploadWorld();

    std::array<std::vector<bool>, 2> changes{
        std::vector<bool>(grids[0][0] * grids[0][1] * grids[0][2], true),
        std::vector<bool>(grids[1][0] * grids[1][1] * grids[1][2], true)};
    std::array<std::vector<bool>, 2> activity{
        std::vector<bool>(changes[0].size()), std::vector<bool>(changes[1].size())};
    size_t sleeping = 0, lifecycle_changes = 0;

    for (size_t tick = 0; tick < ticks; ++tick) {
        const size_t phase = (tick >> 1) & 1, face = tick & 1;
        const bool age_step = tick % AGE_TICK_PERIOD == 0;
        const Grid& grid = grids[phase];
        if (face == 0) {
            for (size_t tx = 0; tx < grid[0]; ++tx)
                for (size_t ty = 0; ty < grid[1]; ++ty)
                    for (size_t tz = 0; tz < grid[2]; ++tz) {
                        const size_t id = (tx * grid[1] + ty) * grid[2] + tz;
#ifdef MEEP_FEATURE_DIRTY
                        activity[phase][id] = referenceActive(padded, phase, tx, ty, tz, changes);
#else
                        activity[phase][id] = true;
#endif
                    }
            changes[phase].assign(changes[phase].size(), false);
        }
        // Full CPU update: every tile ages and transitions, regardless of activity.
        auto next = current;
        for (size_t tx = 0; tx < grid[0]; ++tx)
            for (size_t ty = 0; ty < grid[1]; ++ty)
                for (size_t tz = 0; tz < grid[2]; ++tz) {
                    const size_t id = (tx * grid[1] + ty) * grid[2] + tz;
                    sleeping += !activity[phase][id];
                    size_t indices[8];
                    CubeTile tile;
                    for (unsigned c = 0; c < 8; ++c) {
                        indices[c] = cellIndex(padded, 2 * tx + phase + ((c >> 2) & 1),
                                               2 * ty + phase + ((c >> 1) & 1),
                                               2 * tz + phase + (c & 1));
                        tile.cells[c] = current[indices[c]];
                    }
                    // Aging (and so lifecycle expiry) runs only on aging ticks.
                    const CubeTile aged = age_step ? ageTile(tile, true) : tile;
                    for (unsigned c = 0; c < 8; ++c)
                        lifecycle_changes += aged.cells[c].elem != tile.cells[c].elem;
                    const CubeTile result = referenceTransition(host_lut, aged, face);
                    for (unsigned c = 0; c < 8; ++c) next[indices[c]] = result.cells[c];
                    const bool dirty = tileBits(result) != tileBits(tile) || !tileSettled(result);
                    changes[phase][id] = changes[phase][id] || dirty;
                    require(activity[phase][id] || !dirty,
                            "Sleeping tile would have changed: tick=" + std::to_string(tick));
                }

#ifdef MEEP_FEATURE_DIRTY
        if (face == 0) world.updateActiveTiles(tick);
#endif
        world.updateWorld(tick, lut);
        world.waitForTick();
        world.swapBuffers();
        std::vector<Cell> actual;
        world.downloadWorld(actual);
        for (size_t i = 0; i < cell_count; ++i)
            require(actual[i].elem == next[i].elem && actual[i].state == next[i].state,
                    "CPU/GPU mismatch tick=" + std::to_string(tick) + " cell=" + std::to_string(i) +
                    " expected " + std::to_string(unsigned(next[i].elem)) + "/" +
                    std::to_string(unsigned(next[i].state)) + " got " +
                    std::to_string(unsigned(actual[i].elem)) + "/" +
                    std::to_string(unsigned(actual[i].state)));
#ifdef MEEP_FEATURE_DIRTY
        checkBitmap(world.d_active, activity[phase], "activity tick=" + std::to_string(tick));
        checkBitmap(phase == 0 ? world.d_phase0_dirty_next : world.d_phase1_dirty_next,
                    changes[phase], "changes tick=" + std::to_string(tick));
#endif
        current = std::move(next);
    }
    coverage.sleeping += sleeping;
    coverage.lifecycle_changes += lifecycle_changes;
    std::cout << n << 'x' << m << 'x' << k << ": PASS " << ticks
              << " ticks vs full CPU reference; lifecycle cell changes=" << lifecycle_changes
              << ", reference sleeping tile visits=" << sleeping << '\n';
}
} // namespace
#endif

int main(int argc, char* argv[]) {
#if !MEEP_FEATURE_AGE
    (void)argc;
    (void)argv;
    std::cout << "SKIP: built without MEEP_FEATURE_AGE\n";
    return 0;
#else
    try {
        require(argc <= 2, "Usage: world_age [age LUT path]");
        const std::filesystem::path lut_path = argc == 2
            ? std::filesystem::path(argv[1])
            : std::filesystem::path(MEEP_SRC_DIR) /
                  (std::string("build/lut_a1_p0_s") + (MEEP_FEATURE_SYMMETRY ? "1" : "0") + ".bin");
        checkHelpers(lut_path);
        checkDeviceAging();

        LUT lut(lut_path.c_str());
        std::vector<AgeLUTEntry> host_entries(std::filesystem::file_size(lut_path) /
                                              sizeof(AgeLUTEntry));
        std::ifstream file(lut_path, std::ios::binary);
        require(bool(file.read(reinterpret_cast<char*>(host_entries.data()),
                               host_entries.size() * sizeof(AgeLUTEntry))),
                "Failed to read " + lut_path.string());
        DeviceLUTView host_lut{nullptr, MEEP_FEATURE_SYMMETRY != 0, host_entries.data(), true};

        const size_t sizes[][3] = {{1, 1, 1}, {3, 4, 5}, {9, 8, 7}, {16, 12, 10}};
        Coverage coverage;
        for (const auto& size : sizes)
            checkWorld(size[0], size[1], size[2], lut, host_lut, coverage);
        require(coverage.lifecycle_changes != 0, "Fixtures did not exercise lifecycles");
#ifdef MEEP_FEATURE_DIRTY
        require(coverage.sleeping != 0, "Fixtures did not exercise sleeping tiles");
#endif
        std::cout << "PASS: aging, lifecycles, and settled-aware dirty scheduling\n";
    } catch (const std::exception& error) {
        std::cerr << "FAIL: " << error.what() << '\n';
        return 1;
    }
#endif
}
