#include "state.hpp"
#include "config.hpp"
#include "extra/check.hpp"

#include <cuda_runtime.h>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <cassert>
#include <memory>
#include <stdexcept>
#include <vector>
#include <utility>

#ifdef MEEP_FEATURE_DIRTY
// One bitmap word per warp: __ballot_sync lanes must map onto aligned tile ids.
static_assert(THREADS_PER_BLOCK > 0 && THREADS_PER_BLOCK % 32 == 0);

// Division by a launch-invariant divisor without the ~25-instruction runtime
// divide: q = (n * mul) >> shift, exact for every n < 2^31 (round-up method,
// mul = ceil(2^(31+l) / d) with l = ceil(log2 d), so mul < 2^32).
struct FastDiv {
    uint32_t divisor, mul, shift;
    FastDiv() = default;
    explicit FastDiv(uint32_t d) : divisor(d) {
        uint32_t l = 0;
        while ((uint64_t{1} << l) < d) ++l;
        shift = 31 + l;
        mul = static_cast<uint32_t>(((uint64_t{1} << shift) + d - 1) / d);
    }
    __device__ __forceinline__ uint32_t div(uint32_t n) const {
        return static_cast<uint32_t>((static_cast<uint64_t>(n) * mul) >> shift);
    }
};

__global__ static void gatherActiveTiles(DeviceWorldView buffers, uint32_t tile_count,
                                         uint32_t tile_phase, FastDiv div_z, FastDiv div_y);
#endif
// AGE builds pass the kernel one extra argument: whether this tick ages cells.
#if MEEP_FEATURE_AGE

#if MEEP_FEATURE_PROBABILITY
#define MEEP_AGE_PARAM , uint32_t age_step, uint32_t age_epoch
#define MEEP_AGE_ARG , age_step, age_epoch

// Which cells age this tick.
enum AgeStep : uint32_t { AGE_NONE, AGE_ALL, AGE_EXPLOSIONS };

// Each tile gets a different key for this aging event.
#define MEEP_AGE_TILE_ARG \
    , age_step, (age_epoch ^ lifecycleHash(tile_id))
#else
#define MEEP_AGE_PARAM , uint32_t age_step
#define MEEP_AGE_ARG , age_step
#define MEEP_AGE_TILE_ARG , age_step
#endif

#else

#define MEEP_AGE_PARAM
#define MEEP_AGE_ARG
#define MEEP_AGE_TILE_ARG

#endif

#if MEEP_FEATURE_PROBABILITY

#define MEEP_PROB_PARAM , uint32_t probability_key
#define MEEP_PROB_ARG , probability_key

// Different tiles get different random sequences.
#define MEEP_PROB_TILE_ARG \
    , (probability_key ^ probabilityHash(tile_id))

__device__ __forceinline__
static uint32_t probabilityHash(uint32_t value) {
    value ^= value >> 16;
    value *= 0x7FEB352Du;
    value ^= value >> 15;
    value *= 0x846CA68Bu;
    value ^= value >> 16;
    return value;
}

#else

#define MEEP_PROB_PARAM
#define MEEP_PROB_ARG
#define MEEP_PROB_TILE_ARG

#endif

__device__ static CubeTile stateTransition(DeviceLUTView lut, CubeTile tile, uint32_t orientation MEEP_PROB_PARAM);
__global__ static void updateTile(DeviceWorldView buffers, DeviceLUTView lut,
                                  uint32_t tile_count, uint32_t tile_phase,
                                  uint32_t face_phase, uint32_t orientation MEEP_AGE_PARAM MEEP_PROB_PARAM);

static_assert(FACE_TRANSITION && !CUBE_TRANSITION,
              "Only face transitions are implemented");

// WorldState: CPU ownership, initialization, and tick submission.

std::tuple<size_t, size_t, size_t> WorldState::validateWorldFile(const char* f) {
    std::filesystem::path path(f);
    if (!std::filesystem::exists(path)) {
        throw std::runtime_error("World file does not exist: " + path.string());
    }

    std::ifstream file(path, std::ios::binary);
    if (!file.is_open()) {
        throw std::runtime_error("Failed to open world file: " + path.string());
    }

    // Read the dimensions from the file
    size_t n, m, k;
    if (!file.read(reinterpret_cast<char*>(&n), sizeof(n)) ||
        !file.read(reinterpret_cast<char*>(&m), sizeof(m)) ||
        !file.read(reinterpret_cast<char*>(&k), sizeof(k))) {
        throw std::runtime_error("Failed to read world dimensions");
    }

    return std::make_tuple(n, m, k);
}

WorldState::WorldState(std::tuple<size_t, size_t, size_t> dims)
    : n(std::get<0>(dims)), m(std::get<1>(dims)), k(std::get<2>(dims)),
      n_pad(0), m_pad(0), k_pad(0), world(nullptr),
#ifdef MEEP_FEATURE_TILEMAJOR
      d_tiles{nullptr, nullptr}, pending_phase(1),
#else
      d_world(nullptr),
#endif
      device_view{}, world_tick_stream(nullptr)
#ifdef MEEP_FEATURE_DIRTY
      , d_active(nullptr), d_phase0_dirty_next(nullptr),
      d_phase1_dirty_next(nullptr)
#endif
{
    const auto max = std::numeric_limits<size_t>::max();
    if (n == 0 || m == 0 || k == 0) {
        throw std::invalid_argument("World dimensions must be positive");
    }
    const auto max_dimension =
        static_cast<size_t>(std::numeric_limits<int>::max()) - 2;
    if (n > max_dimension || m > max_dimension || k > max_dimension) {
        throw std::overflow_error("Padded world dimensions exceed ivec3 range");
    }
    if (n > max - 2 || m > max - 2 || k > max - 2) {
        throw std::overflow_error("Padded world dimensions overflow");
    }
    n_pad = n + 2;
    m_pad = m + 2;
    k_pad = k + 2;
    if (n_pad > max / m_pad ||
        n_pad * m_pad > max / k_pad ||
        n_pad * m_pad * k_pad > max / sizeof(Cell)) {
        throw std::overflow_error("Padded world allocation size overflows");
    }
    const size_t cell_count = n_pad * m_pad * k_pad;
    // The ticker indexes cells with 32-bit integers (no 64-bit GPU divide).
    if (cell_count > std::numeric_limits<uint32_t>::max()) {
        throw std::overflow_error("Padded world exceeds 2^32 cells");
    }
#ifdef MEEP_FEATURE_TILEMAJOR
    // Each phase buffer holds only its tiles; 2*bytes is an upper bound.
    size_t tile_bytes[2];
    for (size_t p = 0; p < 2; ++p)
        tile_bytes[p] = ((n_pad - p) / 2) * ((m_pad - p) / 2) * ((k_pad - p) / 2) * sizeof(CubeTile);
    const size_t bytes = tile_bytes[0];
    constexpr size_t world_buffers = 2;
#else
    const size_t bytes = cell_count * sizeof(Cell);
    constexpr size_t world_buffers = 1;
#endif

#ifdef MEEP_FEATURE_DIRTY
    const size_t phase0_tiles = (n_pad / 2) * (m_pad / 2) * (k_pad / 2);
    const size_t phase1_tiles = ((n_pad - 1) / 2) * ((m_pad - 1) / 2) * ((k_pad - 1) / 2);
    const size_t phase0_bytes = ((phase0_tiles + 31) / 32) * sizeof(uint32_t);
    const size_t phase1_bytes = ((phase1_tiles + 31) / 32) * sizeof(uint32_t);
    // World buffer(s), one active map, two change maps.
    if (bytes > max / world_buffers ||
        phase0_bytes > (max - world_buffers * bytes) / 2 ||
        phase1_bytes > max - world_buffers * bytes - 2 * phase0_bytes) {
        throw std::overflow_error("World and dirty bitmap allocation size overflows");
    }
    const size_t required_bytes = world_buffers * bytes + 2 * phase0_bytes + phase1_bytes;
    size_t free_bytes, total_bytes;
    CUDA_CHECK(cudaMemGetInfo(&free_bytes, &total_bytes));
    if (required_bytes > free_bytes) {
        throw std::runtime_error(
            "Insufficient free GPU memory for world buffers and dirty bitmaps");
    }
#else
    size_t free_bytes, total_bytes;
    CUDA_CHECK(cudaMemGetInfo(&free_bytes, &total_bytes));
    if (bytes > free_bytes / world_buffers) {
        throw std::runtime_error(
            "Insufficient free GPU memory for the padded world buffer(s)");
    }
#endif

    std::unique_ptr<Cell[]> initial(new Cell[cell_count]);
    for (size_t x = 0; x < n_pad; ++x) {
        for (size_t y = 0; y < m_pad; ++y) {
            for (size_t z = 0; z < k_pad; ++z) {
                const bool border =
                    x == 0 || x == n_pad - 1 ||
                    y == 0 || y == m_pad - 1 ||
                    z == 0 || z == k_pad - 1;
                initial[paddedIndex(x, y, z)] =
                    Cell{border ? Element::BLOCK : Element::AIR, 0};
            }
        }
    }

    try {
        CUDA_CHECK(cudaStreamCreate(&world_tick_stream));
#ifdef MEEP_FEATURE_TILEMAJOR
        CUDA_CHECK(cudaMalloc(&d_tiles[0], tile_bytes[0]));
        CUDA_CHECK(cudaMalloc(&d_tiles[1], tile_bytes[1]));
#else
        CUDA_CHECK(cudaMalloc(&d_world, bytes));
#endif
#ifdef MEEP_FEATURE_DIRTY
        CUDA_CHECK(cudaMalloc(&d_active, phase0_bytes));
        CUDA_CHECK(cudaMalloc(&d_phase0_dirty_next, phase0_bytes));
        CUDA_CHECK(cudaMalloc(&d_phase1_dirty_next, phase1_bytes));
        CUDA_CHECK(cudaMemset(d_active, 0, phase0_bytes));
        // Both partitions run on their first visit.
        CUDA_CHECK(cudaMemset(d_phase0_dirty_next, 0xff, phase0_bytes));
        CUDA_CHECK(cudaMemset(d_phase1_dirty_next, 0xff, phase1_bytes));
#endif
    } catch (...) {
        // Construction failure does not run the destructor.
        release();
        throw;
    }
    world = initial.release();
#ifdef MEEP_FEATURE_TILEMAJOR
    device_view.tiles[0] = d_tiles[0];
    device_view.tiles[1] = d_tiles[1];
    // Tick 0 gathers from phase 1, as if phase 1 just ran.
    device_view.live_phase = pending_phase;
#else
    device_view.cells = d_world;
#endif
    device_view.n_pad = static_cast<uint32_t>(n_pad);
    device_view.m_pad = static_cast<uint32_t>(m_pad);
    device_view.k_pad = static_cast<uint32_t>(k_pad);
#ifdef MEEP_FEATURE_DIRTY
    device_view.active = d_active;
    device_view.phase0_dirty_next = d_phase0_dirty_next;
    device_view.phase1_dirty_next = d_phase1_dirty_next;
#endif
    try {
        uploadWorld();
    } catch (...) {
        release();
        throw;
    }
}

WorldState::WorldState(size_t n, size_t m, size_t k) : WorldState(std::make_tuple(n, m, k)) {}

WorldState::WorldState(const char* f) : WorldState(validateWorldFile(f)) {
    std::filesystem::path path(f);
    const auto file_bytes = std::filesystem::file_size(path);
    const auto expected_size = n * m * k * sizeof(Cell);

    if ((file_bytes - 3*sizeof(size_t)) != expected_size) {
        throw std::runtime_error("File size does not match expected world size");
    }

    std::ifstream file(path, std::ios::binary);
    std::vector<Cell> h_world(n * m * k);
    file.seekg(3 * sizeof(size_t), std::ios::beg);
    if (!file.read(reinterpret_cast<char*>(h_world.data()), expected_size)) {
        throw std::runtime_error("Failed to read world cells from file");
    }

    for (size_t x = 0; x < n_pad; ++x) {
        for (size_t y = 0; y < m_pad; ++y) {
            for (size_t z = 0; z < k_pad; ++z) {
                if (!(x == 0 || x == n_pad - 1 ||
                      y == 0 || y == m_pad - 1 ||
                      z == 0 || z == k_pad - 1)) {
                    world[paddedIndex(x, y, z)] = h_world[unPaddedIndex(x - 1, y - 1, z - 1)];
                }
            }
        }
    }
    uploadWorld();
}

WorldState::~WorldState() { release(); }

void WorldState::release() noexcept {
    delete[] world;
    world = nullptr;
#ifdef MEEP_FEATURE_TILEMAJOR
    for (Cell*& buffer : d_tiles) {
        if (buffer) cudaFree(buffer);
        buffer = nullptr;
    }
#else
    if (d_world) cudaFree(d_world);
    d_world = nullptr;
#endif
#ifdef MEEP_FEATURE_DIRTY
    if (d_active) cudaFree(d_active);
    if (d_phase0_dirty_next) cudaFree(d_phase0_dirty_next);
    if (d_phase1_dirty_next) cudaFree(d_phase1_dirty_next);
    d_active = d_phase0_dirty_next = d_phase1_dirty_next = nullptr;
#endif
    if (world_tick_stream) cudaStreamDestroy(world_tick_stream);
    world_tick_stream = nullptr;
}

size_t WorldState::index(size_t x, size_t y, size_t z) const {
    return device_view.index(x, y, z);
}

size_t WorldState::index(Coord c) const {
    if (c.x < -1 || c.y < -1 || c.z < -1 ||
        // The constructor caps n, m, k at INT_MAX - 2, so these casts are exact.
        c.x > static_cast<int>(n) ||
        c.y > static_cast<int>(m) ||
        c.z > static_cast<int>(k)) {
        throw std::out_of_range("Cell coordinate is outside the padded world");
    }
    return device_view.index(c.x, c.y, c.z);
}

Cell& WorldState::operator()(Coord c) {
    return world[index(c)];
}

const Cell& WorldState::operator()(Coord c) const {
    return world[index(c)];
}

size_t WorldState::unPaddedIndex(size_t x, size_t y, size_t z) const {
    return z + k * (y + m * x);
}

size_t WorldState::paddedIndex(size_t x, size_t y, size_t z) const {
    return z + k_pad * (y + m_pad * x);
}

#ifdef MEEP_FEATURE_TILEMAJOR
void WorldState::swapBuffers() {
    // Updates are in place per phase; only the newest buffer changes.
    device_view.live_phase = pending_phase;
}
#endif

void WorldState::uploadWorld() {
#ifdef MEEP_FEATURE_TILEMAJOR
    const DeviceWorldView& v = device_view;
    for (uint32_t p = 0; p < 2; ++p) {
        std::vector<Cell> tiles(size_t(v.tileCount(p)) * 8);
        for (uint32_t x = 0; x < v.n_pad; ++x)
            for (uint32_t y = 0; y < v.m_pad; ++y)
                for (uint32_t z = 0; z < v.k_pad; ++z) {
                    uint32_t idx;
                    if (v.tileMajorIndex(p, x, y, z, idx))
                        tiles[idx] = world[paddedIndex(x, y, z)];
                }
        CUDA_CHECK(cudaMemcpy(d_tiles[p], tiles.data(), tiles.size() * sizeof(Cell),
                              cudaMemcpyHostToDevice));
    }
#else
    CUDA_CHECK(cudaMemcpy(d_world, world, n_pad * m_pad * k_pad * sizeof(Cell),
                          cudaMemcpyHostToDevice));
#endif
}

void WorldState::downloadWorld(std::vector<Cell>& out) const {
    out.resize(n_pad * m_pad * k_pad);
#ifdef MEEP_FEATURE_TILEMAJOR
    const DeviceWorldView& v = device_view;
    std::vector<Cell> tiles[2];
    for (uint32_t p = 0; p < 2; ++p) {
        tiles[p].resize(size_t(v.tileCount(p)) * 8);
        CUDA_CHECK(cudaMemcpy(tiles[p].data(), d_tiles[p], tiles[p].size() * sizeof(Cell),
                              cudaMemcpyDeviceToHost));
    }
    for (uint32_t x = 0; x < v.n_pad; ++x)
        for (uint32_t y = 0; y < v.m_pad; ++y)
            for (uint32_t z = 0; z < v.k_pad; ++z) {
                uint32_t idx;
                uint32_t p = v.live_phase;
                if (!v.tileMajorIndex(p, x, y, z, idx)) {
                    p ^= 1;
                    if (!v.tileMajorIndex(p, x, y, z, idx)) {
                        // Uncovered shell edge/corner: never simulated.
                        out[paddedIndex(x, y, z)] = world[paddedIndex(x, y, z)];
                        continue;
                    }
                }
                out[paddedIndex(x, y, z)] = tiles[p][idx];
            }
#else
    CUDA_CHECK(cudaMemcpy(out.data(), d_world, out.size() * sizeof(Cell),
                          cudaMemcpyDeviceToHost));
#endif
}

DeviceWorldView WorldState::deviceView() const {
    return device_view;
}

__host__ __device__
bool CubeTile::isAir() const noexcept {
    uint64_t bits;
    memcpy(&bits, this, sizeof(bits));
    return (bits & UINT64_C(0x0F0F0F0F0F0F0F0F)) == 0; // Low nibble: element.
}

__host__ __device__
Coord DeviceWorldView::tileOrigin(uint32_t phase, uint32_t tile_id) const noexcept {
    const uint32_t tiles_y = tilesY(phase), tiles_z = tilesZ(phase);
    const uint32_t row = tile_id / tiles_z;
    return Coord(static_cast<int>(2 * (row / tiles_y) + phase) - 1,
                 static_cast<int>(2 * (row % tiles_y) + phase) - 1,
                 static_cast<int>(2 * (tile_id % tiles_z) + phase) - 1);
}

#ifdef MEEP_FEATURE_DIRTY
void WorldState::updateActiveTiles(std::size_t tick) {
    if (tick & 1) return; // Activity stays fixed for both x/z orientations.
    const uint32_t tile_phase = (tick >> 1) & 1;
    const uint32_t tile_count = device_view.tileCount(tile_phase);
    if (tile_count == 0)
        return;

    // FastDiv is exact only below 2^31.
    assert(tile_count < (uint32_t{1} << 31));
    const uint32_t words = 1 + (tile_count - 1) / 32; // One thread per bitmap word.
    const uint32_t blocks = 1 + (words - 1) / THREADS_PER_BLOCK;
    gatherActiveTiles<<<blocks, THREADS_PER_BLOCK, 0, world_tick_stream>>>(
        device_view, tile_count, tile_phase, FastDiv(device_view.tilesZ(tile_phase)),
        FastDiv(device_view.tilesY(tile_phase)));
    CUDA_CHECK(cudaGetLastError()); // Same stream orders the following update.
}

// CubeTile Helper
__host__ __device__
bool CubeTile::operator==(const CubeTile& other) const noexcept {
    // memcpy avoids aliasing casts; compiles to register ops.
    uint64_t tile_bits, other_bits;
    memcpy(&tile_bits, this, sizeof(tile_bits));
    memcpy(&other_bits, &other, sizeof(other_bits));
    // Material mask from Cell's bitfield layout.
    const Cell element_bits{static_cast<Element>(0xf), 0};
    uint8_t element_mask;
    memcpy(&element_mask, &element_bits, sizeof(element_mask));
    const uint64_t mask = uint64_t(element_mask) * UINT64_C(0x0101010101010101);
    return ((tile_bits ^ other_bits) & mask) == 0;
}

__host__ __device__
bool CubeTile::operator!=(const CubeTile& other) const noexcept {
    return !(*this == other);
}

__device__
bool DeviceWorldView::checkTileDirty(uint32_t tile_id) const noexcept {
    return (active[tile_id >> 5] & (1u << (tile_id & 31))) != 0;
}
#endif

#if MEEP_FEATURE_AGE
// SWAR, four cells per word (byte = age << 4 | element). Ages <= 16 and
// lifetimes <= 15, so nothing carries across bytes.

#if MEEP_FEATURE_PROBABILITY
// Reproducible pseudorandom bits; no persistent RNG state.
__device__ __forceinline__
static uint32_t lifecycleHash(uint32_t value) {
    value ^= value >> 16;
    value *= 0x7FEB352Du;
    value ^= value >> 15;
    value *= 0x846CA68Bu;
    value ^= value >> 16;
    return value;
}
#endif

__device__ __forceinline__
static uint32_t ageWord(
    uint32_t word,
    bool age_step,
    uint32_t random_key = 0) {

    const uint32_t elements = word & 0x0F0F0F0Fu;
    uint32_t ages = (word >> 4) & 0x0F0F0F0Fu;

    if (age_step) {
        ages += 0x01010101u;
        ages -= (ages >> 4) & 0x01010101u;
    }

    const uint32_t entries = lifecycleEntries4(elements);
    const uint32_t lifetimes =
        (entries >> 4) & 0x0F0F0F0Fu;

    // Bit 7 of each byte marks an eligible lifecycle transition.
    uint32_t expired =
        ((ages | 0x80808080u) - lifetimes) &
        (lifetimes + 0x7F7F7F7Fu) &
        0x80808080u;

#if MEEP_FEATURE_PROBABILITY
    // Threshold bytes: 1, 2, 4, 6 out of 8.
    constexpr uint32_t thresholds = 0x06040201u;

    #pragma unroll
    for (unsigned lane = 0; lane < 4; ++lane) {
        const unsigned shift = 8 * lane;
        const uint32_t eligible_bit = 0x80u << shift;

        if (!(expired & eligible_bit))
            continue;

        const unsigned element = (elements >> shift) & 15u;
        const unsigned code = lifecycleProbability(element);

        if (code == 4u)
            continue; // Always transition.

        const unsigned threshold =
            (thresholds >> (8 * code)) & 0xFFu;

        const unsigned roll = lifecycleHash(
            random_key ^ (0x9E3779B9u * (lane + 1u))) & 7u;

        if (roll >= threshold) {
            // Keep the element and its incremented, saturated age.
            expired &= ~eligible_bit;
        }
    }
#else
    (void)random_key;
#endif

    const uint32_t expired_bytes = (expired >> 7) * 0xFFu;

    return (((ages << 4) | elements) & ~expired_bytes) |
           (entries & 0x0F0F0F0Fu & expired_bytes);
}

__device__ __forceinline__ static bool wordSettled(uint32_t word) {
    return (word & 0xF0F0F0F0u) == 0xF0F0F0F0u &&
           (lifecycleEntries4(word & 0x0F0F0F0Fu) & 0xF0F0F0F0u) == 0;
}

__device__
CubeTile ageTile(
    CubeTile tile,
    bool age_step,
    uint32_t random_key) noexcept {

    uint32_t low, high;

    memcpy(&low, &tile.cells[0], sizeof(low));
    memcpy(&high, &tile.cells[4], sizeof(high));

    low = ageWord(low, age_step, random_key);
    high = ageWord(high, age_step, random_key ^ 0xA511E9B3u);

    memcpy(&tile.cells[0], &low, sizeof(low));
    memcpy(&tile.cells[4], &high, sizeof(high));

    return tile;
}

__device__
bool tileSettled(const CubeTile& tile) noexcept {
    uint32_t low, high;
    memcpy(&low, &tile.cells[0], sizeof(low));
    memcpy(&high, &tile.cells[4], sizeof(high));
    return wordSettled(low) && wordSettled(high);
}
#endif

// DeviceWorldView: padded indexing and tile access.
__host__ __device__
uint32_t DeviceWorldView::index(uint32_t x, uint32_t y, uint32_t z) const noexcept {
    return (z + 1) + k_pad * ((y + 1) + m_pad * (x + 1));
}

#ifdef MEEP_FEATURE_TILEMAJOR
__host__ __device__
bool DeviceWorldView::tileMajorIndex(uint32_t phase, uint32_t xp, uint32_t yp,
                                     uint32_t zp, uint32_t& idx) const noexcept {
    if (xp < phase || yp < phase || zp < phase) return false;
    const uint32_t ox = xp - phase, oy = yp - phase, oz = zp - phase;
    const uint32_t tx = ox >> 1, ty = oy >> 1, tz = oz >> 1;
    const uint32_t tiles_y = tilesY(phase), tiles_z = tilesZ(phase);
    if (tx >= tilesX(phase) || ty >= tiles_y || tz >= tiles_z) return false;
    idx = (((tx * tiles_y + ty) * tiles_z + tz) << 3) |
          ((ox & 1) << 2) | ((oy & 1) << 1) | (oz & 1);
    return true;
}

__device__
Cell* DeviceWorldView::locate(uint32_t xp, uint32_t yp, uint32_t zp,
                              uint32_t& idx) const noexcept {
    // Ternaries: runtime-indexing tiles[] spills the view to local memory.
    if (tileMajorIndex(live_phase, xp, yp, zp, idx)) return live_phase ? tiles[1] : tiles[0];
    if (tileMajorIndex(live_phase ^ 1, xp, yp, zp, idx)) return live_phase ? tiles[0] : tiles[1];
    // Uncovered shell edge/corner (uploaded as BLOCK).
    return nullptr;
}

__device__
Cell DeviceWorldView::readCell(uint32_t x, uint32_t y, uint32_t z) const noexcept {
    uint32_t idx;
    const Cell* buffer = locate(x + 1, y + 1, z + 1, idx);
    if (!buffer) return Cell{Element::BLOCK, 0};
    return buffer[idx];
}

// Writes the newest copy in place.
__device__
void DeviceWorldView::writeCell(uint32_t x, uint32_t y, uint32_t z,
                                const Cell cell) const noexcept {
    uint32_t idx;
    Cell* buffer = locate(x + 1, y + 1, z + 1, idx);
    if (!buffer) return;
    buffer[idx] = cell;
}

__device__
CubeTile DeviceWorldView::readTile(uint32_t x, uint32_t y, uint32_t z) const noexcept {
    CubeTile tile;
    for (unsigned c = 0; c < 8; ++c)
        tile.cells[c] = readCell(x + ((c >> 2) & 1), y + ((c >> 1) & 1), z + (c & 1));
    return tile;
}

__device__
void DeviceWorldView::writeTile(uint32_t x, uint32_t y, uint32_t z,
                                const CubeTile& tile) const noexcept {
    for (unsigned c = 0; c < 8; ++c)
        writeCell(x + ((c >> 2) & 1), y + ((c >> 1) & 1), z + (c & 1), tile.cells[c]);
}
#else
__device__
Cell DeviceWorldView::readCell(uint32_t x, uint32_t y, uint32_t z) const noexcept {
    return cells[index(x, y, z)];
}

__device__
CubeTile DeviceWorldView::readTile(uint32_t x, uint32_t y, uint32_t z) const noexcept {
    CubeTile tile;
    const uint32_t base = index(x, y, z);
    for (unsigned c = 0; c < 8; ++c) {
        const uint32_t dx = (c >> 2) & 1;
        const uint32_t dy = (c >> 1) & 1;
        const uint32_t dz = c & 1;
        const uint32_t ind = base + m_pad * k_pad * dx + k_pad * dy + dz;
        tile.cells[c] = cells[ind];
    }
    return tile;
}

__device__
void DeviceWorldView::writeCell(uint32_t x, uint32_t y, uint32_t z,
                                const Cell cell) const noexcept {
    cells[index(x, y, z)] = cell;
}

__device__
void DeviceWorldView::writeTile(uint32_t x, uint32_t y, uint32_t z,
                                const CubeTile& tile) const noexcept {
    const uint32_t base = index(x, y, z);
    for (unsigned c = 0; c < 8; ++c) {
        const uint32_t dx = (c >> 2) & 1;
        const uint32_t dy = (c >> 1) & 1;
        const uint32_t dz = c & 1;
        const uint32_t ind = base + m_pad * k_pad * dx + k_pad * dy + dz;
        cells[ind] = tile.cells[c];
    }
}
#endif

__device__
Cell DeviceWorldView::readCell(Coord c) const noexcept {
    return readCell(static_cast<uint32_t>(c.x), static_cast<uint32_t>(c.y),
                    static_cast<uint32_t>(c.z));
}

__device__
CubeTile DeviceWorldView::readTile(Coord c) const noexcept {
    return readTile(static_cast<uint32_t>(c.x), static_cast<uint32_t>(c.y),
                    static_cast<uint32_t>(c.z));
}

__device__
CubeTile DeviceWorldView::readTile(uint32_t phase, uint32_t tile_id) const noexcept {
#ifdef MEEP_FEATURE_TILEMAJOR
    return reinterpret_cast<const CubeTile*>(phase == 0 ? tiles[0] : tiles[1])[tile_id];
#else
    return readTile(tileOrigin(phase, tile_id));
#endif
}

__device__
void DeviceWorldView::writeCell(Coord c, Cell cell) const noexcept {
    writeCell(static_cast<uint32_t>(c.x), static_cast<uint32_t>(c.y),
              static_cast<uint32_t>(c.z), cell);
}

__device__
void DeviceWorldView::writeTile(Coord c, const CubeTile& tile) const noexcept {
    writeTile(static_cast<uint32_t>(c.x), static_cast<uint32_t>(c.y),
              static_cast<uint32_t>(c.z), tile);
}


void WorldState::updateWorld(std::size_t tick, LUT& lut) {
    const uint32_t tile_phase = (tick >> 1) & 1;
    const uint32_t face_phase = tick & 1;
    // face_phase is the pass within a tile phase; the first pass does most of the
    // movement, so alternate which faces go first or sideways motion favors one axis.
    const uint32_t orientation = face_phase ^ ((tick >> 2) & 1);
    const uint32_t tile_count = device_view.tileCount(tile_phase);

#ifdef MEEP_FEATURE_TILEMAJOR
    pending_phase = tile_phase;
#endif

    if (tile_count == 0)
        return;

    const uint32_t blocks =
        1 + (tile_count - 1) / THREADS_PER_BLOCK;

#if MEEP_FEATURE_AGE
#if MEEP_FEATURE_PROBABILITY
    const uint32_t age_step =
        tick % AGE_TICK_PERIOD == 0 ? AGE_ALL :
        tick % EXPLOSION_TICK_PERIOD == 0 ? AGE_EXPLOSIONS : AGE_NONE;
    const uint32_t age_epoch =
        static_cast<uint32_t>(tick / EXPLOSION_TICK_PERIOD);
#else
    const uint32_t age_step =
        (tick % AGE_TICK_PERIOD) == 0;
#endif
#endif

#if MEEP_FEATURE_PROBABILITY
    const uint32_t probability_key =
        static_cast<uint32_t>(tick);
#endif

    updateTile<<<blocks, THREADS_PER_BLOCK, 0, world_tick_stream>>>(
        device_view,
        lut.deviceView(),
        tile_count,
        tile_phase,
        face_phase,
        orientation MEEP_AGE_ARG MEEP_PROB_ARG);

    CUDA_CHECK(cudaGetLastError());
}

void WorldState::waitForTick() {
    // Complete this world's update before renderer access (and TILEMAJOR swapBuffers).
    CUDA_CHECK(cudaStreamSynchronize(world_tick_stream));
}

// GPU update kernel and state transition.

// Tile grid coordinates of tile_id: z changes fastest, then y, then x.
__device__ __forceinline__ static void tileCoords(uint32_t tile_id, uint32_t tiles_y,
                                                  uint32_t tiles_z, uint32_t& tx,
                                                  uint32_t& ty, uint32_t& tz) {
    const uint32_t row = tile_id / tiles_z;
    tz = tile_id % tiles_z;
    ty = row % tiles_y;
    tx = row / tiles_y;
}

#ifdef MEEP_FEATURE_DIRTY
// Bits [lo_z, hi_z] of previous-phase tile row prev_row (z fastest), returned
// starting at bit 0; empty ranges give 0. At most 33 bits, so at most 2 words.
__device__ __forceinline__ static uint64_t prevRowBits(const uint32_t* __restrict__ prev_dirty,
                                                       uint32_t last_word, uint32_t row_bit,
                                                       int32_t lo_z, int32_t hi_z) {
    if (lo_z > hi_z) return 0;
    const uint32_t first = row_bit + static_cast<uint32_t>(lo_z);
    const uint32_t w = first >> 5;
    const uint64_t pair = __ldg(&prev_dirty[w]) |
                          (uint64_t{__ldg(&prev_dirty[min(w + 1, last_word)])} << 32);
    const uint32_t len = static_cast<uint32_t>(hi_z - lo_z) + 1;
    return (pair >> (first & 31)) & ((uint64_t{1} << len) - 1);
}

// One thread per active-bitmap word: computes the activity of 32 consecutive
// tiles with word-wide bit operations instead of 32 threads testing 9 bits each.
// A tile is active if it changed during its own phase's last pair, or if any of
// the 8 previous-phase tiles overlapping it changed (phase 0 overlaps prev
// tiles {t-1, t} per axis, phase 1 {t, t+1}; out-of-grid ones don't exist).
// Along z those neighbors are adjacent bits of one previous-phase row, so each
// of the 4 (x, y) neighbor rows contributes `bits | bits >> 1` over the window.
// Change maps are read-only here; the next update may overwrite them.
__global__ static void gatherActiveTiles(DeviceWorldView buffers, uint32_t tile_count,
                                         uint32_t tile_phase, FastDiv div_z, FastDiv div_y) {
    const uint32_t word = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t first_tile = word * 32;
    if (first_tile >= tile_count) return;
    const uint32_t* __restrict__ own_dirty =
        tile_phase == 0 ? buffers.phase0_dirty_next : buffers.phase1_dirty_next;
    const uint32_t* __restrict__ prev_dirty =
        tile_phase == 0 ? buffers.phase1_dirty_next : buffers.phase0_dirty_next;
    const uint32_t prev_phase = tile_phase ^ 1;
    const int32_t back = static_cast<int32_t>(prev_phase); // 1 for phase 0, else 0.
    const int32_t ptx = static_cast<int32_t>(buffers.tilesX(prev_phase));
    const int32_t pty = static_cast<int32_t>(buffers.tilesY(prev_phase));
    const int32_t ptz = static_cast<int32_t>(buffers.tilesZ(prev_phase));
    const uint32_t last_word = (buffers.tileCount(prev_phase) - 1) >> 5;
    const uint32_t valid = min(32u, tile_count - first_tile);

    // Tile coordinates of the word's first tile; later rows are reached by stepping.
    const uint32_t row = div_z.div(first_tile);
    uint32_t tz0 = first_tile - row * div_z.divisor;
    int32_t tx = static_cast<int32_t>(div_y.div(row));
    int32_t ty = static_cast<int32_t>(row - static_cast<uint32_t>(tx) * div_y.divisor);

    uint32_t active = __ldg(&own_dirty[word]);
    for (uint32_t bit = 0; bit < valid;) {
        // Segment: tiles [tz0, tz0 + len) of row (tx, ty).
        const uint32_t len = min(valid - bit, div_z.divisor - tz0);
        // Window of previous-phase z: [tz0 - back, tz0 - back + len].
        const int32_t base = static_cast<int32_t>(tz0) - back;
        const int32_t lo_z = max(base, 0);
        const int32_t hi_z = min(base + static_cast<int32_t>(len), ptz - 1);
        uint64_t window = 0;
        #pragma unroll
        for (int32_t dx = 0; dx < 2; ++dx) {
            const int32_t px = tx - back + dx;
            #pragma unroll
            for (int32_t dy = 0; dy < 2; ++dy) {
                const int32_t py = ty - back + dy;
                if (px >= 0 && px < ptx && py >= 0 && py < pty)
                    window |= prevRowBits(prev_dirty, last_word,
                                          static_cast<uint32_t>(px * pty + py) * ptz, lo_z, hi_z);
            }
        }
        window <<= lo_z - base; // Bit i now holds previous-phase z = base + i.
        const uint32_t seg = static_cast<uint32_t>(window | (window >> 1)) &
                             (0xffffffffu >> (32 - len));
        active |= seg << bit;
        bit += len;
        tz0 = 0;
        if (++ty == static_cast<int32_t>(div_y.divisor)) {
            ty = 0;
            ++tx;
        }
    }
    // Bits past the last tile stay clear (the change map's tail may be set).
    buffers.active[word] = active & (0xffffffffu >> (32 - valid));
}
#endif

__device__ __forceinline__ static uint64_t tileToBits(const CubeTile& tile) {
    uint64_t bits;
    memcpy(&bits, &tile, sizeof(bits));
    return bits;
}

// One tile step: aging (AGE), then the face transition.
__device__ __forceinline__ static CubeTile advanceTile(DeviceLUTView lut, CubeTile tile,
                                                      uint32_t orientation MEEP_AGE_PARAM MEEP_PROB_PARAM) {
#if MEEP_FEATURE_AGE
    /// Increment ages and attempt lifecycle transitions only on aging events.
    if (age_step) {
        #if MEEP_FEATURE_PROBABILITY
            const CubeTile aged = ageTile(tile, true, age_epoch);
            #pragma unroll
            for (unsigned c = 0; c < 8; ++c)
                if (age_step == AGE_ALL || tile.cells[c].elem == Element::EXPLOSION)
                    tile.cells[c] = aged.cells[c];
        #else
            tile = ageTile(tile, true);
        #endif
    }
#endif
    return stateTransition(lut, tile, orientation MEEP_PROB_ARG);
}

#if MEEP_FEATURE_AGE && defined(MEEP_FEATURE_DIRTY) && !defined(MEEP_FEATURE_TILEMAJOR)
// AGE dirty: any byte changed, or the tile is unsettled (it must stay awake
// for the next aging tick).
__device__ __forceinline__ static bool tileDirty(const CubeTile& before,
                                                 const CubeTile& after) {
    return tileToBits(after) != tileToBits(before) || !tileSettled(after);
}
#endif

#ifdef MEEP_FEATURE_TILEMAJOR
__device__ __forceinline__ static CubeTile bitsToTile(uint64_t bits) {
    CubeTile tile;
    memcpy(&tile, &bits, sizeof(tile));
    return tile;
}

__device__ __forceinline__ static uint64_t loadTileBits(const Cell* buffer, uint32_t tile_id) {
    return reinterpret_cast<const uint64_t*>(buffer)[tile_id];
}

__device__ __forceinline__ static void storeTileBits(Cell* buffer, uint32_t tile_id, uint64_t bits) {
    reinterpret_cast<uint64_t*>(buffer)[tile_id] = bits;
}

// First tick of phase p: build the tile from tiles[p^1], falling back to its own
// old bytes in tiles[p] for cells p^1 doesn't cover. Plain values avoid a local-memory view copy.
__device__ __forceinline__ static uint64_t gatherTileBits(
        const Cell* source, const Cell* own, uint32_t p, uint32_t tx, uint32_t ty,
        uint32_t tz, uint32_t qx, uint32_t qy, uint32_t qz, uint32_t tile_id) {
    const uint32_t q = p ^ 1;
    const bool low_x = !(q && tx == 0), low_y = !(q && ty == 0), low_z = !(q && tz == 0);
    const bool high_x = tx + p < qx, high_y = ty + p < qy, high_z = tz + p < qz;
    const uint32_t stride_x = qy * qz;
    const uint32_t base = ((tx - q) * qy + (ty - q)) * qz + (tz - q);

    uint64_t bits = 0;
    unsigned own_mask = 0; // Byte positions to take from this tile's old bytes.
    #pragma unroll
    for (unsigned c = 0; c < 8; ++c) {
        const unsigned lx = (c >> 2) & 1, ly = (c >> 1) & 1, lz = c & 1;
        const bool ok = (lx ? high_x : low_x) && (ly ? high_y : low_y) && (lz ? high_z : low_z);
        if (ok) {
            const uint32_t id = base + (lx ? stride_x : 0u) + (ly ? qz : 0u) + lz;
            bits |= ((loadTileBits(source, id) >> (8 * (7 - c))) & 0xffu) << (8 * c);
        } else {
            own_mask |= 1u << c;
        }
    }
    if (own_mask) { // Shell tiles only.
        const uint64_t old_bits = loadTileBits(own, tile_id);
        #pragma unroll
        for (unsigned c = 0; c < 8; ++c)
            if (own_mask & (1u << c)) bits |= old_bits & (UINT64_C(0xff) << (8 * c));
    }
    return bits;
}

__global__ static void updateTile(DeviceWorldView buffers, DeviceLUTView lut,
                                  uint32_t tile_count, uint32_t tile_phase,
                                  uint32_t face_phase, uint32_t orientation MEEP_AGE_PARAM MEEP_PROB_PARAM) {
    const uint32_t tile_id = blockIdx.x * blockDim.x + threadIdx.x;
    // No early return: every lane must reach the warp ballot below.
    const bool in_range = tile_id < tile_count;
#ifdef MEEP_FEATURE_DIRTY
    // Inactive tiles are already current in tiles[tile_phase]: skip them.
    const bool active = in_range && buffers.checkTileDirty(tile_id);
    bool dirty = false;
#else
    const bool active = in_range;
#endif

    if (active) {
        Cell* const own = tile_phase == 0 ? buffers.tiles[0] : buffers.tiles[1];
        uint64_t before;
        if (face_phase == 0) {
            const Cell* const other = tile_phase == 0 ? buffers.tiles[1] : buffers.tiles[0];
            const uint32_t q = tile_phase ^ 1;
            uint32_t tx, ty, tz;
            tileCoords(tile_id, buffers.tilesY(tile_phase), buffers.tilesZ(tile_phase),
                       tx, ty, tz);
            before = gatherTileBits(other, own, tile_phase, tx, ty, tz, buffers.tilesX(q),
                                    buffers.tilesY(q), buffers.tilesZ(q), tile_id);
        } else {
            before = loadTileBits(own, tile_id);
        }
        const CubeTile tile = bitsToTile(before);
        const CubeTile next_tile = advanceTile(lut, tile, orientation MEEP_AGE_TILE_ARG MEEP_PROB_TILE_ARG);
        const uint64_t after = tileToBits(next_tile);
        // The gather tick must write: tiles[tile_phase] may hold stale cells.
        if (face_phase == 0 || after != before)
            storeTileBits(own, tile_id, after);
#ifdef MEEP_FEATURE_DIRTY
        // Full-byte compare: state-only changes must also wake neighbors,
        // since skipped tiles rely on tiles[p] being current.
#if MEEP_FEATURE_AGE
        dirty = after != before || !tileSettled(next_tile);
#else
        dirty = after != before;
#endif
#endif
    }

#ifdef MEEP_FEATURE_DIRTY
    uint32_t* dirty_next = tile_phase == 0 ? buffers.phase0_dirty_next : buffers.phase1_dirty_next;
    const unsigned ballot = __ballot_sync(0xffffffffu, dirty);
    // Lane 0 is in range whenever any lane of its warp is.
    if ((threadIdx.x & 31u) == 0 && in_range) {
        if (face_phase == 0)
            dirty_next[tile_id >> 5] = ballot;
        else
            dirty_next[tile_id >> 5] |= ballot;
    }
#endif
}
#else
// In place: a phase's tiles are disjoint, so no thread sees a partial update.
__global__ static void updateTile(DeviceWorldView buffers, DeviceLUTView lut,
                                  uint32_t tile_count, uint32_t tile_phase,
                                  uint32_t face_phase, uint32_t orientation MEEP_AGE_PARAM MEEP_PROB_PARAM) {
    const uint32_t tile_id = blockIdx.x * blockDim.x + threadIdx.x;
    // No early return: every lane must reach the warp ballot below.
    const bool in_range = tile_id < tile_count;
#ifdef MEEP_FEATURE_DIRTY
    // Inactive tiles are already current in place: skip reads and writes.
    const bool active = in_range && buffers.checkTileDirty(tile_id);
    bool dirty = false;
#else
    const bool active = in_range;
#endif

    if (active) {
        uint32_t tx, ty, tz;
        tileCoords(tile_id, buffers.tilesY(tile_phase), buffers.tilesZ(tile_phase), tx, ty, tz);
        // Padded origins -> visible-world origins.
        const Coord origin(static_cast<int>(2 * tx + tile_phase) - 1,
                           static_cast<int>(2 * ty + tile_phase) - 1,
                           static_cast<int>(2 * tz + tile_phase) - 1);
        const CubeTile tile = buffers.readTile(origin);
        const CubeTile next_tile = advanceTile(lut, tile, orientation MEEP_AGE_TILE_ARG MEEP_PROB_TILE_ARG);
        // Unchanged tiles (any byte, state bits included) need no store.
        if (tileToBits(next_tile) != tileToBits(tile))
            buffers.writeTile(origin, next_tile);
#ifdef MEEP_FEATURE_DIRTY
#if MEEP_FEATURE_AGE
        dirty = tileDirty(tile, next_tile);
#else
        dirty = next_tile != tile;
#endif
#endif
    }

#ifdef MEEP_FEATURE_DIRTY
    uint32_t* dirty_next = tile_phase == 0 ? buffers.phase0_dirty_next : buffers.phase1_dirty_next;
    const unsigned ballot = __ballot_sync(0xffffffffu, dirty);
    // Lane 0 is in range whenever any lane of its warp is.
    if ((threadIdx.x & 31u) == 0 && in_range) {
        if (face_phase == 0)
            dirty_next[tile_id >> 5] = ballot;
        else
            dirty_next[tile_id >> 5] |= ballot;
    }
#endif
}
#endif // buffer model

#if MEEP_FEATURE_AGE && MEEP_FEATURE_PROBABILITY
// Whether the tile holds an explosion too old to grow.
__device__ __forceinline__ static bool explosionFading(const CubeTile& tile) {
    bool fading = false;
    #pragma unroll
    for (unsigned c = 0; c < 8; ++c)
        fading |= tile.cells[c].elem == Element::EXPLOSION && tile.cells[c].state >= EXPLOSION_GROWTH_AGE;
    return fading;
}
#endif

__device__ static CubeTile stateTransition(DeviceLUTView lut, CubeTile tile, uint32_t orientation MEEP_PROB_PARAM) {

    CubeTile next_tile = tile;
#if MEEP_FEATURE_AGE && MEEP_FEATURE_PROBABILITY
    // Without an age limit on growth, a blast would never end.
    const bool fading = explosionFading(tile);
#endif

    #pragma unroll
    for (unsigned face = 0; face < 2; ++face) {
        unsigned tl, tr, bl, br;

        if (orientation == 0) {
            // X faces.
            tl = face == 0 ? 2 : 6;
            tr = face == 0 ? 3 : 7;
            bl = face == 0 ? 0 : 4;
            br = face == 0 ? 1 : 5;
        } else {
            // Z faces.
            tl = face == 0 ? 3 : 2;
            tr = face == 0 ? 7 : 6;
            bl = face == 0 ? 1 : 0;
            br = face == 0 ? 5 : 4;
        }

        const FaceETile input =
            packFace(tile, tl, tr, bl, br);

#if MEEP_FEATURE_PROBABILITY
        // Separate random choices for the two faces.
        unsigned roll = probabilityHash(
            probability_key ^
            (face == 0 ? 0xD1B54A35u : 0x94D049BBu)
        ) & (PROBABILITY_SCALE - 1u);
#if MEEP_FEATURE_AGE
        if (fading) roll = PROBABILITY_SCALE - 1u; // Always the normal outcome.
#endif

        const AgeLUTEntry selected =
            lut.lookupProbability(input, roll);

#if MEEP_FEATURE_AGE
        unpackAgeFace(
            selected, tile, next_tile, tl, tr, bl, br);
#else
        unpackFace(
            static_cast<FaceETile>(selected),
            next_tile, tl, tr, bl, br);
#endif

#else

#if MEEP_FEATURE_AGE
        unpackAgeFace(
            lut.lookupAge(input),
            tile, next_tile, tl, tr, bl, br);
#else
        unpackFace(
            lut.lookup(input),
            next_tile, tl, tr, bl, br);
#endif

#endif
    }

    return next_tile;
}