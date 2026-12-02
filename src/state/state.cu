#include "state.hpp"
#include "config.hpp"
#include "extra/check.hpp"

#include <cuda_runtime.h>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <memory>
#include <stdexcept>
#include <vector>
#include <utility>

#ifdef MEEP_FEATURE_DIRTY
// One bitmap word per warp: __ballot_sync lanes must map onto aligned tile ids.
static_assert(THREADS_PER_BLOCK > 0 && THREADS_PER_BLOCK % 32 == 0);
__global__ static void gatherActiveTiles(DeviceWorldView buffers, uint32_t tile_count,
                                         uint32_t tile_phase);
#endif
// AGE builds pass the kernel one extra argument: whether this tick ages cells.
#if MEEP_FEATURE_AGE
#define MEEP_AGE_PARAM , uint32_t age_step
#define MEEP_AGE_ARG , age_step
#else
#define MEEP_AGE_PARAM
#define MEEP_AGE_ARG
#endif

__device__ static CubeTile stateTransition(DeviceLUTView lut, CubeTile tile, uint32_t face_phase);
__global__ static void updateTile(DeviceWorldView buffers, DeviceLUTView lut,
                                  uint32_t tile_count, uint32_t tile_phase,
                                  uint32_t face_phase MEEP_AGE_PARAM);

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
#elif defined(MEEP_FEATURE_1WORLDBUF)
      d_world(nullptr),
#else
      d_curr(nullptr), d_next(nullptr),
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
    // Each phase buffer holds only that phase's tiles; 2*bytes stays an upper bound.
    size_t tile_bytes[2];
    for (size_t p = 0; p < 2; ++p)
        tile_bytes[p] = ((n_pad - p) / 2) * ((m_pad - p) / 2) * ((k_pad - p) / 2) * sizeof(CubeTile);
    const size_t bytes = tile_bytes[0];
#else
    const size_t bytes = cell_count * sizeof(Cell);
#endif
#ifdef MEEP_FEATURE_1WORLDBUF
    constexpr size_t world_buffers = 1;
#else
    constexpr size_t world_buffers = 2;
#endif

#ifdef MEEP_FEATURE_DIRTY
    const size_t phase0_tiles = (n_pad / 2) * (m_pad / 2) * (k_pad / 2);
    const size_t phase1_tiles = ((n_pad - 1) / 2) * ((m_pad - 1) / 2) * ((k_pad - 1) / 2);
    const size_t phase0_bytes = ((phase0_tiles + 31) / 32) * sizeof(uint32_t);
    const size_t phase1_bytes = ((phase1_tiles + 31) / 32) * sizeof(uint32_t);
    // World buffer(s), one shared active map (largest grid), and two change maps.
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
#elif defined(MEEP_FEATURE_1WORLDBUF)
        CUDA_CHECK(cudaMalloc(&d_world, bytes));
#else
        CUDA_CHECK(cudaMalloc(&d_curr, bytes));
        CUDA_CHECK(cudaMalloc(&d_next, bytes));
#endif
#ifdef MEEP_FEATURE_DIRTY
        CUDA_CHECK(cudaMalloc(&d_active, phase0_bytes));
        CUDA_CHECK(cudaMalloc(&d_phase0_dirty_next, phase0_bytes));
        CUDA_CHECK(cudaMalloc(&d_phase1_dirty_next, phase1_bytes));
        CUDA_CHECK(cudaMemset(d_active, 0, phase0_bytes));
        // Both partitions must run on their first visit, even if the other is static.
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
    // Tick 0 is phase 0 and gathers from phase 1, as if a phase-1 pair just ran.
    device_view.live_phase = pending_phase;
#elif defined(MEEP_FEATURE_1WORLDBUF)
    device_view.cells = d_world;
#else
    device_view.curr = d_curr;
    device_view.next = d_next;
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
#elif defined(MEEP_FEATURE_1WORLDBUF)
    if (d_world) cudaFree(d_world);
    d_world = nullptr;
#else
    if (d_curr) cudaFree(d_curr);
    if (d_next) cudaFree(d_next);
    d_curr = d_next = nullptr;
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

void WorldState::swapBuffers() {
#ifdef MEEP_FEATURE_TILEMAJOR
    // Updates are in place per phase; only the newest buffer changes.
    device_view.live_phase = pending_phase;
#elif defined(MEEP_FEATURE_1WORLDBUF)
    // In-place updates: the single buffer is current once waitForTick returns.
#else
    std::swap(d_curr, d_next); // swap in-CPU copies
    device_view.curr = d_curr;
    device_view.next = d_next;
#endif
}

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
#elif defined(MEEP_FEATURE_1WORLDBUF)
    CUDA_CHECK(cudaMemcpy(d_world, world, n_pad * m_pad * k_pad * sizeof(Cell),
                          cudaMemcpyHostToDevice));
#else
    const size_t bytes = n_pad * m_pad * k_pad * sizeof(Cell);
    CUDA_CHECK(cudaMemcpy(d_curr, world, bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_next, world, bytes, cudaMemcpyHostToDevice));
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
                        // Shell edge/corner in no tile of either phase: never
                        // simulated, so the uploaded host value is current.
                        out[paddedIndex(x, y, z)] = world[paddedIndex(x, y, z)];
                        continue;
                    }
                }
                out[paddedIndex(x, y, z)] = tiles[p][idx];
            }
#else
    CUDA_CHECK(cudaMemcpy(out.data(), device_view.readBuffer(), out.size() * sizeof(Cell),
                          cudaMemcpyDeviceToHost));
#endif
}

DeviceWorldView WorldState::deviceView() const {
    return device_view;
}

#ifdef MEEP_FEATURE_DIRTY
void WorldState::updateActiveTiles(std::size_t tick) {
    if (tick & 1) return; // Activity stays fixed for both x/z orientations.
    const uint32_t tile_phase = (tick >> 1) & 1;
    const uint32_t tile_count = device_view.tileCount(tile_phase);
    if (tile_count == 0)
        return;

    const uint32_t blocks = 1 + (tile_count - 1) / THREADS_PER_BLOCK;
    gatherActiveTiles<<<blocks, THREADS_PER_BLOCK, 0, world_tick_stream>>>(
        device_view, tile_count, tile_phase);
    CUDA_CHECK(cudaGetLastError()); // Same stream orders the following update.
}

// CubeTile Helper
__host__ __device__
bool CubeTile::operator==(const CubeTile& other) const noexcept {
    // memcpy avoids aliasing casts and is optimized into register operations.
    uint64_t tile_bits, other_bits;
    memcpy(&tile_bits, this, sizeof(tile_bits));
    memcpy(&other_bits, &other, sizeof(other_bits));
    // Derive the material mask from Cell's bitfield layout, not a byte-order guess.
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

__host__ __device__
bool DeviceWorldView::checkTileDirty(uint32_t tile_id) const noexcept {
    return (active[tile_id >> 5] & (1u << (tile_id & 31))) != 0;
}
#endif

#if MEEP_FEATURE_AGE
// Before each face transition: age every cell by one (saturating) when
// age_step, then apply lifecycles. A cell whose element has lifetime L > 0 and
// age >= L becomes the element's next element at age 0.
#ifdef __CUDA_ARCH__
// SWAR over four cells per 32-bit word. A cell byte is age << 4 | element
// (bitfield order; tests/world_age checks it). Ages stay <= 16 per byte and
// lifetimes <= 15, so no add or subtract carries across bytes.
__device__ __forceinline__ static uint32_t ageWord(uint32_t word, bool age_step) {
    const uint32_t elements = word & 0x0F0F0F0Fu;
    uint32_t ages = (word >> 4) & 0x0F0F0F0Fu;
    if (age_step) {
        ages += 0x01010101u;
        ages -= (ages >> 4) & 0x01010101u; // 16 -> 15: saturate.
    }
    const uint32_t entries = lifecycleEntries4(elements);
    const uint32_t lifetimes = (entries >> 4) & 0x0F0F0F0Fu;
    // Byte bit 7: age >= lifetime, and lifetime != 0.
    const uint32_t expired = ((ages | 0x80808080u) - lifetimes) &
                             (lifetimes + 0x7F7F7F7Fu) & 0x80808080u;
    const uint32_t expired_bytes = (expired >> 7) * 0xFFu;
    // Expired cells become their next element at age 0.
    return (((ages << 4) | elements) & ~expired_bytes) |
           (entries & 0x0F0F0F0Fu & expired_bytes);
}

__device__ __forceinline__ static bool wordSettled(uint32_t word) {
    return (word & 0xF0F0F0F0u) == 0xF0F0F0F0u &&
           (lifecycleEntries4(word & 0x0F0F0F0Fu) & 0xF0F0F0F0u) == 0;
}
#endif

__host__ __device__
CubeTile ageTile(CubeTile tile, bool age_step) noexcept {
#ifdef __CUDA_ARCH__
    uint32_t low, high;
    memcpy(&low, &tile.cells[0], sizeof(low));
    memcpy(&high, &tile.cells[4], sizeof(high));
    low = ageWord(low, age_step);
    high = ageWord(high, age_step);
    memcpy(&tile.cells[0], &low, sizeof(low));
    memcpy(&tile.cells[4], &high, sizeof(high));
    return tile;
#else
    // Host (and reference) path: one cell at a time.
    for (unsigned c = 0; c < 8; ++c) {
        Cell& cell = tile.cells[c];
        unsigned age = cell.state;
        if (age_step && age < MAX_CELL_AGE) ++age;
        const unsigned element = static_cast<unsigned>(cell.elem);
        const unsigned lifetime = lifecycleLifetime(element);
        if (lifetime != 0 && age >= lifetime) {
            cell.elem = static_cast<Element>(lifecycleNext(element));
            age = 0;
        }
        cell.state = static_cast<std::uint8_t>(age);
    }
    return tile;
#endif
}

// Settled: no cell can still age or transform, i.e. every cell is at
// MAX_CELL_AGE and its element has no lifecycle. Unsettled tiles stay dirty.
__host__ __device__
bool tileSettled(const CubeTile& tile) noexcept {
#ifdef __CUDA_ARCH__
    uint32_t low, high;
    memcpy(&low, &tile.cells[0], sizeof(low));
    memcpy(&high, &tile.cells[4], sizeof(high));
    return wordSettled(low) && wordSettled(high);
#else
    for (unsigned c = 0; c < 8; ++c) {
        const Cell cell = tile.cells[c];
        if (cell.state != MAX_CELL_AGE ||
            lifecycleLifetime(static_cast<unsigned>(cell.elem)) != 0)
            return false;
    }
    return true;
#endif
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

__host__ __device__
Cell* DeviceWorldView::locate(uint32_t xp, uint32_t yp, uint32_t zp,
                              uint32_t& idx) const noexcept {
    // Select with ternaries: a runtime index into the tiles[] member of a kernel
    // parameter makes nvcc copy the whole view to local memory.
    if (tileMajorIndex(live_phase, xp, yp, zp, idx)) return live_phase ? tiles[1] : tiles[0];
    if (tileMajorIndex(live_phase ^ 1, xp, yp, zp, idx)) return live_phase ? tiles[0] : tiles[1];
    // Outside the world, or a shell edge/corner no tile of either phase covers
    // (never simulated; uploaded as BLOCK).
    return nullptr;
}

// Visible coordinates; -1 and visible size address the padding shell.
__host__ __device__
Cell DeviceWorldView::readCell(uint32_t x, uint32_t y, uint32_t z) const noexcept {
    uint32_t idx;
    const Cell* buffer = locate(x + 1, y + 1, z + 1, idx);
    if (!buffer) return Cell{Element::BLOCK, 0};
#ifdef __CUDA_ARCH__
    return buffer[idx];
#else
    Cell c;
    cudaMemcpy(&c, &buffer[idx], sizeof(Cell), cudaMemcpyDeviceToHost);
    return c;
#endif
}

// Writes the newest copy in place (there is no separate next buffer).
__host__ __device__
void DeviceWorldView::writeCell(uint32_t x, uint32_t y, uint32_t z,
                                const Cell cell) const noexcept {
    uint32_t idx;
    Cell* buffer = locate(x + 1, y + 1, z + 1, idx);
    if (!buffer) return;
#ifdef __CUDA_ARCH__
    buffer[idx] = cell;
#else
    cudaMemcpy(&buffer[idx], &cell, sizeof(Cell), cudaMemcpyHostToDevice);
#endif
}

__host__ __device__
CubeTile DeviceWorldView::readTile(uint32_t x, uint32_t y, uint32_t z) const noexcept {
    CubeTile tile;
    for (unsigned c = 0; c < 8; ++c)
        tile.cells[c] = readCell(x + ((c >> 2) & 1), y + ((c >> 1) & 1), z + (c & 1));
    return tile;
}

__host__ __device__
void DeviceWorldView::writeTile(uint32_t x, uint32_t y, uint32_t z,
                                const CubeTile& tile) const noexcept {
    for (unsigned c = 0; c < 8; ++c)
        writeCell(x + ((c >> 2) & 1), y + ((c >> 1) & 1), z + (c & 1), tile.cells[c]);
}
#else
__host__ __device__
Cell DeviceWorldView::readCell(uint32_t x, uint32_t y, uint32_t z) const noexcept {
#ifdef __CUDA_ARCH__
    return readBuffer()[index(x, y, z)];
#else
    Cell c;
    cudaMemcpy(&c, &readBuffer()[index(x, y, z)], sizeof(Cell), cudaMemcpyDeviceToHost);
    return c;
#endif
}

__host__ __device__
CubeTile DeviceWorldView::readTile(uint32_t x, uint32_t y, uint32_t z) const noexcept {
    CubeTile tile;
    const uint32_t base = index(x, y, z);
    for (unsigned c = 0; c < 8; ++c) {
        const uint32_t dx = (c >> 2) & 1;
        const uint32_t dy = (c >> 1) & 1;
        const uint32_t dz = c & 1;
        const uint32_t ind = base + m_pad * k_pad * dx + k_pad * dy + dz;
#ifdef __CUDA_ARCH__
        tile.cells[c] = readBuffer()[ind];
#else
        cudaMemcpy(&tile.cells[c], &readBuffer()[ind], sizeof(Cell), cudaMemcpyDeviceToHost);
#endif
    }
    return tile;
}

__host__ __device__
void DeviceWorldView::writeCell(uint32_t x, uint32_t y, uint32_t z,
                                const Cell cell) const noexcept {
#ifdef __CUDA_ARCH__
    writeBuffer()[index(x, y, z)] = cell;
#else
    cudaMemcpy(&writeBuffer()[index(x, y, z)], &cell, sizeof(Cell), cudaMemcpyHostToDevice);
#endif
}

__host__ __device__
void DeviceWorldView::writeTile(uint32_t x, uint32_t y, uint32_t z,
                                const CubeTile& tile) const noexcept {
    const uint32_t base = index(x, y, z);
    for (unsigned c = 0; c < 8; ++c) {
        const uint32_t dx = (c >> 2) & 1;
        const uint32_t dy = (c >> 1) & 1;
        const uint32_t dz = c & 1;
        const uint32_t ind = base + m_pad * k_pad * dx + k_pad * dy + dz;
#ifdef __CUDA_ARCH__
        writeBuffer()[ind] = tile.cells[c];
#else
        cudaMemcpy(&writeBuffer()[ind], &tile.cells[c], sizeof(Cell), cudaMemcpyHostToDevice);
#endif
    }
}
#endif

__host__ __device__
Cell DeviceWorldView::readCell(Coord c) const noexcept {
    return readCell(static_cast<uint32_t>(c.x), static_cast<uint32_t>(c.y),
                    static_cast<uint32_t>(c.z));
}

__host__ __device__
CubeTile DeviceWorldView::readTile(Coord c) const noexcept {
    return readTile(static_cast<uint32_t>(c.x), static_cast<uint32_t>(c.y),
                    static_cast<uint32_t>(c.z));
}

__host__ __device__
void DeviceWorldView::writeCell(Coord c, Cell cell) const noexcept {
    writeCell(static_cast<uint32_t>(c.x), static_cast<uint32_t>(c.y),
              static_cast<uint32_t>(c.z), cell);
}

__host__ __device__
void DeviceWorldView::writeTile(Coord c, const CubeTile& tile) const noexcept {
    writeTile(static_cast<uint32_t>(c.x), static_cast<uint32_t>(c.y),
              static_cast<uint32_t>(c.z), tile);
}

void WorldState::updateWorld(std::size_t tick, LUT& lut) {
    const uint32_t tile_phase = (tick >> 1) & 1; // Partition origin offset: 0 or 1.
    const uint32_t face_phase = tick & 1;        // 0: x faces, 1: z faces.
    const uint32_t tile_count = device_view.tileCount(tile_phase);
#ifdef MEEP_FEATURE_TILEMAJOR
    pending_phase = tile_phase;
#endif

    if (tile_count == 0)
        return;

    const uint32_t blocks = 1 + (tile_count - 1) / THREADS_PER_BLOCK;
#if MEEP_FEATURE_AGE
    const uint32_t age_step = (tick % AGE_TICK_PERIOD) == 0;
#endif
    updateTile<<<blocks, THREADS_PER_BLOCK, 0, world_tick_stream>>>(
        device_view, lut.deviceView(), tile_count, tile_phase, face_phase MEEP_AGE_ARG);
    CUDA_CHECK(cudaGetLastError()); // Checks submission, not GPU completion.
}

void WorldState::waitForTick() {
    // Complete this world's update before buffer swaps or renderer access.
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
// Both change maps stay read-only during gathering. The following update
// kernel may overwrite this partition's old changes after activity is frozen.
__device__ static bool gatherTileActivity(const uint32_t* own_dirty, const uint32_t* prev_dirty,
                                          uint32_t tile_id, uint32_t tile_phase,
                                          uint32_t tx, uint32_t ty, uint32_t tz,
                                          uint32_t prev_tiles_x, uint32_t prev_tiles_y,
                                          uint32_t prev_tiles_z) {
    if (own_dirty[tile_id >> 5] & (1u << (tile_id & 31)))
        return true;

    // Phase 0 gathers {-1,0}; phase 1 gathers {0,1} on each axis.
    // At the shell, clamp the missing neighbor to its valid overlapping partner.
    // Duplicating that bit does not change whether any neighbor is dirty.
    const uint32_t back = tile_phase ^ 1; // 1 for phase 0, else 0.
    const uint32_t stride_x = prev_tiles_y * prev_tiles_z;
    const uint32_t stride_y = prev_tiles_z;
    const uint32_t x0 = (tx >= back ? tx - back : 0u) * stride_x;
    const uint32_t x1 = min(tx + tile_phase, prev_tiles_x - 1) * stride_x;
    const uint32_t y0 = (ty >= back ? ty - back : 0u) * stride_y;
    const uint32_t y1 = min(ty + tile_phase, prev_tiles_y - 1) * stride_y;
    const uint32_t z0 = tz >= back ? tz - back : 0u;
    const uint32_t z1 = min(tz + tile_phase, prev_tiles_z - 1);
    const uint32_t neighbor_ids[8] = {
        x0 + y0 + z0, x0 + y0 + z1,
        x0 + y1 + z0, x0 + y1 + z1,
        x1 + y0 + z0, x1 + y0 + z1,
        x1 + y1 + z0, x1 + y1 + z1
    };

    #pragma unroll
    for (unsigned i = 0; i < 8; ++i) {
        const uint32_t id = neighbor_ids[i];
        if (prev_dirty[id >> 5] & (1u << (id & 31)))
            return true;
    }
    return false;
}

__global__ static void gatherActiveTiles(DeviceWorldView buffers, uint32_t tile_count,
                                         uint32_t tile_phase) {
    const uint32_t tile_id = blockIdx.x * blockDim.x + threadIdx.x;
    if (tile_id >= tile_count) return;
    uint32_t tx, ty, tz;
    tileCoords(tile_id, buffers.tilesY(tile_phase), buffers.tilesZ(tile_phase), tx, ty, tz);
    const uint32_t prev_phase = tile_phase ^ 1;
    const bool active = gatherTileActivity(
        tile_phase == 0 ? buffers.phase0_dirty_next : buffers.phase1_dirty_next,
        tile_phase == 0 ? buffers.phase1_dirty_next : buffers.phase0_dirty_next,
        tile_id, tile_phase, tx, ty, tz, buffers.tilesX(prev_phase),
        buffers.tilesY(prev_phase), buffers.tilesZ(prev_phase));
    const unsigned ballot = __ballot_sync(0xffffffffu, active);
    if ((threadIdx.x & 31u) == 0)
        buffers.active[tile_id >> 5] = ballot;
}
#endif

#if !defined(MEEP_WORLD_DOUBLE_BUFFER) || (MEEP_FEATURE_AGE && defined(MEEP_FEATURE_DIRTY))
__device__ __forceinline__ static uint64_t tileToBits(const CubeTile& tile) {
    uint64_t bits;
    memcpy(&bits, &tile, sizeof(bits));
    return bits;
}
#endif

// One tile step: (AGE) aging and lifecycles first, then the face transition.
__device__ __forceinline__ static CubeTile advanceTile(DeviceLUTView lut, CubeTile tile,
                                                      uint32_t face_phase MEEP_AGE_PARAM) {
#if MEEP_FEATURE_AGE
    // Ages only move on aging ticks, and a lifecycle can only expire right after
    // an increment (the LUT resets ages to 0 when it changes an element), so
    // other ticks skip aging entirely. Uniform per launch: no divergence.
    if (age_step) tile = ageTile(tile, true);
#endif
    return stateTransition(lut, tile, face_phase);
}

#if MEEP_FEATURE_AGE && defined(MEEP_FEATURE_DIRTY) && !defined(MEEP_FEATURE_TILEMAJOR)
// AGE dirty rule: any byte changed (aging, movement, element) or a cell can
// still age or transform. Aging happens only every AGE_TICK_PERIOD ticks, so
// an unchanged but unsettled tile must stay awake for the next aging tick.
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

// First tick of phase p: assemble tile `tile_id` from the newest copies of its
// cells. Cells covered by phase q = p^1 come from tiles[q]; padding cells that
// q does not cover were last written by phase p itself, so they come from this
// tile's own previous bytes in tiles[p].
//
// Per axis, p-tile t overlaps q-tiles t-q (its low half) and t+p (its high half),
// and cell c of the p-tile is byte 7-c of its source tile. The low source is
// missing when q == 1 and t == 0; the high one when t+p is past q's grid.
// Unsigned wrap keeps base+stride exact even when the unused low source underflows.
//
// Takes plain values: a reference to the kernel's DeviceWorldView parameter
// makes nvcc copy the whole struct to local memory in every thread.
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
                                  uint32_t face_phase MEEP_AGE_PARAM) {
    const uint32_t tile_id = blockIdx.x * blockDim.x + threadIdx.x;
    // No early return: every lane must reach the warp ballot below.
    const bool in_range = tile_id < tile_count;
#ifdef MEEP_FEATURE_DIRTY
    // Inactive tiles are already current in tiles[tile_phase]: none of their
    // cells changed since this phase last wrote them. Skip reads and writes.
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
        const CubeTile next_tile = advanceTile(lut, tile, face_phase MEEP_AGE_ARG);
        const uint64_t after = tileToBits(next_tile);
        // The gather tick must write: tiles[tile_phase] may hold stale cells.
        if (face_phase == 0 || after != before)
            storeTileBits(own, tile_id, after);
#ifdef MEEP_FEATURE_DIRTY
        // Full-byte compare, not material-only operator==: skipping a tile
        // relies on tiles[p] being current, so state-only changes (AGE moves
        // ages with their cells) must also wake the overlapping tiles.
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
#elif defined(MEEP_FEATURE_1WORLDBUF)
// In place: a phase's tiles are disjoint and each thread reads its 8 cells
// before writing them, so no thread observes another's partial update.
__global__ static void updateTile(DeviceWorldView buffers, DeviceLUTView lut,
                                  uint32_t tile_count, uint32_t tile_phase,
                                  uint32_t face_phase MEEP_AGE_PARAM) {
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
        // Partition origins are padded coordinates; expose visible-world origins.
        const Coord origin(static_cast<int>(2 * tx + tile_phase) - 1,
                           static_cast<int>(2 * ty + tile_phase) - 1,
                           static_cast<int>(2 * tz + tile_phase) - 1);
        const CubeTile tile = buffers.readTile(origin);
        const CubeTile next_tile = advanceTile(lut, tile, face_phase MEEP_AGE_ARG);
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
#else
__global__ static void updateTile(DeviceWorldView buffers, DeviceLUTView lut,
                                  uint32_t tile_count, uint32_t tile_phase,
                                  uint32_t face_phase MEEP_AGE_PARAM) {
    const uint32_t tile_id = blockIdx.x * blockDim.x + threadIdx.x;
    if (tile_id >= tile_count)
        return;

    uint32_t tx, ty, tz;
    tileCoords(tile_id, buffers.tilesY(tile_phase), buffers.tilesZ(tile_phase), tx, ty, tz);

    // Partition origins are padded coordinates; expose visible-world origins.
    const Coord origin(static_cast<int>(2 * tx + tile_phase) - 1,
                       static_cast<int>(2 * ty + tile_phase) - 1,
                       static_cast<int>(2 * tz + tile_phase) - 1);

#ifdef MEEP_FEATURE_DIRTY
    uint32_t* dirty_next = tile_phase == 0 ? buffers.phase0_dirty_next : buffers.phase1_dirty_next;
    const uint32_t word_idx = tile_id >> 5;
    const bool active = buffers.checkTileDirty(tile_id);
#endif

    const CubeTile tile = buffers.readTile(origin);
#ifdef MEEP_FEATURE_DIRTY
    const CubeTile next_tile = active ? advanceTile(lut, tile, face_phase MEEP_AGE_ARG) : tile;
#else
    const CubeTile next_tile = advanceTile(lut, tile, face_phase MEEP_AGE_ARG);
#endif
    // Sleeping tiles still carry their complete Cell state into the next buffer.
    buffers.writeTile(origin, next_tile);

#ifdef MEEP_FEATURE_DIRTY
#if MEEP_FEATURE_AGE
    // Inactive tiles are settled and unchanged by construction.
    const bool dirty = active && tileDirty(tile, next_tile);
#else
    const bool dirty = next_tile != tile;
#endif
    const unsigned ballot = __ballot_sync(0xffffffffu, dirty);
    if ((threadIdx.x & 31u) == 0) {
        if (face_phase == 0)
            dirty_next[word_idx] = ballot;
        else
            dirty_next[word_idx] |= ballot;
    }
#endif
}
#endif // buffer model

__device__ static CubeTile stateTransition(DeviceLUTView lut, CubeTile tile, uint32_t face_phase) {
    // Start from the input so unpacked faces only overwrite their own cells.
    CubeTile next_tile = tile;

    if (face_phase == 0) { // X faces
        const FaceETile face_0 = packFace(tile, 2, 3, 0, 1);
        const FaceETile face_1 = packFace(tile, 6, 7, 4, 5);

#if MEEP_FEATURE_AGE
        unpackAgeFace(
            lut.lookupAge(face_0),
            tile, next_tile, 2, 3, 0, 1);

        unpackAgeFace(
            lut.lookupAge(face_1),
            tile, next_tile, 6, 7, 4, 5);
#else
        unpackFace(
            lut.lookup(face_0),
            next_tile, 2, 3, 0, 1);

        unpackFace(
            lut.lookup(face_1),
            next_tile, 6, 7, 4, 5);
#endif

    } else { // Z faces
        const FaceETile face_0 = packFace(tile, 3, 7, 1, 5);
        const FaceETile face_1 = packFace(tile, 2, 6, 0, 4);

#if MEEP_FEATURE_AGE
        unpackAgeFace(
            lut.lookupAge(face_0),
            tile, next_tile, 3, 7, 1, 5);

        unpackAgeFace(
            lut.lookupAge(face_1),
            tile, next_tile, 2, 6, 0, 4);
#else
        unpackFace(
            lut.lookup(face_0),
            next_tile, 3, 7, 1, 5);

        unpackFace(
            lut.lookup(face_1),
            next_tile, 2, 6, 0, 4);
#endif
    }

    return next_tile;
}
