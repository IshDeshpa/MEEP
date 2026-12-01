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
__global__ static void gatherActiveTiles(DeviceWorldView buffers,
                                         size_t tiles_y, size_t tiles_z,
                                         size_t tile_count, size_t tile_phase);
#endif
__device__ static CubeTile stateTransition(DeviceLUTView lut, CubeTile tile, size_t face_phase);
__global__ static void updateTile(DeviceWorldView buffers, DeviceLUTView lut,
                           size_t tiles_y, size_t tiles_z, size_t tile_count,
                           size_t tile_phase, size_t face_phase);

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
      n_pad(0), m_pad(0), k_pad(0), world(nullptr), d_curr(nullptr),
      d_next(nullptr), device_view{}, world_tick_stream(nullptr)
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
    const size_t max_coordinate =
        static_cast<size_t>(std::numeric_limits<std::ptrdiff_t>::max());
    if (n_pad > max_coordinate || m_pad > max_coordinate ||
        k_pad > max_coordinate) {
        throw std::overflow_error("Padded dimensions exceed signed coordinate range");
    }
    if (n_pad > max / m_pad ||
        n_pad * m_pad > max / k_pad ||
        n_pad * m_pad * k_pad > max / sizeof(Cell)) {
        throw std::overflow_error("Padded world allocation size overflows");
    }
    const size_t cell_count = n_pad * m_pad * k_pad;
    const size_t bytes = cell_count * sizeof(Cell);

#ifdef MEEP_FEATURE_DIRTY
    const size_t phase0_tiles = (n_pad / 2) * (m_pad / 2) * (k_pad / 2);
    const size_t phase1_tiles = ((n_pad - 1) / 2) * ((m_pad - 1) / 2) * ((k_pad - 1) / 2);
    const size_t phase0_bytes = ((phase0_tiles + 31) / 32) * sizeof(uint32_t);
    const size_t phase1_bytes = ((phase1_tiles + 31) / 32) * sizeof(uint32_t);
    // Two worlds, one shared active map (largest grid), and two change maps.
    if (bytes > max / 2 || phase0_bytes > (max - 2 * bytes) / 2 ||
        phase1_bytes > max - 2 * bytes - 2 * phase0_bytes) {
        throw std::overflow_error("World and dirty bitmap allocation size overflows");
    }
    const size_t required_bytes = 2 * bytes + 2 * phase0_bytes + phase1_bytes;
    size_t free_bytes, total_bytes;
    CUDA_CHECK(cudaMemGetInfo(&free_bytes, &total_bytes));
    if (required_bytes > free_bytes) {
        throw std::runtime_error(
            "Insufficient free GPU memory for world buffers and dirty bitmaps");
    }
#else
    size_t free_bytes, total_bytes;
    CUDA_CHECK(cudaMemGetInfo(&free_bytes, &total_bytes));
    if (bytes > free_bytes / 2) {
        throw std::runtime_error(
            "Insufficient free GPU memory for both padded world buffers");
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
        CUDA_CHECK(cudaMalloc(&d_curr, bytes));
        CUDA_CHECK(cudaMalloc(&d_next, bytes));
#ifdef MEEP_FEATURE_DIRTY
        CUDA_CHECK(cudaMalloc(&d_active, phase0_bytes));
        CUDA_CHECK(cudaMalloc(&d_phase0_dirty_next, phase0_bytes));
        CUDA_CHECK(cudaMalloc(&d_phase1_dirty_next, phase1_bytes));
        CUDA_CHECK(cudaMemset(d_active, 0, phase0_bytes));
        // Both partitions must run on their first visit, even if the other is static.
        CUDA_CHECK(cudaMemset(d_phase0_dirty_next, 0xff, phase0_bytes));
        CUDA_CHECK(cudaMemset(d_phase1_dirty_next, 0xff, phase1_bytes));
#endif
        CUDA_CHECK(cudaMemcpy(d_curr, initial.get(), bytes, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_next, initial.get(), bytes, cudaMemcpyHostToDevice));
    } catch (...) {
        // Construction failure does not run the destructor.
#ifdef MEEP_FEATURE_DIRTY
        if (d_active) cudaFree(d_active);
        if (d_phase0_dirty_next) cudaFree(d_phase0_dirty_next);
        if (d_phase1_dirty_next) cudaFree(d_phase1_dirty_next);
        d_active = d_phase0_dirty_next = d_phase1_dirty_next = nullptr;
#endif
        if (d_next) cudaFree(d_next);
        if (d_curr) cudaFree(d_curr);
        if (world_tick_stream) cudaStreamDestroy(world_tick_stream);
        d_next = nullptr;
        d_curr = nullptr;
        world_tick_stream = nullptr;
        throw;
    }
    world = initial.release();
#ifdef MEEP_FEATURE_DIRTY
    device_view = {d_curr, d_next, n_pad, m_pad, k_pad,
                   d_active, d_phase0_dirty_next, d_phase1_dirty_next};
#else
    device_view = {d_curr, d_next, n_pad, m_pad, k_pad};
#endif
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
    CUDA_CHECK(cudaMemcpy(d_curr, world, n_pad * m_pad * k_pad * sizeof(Cell), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_next, world, n_pad * m_pad * k_pad * sizeof(Cell), cudaMemcpyHostToDevice));
}

WorldState::~WorldState() {
    delete[] world;
    cudaFree(d_curr);
    cudaFree(d_next);
    cudaStreamDestroy(world_tick_stream);
#ifdef MEEP_FEATURE_DIRTY
    cudaFree(d_active);
    cudaFree(d_phase0_dirty_next);
    cudaFree(d_phase1_dirty_next);
#endif
}

size_t WorldState::index(size_t x, size_t y, size_t z) const {
    return device_view.index(static_cast<std::ptrdiff_t>(x),
                              static_cast<std::ptrdiff_t>(y),
                              static_cast<std::ptrdiff_t>(z));
}

size_t WorldState::index(Coord c) const {
    if (c.x < -1 || c.y < -1 || c.z < -1 ||
        static_cast<std::ptrdiff_t>(c.x) > static_cast<std::ptrdiff_t>(n) ||
        static_cast<std::ptrdiff_t>(c.y) > static_cast<std::ptrdiff_t>(m) ||
        static_cast<std::ptrdiff_t>(c.z) > static_cast<std::ptrdiff_t>(k)) {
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
    std::swap(d_curr, d_next); // swap in-CPU copies
#ifdef MEEP_FEATURE_DIRTY
    device_view = {d_curr, d_next, n_pad, m_pad, k_pad,
                   d_active, d_phase0_dirty_next, d_phase1_dirty_next};
#else
    device_view = {d_curr, d_next, n_pad, m_pad, k_pad};
#endif
}

DeviceWorldView WorldState::deviceView() const {
    return device_view;
}

#ifdef MEEP_FEATURE_DIRTY
void WorldState::updateActiveTiles(std::size_t tick) {
    if (tick & 1) return; // Activity stays fixed for both x/z orientations.
    const size_t tile_phase = (tick >> 1) & 1;
    const size_t tiles_x = (n_pad - tile_phase) / 2;
    const size_t tiles_y = (m_pad - tile_phase) / 2;
    const size_t tiles_z = (k_pad - tile_phase) / 2;
    const size_t tile_count = tiles_x * tiles_y * tiles_z;
    if (tile_count == 0)
        return;

    const size_t blocks = 1 + (tile_count - 1) / THREADS_PER_BLOCK;
    gatherActiveTiles<<<blocks, THREADS_PER_BLOCK, 0, world_tick_stream>>>(
        device_view, tiles_y, tiles_z, tile_count, tile_phase);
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
bool DeviceWorldView::checkTileDirty(size_t tile_id) const noexcept {
    return (active[tile_id >> 5] & (1u << (tile_id & 31))) != 0;
}
#endif

// DeviceWorldView: padded indexing and tile access.
__host__ __device__
std::size_t DeviceWorldView::index(std::size_t x, std::size_t y,
                                  std::size_t z) const noexcept {
    return static_cast<std::size_t>(z + 1) +
           k_pad * (static_cast<std::size_t>(y + 1) +
                    m_pad * static_cast<std::size_t>(x + 1));
}

__host__ __device__
Cell DeviceWorldView::readCell(std::size_t x, std::size_t y,
                               std::size_t z) const noexcept {
#ifdef __CUDA_ARCH__
    return curr[index(x, y, z)];
#else
    Cell c;
    cudaMemcpy(&c, &curr[index(x, y, z)], sizeof(Cell), cudaMemcpyDeviceToHost);
    return c;
#endif
}

__host__ __device__
Cell DeviceWorldView::readCell(Coord c) const noexcept {
    return readCell(static_cast<std::size_t>(c.x),
                    static_cast<std::size_t>(c.y),
                    static_cast<std::size_t>(c.z));
}

__host__ __device__
CubeTile DeviceWorldView::readTile(std::size_t x, std::size_t y,
                                   std::size_t z) const noexcept {
    CubeTile tile;
    const auto base = index(x, y, z);
    for (unsigned c = 0; c < 8; ++c) {
        const std::size_t dx = (c >> 2) & 1;
        const std::size_t dy = (c >> 1) & 1;
        const std::size_t dz = c & 1;

        const std::size_t ind = base + m_pad * k_pad * dx + k_pad * dy + dz;
#ifdef __CUDA_ARCH__
        tile.cells[c] = curr[ind];
#else
        cudaMemcpy(&tile.cells[c], &curr[ind], sizeof(Cell), cudaMemcpyDeviceToHost);
#endif
    }
    return tile;
}

__host__ __device__
CubeTile DeviceWorldView::readTile(Coord c) const noexcept {
    return readTile(static_cast<std::size_t>(c.x),
                   static_cast<std::size_t>(c.y),
                   static_cast<std::size_t>(c.z));
}

__host__ __device__
void DeviceWorldView::writeCell(std::size_t x, std::size_t y,
                                std::size_t z, const Cell cell) const noexcept {
#ifdef __CUDA_ARCH__
    next[index(x, y, z)] = cell;
#else
    Cell c;
    cudaMemcpy(&next[index(x, y, z)], &cell, sizeof(Cell), cudaMemcpyHostToDevice);
#endif
}

__host__ __device__
void DeviceWorldView::writeCell(Coord c, Cell cell) const noexcept {
    writeCell(static_cast<std::size_t>(c.x),
                static_cast<std::size_t>(c.y),
                static_cast<std::size_t>(c.z), cell);
}

__host__ __device__
void DeviceWorldView::writeTile(std::size_t x, std::size_t y,
                                std::size_t z,
                                const CubeTile& tile) const noexcept {
    const auto base = index(x, y, z);
    for (unsigned c = 0; c < 8; ++c) {
        const std::size_t dx = (c >> 2) & 1;
        const std::size_t dy = (c >> 1) & 1;
        const std::size_t dz = c & 1;
        const std::size_t ind = base + m_pad * k_pad * dx + k_pad * dy + dz;
#ifdef __CUDA_ARCH__
        next[ind] = tile.cells[c];
#else
        cudaMemcpy(&next[ind], &tile.cells[c], sizeof(Cell), cudaMemcpyHostToDevice);
#endif
    }
}

__host__ __device__
void DeviceWorldView::writeTile(Coord c, const CubeTile& tile) const noexcept {
    writeTile(static_cast<std::size_t>(c.x),
            static_cast<std::size_t>(c.y),
            static_cast<std::size_t>(c.z), tile);
}

void WorldState::updateWorld(std::size_t tick, LUT& lut) {
    const size_t tile_phase = (tick >> 1) & 1; // Partition origin offset: 0 or 1.
    const size_t tiles_x = (n_pad - tile_phase) / 2;
    const size_t tiles_y = (m_pad - tile_phase) / 2;
    const size_t tiles_z = (k_pad - tile_phase) / 2;
    const size_t tile_count = tiles_x * tiles_y * tiles_z;
    const size_t face_phase = tick & 1; // 0: x faces, 1: z faces.

    if (tile_count == 0)
        return;

    const size_t blocks = 1 + (tile_count - 1) / THREADS_PER_BLOCK;
    updateTile<<<blocks, THREADS_PER_BLOCK, 0, world_tick_stream>>>(
        device_view, lut.deviceView(), tiles_y, tiles_z, tile_count,
        tile_phase, face_phase);
    CUDA_CHECK(cudaGetLastError()); // Checks submission, not GPU completion.
}

void WorldState::waitForTick() {
    // Complete this world's update before buffer swaps or renderer access.
    CUDA_CHECK(cudaStreamSynchronize(world_tick_stream));
}

// GPU update kernel and state transition.

#ifdef MEEP_FEATURE_DIRTY
// Both change maps stay read-only during gathering. The following update
// kernel may overwrite this partition's old changes after activity is frozen.
__device__ static bool gatherTileActivity(DeviceWorldView buffers, size_t tile_phase,
                                          size_t tx, size_t ty, size_t tz) {
    const size_t tiles_y = (buffers.m_pad - tile_phase) / 2;
    const size_t tiles_z = (buffers.k_pad - tile_phase) / 2;
    const size_t tile_id = (tx * tiles_y + ty) * tiles_z + tz;
    const uint32_t* dirty_next = tile_phase == 0 ? buffers.phase0_dirty_next : buffers.phase1_dirty_next;
    if (dirty_next[tile_id >> 5] & (1u << (tile_id & 31)))
        return true;

    const size_t prev_phase = tile_phase ^ 1;
    const size_t prev_tiles_x = (buffers.n_pad - prev_phase) / 2;
    const size_t prev_tiles_y = (buffers.m_pad - prev_phase) / 2;
    const size_t prev_tiles_z = (buffers.k_pad - prev_phase) / 2;
    const uint32_t* prev_phase_dirty = tile_phase == 0 ? buffers.phase1_dirty_next : buffers.phase0_dirty_next;
    // Phase 0 gathers {-1,0}; phase 1 gathers {0,1} on each axis.
    // At the shell, clamp the missing neighbor to its valid overlapping partner.
    // Duplicating that bit does not change whether any neighbor is dirty.
    const int offset = tile_phase == 0 ? -1 : 0;
    const size_t stride_x = prev_tiles_y * prev_tiles_z;
    const size_t stride_y = prev_tiles_z;
    const size_t x0 = size_t(max(int(tx) + offset, 0)) * stride_x;
    const size_t x1 = min(tx + tile_phase, prev_tiles_x - 1) * stride_x;
    const size_t y0 = size_t(max(int(ty) + offset, 0)) * stride_y;
    const size_t y1 = min(ty + tile_phase, prev_tiles_y - 1) * stride_y;
    const size_t z0 = size_t(max(int(tz) + offset, 0));
    const size_t z1 = min(tz + tile_phase, prev_tiles_z - 1);
    const size_t neighbor_ids[8] = {
        x0 + y0 + z0, x0 + y0 + z1,
        x0 + y1 + z0, x0 + y1 + z1,
        x1 + y0 + z0, x1 + y0 + z1,
        x1 + y1 + z0, x1 + y1 + z1
    };

    #pragma unroll
    for (unsigned i = 0; i < 8; ++i) {
        const size_t id = neighbor_ids[i];
        if (prev_phase_dirty[id >> 5] & (1u << (id & 31)))
            return true;
    }
    return false;
}

__global__ static void gatherActiveTiles(DeviceWorldView buffers,
                                         size_t tiles_y, size_t tiles_z,
                                         size_t tile_count, size_t tile_phase) {
    const size_t tile_id = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (tile_id >= tile_count) return;
    const size_t tz = tile_id % tiles_z;
    const size_t ty = (tile_id / tiles_z) % tiles_y;
    const size_t tx = tile_id / (tiles_z * tiles_y);
    const bool active = gatherTileActivity(buffers, tile_phase, tx, ty, tz);
    const unsigned ballot = __ballot_sync(0xffffffffu, active);
    if ((threadIdx.x & 31u) == 0)
        buffers.active[tile_id >> 5] = ballot;
}
#endif

__global__ static void updateTile(DeviceWorldView buffers, DeviceLUTView lut,
                           size_t tiles_y, size_t tiles_z, size_t tile_count,
                           size_t tile_phase, size_t face_phase) {
    const size_t tile_id = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (tile_id >= tile_count)
        return;

    // Coordinates in the tile grid: z changes fastest, then y, then x.
    const size_t tz = tile_id % tiles_z;
    const size_t ty = (tile_id / tiles_z) % tiles_y;
    const size_t tx = tile_id / (tiles_z * tiles_y);

    // Partition origins are padded coordinates; expose visible-world origins.
    const auto x = static_cast<std::ptrdiff_t>(2 * tx + tile_phase) - 1;
    const auto y = static_cast<std::ptrdiff_t>(2 * ty + tile_phase) - 1;
    const auto z = static_cast<std::ptrdiff_t>(2 * tz + tile_phase) - 1;

#ifdef MEEP_FEATURE_DIRTY
    uint32_t* dirty_next = tile_phase == 0 ? buffers.phase0_dirty_next : buffers.phase1_dirty_next;
    const size_t word_idx = tile_id >> 5;
    const bool active = buffers.checkTileDirty(tile_id);
#endif

    const CubeTile tile = buffers.readTile(x, y, z);
#ifdef MEEP_FEATURE_DIRTY
    const CubeTile next_tile = active ? stateTransition(lut, tile, face_phase) : tile;
#else
    const CubeTile next_tile = stateTransition(lut, tile, face_phase);
#endif
    // Sleeping tiles still carry their complete Cell state into the next buffer.
    buffers.writeTile(x, y, z, next_tile);

#ifdef MEEP_FEATURE_DIRTY
    const bool dirty = next_tile != tile;
    const unsigned ballot = __ballot_sync(0xffffffffu, dirty);
    if ((threadIdx.x & 31u) == 0) {
        if (face_phase == 0)
            dirty_next[word_idx] = ballot;
        else
            dirty_next[word_idx] |= ballot;
    }
#endif

    // Uncovered cells are padding only and retain their initialized BLOCK value.
    // TODO: swap buffers after completion. LUT calls are still placeholders.
}


__device__ static CubeTile stateTransition(DeviceLUTView lut, CubeTile tile, size_t face_phase) {
    CubeTile next_tile = tile; // Keep reserved state bits initialized.
    FaceETile face_0, face_1;

    if (face_phase == 0) { // x faces
        face_0 = packFace(tile, 2, 3, 0, 1);
        face_1 = packFace(tile, 6, 7, 4, 5);
        face_0 = lut.lookup(face_0);
        face_1 = lut.lookup(face_1);
        unpackFace(face_0, next_tile, 2, 3, 0, 1);
        unpackFace(face_1, next_tile, 6, 7, 4, 5);
    } else {              // z faces
        face_0 = packFace(tile, 3, 7, 1, 5);
        face_1 = packFace(tile, 2, 6, 0, 4);
        face_0 = lut.lookup(face_0);
        face_1 = lut.lookup(face_1);
        unpackFace(face_0, next_tile, 3, 7, 1, 5);
        unpackFace(face_1, next_tile, 2, 6, 0, 4);
    }
    return next_tile;
}
