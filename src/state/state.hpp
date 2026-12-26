#pragma once

#include "extra/cuda_compat.hpp"
#include "lut.hpp"

#include <cuda_runtime.h>
#include <cstddef>
#include <cstdint>
#include <tuple>
#include <type_traits>
#include <vector>
#include <glm/vec3.hpp>

// Buffer model: one row-major buffer updated in place (default), or
// TILEMAJOR (one tile-major buffer per tile phase).
#ifdef MEEP_FEATURE_1WORLDBUF
#error "1WORLDBUF is now the default row-major model; drop it from FEATURES"
#endif

// DIRTY sleeps tiles that did not change; a random transition can change an
// unchanged tile. Supporting both needs a per-LUT-entry "random" bit that keeps
// such tiles awake (see experiments/tick_ncu/HANDOFF.md); until then DIRTY
// would have to wake every tile, which is pure overhead.
#if defined(MEEP_FEATURE_DIRTY) && MEEP_FEATURE_PROBABILITY
#error "DIRTY with PROBABILITY is not supported yet; drop one from FEATURES"
#endif

using dim = std::size_t;
using Coord = glm::ivec3;

enum class Element : std::uint8_t {
  AIR = 0, WATER = 1, EARTH = 2, LAVA = 3,
  NATURE = 4, STEAM = 5, FIRE = 6, ACID = 7,
  ICE = 8, HOTAIR = 9, EXPLOSION = 10, SAND = 11,
  BOMB = 12, BLOCK = 13, EMITTER = 14, VOID = 15
};
inline constexpr std::size_t ELEMENT_COUNT = 16;

struct Cell {
  Element elem: 4;
  std::uint8_t state: 4;
};

struct alignas(8) CubeTile {
  Cell cells[8];
  MEEP_HOST_DEVICE bool isAir() const noexcept;
#ifdef MEEP_FEATURE_DIRTY
  // Equality compares material IDs only; reserved state bits are ignored.
  MEEP_HOST_DEVICE
  bool operator==(const CubeTile& other) const noexcept;
  MEEP_HOST_DEVICE
  bool operator!=(const CubeTile& other) const noexcept;
#endif
};
static_assert(sizeof(Cell) == 1);

#if MEEP_FEATURE_AGE
// Ages each cell (saturating) if age_step, then applies lifecycles.
// SWAR: assumes cell byte = age << 4 | element.
MEEP_DEVICE CubeTile ageTile(CubeTile tile, bool age_step, std::uint32_t random_key = 0) noexcept;
// True when every cell is at MAX_CELL_AGE with no lifecycle.
MEEP_DEVICE bool tileSettled(const CubeTile& tile) noexcept;
#endif
static_assert(sizeof(CubeTile) == 8 * sizeof(Cell));

// 32-bit indices (no 64-bit GPU divide); WorldState guarantees they fit.
struct DeviceWorldView {
#ifdef MEEP_FEATURE_TILEMAJOR
  // tiles[p]: phase p's tiles, 8 bytes each, cell order (dx<<2)|(dy<<1)|dz.
  // live_phase names the newest buffer.
  Cell* tiles[2];
  std::uint32_t live_phase;
#else
  // Row-major padded, updated in place.
  Cell* cells;
#endif
  std::uint32_t n_pad, m_pad, k_pad;
#ifdef MEEP_FEATURE_DIRTY
  uint32_t* active;
  uint32_t* phase0_dirty_next;
  uint32_t* phase1_dirty_next;

  // Reads the frozen activity bitmap.
  MEEP_DEVICE
  bool checkTileDirty(std::uint32_t tile_id) const noexcept;
#endif

  MEEP_HOST_DEVICE std::uint32_t tilesX(std::uint32_t phase) const noexcept { return (n_pad - phase) / 2; }
  MEEP_HOST_DEVICE std::uint32_t tilesY(std::uint32_t phase) const noexcept { return (m_pad - phase) / 2; }
  MEEP_HOST_DEVICE std::uint32_t tilesZ(std::uint32_t phase) const noexcept { return (k_pad - phase) / 2; }
  MEEP_HOST_DEVICE std::uint32_t tileCount(std::uint32_t phase) const noexcept {
    return tilesX(phase) * tilesY(phase) * tilesZ(phase);
  }
#ifdef MEEP_FEATURE_TILEMAJOR
  // Padded coords -> offset in tiles[phase]; false if no tile of phase covers it.
  MEEP_HOST_DEVICE
  bool tileMajorIndex(std::uint32_t phase, std::uint32_t xp, std::uint32_t yp,
                      std::uint32_t zp, std::uint32_t& idx) const noexcept;
  // Buffer holding the newest copy of a padded cell; nullptr if neither phase covers it.
  MEEP_DEVICE
  Cell* locate(std::uint32_t xp, std::uint32_t yp, std::uint32_t zp,
               std::uint32_t& idx) const noexcept;
#endif

  // Phase whose tiles hold the newest copy of every visible cell. Row-major
  // builds have one copy; phase 1 skips most of the shell.
  MEEP_HOST_DEVICE std::uint32_t livePhase() const noexcept {
#ifdef MEEP_FEATURE_TILEMAJOR
    return live_phase;
#else
    return 1;
#endif
  }
  // Visible coords of a tile's first cell (-1 is the shell).
  MEEP_HOST_DEVICE
  Coord tileOrigin(std::uint32_t phase, std::uint32_t tile_id) const noexcept;

  MEEP_HOST_DEVICE std::uint32_t visibleN() const noexcept { return n_pad - 2; }
  MEEP_HOST_DEVICE std::uint32_t visibleM() const noexcept { return m_pad - 2; }
  MEEP_HOST_DEVICE std::uint32_t visibleK() const noexcept { return k_pad - 2; }
  MEEP_HOST_DEVICE std::uint32_t size() const noexcept {
    return visibleN() * visibleM() * visibleK();
  }

  // False for the shell.
  MEEP_HOST_DEVICE bool isVisible(Coord c) const noexcept {
    return static_cast<std::uint32_t>(c.x) < visibleN() &&
           static_cast<std::uint32_t>(c.y) < visibleM() &&
           static_cast<std::uint32_t>(c.z) < visibleK();
  }

  // Visible coords (-1 / size reach the shell) -> row-major padded index.
  MEEP_HOST_DEVICE
  std::uint32_t index(std::uint32_t x, std::uint32_t y, std::uint32_t z) const noexcept;
  MEEP_HOST_DEVICE
  Coord coord(std::uint32_t ind) const noexcept {
    const std::uint32_t visible_m = visibleM(), visible_k = visibleK();
    const std::uint32_t row = ind / visible_k;
    return Coord(static_cast<int>(row / visible_m),
                 static_cast<int>(row % visible_m),
                 static_cast<int>(ind % visible_k));
  }
  // Kernels only; host code uses uploadWorld/downloadWorld.
  MEEP_DEVICE Cell readCell(std::uint32_t x, std::uint32_t y,
                            std::uint32_t z) const noexcept;
  MEEP_DEVICE Cell readCell(Coord c) const noexcept;
  MEEP_DEVICE CubeTile readTile(std::uint32_t x, std::uint32_t y,
                                std::uint32_t z) const noexcept;
  MEEP_DEVICE CubeTile readTile(Coord c) const noexcept;
  MEEP_DEVICE CubeTile readTile(std::uint32_t phase, std::uint32_t tile_id) const noexcept;
  MEEP_DEVICE void writeCell(std::uint32_t x, std::uint32_t y,
                             std::uint32_t z, Cell cell) const noexcept;
  MEEP_DEVICE void writeCell(Coord c, Cell cell) const noexcept;
  MEEP_DEVICE void writeTile(std::uint32_t x, std::uint32_t y,
                             std::uint32_t z, const CubeTile& tile) const noexcept;
  MEEP_DEVICE void writeTile(Coord c, const CubeTile& tile) const noexcept;
};
static_assert(std::is_trivially_copyable_v<DeviceWorldView>);

struct WorldState {
  dim n, m, k;
  std::size_t n_pad, m_pad, k_pad;
  // Host mirror, always row-major padded (see paddedIndex).
  Cell* world;
#ifdef MEEP_FEATURE_TILEMAJOR
  Cell* d_tiles[2];
  // Phase updated by the last updateWorld; published by swapBuffers.
  std::uint32_t pending_phase;
#else
  Cell* d_world;
#endif
  // Passed to kernels by value; TILEMAJOR swapBuffers updates live_phase.
  DeviceWorldView device_view;
  cudaStream_t world_tick_stream;
#ifdef MEEP_FEATURE_DIRTY
  // Shared frozen activity for the current partition's x/z pair.
  uint32_t* d_active;
  uint32_t* d_phase0_dirty_next;
  uint32_t* d_phase1_dirty_next;
#endif

  static std::tuple<size_t, size_t, size_t> validateWorldFile(const char* f);
  WorldState(std::tuple<size_t, size_t, size_t> dims);
  WorldState(size_t n, size_t m, size_t k);
  WorldState(const char* f);
  ~WorldState();
  WorldState(const WorldState&) = delete;
  WorldState& operator=(const WorldState&) = delete;
  size_t index(size_t x, size_t y, size_t z) const;
  size_t index(Coord c) const;
  Cell& operator()(Coord c);
  const Cell& operator()(Coord c) const;
  size_t unPaddedIndex(size_t x, size_t y, size_t z) const;
  size_t paddedIndex(size_t x, size_t y, size_t z) const;
  DeviceWorldView deviceView() const;
  // Host mirror <-> GPU in any layout; download returns the newest state, row-major padded.
  void uploadWorld();
  void downloadWorld(std::vector<Cell>& out) const;
#ifdef MEEP_FEATURE_DIRTY
  // Call on even ticks (incl. 0) before updateWorld.
  void updateActiveTiles(std::size_t tick);
#endif
  void updateWorld(std::size_t tick, LUT& lut);
  void waitForTick();
#ifdef MEEP_FEATURE_TILEMAJOR
  // After waitForTick: publish the phase written by the last updateWorld.
  void swapBuffers();
#endif

private:
  // Frees every owned resource; safe on partially constructed objects.
  void release() noexcept;
};
