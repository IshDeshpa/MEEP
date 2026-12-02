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

// World buffer models (pick at most one flag; neither = default ping-pong):
// - MEEP_FEATURE_TILEMAJOR: one tile-major buffer per tile phase.
// - MEEP_FEATURE_1WORLDBUF: one row-major buffer, tiles updated in place.
#if defined(MEEP_FEATURE_TILEMAJOR) && defined(MEEP_FEATURE_1WORLDBUF)
#error "TILEMAJOR keeps one buffer per tile phase; it cannot combine with 1WORLDBUF"
#endif
#if !defined(MEEP_FEATURE_TILEMAJOR) && !defined(MEEP_FEATURE_1WORLDBUF)
#define MEEP_WORLD_DOUBLE_BUFFER 1 // Row-major current/next, swapped every tick.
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

#if defined(MEEP_FEATURE_DIRTY) || !defined(MEEP_WORLD_DOUBLE_BUFFER)
struct alignas(8) CubeTile {
  Cell cells[8];
#ifdef MEEP_FEATURE_DIRTY
  // Equality compares material IDs only; reserved state bits are ignored.
  MEEP_HOST_DEVICE
  bool operator==(const CubeTile& other) const noexcept;
  MEEP_HOST_DEVICE
  bool operator!=(const CubeTile& other) const noexcept;
#endif
};
#else
struct CubeTile { Cell cells[8]; };
#endif
static_assert(sizeof(Cell) == 1);

#if MEEP_FEATURE_AGE
// On aging ticks, before the face transition: age every cell by one
// (saturating) when age_step, then apply lifecycles (lut.hpp). The device path
// works on four cells per 32-bit word and assumes a cell byte is
// age << 4 | element (tests/world_age checks the layout).
MEEP_HOST_DEVICE CubeTile ageTile(CubeTile tile, bool age_step) noexcept;
// Settled: every cell is at MAX_CELL_AGE and has no lifecycle, so the tile can
// no longer age or transform. Unsettled tiles stay dirty.
MEEP_HOST_DEVICE bool tileSettled(const CubeTile& tile) noexcept;
#endif
static_assert(sizeof(CubeTile) == 8 * sizeof(Cell));

// Ticker-side indices are 32-bit: GPUs have no hardware 64-bit integer divide,
// and WorldState guarantees every padded cell index fits in uint32_t.
struct DeviceWorldView {
#ifdef MEEP_FEATURE_TILEMAJOR
  // One buffer per tile phase. Tile t of phase p owns bytes [8t, 8t+8), cell
  // order (dx<<2)|(dy<<1)|dz. Ticks of phase p update tiles[p]; the first tick
  // of a phase gathers from tiles[p^1]. live_phase names the newest buffer.
  Cell* tiles[2];
  std::uint32_t live_phase;
#elif defined(MEEP_FEATURE_1WORLDBUF)
  // Row-major padded; tiles of a phase are disjoint, so ticks update in place.
  Cell* cells;
#else
  const Cell* curr;
  Cell* next;
#endif
  std::uint32_t n_pad, m_pad, k_pad;
#ifdef MEEP_FEATURE_DIRTY
  uint32_t* active;
  uint32_t* phase0_dirty_next;
  uint32_t* phase1_dirty_next;

  // Read frozen activity; overlap gathering belongs to the activity kernel.
  MEEP_HOST_DEVICE
  bool checkTileDirty(std::uint32_t tile_id) const noexcept;
#endif

  MEEP_HOST_DEVICE std::uint32_t tilesX(std::uint32_t phase) const noexcept { return (n_pad - phase) / 2; }
  MEEP_HOST_DEVICE std::uint32_t tilesY(std::uint32_t phase) const noexcept { return (m_pad - phase) / 2; }
  MEEP_HOST_DEVICE std::uint32_t tilesZ(std::uint32_t phase) const noexcept { return (k_pad - phase) / 2; }
  MEEP_HOST_DEVICE std::uint32_t tileCount(std::uint32_t phase) const noexcept {
    return tilesX(phase) * tilesY(phase) * tilesZ(phase);
  }
#ifdef MEEP_FEATURE_TILEMAJOR
  // Padded coordinates -> byte offset in tiles[phase]. False for the padding
  // cells that phase's tiles do not cover. Every visible cell is covered by both.
  MEEP_HOST_DEVICE
  bool tileMajorIndex(std::uint32_t phase, std::uint32_t xp, std::uint32_t yp,
                      std::uint32_t zp, std::uint32_t& idx) const noexcept;
  // Newest copy of a padded cell: the live buffer, else the other phase's
  // buffer (the live phase never touches cells it does not cover). nullptr for
  // shell edges/corners that no tile of either phase contains.
  MEEP_HOST_DEVICE
  Cell* locate(std::uint32_t xp, std::uint32_t yp, std::uint32_t zp,
               std::uint32_t& idx) const noexcept;
#endif

#ifndef MEEP_FEATURE_TILEMAJOR
  // Row-major source and destination of a tick (the same buffer in 1WORLDBUF).
#ifdef MEEP_FEATURE_1WORLDBUF
  MEEP_HOST_DEVICE const Cell* readBuffer() const noexcept { return cells; }
  MEEP_HOST_DEVICE Cell* writeBuffer() const noexcept { return cells; }
#else
  MEEP_HOST_DEVICE const Cell* readBuffer() const noexcept { return curr; }
  MEEP_HOST_DEVICE Cell* writeBuffer() const noexcept { return next; }
#endif
#endif

  MEEP_HOST_DEVICE std::uint32_t visibleN() const noexcept { return n_pad - 2; }
  MEEP_HOST_DEVICE std::uint32_t visibleM() const noexcept { return m_pad - 2; }
  MEEP_HOST_DEVICE std::uint32_t visibleK() const noexcept { return k_pad - 2; }
  MEEP_HOST_DEVICE std::uint32_t size() const noexcept {
    return visibleN() * visibleM() * visibleK();
  }

  // Visible coordinates (-1 and the visible size address the padding shell)
  // -> row-major padded index.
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
  MEEP_HOST_DEVICE Cell readCell(std::uint32_t x, std::uint32_t y,
                                 std::uint32_t z) const noexcept;
  MEEP_HOST_DEVICE Cell readCell(Coord c) const noexcept;
  MEEP_HOST_DEVICE CubeTile readTile(std::uint32_t x, std::uint32_t y,
                                     std::uint32_t z) const noexcept;
  MEEP_HOST_DEVICE CubeTile readTile(Coord c) const noexcept;
  MEEP_HOST_DEVICE void writeCell(std::uint32_t x, std::uint32_t y,
                                  std::uint32_t z, Cell cell) const noexcept;
  MEEP_HOST_DEVICE void writeCell(Coord c, Cell cell) const noexcept;
  MEEP_HOST_DEVICE void writeTile(std::uint32_t x, std::uint32_t y,
                                  std::uint32_t z, const CubeTile& tile) const noexcept;
  MEEP_HOST_DEVICE void writeTile(Coord c, const CubeTile& tile) const noexcept;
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
#elif defined(MEEP_FEATURE_1WORLDBUF)
  Cell* d_world;
#else
  Cell* d_curr;
  Cell* d_next;
#endif
  // Per-world view, refreshed whenever the GPU buffers change roles.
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
  // Layout-independent transfers between the row-major host mirror and the GPU.
  // uploadWorld copies `world` into every device buffer. downloadWorld returns
  // the newest published state, row-major padded.
  void uploadWorld();
  void downloadWorld(std::vector<Cell>& out) const;
#ifdef MEEP_FEATURE_DIRTY
  // Call on even ticks before updateWorld, including tick 0. No host wait.
  void updateActiveTiles(std::size_t tick);
#endif
  void updateWorld(std::size_t tick, LUT& lut);
  void waitForTick();
  // Publish the finished tick to device_view: swap, set the live tile phase,
  // or (1WORLDBUF) nothing, since the single buffer is already current.
  void swapBuffers();

private:
  // Frees every owned resource; safe on partially constructed objects.
  void release() noexcept;
};
