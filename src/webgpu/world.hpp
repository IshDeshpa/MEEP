#pragma once

#include "gpu.hpp"
#include "state/element.hpp"

#include <cstdint>
#include <string>
#include <vector>

#include <glm/vec3.hpp>

// Starting cells, row-major (z fastest), without the shell. A cell byte is
// age << 4 | element.
struct WorldData {
  glm::uvec3 size;
  std::vector<std::uint8_t> cells;

  static WorldData blank(glm::uvec3 size);
  static WorldData load(const std::string& path);
  Element at(glm::uvec3 c) const;
};

// The world and its tick. Keeps one buffer of 2x2x2 tiles per tile phase, updated in
// place, and a one-cell BLOCK shell around the visible cells.
// With dirty, tiles that cannot change are skipped. Results are the same; it is faster
// for mostly still worlds.
class World {
public:
  static constexpr std::uint32_t MAX_TICKS_PER_SUBMIT = 64;

  World(Gpu& gpu, const WorldData& data, const std::string& lut_path, bool dirty = false);
  ~World();
  World(const World&) = delete;
  World& operator=(const World&) = delete;

  // Records count ticks, up to MAX_TICKS_PER_SUBMIT. At most one call per
  // submission. If given, queries 0 and 1 get the start and end times.
  void update(WGPUCommandEncoder encoder, std::uint32_t count, WGPUQuerySet timestamps = nullptr);

  // Records replacing a sphere of cells. At most one call per submission.
  void placeSphere(WGPUCommandEncoder encoder, glm::ivec3 center, int radius, Element element);

  // Newest cells, row-major, with the shell.
  std::vector<std::uint8_t> download() const;

  glm::uvec3 size() const { return visible; }
  // The buffer with the newest copy of every visible cell is tiles(livePhase()).
  std::uint32_t livePhase() const { return live_phase; }
  WGPUBuffer tileBuffer(std::uint32_t phase) const { return tiles[phase]; }
  glm::uvec3 tileGrid(std::uint32_t phase) const { return (padded - phase) / 2u; }
  std::uint32_t tileCount(std::uint32_t phase) const;

private:
  Gpu& gpu;
  glm::uvec3 visible, padded; // Without and with the shell.
  std::vector<std::uint8_t> initial; // Row-major, with the shell.
  std::uint32_t live_phase = 1;      // Tick 0 gathers from phase 1.
  std::uint32_t next_tick = 0;
  WGPUBuffer tiles[2]{}, lut = nullptr, params = nullptr, place_params = nullptr;
  WGPUComputePipeline update_pipeline = nullptr, place_pipeline = nullptr;
  WGPUBindGroup update_groups[2]{}, place_group = nullptr;

  // Only with dirty; see dirty.wgsl. Every tile runs on ticks before wake_until.
  const bool dirty;
  std::uint32_t wake_until = 4; // A full visit of each phase.
  WGPUBuffer changed[2]{}, awake = nullptr, awake_dispatch = nullptr;
  WGPUComputePipeline reset_awake = nullptr, find_awake = nullptr, update_awake = nullptr;
  WGPUBindGroup dirty_groups[2]{}, dispatch_group = nullptr;

  // Padded cell -> byte in tiles[phase]; false if no tile of phase covers it.
  bool tileIndex(std::uint32_t phase, glm::uvec3 cell, std::size_t& index) const;
  std::uint32_t groupCount(std::uint32_t phase) const { return (tileCount(phase) + 31) / 32; }
  void createPipelines();
  void release() noexcept;
};
