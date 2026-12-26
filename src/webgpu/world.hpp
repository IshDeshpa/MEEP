#pragma once

#include "gpu.hpp"

#include <array>
#include <cstdint>
#include <string>
#include <vector>

// The world and its tick on WebGPU. Matches the CUDA build with TILEMAJOR, AGE
// and PROBABILITY: one buffer of 2x2x2 tiles per tile phase, updated in place.
class World {
public:
  World(Gpu& gpu, const std::string& world_path, const std::string& lut_path);
  ~World();
  World(const World&) = delete;
  World& operator=(const World&) = delete;

  // Submits one tick. If given, queries 0 and 1 get its start and end times.
  void update(std::uint32_t tick, WGPUQuerySet timestamps = nullptr);

  // Newest cells, row-major padded (z fastest).
  std::vector<std::uint8_t> download() const;

  std::array<std::uint32_t, 3> size{}; // Without the shell.

private:
  Gpu& gpu;
  std::array<std::uint32_t, 3> padded{};
  std::vector<std::uint8_t> initial; // Row-major padded.
  std::uint32_t live_phase = 1;      // Tick 0 gathers from phase 1.
  WGPUBuffer tiles[2]{}, lut = nullptr, params = nullptr;
  WGPUComputePipeline pipeline = nullptr;
  WGPUBindGroup groups[2]{};

  std::array<std::uint32_t, 3> tileGrid(std::uint32_t phase) const;
  std::uint32_t tileCount(std::uint32_t phase) const;
  // Padded cell -> byte in tiles[phase]; false if no tile of phase covers it.
  bool tileIndex(std::uint32_t phase, std::uint32_t x, std::uint32_t y, std::uint32_t z,
                 std::size_t& index) const;
  void createPipeline();
  void release() noexcept;
};
