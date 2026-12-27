#pragma once

#include "camera.hpp"
#include "gpu.hpp"
#include "world.hpp"

#include <cstdint>
#include <vector>

#include <glm/vec2.hpp>

// Draws a World: finds its visible cells, orders the transparent ones, and draws
// both lists with indirect draws, so the CPU never waits for the counts.
class Renderer {
public:
  Renderer(Gpu& gpu, const World& world, WGPUTextureFormat target_format);
  ~Renderer();
  Renderer(const Renderer&) = delete;
  Renderer& operator=(const Renderer&) = delete;

  // Records one frame, clearing target first. At most one call per submission.
  void render(WGPUCommandEncoder encoder, WGPUTextureView target, std::uint32_t width,
              std::uint32_t height, const Camera& camera, unsigned render_distance);

  // Call after submitting a frame. Checks whether a recent frame's cells fit in the
  // lists, and grows them if not; that takes effect a few frames late.
  void finishFrame();

  // Whether every cell fit in the last frame that was checked.
  bool complete() const { return lists_fit; }

  // The lists of the last frame, packed as in view.wgsl. For tests.
  struct Cells { std::vector<glm::uvec2> opaque, transparent; };
  Cells readCells() const;

private:
  // Mirrors Counts in visible.wgsl, without the buckets.
  struct Counts { std::uint32_t opaque, transparent; };
  enum class Readback { Idle, Copied, Mapping, Mapped };

  Gpu& gpu;
  const World& world;

  WGPUBuffer view_buffer = nullptr, counts = nullptr, draws = nullptr, readback = nullptr;
  WGPUBuffer opaque_cells = nullptr, unsorted_cells = nullptr, sorted_cells = nullptr;
  std::uint32_t opaque_capacity = 0, transparent_capacity = 0;
  Readback readback_state = Readback::Idle;
  bool lists_fit = false;

  WGPUComputePipeline find_visible = nullptr, prepare_draws = nullptr, sort_transparent = nullptr;
  WGPURenderPipeline draw_opaque = nullptr, draw_floor = nullptr, draw_transparent = nullptr;

  WGPUTexture depth_texture = nullptr;
  WGPUTextureView depth_view = nullptr;
  std::uint32_t depth_width = 0, depth_height = 0;

  void createPipelines(WGPUTextureFormat target_format);
  void growOpaque(std::uint32_t capacity);
  void growTransparent(std::uint32_t capacity);
  void resizeDepth(std::uint32_t width, std::uint32_t height);
  void writeView(std::uint32_t width, std::uint32_t height, const Camera& camera,
                 unsigned render_distance);
  void listCells(WGPUCommandEncoder encoder);
  void drawCells(WGPUCommandEncoder encoder, WGPUTextureView target);
  void release() noexcept;
};
