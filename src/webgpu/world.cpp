#include "world.hpp"

#include "config.hpp"
#include "state/lifecycle.hpp"

#include <algorithm>
#include <cstring>
#include <fstream>
#include <iterator>
#include <stdexcept>

static constexpr std::uint8_t BLOCK = 13, EXPLOSION = 10;
static constexpr std::uint32_t WORKGROUP_SIZE = 256;   // As in tick.wgsl.
static constexpr std::uint32_t MAX_WORKGROUPS = 65535; // Per dimension, WebGPU default.

// Mirrors Params in tick.wgsl.
struct Params {
  std::array<std::uint32_t, 3> tiles;
  std::uint32_t tile_count;
  std::array<std::uint32_t, 3> other_tiles;
  std::uint32_t phase, face_phase, orientation, age_step, age_epoch, tick, row_width, padding[2];
};
static_assert(sizeof(Params) == 64);

static std::vector<char> readFile(const std::string& path) {
  std::ifstream file(path, std::ios::binary);
  if (!file) throw std::runtime_error("Failed to open " + path);
  return {std::istreambuf_iterator<char>(file), {}};
}

// The table's header must match lut_gen.py --age --prob.
static std::vector<char> readTable(const std::string& path) {
  static constexpr unsigned char HEADER[16] = {'M', 'P', 'R', 'B', 1, 1, 8, 64,
                                               0,   0,   1,   0,   1, 4, 16, 32};
  std::vector<char> file = readFile(path);
  if (file.size() != sizeof(HEADER) + 65536 * 8 || std::memcmp(file.data(), HEADER, sizeof(HEADER)))
    throw std::runtime_error("Not an --age --prob rule table: " + path);
  file.erase(file.begin(), file.begin() + sizeof(HEADER));
  return file;
}

static std::string shaderConstants() {
  std::uint32_t next[2] = {0x76543210u, 0xFEDCBA98u}, lifetime[2]{}, probability[2]{};
  for (const LifecycleRule& rule : LIFECYCLE_RULES) {
    const unsigned word = rule.element / 8, shift = 4 * (rule.element % 8);
    next[word] = (next[word] & ~(15u << shift)) | (std::uint32_t{rule.next} << shift);
    lifetime[word] |= std::uint32_t{rule.lifetime} << shift;
    probability[word] |= std::uint32_t{rule.probability} << shift;
  }
  const auto table = [](const char* name, const std::uint32_t (&words)[2]) {
    return std::string("const ") + name + " = vec2u(" + std::to_string(words[0]) + "u, " +
           std::to_string(words[1]) + "u);\n";
  };
  return table("LIFECYCLE_NEXT", next) + table("LIFECYCLE_LIFETIME", lifetime) +
         table("LIFECYCLE_PROBABILITY", probability) +
         "const EXPLOSION = " + std::to_string(EXPLOSION) + "u;\n" +
         "const EXPLOSION_GROWTH_AGE = " + std::to_string(EXPLOSION_GROWTH_AGE) + "u;\n";
}

World::World(Gpu& gpu, const std::string& world_path, const std::string& lut_path) : gpu(gpu) {
  // World file: three 64-bit dimensions, then the cells.
  const std::vector<char> file = readFile(world_path);
  std::uint64_t dims[3];
  if (file.size() < sizeof(dims)) throw std::runtime_error("World file is too short");
  std::memcpy(dims, file.data(), sizeof(dims));
  for (int i = 0; i < 3; ++i) {
    if (dims[i] == 0 || dims[i] > 4096) throw std::runtime_error("Unsupported world size");
    size[i] = static_cast<std::uint32_t>(dims[i]);
    padded[i] = size[i] + 2;
  }
  if (file.size() != sizeof(dims) + dims[0] * dims[1] * dims[2])
    throw std::runtime_error("World file size does not match its dimensions");

  initial.assign(std::size_t{padded[0]} * padded[1] * padded[2], BLOCK);
  const char* row = file.data() + sizeof(dims);
  for (std::size_t x = 1; x <= size[0]; ++x)
    for (std::size_t y = 1; y <= size[1]; ++y, row += size[2])
      std::memcpy(&initial[(x * padded[1] + y) * padded[2] + 1], row, size[2]);

  const std::vector<char> table = readTable(lut_path);
  try {
    for (std::uint32_t phase = 0; phase < 2; ++phase) {
      std::vector<std::uint8_t> cells(std::size_t{tileCount(phase)} * 8);
      for (std::uint32_t x = 0; x < padded[0]; ++x)
        for (std::uint32_t y = 0; y < padded[1]; ++y)
          for (std::uint32_t z = 0; z < padded[2]; ++z)
            if (std::size_t index; tileIndex(phase, x, y, z, index))
              cells[index] = initial[(std::size_t{x} * padded[1] + y) * padded[2] + z];
      tiles[phase] = gpu.createBuffer(
          cells.size(), WGPUBufferUsage_Storage | WGPUBufferUsage_CopySrc | WGPUBufferUsage_CopyDst);
      wgpuQueueWriteBuffer(gpu.queue, tiles[phase], 0, cells.data(), cells.size());
    }
    lut = gpu.createBuffer(table.size(), WGPUBufferUsage_Storage | WGPUBufferUsage_CopyDst);
    wgpuQueueWriteBuffer(gpu.queue, lut, 0, table.data(), table.size());
    params = gpu.createBuffer(sizeof(Params), WGPUBufferUsage_Uniform | WGPUBufferUsage_CopyDst);
    createPipeline();
    gpu.wait();
  } catch (...) {
    release();
    throw;
  }
}

World::~World() { release(); }

void World::release() noexcept {
  for (WGPUBindGroup group : groups)
    if (group) wgpuBindGroupRelease(group);
  if (pipeline) wgpuComputePipelineRelease(pipeline);
  for (WGPUBuffer buffer : {tiles[0], tiles[1], lut, params})
    if (buffer) wgpuBufferRelease(buffer);
}

std::array<std::uint32_t, 3> World::tileGrid(std::uint32_t phase) const {
  return {(padded[0] - phase) / 2, (padded[1] - phase) / 2, (padded[2] - phase) / 2};
}

std::uint32_t World::tileCount(std::uint32_t phase) const {
  const auto grid = tileGrid(phase);
  return grid[0] * grid[1] * grid[2];
}

bool World::tileIndex(std::uint32_t phase, std::uint32_t x, std::uint32_t y, std::uint32_t z,
                      std::size_t& index) const {
  if (x < phase || y < phase || z < phase) return false;
  x -= phase;
  y -= phase;
  z -= phase;
  const auto grid = tileGrid(phase);
  if (x / 2 >= grid[0] || y / 2 >= grid[1] || z / 2 >= grid[2]) return false;
  index = ((std::size_t{x / 2} * grid[1] + y / 2) * grid[2] + z / 2) * 8 +
          ((x & 1) << 2 | (y & 1) << 1 | (z & 1));
  return true;
}

void World::createPipeline() {
  const std::vector<char> file = readFile(MEEP_SRC_DIR "/webgpu/tick.wgsl");
  const std::string code = shaderConstants() + std::string(file.begin(), file.end());

  WGPUShaderSourceWGSL source = WGPU_SHADER_SOURCE_WGSL_INIT;
  source.code = view(code);
  WGPUShaderModuleDescriptor module_descriptor = WGPU_SHADER_MODULE_DESCRIPTOR_INIT;
  module_descriptor.nextInChain = &source.chain;
  WGPUShaderModule module = wgpuDeviceCreateShaderModule(gpu.device, &module_descriptor);
  gpu.check();

  WGPUComputePipelineDescriptor descriptor = WGPU_COMPUTE_PIPELINE_DESCRIPTOR_INIT;
  descriptor.compute.module = module;
  descriptor.compute.entryPoint = view("updateTile");
  pipeline = wgpuDeviceCreateComputePipeline(gpu.device, &descriptor);
  wgpuShaderModuleRelease(module);
  gpu.check();

  WGPUBindGroupLayout layout = wgpuComputePipelineGetBindGroupLayout(pipeline, 0);
  for (std::uint32_t phase = 0; phase < 2; ++phase) {
    const WGPUBuffer buffers[] = {tiles[phase], tiles[phase ^ 1], lut, params};
    WGPUBindGroupEntry entries[4];
    for (std::uint32_t i = 0; i < 4; ++i) {
      entries[i] = WGPU_BIND_GROUP_ENTRY_INIT;
      entries[i].binding = i;
      entries[i].buffer = buffers[i];
    }
    WGPUBindGroupDescriptor group = WGPU_BIND_GROUP_DESCRIPTOR_INIT;
    group.layout = layout;
    group.entryCount = 4;
    group.entries = entries;
    groups[phase] = wgpuDeviceCreateBindGroup(gpu.device, &group);
  }
  wgpuBindGroupLayoutRelease(layout);
  gpu.check();
}

void World::update(std::uint32_t tick, WGPUQuerySet timestamps) {
  // The same schedule as WorldState::updateWorld.
  const std::uint32_t phase = (tick >> 1) & 1, face_phase = tick & 1;
  const std::uint32_t count = tileCount(phase);
  live_phase = phase;

  const std::uint32_t workgroups = (count - 1) / WORKGROUP_SIZE + 1;
  const std::uint32_t columns = std::min(workgroups, MAX_WORKGROUPS);
  const std::uint32_t rows = (workgroups - 1) / columns + 1;

  Params p{};
  p.tiles = tileGrid(phase);
  p.tile_count = count;
  p.other_tiles = tileGrid(phase ^ 1);
  p.phase = phase;
  p.face_phase = face_phase;
  p.orientation = face_phase ^ ((tick >> 2) & 1);
  p.age_step = tick % AGE_TICK_PERIOD == 0 ? 1 : tick % EXPLOSION_TICK_PERIOD == 0 ? 2 : 0;
  p.age_epoch = tick / EXPLOSION_TICK_PERIOD;
  p.tick = tick;
  p.row_width = columns * WORKGROUP_SIZE;
  wgpuQueueWriteBuffer(gpu.queue, params, 0, &p, sizeof(p));

  WGPUCommandEncoder encoder = wgpuDeviceCreateCommandEncoder(gpu.device, nullptr);
  WGPUPassTimestampWrites writes = WGPU_PASS_TIMESTAMP_WRITES_INIT;
  writes.querySet = timestamps;
  writes.beginningOfPassWriteIndex = 0;
  writes.endOfPassWriteIndex = 1;
  WGPUComputePassDescriptor descriptor = WGPU_COMPUTE_PASS_DESCRIPTOR_INIT;
  descriptor.timestampWrites = timestamps ? &writes : nullptr;
  WGPUComputePassEncoder pass = wgpuCommandEncoderBeginComputePass(encoder, &descriptor);
  wgpuComputePassEncoderSetPipeline(pass, pipeline);
  wgpuComputePassEncoderSetBindGroup(pass, 0, groups[phase], 0, nullptr);
  wgpuComputePassEncoderDispatchWorkgroups(pass, columns, rows, 1);
  wgpuComputePassEncoderEnd(pass);
  wgpuComputePassEncoderRelease(pass);

  WGPUCommandBuffer commands = wgpuCommandEncoderFinish(encoder, nullptr);
  wgpuQueueSubmit(gpu.queue, 1, &commands);
  wgpuCommandBufferRelease(commands);
  wgpuCommandEncoderRelease(encoder);
}

std::vector<std::uint8_t> World::download() const {
  std::vector<std::byte> cells[2];
  for (std::uint32_t phase = 0; phase < 2; ++phase)
    cells[phase] = gpu.read(tiles[phase], std::uint64_t{tileCount(phase)} * 8);

  std::vector<std::uint8_t> out = initial; // Shell cells in no tile never change.
  std::size_t i = 0;
  for (std::uint32_t x = 0; x < padded[0]; ++x)
    for (std::uint32_t y = 0; y < padded[1]; ++y)
      for (std::uint32_t z = 0; z < padded[2]; ++z, ++i)
        for (const std::uint32_t phase : {live_phase, live_phase ^ 1})
          if (std::size_t index; tileIndex(phase, x, y, z, index)) {
            out[i] = std::to_integer<std::uint8_t>(cells[phase][index]);
            break;
          }
  return out;
}
