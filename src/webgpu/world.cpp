#include "world.hpp"

#include "config.hpp"
#include "state/lifecycle.hpp"

#include <array>
#include <cstring>
#include <fstream>
#include <iterator>
#include <stdexcept>

static constexpr std::uint32_t WORKGROUP_SIZE = 256; // As in tick.wgsl.

// Mirrors Params in tick.wgsl.
struct TickParams {
  glm::uvec3 tiles;
  std::uint32_t tile_count;
  glm::uvec3 other_tiles;
  std::uint32_t phase, face_phase, orientation, age_step, age_epoch, tick, row_width, wake_all, padding;
};
static_assert(sizeof(TickParams) == 64);
// Uniform offsets must be multiples of 256, one slot per tick.
struct TickSlot { TickParams params; std::uint32_t padding[48]; };
static_assert(sizeof(TickSlot) == 256);

// Mirrors Place in place.wgsl.
struct PlaceParams {
  glm::ivec3 center;
  float reach;
  glm::ivec3 size;
  std::uint32_t cell;
  glm::ivec3 first;
  std::uint32_t padding;
};
static_assert(sizeof(PlaceParams) == 48);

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

static void checkSize(glm::u64vec3 size) {
  for (int i = 0; i < 3; ++i)
    if (size[i] == 0 || size[i] > 4096) // Visible cells have 12 bits per axis.
      throw std::runtime_error("World dimensions must be from 1 to 4096");
  if (size.x * size.y * size.z > (std::uint64_t{1} << 31))
    throw std::runtime_error("World is too large");
}

WorldData WorldData::blank(glm::uvec3 size) {
  checkSize(size);
  return {size, std::vector<std::uint8_t>(std::size_t{size.x} * size.y * size.z)};
}

// World file: three 64-bit dimensions, then the cells.
WorldData WorldData::load(const std::string& path) {
  const std::vector<char> file = readFile(path);
  glm::u64vec3 size;
  if (file.size() < sizeof(size)) throw std::runtime_error("World file is too short");
  std::memcpy(&size, file.data(), sizeof(size));
  checkSize(size);
  if (file.size() != sizeof(size) + size.x * size.y * size.z)
    throw std::runtime_error("World file size does not match its dimensions");
  return {glm::uvec3(size), {file.begin() + sizeof(size), file.end()}};
}

Element WorldData::at(glm::uvec3 c) const {
  return static_cast<Element>(cells[(std::size_t{c.x} * size.y + c.y) * size.z + c.z] & 15);
}

static std::string shaderConstants() {
  std::uint32_t next[2] = {0x76543210u, 0xFEDCBA98u}, lifetime[2]{}, probability[2]{}, aging = 0;
  for (const LifecycleRule& rule : LIFECYCLE_RULES) {
    const unsigned word = rule.element / 8, shift = 4 * (rule.element % 8);
    next[word] = (next[word] & ~(15u << shift)) | (std::uint32_t{rule.next} << shift);
    lifetime[word] |= std::uint32_t{rule.lifetime} << shift;
    probability[word] |= std::uint32_t{rule.probability} << shift;
    aging |= 1u << rule.element;
  }
  const auto table = [](const char* name, const std::uint32_t (&words)[2]) {
    return std::string("const ") + name + " = vec2u(" + std::to_string(words[0]) + "u, " +
           std::to_string(words[1]) + "u);\n";
  };
  return table("LIFECYCLE_NEXT", next) + table("LIFECYCLE_LIFETIME", lifetime) +
         table("LIFECYCLE_PROBABILITY", probability) +
         "const AGING_ELEMENTS = " + std::to_string(aging) + "u;\n" +
         "const EXPLOSION = " + std::to_string(static_cast<int>(Element::EXPLOSION)) + "u;\n" +
         "const EXPLOSION_GROWTH_AGE = " + std::to_string(EXPLOSION_GROWTH_AGE) + "u;\n";
}

World::World(Gpu& gpu, const WorldData& data, const std::string& lut_path, bool dirty)
    : gpu(gpu), visible(data.size), padded(data.size + 2u), dirty(dirty) {
  initial.assign(std::size_t{padded.x} * padded.y * padded.z, static_cast<std::uint8_t>(Element::BLOCK));
  const std::uint8_t* row = data.cells.data();
  for (std::size_t x = 1; x <= visible.x; ++x)
    for (std::size_t y = 1; y <= visible.y; ++y, row += visible.z)
      std::memcpy(&initial[(x * padded.y + y) * padded.z + 1], row, visible.z);

  const std::vector<char> table = readTable(lut_path);
  try {
    for (std::uint32_t phase = 0; phase < 2; ++phase) {
      std::vector<std::uint8_t> cells(std::size_t{tileCount(phase)} * 8);
      std::size_t i = 0, index;
      for (std::uint32_t x = 0; x < padded.x; ++x)
        for (std::uint32_t y = 0; y < padded.y; ++y)
          for (std::uint32_t z = 0; z < padded.z; ++z, ++i)
            if (tileIndex(phase, {x, y, z}, index)) cells[index] = initial[i];
      tiles[phase] = gpu.createBuffer(
          cells.size(), WGPUBufferUsage_Storage | WGPUBufferUsage_CopySrc | WGPUBufferUsage_CopyDst);
      wgpuQueueWriteBuffer(gpu.queue, tiles[phase], 0, cells.data(), cells.size());
    }
    lut = gpu.createBuffer(table.size(), WGPUBufferUsage_Storage | WGPUBufferUsage_CopyDst);
    wgpuQueueWriteBuffer(gpu.queue, lut, 0, table.data(), table.size());
    params = gpu.createBuffer(MAX_TICKS_PER_SUBMIT * sizeof(TickSlot),
                              WGPUBufferUsage_Uniform | WGPUBufferUsage_CopyDst);
    place_params = gpu.createBuffer(sizeof(PlaceParams),
                                    WGPUBufferUsage_Uniform | WGPUBufferUsage_CopyDst);
    if (dirty) {
      for (std::uint32_t phase = 0; phase < 2; ++phase)
        changed[phase] = gpu.createBuffer(std::uint64_t{groupCount(phase)} * 4, WGPUBufferUsage_Storage);
      awake = gpu.createBuffer(8 + std::uint64_t{groupCount(0)} * 8, WGPUBufferUsage_Storage);
      awake_dispatch = gpu.createBuffer(12, WGPUBufferUsage_Storage | WGPUBufferUsage_Indirect);
    }
    createPipelines();
    gpu.wait();
  } catch (...) {
    release();
    throw;
  }
}

World::~World() { release(); }

void World::release() noexcept {
  for (WGPUBindGroup group : {update_groups[0], update_groups[1], place_group, dirty_groups[0],
                              dirty_groups[1], dispatch_group})
    if (group) wgpuBindGroupRelease(group);
  for (WGPUComputePipeline pipeline : {update_pipeline, place_pipeline, reset_awake, find_awake, update_awake})
    if (pipeline) wgpuComputePipelineRelease(pipeline);
  for (WGPUBuffer buffer : {tiles[0], tiles[1], lut, params, place_params, changed[0], changed[1],
                            awake, awake_dispatch})
    if (buffer) wgpuBufferRelease(buffer);
}

std::uint32_t World::tileCount(std::uint32_t phase) const {
  const glm::uvec3 grid = tileGrid(phase);
  return grid.x * grid.y * grid.z;
}

bool World::tileIndex(std::uint32_t phase, glm::uvec3 cell, std::size_t& index) const {
  if (cell.x < phase || cell.y < phase || cell.z < phase) return false;
  cell -= phase;
  const glm::uvec3 grid = tileGrid(phase), tile = cell / 2u;
  if (tile.x >= grid.x || tile.y >= grid.y || tile.z >= grid.z) return false;
  index = ((std::size_t{tile.x} * grid.y + tile.y) * grid.z + tile.z) * 8 +
          ((cell.x & 1) << 2 | (cell.y & 1) << 1 | (cell.z & 1));
  return true;
}

static WGPUBindGroupLayout createLayout(const Gpu& gpu,
                                        std::initializer_list<WGPUBufferBindingType> types) {
  std::vector<WGPUBindGroupLayoutEntry> entries;
  for (const WGPUBufferBindingType type : types) {
    WGPUBindGroupLayoutEntry entry = WGPU_BIND_GROUP_LAYOUT_ENTRY_INIT;
    entry.binding = static_cast<std::uint32_t>(entries.size());
    entry.visibility = WGPUShaderStage_Compute;
    entry.buffer.type = type;
    entry.buffer.hasDynamicOffset = type == WGPUBufferBindingType_Uniform;
    entries.push_back(entry);
  }
  WGPUBindGroupLayoutDescriptor descriptor = WGPU_BIND_GROUP_LAYOUT_DESCRIPTOR_INIT;
  descriptor.entryCount = entries.size();
  descriptor.entries = entries.data();
  return wgpuDeviceCreateBindGroupLayout(gpu.device, &descriptor);
}

// The first group_count of group_layouts.
static WGPUPipelineLayout createLayout(const Gpu& gpu, const WGPUBindGroupLayout* group_layouts,
                                       std::size_t group_count) {
  WGPUPipelineLayoutDescriptor descriptor = WGPU_PIPELINE_LAYOUT_DESCRIPTOR_INIT;
  descriptor.bindGroupLayoutCount = group_count;
  descriptor.bindGroupLayouts = group_layouts;
  return wgpuDeviceCreatePipelineLayout(gpu.device, &descriptor);
}

void World::createPipelines() {
  WGPUShaderModule place_shader = gpu.createShader("", {"place.wgsl"});
  place_pipeline = gpu.createComputePipeline(place_shader, "placeSphere");
  place_group = gpu.createBindGroup(place_pipeline, {{0, place_params}, {1, tiles[0]}, {2, tiles[1]}});
  wgpuShaderModuleRelease(place_shader);

  // Spelled out because automatic layouts have no dynamic offsets.
  constexpr auto WRITE = WGPUBufferBindingType_Storage, READ = WGPUBufferBindingType_ReadOnlyStorage;
  const WGPUBindGroupLayout layouts[] = {
      createLayout(gpu, {WRITE, READ, READ, WGPUBufferBindingType_Uniform}),
      createLayout(gpu, {WRITE, READ, WRITE}),
      createLayout(gpu, {WRITE})};
  for (std::uint32_t phase = 0; phase < 2; ++phase)
    update_groups[phase] = gpu.createBindGroup(
        layouts[0],
        {{0, tiles[phase]}, {1, tiles[phase ^ 1]}, {2, lut}, {3, params, sizeof(TickParams)}});

  if (!dirty) {
    WGPUShaderModule shader = gpu.createShader(shaderConstants(), {"tick.wgsl"});
    WGPUPipelineLayout layout = createLayout(gpu, layouts, 1);
    update_pipeline = gpu.createComputePipeline(shader, "updateTile", layout);
    wgpuPipelineLayoutRelease(layout);
    wgpuShaderModuleRelease(shader);
  } else {
    for (std::uint32_t phase = 0; phase < 2; ++phase)
      dirty_groups[phase] =
          gpu.createBindGroup(layouts[1], {{0, changed[phase]}, {1, changed[phase ^ 1]}, {2, awake}});
    // Apart from the others: updateAwake is dispatched from this buffer, so it cannot bind it.
    dispatch_group = gpu.createBindGroup(layouts[2], {{0, awake_dispatch}});

    WGPUShaderModule shader = gpu.createShader(shaderConstants(), {"tick.wgsl", "dirty.wgsl"});
    WGPUPipelineLayout find_layout = createLayout(gpu, layouts, 3);
    WGPUPipelineLayout update_layout = createLayout(gpu, layouts, 2);
    reset_awake = gpu.createComputePipeline(shader, "resetAwake", find_layout);
    find_awake = gpu.createComputePipeline(shader, "findAwake", find_layout);
    update_awake = gpu.createComputePipeline(shader, "updateAwake", update_layout);
    wgpuPipelineLayoutRelease(update_layout);
    wgpuPipelineLayoutRelease(find_layout);
    wgpuShaderModuleRelease(shader);
  }
  for (WGPUBindGroupLayout layout : layouts) wgpuBindGroupLayoutRelease(layout);
}

void World::update(WGPUCommandEncoder encoder, std::uint32_t count, WGPUQuerySet timestamps) {
  if (count == 0) return;
  if (count > MAX_TICKS_PER_SUBMIT) throw std::logic_error("Too many ticks in one submission");

  WGPUPassTimestampWrites writes = WGPU_PASS_TIMESTAMP_WRITES_INIT;
  writes.querySet = timestamps;
  writes.beginningOfPassWriteIndex = 0;
  writes.endOfPassWriteIndex = 1;
  WGPUComputePassDescriptor descriptor = WGPU_COMPUTE_PASS_DESCRIPTOR_INIT;
  descriptor.timestampWrites = timestamps ? &writes : nullptr;
  WGPUComputePassEncoder pass = wgpuCommandEncoderBeginComputePass(encoder, &descriptor);
  if (!dirty) wgpuComputePassEncoderSetPipeline(pass, update_pipeline);
  else wgpuComputePassEncoderSetBindGroup(pass, 2, dispatch_group, 0, nullptr);

  std::array<TickSlot, MAX_TICKS_PER_SUBMIT> slots{};
  for (std::uint32_t i = 0; i < count; ++i) {
    // Each phase is visited for two ticks, one per face orientation.
    const std::uint32_t tick = next_tick++;
    const std::uint32_t phase = (tick >> 1) & 1, face_phase = tick & 1;
    // Threads: tiles, or groups of 32 tiles for findAwake.
    const Dispatch dispatch(dirty ? groupCount(phase) : tileCount(phase), WORKGROUP_SIZE);

    TickParams& p = slots[i].params;
    p.tiles = tileGrid(phase);
    p.tile_count = tileCount(phase);
    p.other_tiles = tileGrid(phase ^ 1);
    p.phase = phase;
    p.face_phase = face_phase;
    // The first tick of a visit does most of the movement, so alternate which faces
    // go first, or sideways motion would favor one axis.
    p.orientation = face_phase ^ ((tick >> 2) & 1);
    p.age_step = tick % AGE_TICK_PERIOD == 0 ? 1 : tick % EXPLOSION_TICK_PERIOD == 0 ? 2 : 0;
    p.age_epoch = tick / EXPLOSION_TICK_PERIOD;
    p.tick = tick;
    p.row_width = dispatch.row_width;
    p.wake_all = tick < wake_until;

    const std::uint32_t offset = i * sizeof(TickSlot);
    wgpuComputePassEncoderSetBindGroup(pass, 0, update_groups[phase], 1, &offset);
    if (!dirty) {
      wgpuComputePassEncoderDispatchWorkgroups(pass, dispatch.columns, dispatch.rows, 1);
    } else {
      wgpuComputePassEncoderSetBindGroup(pass, 1, dirty_groups[phase], 0, nullptr);
      if (face_phase == 0 || p.wake_all) {
        wgpuComputePassEncoderSetPipeline(pass, reset_awake);
        wgpuComputePassEncoderDispatchWorkgroups(pass, 1, 1, 1);
        wgpuComputePassEncoderSetPipeline(pass, find_awake);
        wgpuComputePassEncoderDispatchWorkgroups(pass, dispatch.columns, dispatch.rows, 1);
      }
      wgpuComputePassEncoderSetPipeline(pass, update_awake);
      wgpuComputePassEncoderDispatchWorkgroupsIndirect(pass, awake_dispatch, 0);
    }
    live_phase = phase;
  }
  wgpuQueueWriteBuffer(gpu.queue, params, 0, slots.data(), count * sizeof(TickSlot));

  wgpuComputePassEncoderEnd(pass);
  wgpuComputePassEncoderRelease(pass);
}

void World::placeSphere(WGPUCommandEncoder encoder, glm::ivec3 center, int radius, Element element) {
  PlaceParams p{};
  p.center = center;
  p.reach = static_cast<float>(radius) - 0.5f;
  p.size = glm::ivec3(visible);
  p.cell = static_cast<std::uint32_t>(element) * 0x01010101u; // Age 0.
  p.first = center - (radius - 1);
  wgpuQueueWriteBuffer(gpu.queue, place_params, 0, &p, sizeof(p));
  // The rest of the current visit, then a full visit of each phase.
  wake_until = next_tick + (next_tick & 1) + 4;

  // The box is 2 * radius - 1 cells wide, so it touches at most radius tiles per axis.
  const std::uint32_t workgroups = (static_cast<std::uint32_t>(radius) + 3) / 4;
  WGPUComputePassEncoder pass = wgpuCommandEncoderBeginComputePass(encoder, nullptr);
  wgpuComputePassEncoderSetPipeline(pass, place_pipeline);
  wgpuComputePassEncoderSetBindGroup(pass, 0, place_group, 0, nullptr);
  wgpuComputePassEncoderDispatchWorkgroups(pass, workgroups, workgroups, workgroups);
  wgpuComputePassEncoderEnd(pass);
  wgpuComputePassEncoderRelease(pass);
}

std::vector<std::uint8_t> World::download() const {
  std::vector<std::byte> cells[2];
  for (std::uint32_t phase = 0; phase < 2; ++phase)
    cells[phase] = gpu.read(tiles[phase], std::uint64_t{tileCount(phase)} * 8);

  std::vector<std::uint8_t> out = initial; // Shell cells in no tile never change.
  std::size_t i = 0, index;
  for (std::uint32_t x = 0; x < padded.x; ++x)
    for (std::uint32_t y = 0; y < padded.y; ++y)
      for (std::uint32_t z = 0; z < padded.z; ++z, ++i)
        for (const std::uint32_t phase : {live_phase, live_phase ^ 1})
          if (tileIndex(phase, {x, y, z}, index)) {
            out[i] = std::to_integer<std::uint8_t>(cells[phase][index]);
            break;
          }
  return out;
}
