#include "renderer.hpp"

#include "config.hpp"
#include "state/visual.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <string>

#include <glm/mat4x4.hpp>

static constexpr std::uint32_t WORKGROUP_SIZE = 256;
static constexpr std::uint32_t BUCKETS = 4096; // Distances the transparent sort tells apart.
static constexpr std::uint32_t INITIAL_CAPACITY = 1 << 16; // Cells.
static constexpr std::uint64_t CELL_BYTES = 8;
static constexpr WGPUTextureFormat DEPTH_FORMAT = WGPUTextureFormat_Depth24Plus;

// Offsets in Draws in visible.wgsl.
static constexpr std::uint64_t OPAQUE_DRAW = 0, TRANSPARENT_DRAW = 16, SORT_DISPATCH = 32;
static constexpr std::uint64_t DRAWS_BYTES = 48;

// Mirrors View in view.wgsl.
struct View {
  glm::mat4 view_projection;
  glm::uvec3 tiles;
  std::uint32_t phase;
  glm::uvec3 size;
  std::uint32_t row_width;
  glm::ivec3 camera_cell;
  float render_distance;
  glm::vec2 player;
  std::uint32_t opaque_capacity, transparent_capacity;
  glm::vec2 floor_min, floor_max;
  glm::vec3 light;
  float light_ambient, light_intensity, padding[3];
};
static_assert(sizeof(View) == 176);

static std::string toWgsl(Color c, bool alpha) {
  std::string s = alpha ? "vec4f(" : "vec3f(";
  s += std::to_string(c.r) + ", " + std::to_string(c.g) + ", " + std::to_string(c.b);
  if (alpha) s += ", " + std::to_string(c.a);
  return s + ") / 255.0";
}

static std::string visibleConstants() {
  std::uint32_t opaque = 0;
  for (std::size_t i = 0; i < ELEMENT_COUNT; ++i)
    if (ELEMENT_COLORS[i].a == 255) opaque |= 1u << i;
  return "const WORKGROUP_SIZE = " + std::to_string(WORKGROUP_SIZE) + "u;\n" +
         "const BUCKETS = " + std::to_string(BUCKETS) + "u;\n" +
         "const OPAQUE_ELEMENTS = " + std::to_string(opaque) + "u;\n";
}

static std::string drawConstants() {
  std::string colors = "const ELEMENT_COLORS = array<vec4f, 16>(";
  for (std::size_t i = 0; i < ELEMENT_COUNT; ++i)
    colors += (i ? ", " : "") + toWgsl(ELEMENT_COLORS[i], true);
  return colors + ");\nconst FLOOR_COLOR = " + toWgsl(PADDING_FLOOR_COLOR, false) + ";\n";
}

Renderer::Renderer(Gpu& gpu, const World& world, WGPUTextureFormat target_format)
    : gpu(gpu), world(world) {
  try {
    view_buffer = gpu.createBuffer(sizeof(View), WGPUBufferUsage_Uniform | WGPUBufferUsage_CopyDst);
    counts = gpu.createBuffer(sizeof(Counts) + BUCKETS * sizeof(std::uint32_t),
                              WGPUBufferUsage_Storage | WGPUBufferUsage_CopySrc | WGPUBufferUsage_CopyDst);
    draws = gpu.createBuffer(DRAWS_BYTES, WGPUBufferUsage_Storage | WGPUBufferUsage_Indirect);
    readback = gpu.createBuffer(sizeof(Counts), WGPUBufferUsage_MapRead | WGPUBufferUsage_CopyDst);
    growOpaque(INITIAL_CAPACITY);
    growTransparent(INITIAL_CAPACITY);
    createPipelines(target_format);
  } catch (...) {
    release();
    throw;
  }
}

Renderer::~Renderer() {
  // The readback callback points here.
  if (readback_state == Readback::Mapping) wgpuDevicePoll(gpu.device, true, nullptr);
  release();
}

void Renderer::release() noexcept {
  for (WGPUBuffer buffer : {view_buffer, counts, draws, readback, opaque_cells, unsorted_cells, sorted_cells})
    if (buffer) wgpuBufferRelease(buffer);
  for (WGPUComputePipeline pipeline : {find_visible, prepare_draws, sort_transparent})
    if (pipeline) wgpuComputePipelineRelease(pipeline);
  for (WGPURenderPipeline pipeline : {draw_opaque, draw_floor, draw_transparent})
    if (pipeline) wgpuRenderPipelineRelease(pipeline);
  if (depth_view) wgpuTextureViewRelease(depth_view);
  if (depth_texture) wgpuTextureRelease(depth_texture);
}

void Renderer::growOpaque(std::uint32_t capacity) {
  if (opaque_cells) wgpuBufferRelease(opaque_cells);
  opaque_cells = nullptr;
  opaque_cells = gpu.createBuffer(capacity * CELL_BYTES, WGPUBufferUsage_Storage | WGPUBufferUsage_CopySrc);
  opaque_capacity = capacity;
}

void Renderer::growTransparent(std::uint32_t capacity) {
  for (WGPUBuffer* buffer : {&unsorted_cells, &sorted_cells}) {
    if (*buffer) wgpuBufferRelease(*buffer);
    *buffer = nullptr;
    *buffer = gpu.createBuffer(capacity * CELL_BYTES, WGPUBufferUsage_Storage | WGPUBufferUsage_CopySrc);
  }
  transparent_capacity = capacity;
}

void Renderer::createPipelines(WGPUTextureFormat target_format) {
  WGPUShaderModule visible = gpu.createShader(visibleConstants(), {"view.wgsl", "visible.wgsl"});
  find_visible = gpu.createComputePipeline(visible, "findVisible");
  prepare_draws = gpu.createComputePipeline(visible, "prepareDraws");
  sort_transparent = gpu.createComputePipeline(visible, "sortTransparent");
  wgpuShaderModuleRelease(visible);

  WGPUShaderModule draw = gpu.createShader(drawConstants(), {"view.wgsl", "draw.wgsl"});
  const auto create = [&](const char* vertex, const char* fragment, bool transparent) {
    const WGPUBlendComponent over = {WGPUBlendOperation_Add, WGPUBlendFactor_SrcAlpha,
                                     WGPUBlendFactor_OneMinusSrcAlpha};
    const WGPUBlendState blend = {over, over};
    WGPUColorTargetState target = WGPU_COLOR_TARGET_STATE_INIT;
    target.format = target_format;
    target.blend = transparent ? &blend : nullptr;
    WGPUFragmentState fragment_state = WGPU_FRAGMENT_STATE_INIT;
    fragment_state.module = draw;
    fragment_state.entryPoint = view(fragment);
    fragment_state.targetCount = 1;
    fragment_state.targets = &target;
    WGPUDepthStencilState depth = WGPU_DEPTH_STENCIL_STATE_INIT;
    depth.format = DEPTH_FORMAT;
    depth.depthWriteEnabled = transparent ? WGPUOptionalBool_False : WGPUOptionalBool_True;
    depth.depthCompare = WGPUCompareFunction_Less;

    WGPURenderPipelineDescriptor descriptor = WGPU_RENDER_PIPELINE_DESCRIPTOR_INIT;
    descriptor.vertex.module = draw;
    descriptor.vertex.entryPoint = view(vertex);
    descriptor.primitive.topology = WGPUPrimitiveTopology_TriangleList;
    descriptor.primitive.frontFace = WGPUFrontFace_CW;
    descriptor.primitive.cullMode = transparent ? WGPUCullMode_None : WGPUCullMode_Back;
    descriptor.depthStencil = &depth;
    descriptor.fragment = &fragment_state;
    WGPURenderPipeline pipeline = wgpuDeviceCreateRenderPipeline(gpu.device, &descriptor);
    gpu.check();
    return pipeline;
  };
  draw_opaque = create("cellVertex", "cellFragment", false);
  draw_floor = create("floorVertex", "floorFragment", false);
  draw_transparent = create("cellVertex", "cellFragment", true);
  wgpuShaderModuleRelease(draw);
}

void Renderer::resizeDepth(std::uint32_t width, std::uint32_t height) {
  if (width == depth_width && height == depth_height) return;
  if (depth_view) wgpuTextureViewRelease(depth_view);
  if (depth_texture) wgpuTextureRelease(depth_texture);

  WGPUTextureDescriptor descriptor = WGPU_TEXTURE_DESCRIPTOR_INIT;
  descriptor.usage = WGPUTextureUsage_RenderAttachment;
  descriptor.dimension = WGPUTextureDimension_2D;
  descriptor.size = {width, height, 1};
  descriptor.format = DEPTH_FORMAT;
  depth_texture = wgpuDeviceCreateTexture(gpu.device, &descriptor);
  depth_view = wgpuTextureCreateView(depth_texture, nullptr);
  depth_width = width;
  depth_height = height;
}

void Renderer::writeView(std::uint32_t width, std::uint32_t height, const Camera& camera,
                         unsigned render_distance) {
  const std::uint32_t phase = world.livePhase();
  const glm::dvec3 position = camera.getPosition();

  View v{};
  v.view_projection = glm::mat4(camera.viewProjection(static_cast<double>(width) / height));
  v.tiles = world.tileGrid(phase);
  v.phase = phase;
  v.size = world.size();
  v.row_width = Dispatch(world.tileCount(phase), WORKGROUP_SIZE).row_width;
  v.camera_cell = glm::ivec3(glm::floor(position + 0.5)); // Cells are centered on integers.
  v.render_distance = static_cast<float>(render_distance);
  v.player = glm::vec2(position.x, position.z);
  v.opaque_capacity = opaque_capacity;
  v.transparent_capacity = transparent_capacity;
  const glm::dvec2 center(std::floor(position.x), std::floor(position.z));
  v.floor_min = glm::vec2(center - (render_distance + 0.5));
  v.floor_max = glm::vec2(center + (render_distance + 0.5));
  v.light = LIGHT_SOURCE_POS;
  v.light_ambient = LIGHT_SOURCE_AMBIENT;
  v.light_intensity = LIGHT_SOURCE_INTENSITY;
  wgpuQueueWriteBuffer(gpu.queue, view_buffer, 0, &v, sizeof(v));
}

void Renderer::listCells(WGPUCommandEncoder encoder) {
  const std::uint32_t phase = world.livePhase();
  const Dispatch dispatch(world.tileCount(phase), WORKGROUP_SIZE);

  wgpuCommandEncoderClearBuffer(encoder, counts, 0, WGPU_WHOLE_SIZE);

  WGPUBindGroup find_group = gpu.createBindGroup(
      find_visible, {{0, view_buffer}, {1, world.tileBuffer(phase)}, {2, opaque_cells},
                     {3, unsorted_cells}, {4, counts}});
  WGPUBindGroup prepare_group =
      gpu.createBindGroup(prepare_draws, {{0, view_buffer}, {4, counts}, {5, draws}});
  WGPUBindGroup sort_group = gpu.createBindGroup(
      sort_transparent, {{0, view_buffer}, {3, unsorted_cells}, {4, counts}, {6, sorted_cells}});

  WGPUComputePassEncoder pass = wgpuCommandEncoderBeginComputePass(encoder, nullptr);
  wgpuComputePassEncoderSetPipeline(pass, find_visible);
  wgpuComputePassEncoderSetBindGroup(pass, 0, find_group, 0, nullptr);
  wgpuComputePassEncoderDispatchWorkgroups(pass, dispatch.columns, dispatch.rows, 1);
  wgpuComputePassEncoderSetPipeline(pass, prepare_draws);
  wgpuComputePassEncoderSetBindGroup(pass, 0, prepare_group, 0, nullptr);
  wgpuComputePassEncoderDispatchWorkgroups(pass, 1, 1, 1);
  wgpuComputePassEncoderSetPipeline(pass, sort_transparent);
  wgpuComputePassEncoderSetBindGroup(pass, 0, sort_group, 0, nullptr);
  wgpuComputePassEncoderDispatchWorkgroupsIndirect(pass, draws, SORT_DISPATCH);
  wgpuComputePassEncoderEnd(pass);
  wgpuComputePassEncoderRelease(pass);

  for (WGPUBindGroup group : {find_group, prepare_group, sort_group}) wgpuBindGroupRelease(group);

  if (readback_state == Readback::Idle) {
    wgpuCommandEncoderCopyBufferToBuffer(encoder, counts, 0, readback, 0, sizeof(Counts));
    readback_state = Readback::Copied;
  }
}

void Renderer::drawCells(WGPUCommandEncoder encoder, WGPUTextureView target) {
  WGPURenderPassColorAttachment color = WGPU_RENDER_PASS_COLOR_ATTACHMENT_INIT;
  color.view = target;
  color.loadOp = WGPULoadOp_Clear;
  color.storeOp = WGPUStoreOp_Store;
  color.clearValue = {25 / 255.0, 25 / 255.0, 25 / 255.0, 1.0};
  WGPURenderPassDepthStencilAttachment depth = WGPU_RENDER_PASS_DEPTH_STENCIL_ATTACHMENT_INIT;
  depth.view = depth_view;
  depth.depthLoadOp = WGPULoadOp_Clear;
  depth.depthStoreOp = WGPUStoreOp_Discard;
  depth.depthClearValue = 1.0F;
  WGPURenderPassDescriptor descriptor = WGPU_RENDER_PASS_DESCRIPTOR_INIT;
  descriptor.colorAttachmentCount = 1;
  descriptor.colorAttachments = &color;
  descriptor.depthStencilAttachment = &depth;
  WGPURenderPassEncoder pass = wgpuCommandEncoderBeginRenderPass(encoder, &descriptor);

  const auto bind = [&](WGPURenderPipeline pipeline, std::initializer_list<Gpu::Binding> bindings) {
    WGPUBindGroupLayout layout = wgpuRenderPipelineGetBindGroupLayout(pipeline, 0);
    WGPUBindGroup group = gpu.createBindGroup(layout, bindings);
    wgpuRenderPassEncoderSetPipeline(pass, pipeline);
    wgpuRenderPassEncoderSetBindGroup(pass, 0, group, 0, nullptr);
    wgpuBindGroupRelease(group);
    wgpuBindGroupLayoutRelease(layout);
  };
  bind(draw_opaque, {{0, view_buffer}, {1, opaque_cells}});
  wgpuRenderPassEncoderDrawIndirect(pass, draws, OPAQUE_DRAW);
  // Opaque, so it goes before the transparent cells.
  bind(draw_floor, {{0, view_buffer}});
  wgpuRenderPassEncoderDraw(pass, 6, 1, 0, 0);
  bind(draw_transparent, {{0, view_buffer}, {1, sorted_cells}});
  wgpuRenderPassEncoderDrawIndirect(pass, draws, TRANSPARENT_DRAW);

  wgpuRenderPassEncoderEnd(pass);
  wgpuRenderPassEncoderRelease(pass);
}

void Renderer::render(WGPUCommandEncoder encoder, WGPUTextureView target, std::uint32_t width,
                      std::uint32_t height, const Camera& camera, unsigned render_distance) {
  resizeDepth(width, height);
  writeView(width, height, camera, render_distance);
  listCells(encoder);
  drawCells(encoder, target);
}

void Renderer::finishFrame() {
  if (readback_state == Readback::Copied) {
    readback_state = Readback::Mapping;
    WGPUBufferMapCallbackInfo on_map = WGPU_BUFFER_MAP_CALLBACK_INFO_INIT;
    on_map.mode = WGPUCallbackMode_AllowProcessEvents;
    on_map.callback = [](WGPUMapAsyncStatus status, WGPUStringView, void* renderer, void*) {
      static_cast<Renderer*>(renderer)->readback_state =
          status == WGPUMapAsyncStatus_Success ? Readback::Mapped : Readback::Idle;
    };
    on_map.userdata1 = this;
    wgpuBufferMapAsync(readback, WGPUMapMode_Read, 0, sizeof(Counts), on_map);
  }
  wgpuDevicePoll(gpu.device, false, nullptr);
  gpu.check();
  if (readback_state != Readback::Mapped) return;

  const Counts found =
      *static_cast<const Counts*>(wgpuBufferGetConstMappedRange(readback, 0, sizeof(Counts)));
  wgpuBufferUnmap(readback);
  readback_state = Readback::Idle;

  lists_fit = found.opaque <= opaque_capacity && found.transparent <= transparent_capacity;
  // Leave room to spare: a growing world would otherwise get here every few frames.
  if (found.opaque > opaque_capacity) growOpaque(found.opaque + found.opaque / 2);
  if (found.transparent > transparent_capacity) growTransparent(found.transparent + found.transparent / 2);
}

Renderer::Cells Renderer::readCells() const {
  const auto readList = [&](WGPUBuffer buffer, std::uint32_t count) {
    std::vector<glm::uvec2> cells(count);
    if (count) std::memcpy(cells.data(), gpu.read(buffer, count * CELL_BYTES).data(), count * CELL_BYTES);
    return cells;
  };
  Counts found;
  std::memcpy(&found, gpu.read(counts, sizeof(found)).data(), sizeof(found));
  return {readList(opaque_cells, std::min(found.opaque, opaque_capacity)),
          readList(sorted_cells, std::min(found.transparent, transparent_capacity))};
}
