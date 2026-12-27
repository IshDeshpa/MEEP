// Headless render benchmark. Each frame is waited for, so the times cover the full
// render path.
//
// Usage: render_bench --world FILE --lut FILE [--frames N] [--ticks N]
//                     [--backend vulkan|d3d12|metal] [--camera X,Y,Z,DX,DY,DZ]
//                     [--width W] [--height H] [--dump FILE]
// --ticks runs the world first. --dump writes the last frame as a PPM.

#include "gpu.hpp"
#include "renderer.hpp"
#include "world.hpp"

#include "config.hpp"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

// The buffer rows must be multiples of 256 bytes.
static void dumpTexture(const Gpu& gpu, WGPUTexture texture, std::uint32_t width,
                        std::uint32_t height, const std::string& path) {
  const std::uint32_t row_bytes = (width * 4 + 255) / 256 * 256;
  WGPUBuffer buffer = gpu.createBuffer(std::uint64_t{row_bytes} * height,
                                       WGPUBufferUsage_CopyDst | WGPUBufferUsage_CopySrc);
  WGPUTexelCopyTextureInfo source = WGPU_TEXEL_COPY_TEXTURE_INFO_INIT;
  source.texture = texture;
  WGPUTexelCopyBufferInfo destination = WGPU_TEXEL_COPY_BUFFER_INFO_INIT;
  destination.buffer = buffer;
  destination.layout.bytesPerRow = row_bytes;
  destination.layout.rowsPerImage = height;
  const WGPUExtent3D size = {width, height, 1};
  WGPUCommandEncoder encoder = gpu.createEncoder();
  wgpuCommandEncoderCopyTextureToBuffer(encoder, &source, &destination, &size);
  gpu.submit(encoder);
  const std::vector<std::byte> pixels = gpu.read(buffer, std::uint64_t{row_bytes} * height);
  wgpuBufferRelease(buffer);

  std::ofstream file(path, std::ios::binary);
  file << "P6\n" << width << ' ' << height << "\n255\n";
  for (std::uint32_t y = 0; y < height; ++y)
    for (std::uint32_t x = 0; x < width; ++x)
      file.write(reinterpret_cast<const char*>(&pixels[std::size_t{y} * row_bytes + x * 4]), 3);
}

int main(int argc, char* argv[]) {
  try {
    std::string world_path, lut_path, dump_path;
    std::uint32_t frames = 300, ticks = 0, width = SCREEN_WIDTH, height = SCREEN_HEIGHT;
    glm::dvec3 position, direction;
    bool camera_given = false;
    WGPUBackendType backend = WGPUBackendType_Undefined;
    for (int i = 1; i + 1 < argc; i += 2) {
      const std::string option = argv[i], value = argv[i + 1];
      if (option == "--world") world_path = value;
      else if (option == "--lut") lut_path = value;
      else if (option == "--frames") frames = std::stoul(value);
      else if (option == "--ticks") ticks = std::stoul(value);
      else if (option == "--width") width = std::stoul(value);
      else if (option == "--height") height = std::stoul(value);
      else if (option == "--dump") dump_path = value;
      else if (option == "--camera" &&
               std::sscanf(value.c_str(), "%lf,%lf,%lf,%lf,%lf,%lf", &position.x, &position.y,
                           &position.z, &direction.x, &direction.y, &direction.z) == 6)
        camera_given = true;
      else if (option == "--backend" && value == "vulkan") backend = WGPUBackendType_Vulkan;
      else if (option == "--backend" && value == "d3d12") backend = WGPUBackendType_D3D12;
      else if (option == "--backend" && value == "metal") backend = WGPUBackendType_Metal;
      else throw std::runtime_error("Unknown option: " + option + " " + value);
    }
    if (argc % 2 == 0 || world_path.empty() || lut_path.empty() || !frames || !width || !height)
      throw std::runtime_error("--world FILE and --lut FILE are required");

    Gpu gpu(backend);
    World world(gpu, WorldData::load(world_path), lut_path);
    Renderer renderer(gpu, world, WGPUTextureFormat_RGBA8Unorm);

    WGPUTextureDescriptor descriptor = WGPU_TEXTURE_DESCRIPTOR_INIT;
    descriptor.usage = WGPUTextureUsage_RenderAttachment | WGPUTextureUsage_CopySrc;
    descriptor.dimension = WGPUTextureDimension_2D;
    descriptor.size = {width, height, 1};
    descriptor.format = WGPUTextureFormat_RGBA8Unorm;
    WGPUTexture texture = wgpuDeviceCreateTexture(gpu.device, &descriptor);
    WGPUTextureView target = wgpuTextureCreateView(texture, nullptr);

    if (!camera_given) {
      const glm::dvec3 size(world.size()), center = (size - 1.0) * 0.5;
      const double offset = std::clamp(0.75 * std::max(size.x, size.z), 10.0, 0.75 * RENDER_DISTANCE);
      position = center + glm::dvec3(0.0, std::max(offset, 0.5 * size.y + 5.0), -offset);
      direction = center - position;
    }
    Camera camera;
    camera.setPose(position, direction);

    for (std::uint32_t tick = 0; tick < ticks;) {
      const std::uint32_t count = std::min(ticks - tick, World::MAX_TICKS_PER_SUBMIT);
      WGPUCommandEncoder encoder = gpu.createEncoder();
      world.update(encoder, count);
      gpu.submit(encoder);
      tick += count;
    }

    const auto renderFrame = [&] {
      WGPUCommandEncoder encoder = gpu.createEncoder();
      renderer.render(encoder, target, width, height, camera, RENDER_DISTANCE);
      gpu.submit(encoder);
      gpu.wait();
      renderer.finishFrame();
    };
    for (int i = 0; i < 30 || !renderer.complete(); ++i) renderFrame();

    using Clock = std::chrono::steady_clock;
    std::vector<double> ms;
    for (std::uint32_t i = 0; i < frames; ++i) {
      const auto start = Clock::now();
      renderFrame();
      ms.push_back(std::chrono::duration<double, std::milli>(Clock::now() - start).count());
    }
    double sum = 0;
    for (double t : ms) sum += t;
    std::sort(ms.begin(), ms.end());
    std::printf("%s: %u frames at %ux%u, mean %.3f ms (%.1f FPS), p50 %.3f ms, p95 %.3f ms\n",
                gpu.name.c_str(), frames, width, height, sum / frames, 1000 * frames / sum,
                ms[frames / 2], ms[frames * 95 / 100]);

    if (!dump_path.empty()) dumpTexture(gpu, texture, width, height, dump_path);
    wgpuTextureViewRelease(target);
    wgpuTextureRelease(texture);
  } catch (const std::exception& error) {
    std::cerr << "FAIL: " << error.what() << '\n';
    return 1;
  }
}
