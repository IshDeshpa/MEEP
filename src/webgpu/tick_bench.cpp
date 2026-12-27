// Headless tick benchmark.
//
// Usage: tick_bench --world FILE --lut FILE [--ticks N] [--skip N] [--batch N] [--dirty 0|1]
//                   [--backend vulkan|d3d12|metal] [--dump FILE]
//                   [--place TICK,X,Y,Z,RADIUS,ELEMENT]
// --skip leaves the first N ticks out of the times (default 4).
// --batch submits N ticks at a time, as the game does at high tick rates.
// --dump writes the final cells, with the shell, to compare runs.

#include "gpu.hpp"
#include "world.hpp"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

static void printTimes(const char* label, std::vector<double> ms) {
  double sum = 0;
  for (double t : ms) sum += t;
  std::sort(ms.begin(), ms.end());
  std::printf("%-5s mean %.4f ms, median %.4f, p99 %.4f\n", label, sum / ms.size(),
              ms[ms.size() / 2], ms[ms.size() * 99 / 100]);
}

int main(int argc, char* argv[]) {
  try {
    std::string world_path, lut_path, dump_path;
    std::uint32_t ticks = 300, batch = 1, skip = 4;
    bool dirty = false;
    struct { unsigned tick = 0; glm::ivec3 center; int radius = 0, element; } place;
    WGPUBackendType backend = WGPUBackendType_Undefined;
    for (int i = 1; i + 1 < argc; i += 2) {
      const std::string option = argv[i], value = argv[i + 1];
      if (option == "--world") world_path = value;
      else if (option == "--lut") lut_path = value;
      else if (option == "--ticks") ticks = std::stoul(value);
      else if (option == "--batch") batch = std::stoul(value);
      else if (option == "--skip") skip = std::stoul(value);
      else if (option == "--dirty") dirty = value != "0";
      else if (option == "--dump") dump_path = value;
      else if (option == "--place" &&
               std::sscanf(value.c_str(), "%u,%d,%d,%d,%d,%d", &place.tick, &place.center.x,
                           &place.center.y, &place.center.z, &place.radius, &place.element) == 6) {}
      else if (option == "--backend" && value == "vulkan") backend = WGPUBackendType_Vulkan;
      else if (option == "--backend" && value == "d3d12") backend = WGPUBackendType_D3D12;
      else if (option == "--backend" && value == "metal") backend = WGPUBackendType_Metal;
      else throw std::runtime_error("Unknown option: " + option + " " + value);
    }
    if (argc % 2 == 0 || world_path.empty() || lut_path.empty() || ticks <= skip || batch == 0 ||
        batch > World::MAX_TICKS_PER_SUBMIT)
      throw std::runtime_error("Usage: tick_bench --world FILE --lut FILE [--ticks N] [--skip N] [--dirty 0|1] "
                               "[--batch N<=64] [--backend vulkan|d3d12|metal] [--dump FILE] "
                               "[--place TICK,X,Y,Z,RADIUS,ELEMENT]");

    Gpu gpu(backend);
    World world(gpu, WorldData::load(world_path), lut_path, dirty);

    WGPUQuerySet queries = nullptr;
    WGPUBuffer resolved = nullptr;
    if (gpu.timestamps) {
      WGPUQuerySetDescriptor descriptor = WGPU_QUERY_SET_DESCRIPTOR_INIT;
      descriptor.type = WGPUQueryType_Timestamp;
      descriptor.count = 2;
      queries = wgpuDeviceCreateQuerySet(gpu.device, &descriptor);
      resolved = gpu.createBuffer(16, WGPUBufferUsage_QueryResolve | WGPUBufferUsage_CopySrc);
    }
    const double period_ns = queries ? wgpuQueueGetTimestampPeriod(gpu.queue) : 0;

    std::vector<double> host_ms, gpu_ms; // Per tick.
    using Clock = std::chrono::steady_clock;
    for (std::uint32_t tick = 0; tick < ticks;) {
      const std::uint32_t count = std::min(batch, ticks - tick);
      if (place.radius > 0 && tick <= place.tick && place.tick < tick + count) {
        WGPUCommandEncoder encoder = gpu.createEncoder();
        world.placeSphere(encoder, place.center, place.radius, static_cast<Element>(place.element));
        gpu.submit(encoder);
      }

      const auto start = Clock::now();
      WGPUCommandEncoder encoder = gpu.createEncoder();
      world.update(encoder, count, queries);
      gpu.submit(encoder);
      gpu.wait();
      const std::chrono::duration<double, std::milli> elapsed = Clock::now() - start;
      tick += count;
      if (tick <= skip) continue;
      host_ms.push_back(elapsed.count() / count);

      if (!queries) continue;
      encoder = gpu.createEncoder();
      wgpuCommandEncoderResolveQuerySet(encoder, queries, 0, 2, resolved, 0);
      gpu.submit(encoder);
      std::uint64_t stamps[2];
      std::memcpy(stamps, gpu.read(resolved, sizeof(stamps)).data(), sizeof(stamps));
      gpu_ms.push_back((stamps[1] - stamps[0]) * period_ns / 1e6 / count);
    }

    std::printf("%s, %ux%ux%u, %u ticks\n", gpu.name.c_str(), world.size().x, world.size().y,
                world.size().z, ticks);
    printTimes("host", host_ms);
    if (queries) printTimes("gpu", gpu_ms);

    if (!dump_path.empty()) {
      const std::vector<std::uint8_t> cells = world.download();
      std::ofstream(dump_path, std::ios::binary)
          .write(reinterpret_cast<const char*>(cells.data()), cells.size());
    }
    if (resolved) wgpuBufferRelease(resolved);
    if (queries) wgpuQuerySetRelease(queries);
  } catch (const std::exception& error) {
    std::cerr << "FAIL: " << error.what() << '\n';
    return 1;
  }
}
