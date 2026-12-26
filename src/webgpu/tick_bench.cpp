// Headless WebGPU tick benchmark, the counterpart of tests/tick_bench.cu.
//
// Usage: tick_bench --world FILE --lut FILE [--ticks N] [--backend vulkan|d3d12|metal]
//                   [--dump FILE]
// --dump writes the final padded world, to compare with the CUDA tick_bench.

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
    std::uint32_t ticks = 300;
    WGPUBackendType backend = WGPUBackendType_Undefined;
    for (int i = 1; i + 1 < argc; i += 2) {
      const std::string option = argv[i], value = argv[i + 1];
      if (option == "--world") world_path = value;
      else if (option == "--lut") lut_path = value;
      else if (option == "--ticks") ticks = std::stoul(value);
      else if (option == "--dump") dump_path = value;
      else if (option == "--backend" && value == "vulkan") backend = WGPUBackendType_Vulkan;
      else if (option == "--backend" && value == "d3d12") backend = WGPUBackendType_D3D12;
      else if (option == "--backend" && value == "metal") backend = WGPUBackendType_Metal;
      else throw std::runtime_error("Unknown option: " + option + " " + value);
    }
    if (argc % 2 == 0 || world_path.empty() || lut_path.empty() || ticks <= 4)
      throw std::runtime_error("Usage: tick_bench --world FILE --lut FILE [--ticks N>4] "
                               "[--backend vulkan|d3d12|metal] [--dump FILE]");

    Gpu gpu(backend);
    World world(gpu, world_path, lut_path);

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

    std::vector<double> host_ms, gpu_ms;
    using Clock = std::chrono::steady_clock;
    for (std::uint32_t tick = 0; tick < ticks; ++tick) {
      const auto start = Clock::now();
      world.update(tick, queries);
      gpu.wait();
      const std::chrono::duration<double, std::milli> elapsed = Clock::now() - start;
      if (tick < 4) continue; // Warm-up, as in the CUDA benchmark.
      host_ms.push_back(elapsed.count());

      if (!queries) continue;
      WGPUCommandEncoder encoder = wgpuDeviceCreateCommandEncoder(gpu.device, nullptr);
      wgpuCommandEncoderResolveQuerySet(encoder, queries, 0, 2, resolved, 0);
      WGPUCommandBuffer commands = wgpuCommandEncoderFinish(encoder, nullptr);
      wgpuQueueSubmit(gpu.queue, 1, &commands);
      wgpuCommandBufferRelease(commands);
      wgpuCommandEncoderRelease(encoder);
      std::uint64_t stamps[2];
      std::memcpy(stamps, gpu.read(resolved, sizeof(stamps)).data(), sizeof(stamps));
      gpu_ms.push_back((stamps[1] - stamps[0]) * period_ns / 1e6);
    }

    std::printf("%s, %ux%ux%u, %u ticks\n", gpu.name.c_str(), world.size[0], world.size[1],
                world.size[2], ticks);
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
