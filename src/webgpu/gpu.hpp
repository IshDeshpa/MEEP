#pragma once

#include <webgpu/webgpu.h>
#include <webgpu/wgpu.h>

#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

inline WGPUStringView view(std::string_view s) { return {s.data(), s.size()}; }

// The device, its queue, and blocking helpers. Throws std::runtime_error on failure.
struct Gpu {
  WGPUInstance instance = nullptr;
  WGPUAdapter adapter = nullptr;
  WGPUDevice device = nullptr;
  WGPUQueue queue = nullptr;
  bool timestamps = false;
  std::string name; // Adapter and backend.

  explicit Gpu(WGPUBackendType backend = WGPUBackendType_Undefined);
  ~Gpu();
  Gpu(const Gpu&) = delete;
  Gpu& operator=(const Gpu&) = delete;

  // size is rounded up to 4 bytes.
  WGPUBuffer createBuffer(std::uint64_t size, WGPUBufferUsage usage) const;
  std::vector<std::byte> read(WGPUBuffer source, std::uint64_t size) const;
  void wait() const;  // Until all submitted work is done.
  void check() const; // Throws the first WebGPU error so far, if any.

private:
  std::string error;
  void release() noexcept;
};
