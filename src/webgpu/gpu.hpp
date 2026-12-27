#pragma once

#include <webgpu/webgpu.h>
#include <webgpu/wgpu.h>

#include <cstddef>
#include <cstdint>
#include <functional>
#include <initializer_list>
#include <string>
#include <string_view>
#include <vector>

inline WGPUStringView view(std::string_view s) { return {s.data(), s.size()}; }

// The device, its queue, and helpers. Throws std::runtime_error on failure.
struct Gpu {
  using CreateSurface = std::function<WGPUSurface(WGPUInstance)>;

  WGPUInstance instance = nullptr;
  WGPUSurface surface = nullptr; // Only if create_surface was given.
  WGPUAdapter adapter = nullptr;
  WGPUDevice device = nullptr;
  WGPUQueue queue = nullptr;
  bool timestamps = false;
  std::string name; // Adapter and backend.

  explicit Gpu(WGPUBackendType backend = WGPUBackendType_Undefined,
               const CreateSurface& create_surface = {});
  ~Gpu();
  Gpu(const Gpu&) = delete;
  Gpu& operator=(const Gpu&) = delete;

  // size is rounded up to 4 bytes.
  WGPUBuffer createBuffer(std::uint64_t size, WGPUBufferUsage usage) const;
  // Compiles constants followed by the named files from src/webgpu.
  WGPUShaderModule createShader(const std::string& constants,
                                std::initializer_list<const char*> files) const;
  WGPUComputePipeline createComputePipeline(WGPUShaderModule module, const char* entry_point,
                                            WGPUPipelineLayout layout = nullptr) const;

  struct Binding {
    std::uint32_t index;
    WGPUBuffer buffer;
    std::uint64_t size = WGPU_WHOLE_SIZE;
  };
  WGPUBindGroup createBindGroup(WGPUBindGroupLayout layout,
                                std::initializer_list<Binding> bindings) const;
  // For pipelines with an automatic layout.
  WGPUBindGroup createBindGroup(WGPUComputePipeline pipeline,
                                std::initializer_list<Binding> bindings) const;

  WGPUCommandEncoder createEncoder() const;
  void submit(WGPUCommandEncoder encoder) const; // Also releases it.

  std::vector<std::byte> read(WGPUBuffer source, std::uint64_t size) const;
  void wait() const;  // Until all submitted work is done.
  void check() const; // Throws the first WebGPU error so far, if any.

private:
  std::string error;
  void requestAdapter(WGPUBackendType backend);
  void requestDevice();
  void release() noexcept;
};

// Workgroup counts that cover count threads. Large counts need a second dimension.
struct Dispatch {
  std::uint32_t columns, rows, row_width; // row_width in threads.
  Dispatch(std::uint32_t count, std::uint32_t workgroup_size);
};
