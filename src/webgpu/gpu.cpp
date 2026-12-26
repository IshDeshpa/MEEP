#include "gpu.hpp"

#include <cstring>
#include <stdexcept>

static std::string toString(WGPUStringView s) {
  if (!s.data) return {};
  return s.length == WGPU_STRLEN ? std::string(s.data) : std::string(s.data, s.length);
}

static const char* backendName(WGPUBackendType backend) {
  switch (backend) {
    case WGPUBackendType_D3D12: return "D3D12";
    case WGPUBackendType_Vulkan: return "Vulkan";
    case WGPUBackendType_Metal: return "Metal";
    default: return "other";
  }
}

Gpu::Gpu(WGPUBackendType backend) {
  try {
    instance = wgpuCreateInstance(nullptr);
    if (!instance) throw std::runtime_error("WebGPU is not available");

    WGPURequestAdapterOptions options = WGPU_REQUEST_ADAPTER_OPTIONS_INIT;
    options.powerPreference = WGPUPowerPreference_HighPerformance;
    options.backendType = backend;
    WGPURequestAdapterCallbackInfo on_adapter = WGPU_REQUEST_ADAPTER_CALLBACK_INFO_INIT;
    on_adapter.mode = WGPUCallbackMode_AllowProcessEvents;
    on_adapter.callback = [](WGPURequestAdapterStatus, WGPUAdapter result, WGPUStringView message,
                             void* gpu, void*) {
      static_cast<Gpu*>(gpu)->adapter = result;
      if (!result) static_cast<Gpu*>(gpu)->error = toString(message);
    };
    on_adapter.userdata1 = this;
    wgpuInstanceRequestAdapter(instance, &options, on_adapter);
    wgpuInstanceProcessEvents(instance);
    if (!adapter) throw std::runtime_error("No GPU adapter: " + error);

    WGPUAdapterInfo info = WGPU_ADAPTER_INFO_INIT;
    wgpuAdapterGetInfo(adapter, &info);
    name = toString(info.device) + " (" + backendName(info.backendType) + ")";
    wgpuAdapterInfoFreeMembers(info);

    // Ask for everything the adapter has: large worlds exceed the default limits.
    WGPULimits limits = WGPU_LIMITS_INIT;
    wgpuAdapterGetLimits(adapter, &limits);
    timestamps = wgpuAdapterHasFeature(adapter, WGPUFeatureName_TimestampQuery);
    const WGPUFeatureName feature = WGPUFeatureName_TimestampQuery;

    WGPUDeviceDescriptor descriptor = WGPU_DEVICE_DESCRIPTOR_INIT;
    descriptor.requiredLimits = &limits;
    descriptor.requiredFeatureCount = timestamps ? 1 : 0;
    descriptor.requiredFeatures = &feature;
    descriptor.uncapturedErrorCallbackInfo.callback =
        [](WGPUDevice const*, WGPUErrorType, WGPUStringView message, void* gpu, void*) {
          std::string& first = static_cast<Gpu*>(gpu)->error;
          if (first.empty()) first = toString(message);
        };
    descriptor.uncapturedErrorCallbackInfo.userdata1 = this;

    WGPURequestDeviceCallbackInfo on_device = WGPU_REQUEST_DEVICE_CALLBACK_INFO_INIT;
    on_device.mode = WGPUCallbackMode_AllowProcessEvents;
    on_device.callback = [](WGPURequestDeviceStatus, WGPUDevice result, WGPUStringView message,
                            void* gpu, void*) {
      static_cast<Gpu*>(gpu)->device = result;
      if (!result) static_cast<Gpu*>(gpu)->error = toString(message);
    };
    on_device.userdata1 = this;
    wgpuAdapterRequestDevice(adapter, &descriptor, on_device);
    wgpuInstanceProcessEvents(instance);
    if (!device) throw std::runtime_error("No GPU device: " + error);
    queue = wgpuDeviceGetQueue(device);
  } catch (...) {
    release();
    throw;
  }
}

Gpu::~Gpu() { release(); }

void Gpu::release() noexcept {
  if (queue) wgpuQueueRelease(queue);
  if (device) wgpuDeviceRelease(device);
  if (adapter) wgpuAdapterRelease(adapter);
  if (instance) wgpuInstanceRelease(instance);
}

void Gpu::check() const {
  if (!error.empty()) throw std::runtime_error("WebGPU: " + error);
}

void Gpu::wait() const {
  wgpuDevicePoll(device, true, nullptr);
  check();
}

WGPUBuffer Gpu::createBuffer(std::uint64_t size, WGPUBufferUsage usage) const {
  WGPUBufferDescriptor descriptor = WGPU_BUFFER_DESCRIPTOR_INIT;
  descriptor.size = (size + 3) & ~std::uint64_t{3};
  descriptor.usage = usage;
  WGPUBuffer buffer = wgpuDeviceCreateBuffer(device, &descriptor);
  check();
  if (!buffer) throw std::runtime_error("WebGPU: buffer allocation failed");
  return buffer;
}

std::vector<std::byte> Gpu::read(WGPUBuffer source, std::uint64_t size) const {
  WGPUBuffer staging = createBuffer(size, WGPUBufferUsage_MapRead | WGPUBufferUsage_CopyDst);
  WGPUCommandEncoder encoder = wgpuDeviceCreateCommandEncoder(device, nullptr);
  wgpuCommandEncoderCopyBufferToBuffer(encoder, source, 0, staging, 0, size);
  WGPUCommandBuffer commands = wgpuCommandEncoderFinish(encoder, nullptr);
  wgpuQueueSubmit(queue, 1, &commands);
  wgpuCommandBufferRelease(commands);
  wgpuCommandEncoderRelease(encoder);

  bool mapped = false;
  WGPUBufferMapCallbackInfo on_map = WGPU_BUFFER_MAP_CALLBACK_INFO_INIT;
  on_map.mode = WGPUCallbackMode_AllowProcessEvents;
  on_map.callback = [](WGPUMapAsyncStatus status, WGPUStringView, void* result, void*) {
    *static_cast<bool*>(result) = status == WGPUMapAsyncStatus_Success;
  };
  on_map.userdata1 = &mapped;
  wgpuBufferMapAsync(staging, WGPUMapMode_Read, 0, size, on_map);
  wgpuDevicePoll(device, true, nullptr);

  std::vector<std::byte> out;
  if (mapped) {
    out.resize(size);
    std::memcpy(out.data(), wgpuBufferGetConstMappedRange(staging, 0, size), size);
    wgpuBufferUnmap(staging);
  }
  wgpuBufferRelease(staging);
  check();
  if (!mapped) throw std::runtime_error("WebGPU: reading a buffer failed");
  return out;
}
