#include "window.hpp"

#include "config.hpp"

#if defined(_WIN32)
#define GLFW_EXPOSE_NATIVE_WIN32
#elif defined(__APPLE__)
#define GLFW_EXPOSE_NATIVE_COCOA
#else
#define GLFW_EXPOSE_NATIVE_X11
#define GLFW_EXPOSE_NATIVE_WAYLAND
#endif
#define GLFW_INCLUDE_NONE
#include <GLFW/glfw3.h>
#include <GLFW/glfw3native.h>

#include "imgui.h"
#include "backends/imgui_impl_wgpu.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <stdexcept>
#include <utility>

static Window& from(GLFWwindow* window) {
  return *static_cast<Window*>(glfwGetWindowUserPointer(window));
}

Window::Window() {
  glfwSetErrorCallback([](int code, const char* message) {
    std::fprintf(stderr, "GLFW error %d: %s\n", code, message);
  });
  if (!glfwInit()) throw std::runtime_error("Unable to initialize GLFW");

  glfwWindowHint(GLFW_CLIENT_API, GLFW_NO_API);
  window = glfwCreateWindow(SCREEN_WIDTH, SCREEN_HEIGHT, "MEEP", nullptr, nullptr);
  if (!window) {
    glfwTerminate();
    throw std::runtime_error("Unable to create a window");
  }
  glfwSetWindowUserPointer(window, this);
  glfwSetKeyCallback(window, onKey);
  glfwSetMouseButtonCallback(window, onButton);
  glfwSetScrollCallback(window, onScroll);
  glfwSetWindowFocusCallback(window, onFocus);
}

Window::~Window() {
  if (texture) wgpuTextureRelease(texture);
  glfwDestroyWindow(window);
  glfwTerminate();
}

WGPUSurface Window::createSurface(WGPUInstance instance) const {
  ImGui_ImplWGPU_CreateSurfaceInfo info{};
  info.Instance = instance;
#if defined(_WIN32)
  info.System = "win32";
  info.RawWindow = glfwGetWin32Window(window);
  info.RawInstance = GetModuleHandle(nullptr);
#elif defined(__APPLE__)
  info.System = "cocoa";
  info.RawWindow = glfwGetCocoaWindow(window);
#else
  if (glfwGetPlatform() == GLFW_PLATFORM_WAYLAND) {
    info.System = "wayland";
    info.RawDisplay = glfwGetWaylandDisplay();
    info.RawSurface = glfwGetWaylandWindow(window);
  } else {
    info.System = "x11";
    info.RawDisplay = glfwGetX11Display();
    info.RawWindow = reinterpret_cast<void*>(glfwGetX11Window(window));
  }
#endif
  return ImGui_ImplWGPU_CreateWGPUSurfaceHelper(&info);
}

void Window::configureSurface(const Gpu& gpu, bool vsync) {
  device = gpu.device;
  surface = gpu.surface;

  WGPUSurfaceCapabilities capabilities = WGPU_SURFACE_CAPABILITIES_INIT;
  wgpuSurfaceGetCapabilities(surface, gpu.adapter, &capabilities);
  // The colors are already in sRGB, so an sRGB format would convert them twice.
  for (std::size_t i = 0; i < capabilities.formatCount && format == WGPUTextureFormat_Undefined; ++i)
    if (capabilities.formats[i] == WGPUTextureFormat_BGRA8Unorm ||
        capabilities.formats[i] == WGPUTextureFormat_RGBA8Unorm)
      format = capabilities.formats[i];
  if (!vsync)
    for (std::size_t i = 0; i < capabilities.presentModeCount; ++i)
      if (capabilities.presentModes[i] == WGPUPresentMode_Immediate)
        present_mode = WGPUPresentMode_Immediate;
  wgpuSurfaceCapabilitiesFreeMembers(capabilities);
  if (format == WGPUTextureFormat_Undefined)
    throw std::runtime_error("The window has no 8-bit color format");
  resizeSurface(true);
}

// Fits the surface to the window. Returns whether there is anything to draw to.
bool Window::resizeSurface(bool force) {
  int width, height;
  glfwGetFramebufferSize(window, &width, &height);
  if (width <= 0 || height <= 0) return false;
  const auto w = static_cast<std::uint32_t>(width), h = static_cast<std::uint32_t>(height);
  if (!force && w == surface_width && h == surface_height) return true;

  WGPUSurfaceConfiguration configuration = WGPU_SURFACE_CONFIGURATION_INIT;
  configuration.device = device;
  configuration.format = format;
  configuration.usage = WGPUTextureUsage_RenderAttachment;
  configuration.width = w;
  configuration.height = h;
  configuration.presentMode = present_mode;
  wgpuSurfaceConfigure(surface, &configuration);
  surface_width = w;
  surface_height = h;
  return true;
}

WGPUTexture Window::acquire() {
  if (!resizeSurface(false)) return nullptr;

  WGPUSurfaceTexture current = WGPU_SURFACE_TEXTURE_INIT;
  wgpuSurfaceGetCurrentTexture(surface, &current);
  if (current.status == WGPUSurfaceGetCurrentTextureStatus_SuccessOptimal ||
      current.status == WGPUSurfaceGetCurrentTextureStatus_SuccessSuboptimal)
    return texture = current.texture;

  // Usually the window just changed; skip this frame.
  if (current.texture) wgpuTextureRelease(current.texture);
  resizeSurface(true);
  return nullptr;
}

void Window::present() {
  wgpuSurfacePresent(surface);
  wgpuTextureRelease(std::exchange(texture, nullptr));
}

bool Window::shouldClose() const { return glfwWindowShouldClose(window); }

bool Window::isDown(int key) const { return glfwGetKey(window, key) == GLFW_PRESS; }

Input Window::poll() {
  glfwPollEvents();
  if (!mouse_captured) return {};

  Input input;
  double x, y;
  glfwGetCursorPos(window, &x, &y);
  input.turn_x = x - std::exchange(cursor_x, x);
  input.turn_y = y - std::exchange(cursor_y, y);

  const bool shift = isDown(GLFW_KEY_LEFT_SHIFT) || isDown(GLFW_KEY_RIGHT_SHIFT);
  const bool ctrl = isDown(GLFW_KEY_LEFT_CONTROL) || isDown(GLFW_KEY_RIGHT_CONTROL);
  input.forward = isDown(GLFW_KEY_W) - isDown(GLFW_KEY_S);
  input.left = isDown(GLFW_KEY_A) - isDown(GLFW_KEY_D);
  if (ctrl) input.up = -1;
  else if (isDown(GLFW_KEY_SPACE)) input.up = shift ? -1 : 1;

  // Trackpads scroll by fractions, which carry over.
  input.scroll = static_cast<int>(pending_scroll);
  input.shift_scroll = static_cast<int>(pending_shift_scroll);
  pending_scroll -= input.scroll;
  pending_shift_scroll -= input.shift_scroll;
  input.place = std::exchange(pending_place, false);
  return input;
}

void Window::capture() {
  glfwSetInputMode(window, GLFW_CURSOR, GLFW_CURSOR_DISABLED);
  if (glfwRawMouseMotionSupported()) glfwSetInputMode(window, GLFW_RAW_MOUSE_MOTION, GLFW_TRUE);
  glfwGetCursorPos(window, &cursor_x, &cursor_y);
  pending_scroll = pending_shift_scroll = 0;
  pending_place = false;
  mouse_captured = true;
  ImGui::GetIO().ConfigFlags |= ImGuiConfigFlags_NoMouse;
}

void Window::release() {
  if (!mouse_captured) return;
  mouse_captured = false;
  glfwSetInputMode(window, GLFW_CURSOR, GLFW_CURSOR_NORMAL);
  ImGui::GetIO().ConfigFlags &= ~ImGuiConfigFlags_NoMouse;
}

void Window::onKey(GLFWwindow* w, int key, int, int action, int) {
  if (key == GLFW_KEY_ESCAPE && action == GLFW_PRESS) from(w).release();
}

void Window::onButton(GLFWwindow* w, int button, int action, int) {
  if (button != GLFW_MOUSE_BUTTON_LEFT || action != GLFW_PRESS) return;
  Window& self = from(w);
  if (self.mouse_captured) self.pending_place = true;
  else if (!ImGui::GetIO().WantCaptureMouse) self.capture();
}

void Window::onScroll(GLFWwindow* w, double x, double y) {
  Window& self = from(w);
  if (!self.mouse_captured || !std::isfinite(x) || !std::isfinite(y)) return;
  const bool shift = self.isDown(GLFW_KEY_LEFT_SHIFT) || self.isDown(GLFW_KEY_RIGHT_SHIFT);
  // macOS turns Shift+scroll into horizontal scrolling.
  if (shift) self.pending_shift_scroll += y == 0 ? x : y;
  else self.pending_scroll += y;
}

void Window::onFocus(GLFWwindow* w, int focused) {
  if (!focused) from(w).release();
}
