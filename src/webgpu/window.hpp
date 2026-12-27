#pragma once

#include "gpu.hpp"

#include <cstdint>

struct GLFWwindow;

// What the player did since the last poll. All zero while the mouse is free.
struct Input {
  double turn_x = 0, turn_y = 0;       // Mouse movement.
  int forward = 0, left = 0, up = 0;   // -1, 0 or 1.
  int scroll = 0, shift_scroll = 0;    // Whole steps.
  bool place = false;
};

// The window, its input and its surface. Used from the main thread only.
// Clicking outside the menus captures the mouse; Escape frees it.
class Window {
public:
  Window();
  ~Window();
  Window(const Window&) = delete;
  Window& operator=(const Window&) = delete;

  WGPUSurface createSurface(WGPUInstance instance) const;
  // The Gpu must have been created with createSurface.
  void configureSurface(const Gpu& gpu, bool vsync);
  WGPUTextureFormat surfaceFormat() const { return format; }

  // Texture for the next frame, valid until present(); nullptr if there is nothing
  // to draw to right now, such as while minimized.
  WGPUTexture acquire();
  void present();
  std::uint32_t width() const { return surface_width; }
  std::uint32_t height() const { return surface_height; }

  bool shouldClose() const;
  Input poll();
  bool captured() const { return mouse_captured; }
  GLFWwindow* handle() const { return window; }

private:
  GLFWwindow* window = nullptr;
  WGPUDevice device = nullptr;
  WGPUSurface surface = nullptr;
  WGPUTexture texture = nullptr;
  WGPUTextureFormat format = WGPUTextureFormat_Undefined;
  WGPUPresentMode present_mode = WGPUPresentMode_Fifo;
  std::uint32_t surface_width = 0, surface_height = 0; // Zero if not configured.

  bool mouse_captured = false;
  double cursor_x = 0, cursor_y = 0;
  double pending_scroll = 0, pending_shift_scroll = 0;
  bool pending_place = false;

  bool resizeSurface(bool force);
  bool isDown(int key) const;
  void capture();
  void release();
  static void onKey(GLFWwindow*, int, int, int, int);
  static void onButton(GLFWwindow*, int, int, int);
  static void onScroll(GLFWwindow*, double, double);
  static void onFocus(GLFWwindow*, int);
};
