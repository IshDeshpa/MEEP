#ifdef _WIN32

#pragma once

#include <GL/glew.h>

#ifndef GLFW_INCLUDE_NONE
#define GLFW_INCLUDE_NONE
#endif
#include <GLFW/glfw3.h>

#include "imgui.h"

#include <array>
#include <atomic>
#include <bitset>
#include <chrono>
#include <concepts>
#include <functional>
#include <mutex>
#include <string>
#include <thread>
#include <type_traits>
#include <utility>
#include <vector>

class RendererGL;

class GameWindow {
public:
  static GameWindow &instance();

  GameWindow(const GameWindow &) = delete;
  GameWindow &operator=(const GameWindow &) = delete;

  void initGL();
  void shutdownGL();
  void bindFramebuffer();
  void present(RendererGL &renderer);

  bool isGLContextCurrent() const;

  bool usesCudaGLInterop() const {
    return cuda_gl_interop;
  }

  bool usesEglPresentation() const {
    return false;
  }

  GLuint sceneColorTexture() const {
    return color_buffer;
  }

  // Kept for compatibility with the renderer's pixel-packing code.
  // Native Windows presentation does not need pixel packing.
  std::array<GLuint, 3> colorBits() const {
    return {8, 8, 8};
  }

  std::array<GLuint, 3> colorShifts() const {
    return {16, 8, 0};
  }

  std::bitset<256> pressedKeys();

  static bool isPressed(
      char c,
      const std::bitset<256>& state,
      bool shift = false);

  void join();

  std::pair<double, double> consumeMouseMove();
  std::pair<bool, bool> consumeMouseClicks();

  template<typename T>
    requires (std::integral<T> || std::floating_point<T>) &&
             (!std::same_as<T, bool>)
  void initSlider(
      T &value,
      T min,
      T max,
      std::string label = "Value") {

    addSlider([&value, min, max, label = std::move(label)] {
      ImGui::SliderScalar(
          label.c_str(), sliderType<T>(), &value, &min, &max);
    });
  }

  template<typename T>
    requires (std::integral<T> || std::floating_point<T>) &&
             (!std::same_as<T, bool>)
  void initSlider(
      std::atomic<T> &value,
      T min,
      T max,
      std::string label = "Value") {

    addSlider([&value, min, max, label = std::move(label)] {
      T current = value.load();

      if (ImGui::SliderScalar(
              label.c_str(), sliderType<T>(), &current, &min, &max)) {
        value.store(current);
      }
    });
  }

private:
  GameWindow();
  ~GameWindow();

  bool grabInput();
  void releaseInput();

  void addSlider(std::function<void()> slider);
  void drawSliders();
  void deleteFramebuffer();

  template<typename T>
  static constexpr ImGuiDataType sliderType() {
    if constexpr (std::same_as<T, float>) {
      return ImGuiDataType_Float;
    } else if constexpr (std::same_as<T, double>) {
      return ImGuiDataType_Double;
    } else {
      static_assert(std::integral<T>);

      if constexpr (sizeof(T) == 1) {
        return std::is_signed_v<T>
            ? ImGuiDataType_S8 : ImGuiDataType_U8;
      } else if constexpr (sizeof(T) == 2) {
        return std::is_signed_v<T>
            ? ImGuiDataType_S16 : ImGuiDataType_U16;
      } else if constexpr (sizeof(T) == 4) {
        return std::is_signed_v<T>
            ? ImGuiDataType_S32 : ImGuiDataType_U32;
      } else {
        static_assert(sizeof(T) == 8);
        return std::is_signed_v<T>
            ? ImGuiDataType_S64 : ImGuiDataType_U64;
      }
    }
  }

  static GameWindow &from(GLFWwindow *window);
  static int keySlot(int key);

  static void keyCallback(GLFWwindow *, int, int, int, int);
  static void cursorCallback(GLFWwindow *, double, double);
  static void buttonCallback(GLFWwindow *, int, int, int);
  static void focusCallback(GLFWwindow *, int);
  static void framebufferCallback(GLFWwindow *, int, int);

  GLFWwindow *window = nullptr;

  bool cuda_gl_interop = false;
  bool gl_initialized = false;

  GLuint framebuffer = 0;
  GLuint color_buffer = 0;
  GLuint depth_buffer = 0;

  std::thread::id gl_thread;

  std::atomic<int> framebuffer_width{0};
  std::atomic<int> framebuffer_height{0};

  // Only the main thread accesses cursor bookkeeping.
  bool captured = false;
  bool have_cursor = false;

  double last_x = 0;
  double last_y = 0;

  std::mutex input_mutex;
  std::bitset<256> held_keys;

  std::pair<double, double> pending_move{0, 0};
  std::pair<bool, bool> pending_clicks{false, false};

  enum class UIEventType {
    Motion,
    Button,
    Focus
  };

  struct UIEvent {
    UIEventType type;
    float x, y;
    int button;
    bool down;
  };

  std::mutex ui_mutex;
  std::vector<UIEvent> ui_events;

  std::atomic<float> ui_left{10};
  std::atomic<float> ui_top{10};
  std::atomic<float> ui_right{310};
  std::atomic<float> ui_bottom{110};

  std::mutex sliders_mutex;
  std::vector<std::function<void()>> sliders;

  std::chrono::steady_clock::time_point ui_last_frame;
};

#else

#pragma once

#include <GL/glew.h>
#include <EGL/egl.h>
#include <GL/glx.h>
#include <vector>
#include <array>
#include "mouse/mouse.hpp"
#include <X11/Xutil.h>
#include <X11/XKBlib.h>
#include <bitset>
#include <atomic>
#include <chrono>
#include <concepts>
#include <functional>
#include <string>
#include <type_traits>
#include "imgui.h"
#include <mutex>
#include <thread>
#include <unordered_set>
#include <utility>


class RendererGL;

class GameWindow {
public:
  static GameWindow &instance();

  GameWindow(const GameWindow &) = delete;
  GameWindow &operator=(const GameWindow &) = delete;

  // to be used by render thread
  void initGL();
  void shutdownGL();
  void bindFramebuffer();
  void updateFrameSize();
  std::pair<int, int> frameSize() const { return {frame_width, frame_height}; }
  void present(RendererGL &renderer, double render_tps);
  // Call only while context initialization and shutdown are not running.
  bool isGLContextCurrent() const;
  bool usesCudaGLInterop() const { return cuda_gl_interop; }
  bool usesEglPresentation() const { return gl_context != EGL_NO_CONTEXT; }
  GLuint sceneColorTexture() const { return color_buffer; }
  std::array<GLuint, 3> colorBits() const { return {red.bits, green.bits, blue.bits}; }
  std::array<GLuint, 3> colorShifts() const { return {red.shift, green.shift, blue.shift}; }

  std::bitset<256> pressedKeys();
  static bool isPressed(char c, const std::bitset<256>& state, bool shift = false);
  void join();
  MouseInput::Movement consumeMouseMove();
  std::pair<bool, bool> consumeMouseClicks();
  // Register before rendering starts; the referenced value must outlive the window's use of it.
  // Use an atomic value when another thread accesses it while rendering.
  template<typename T> requires (std::integral<T> || std::floating_point<T>) && (!std::same_as<T, bool>)
  void initSlider(T &value, T min, T max, std::string label = "Value") {
    addSlider([&value, min, max, label = std::move(label)] {
      ImGui::SliderScalar(label.c_str(), sliderType<T>(), &value, &min, &max);
    });
  }

  template<typename T> requires (std::integral<T> || std::floating_point<T>) && (!std::same_as<T, bool>)
  void initSlider(std::atomic<T> &value, T min, T max, std::string label = "Value") {
    addSlider([&value, min, max, label = std::move(label)] {
      T current = value.load();
      if (ImGui::SliderScalar(label.c_str(), sliderType<T>(), &current, &min, &max))
        value.store(current);
    });
  }

private:
  GameWindow();
  ~GameWindow();
  bool grabInput();
  void releaseInput();
  void addSlider(std::function<void()> slider);
  void drawSliders(double render_tps);
  template<typename T> static constexpr ImGuiDataType sliderType() {
    if constexpr (std::same_as<T, float>) return ImGuiDataType_Float;
    else if constexpr (std::same_as<T, double>) return ImGuiDataType_Double;
    else {
      static_assert(std::integral<T>, "Slider supports integral types, float, and double");
      if constexpr (sizeof(T) == 1) return std::is_signed_v<T> ? ImGuiDataType_S8 : ImGuiDataType_U8;
      else if constexpr (sizeof(T) == 2) return std::is_signed_v<T> ? ImGuiDataType_S16 : ImGuiDataType_U16;
      else if constexpr (sizeof(T) == 4) return std::is_signed_v<T> ? ImGuiDataType_S32 : ImGuiDataType_U32;
      else { static_assert(sizeof(T) == 8); return std::is_signed_v<T> ? ImGuiDataType_S64 : ImGuiDataType_U64; }
    }
  }

  Display *disp = nullptr;
  int screen = 0;
  std::mutex dimensions_mutex;
  int window_width = 0;
  int window_height = 0;
  int frame_width = 0;
  int frame_height = 0;
  Window window = 0;
  GC gc = nullptr;
  XImage *image = nullptr;

  struct ColorChannel {
    unsigned bits = 0;
    unsigned shift = 0;
  };
  ColorChannel red, green, blue;

  EGLDisplay egl_display = EGL_NO_DISPLAY;
  EGLContext gl_context = EGL_NO_CONTEXT;
  EGLSurface egl_surface = EGL_NO_SURFACE;

  bool cuda_gl_interop = false;
  GLXContext glx_context = nullptr;
  GLXPbuffer glx_pbuffer = 0;
  void destroyGLContext();
  GLuint framebuffer = 0;
  GLuint color_buffer = 0;
  GLuint depth_buffer = 0;
  std::vector<unsigned char> pixels;
  std::vector<GLuint> packed_pixels;
  std::thread::id gl_thread;
  Atom wm_delete = None;
  MouseInput mouse;
  bool focused = false;
  bool detectable_repeat = false;
  struct UIEvent { int type; float x; float y; int button; bool down; };
  std::mutex ui_mutex;
  std::vector<UIEvent> ui_events;
  std::atomic<float> ui_left{10}, ui_top{45}, ui_right{310}, ui_bottom{145};
  bool ui_dragging = false;
  std::mutex sliders_mutex;
  std::vector<std::function<void()>> sliders;
  std::chrono::steady_clock::time_point ui_last_frame;

  std::mutex pressed_keys_mutex;
  std::bitset<256> held_keys;
  const std::unordered_set<unsigned int> VALID_KEYSYMS = {
      XK_W, XK_A, XK_S, XK_D, XK_space, XK_Shift_L, XK_Shift_R};
  std::bitset<256> valid_keys;

};

#endif
