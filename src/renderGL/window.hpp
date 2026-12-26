#pragma once

#include <GL/glew.h>

#ifndef GLFW_INCLUDE_NONE
#define GLFW_INCLUDE_NONE
#endif
#include <GLFW/glfw3.h>

#include "imgui.h"
#include "renderGL/render_surface.hpp"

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

class GameWindow : public RenderSurface {
public:
  static GameWindow &instance();

  GameWindow(const GameWindow &) = delete;
  GameWindow &operator=(const GameWindow &) = delete;

  void initGL();
  void shutdownGL();
  void bindFramebuffer();
  void updateFrameSize();
  std::pair<int, int> frameSize() const { return {frame_width, frame_height}; }
  void present(RendererGL &renderer, double render_tps);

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

  // Configure on the main thread before entering the event loop.
  void setMouseMode(bool raw, bool center) { raw_mouse_motion = raw; center_mouse = center; }
  void join();

  std::pair<double, double> consumeMouseMove();
  std::pair<bool, bool> consumeMouseClicks();
  // Whole scroll steps since the last call, without and with Shift held;
  // fractions carry over.
  std::pair<int, int> consumeScroll();

  void setSelectedMaterial(int id) { selected_material.store(id); }
  void setPlacementRadius(int radius) { placement_radius.store(radius); }
  // Pass string literals: the pointer is shared with the render thread.
  void setPlacementStatus(const char *message) { placement_status.store(message); }

  template<typename T>
    requires (std::integral<T> || std::floating_point<T>) &&
             (!std::same_as<T, bool>)
  void initSlider(
      T &value,
      T min,
      T max,
      std::string label = "Value",
      const char *format = nullptr) {

    addSlider([&value, min, max, label = std::move(label), format] {
      ImGui::SliderScalar(
          label.c_str(), sliderType<T>(), &value, &min, &max, format);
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

  // Multiples of step from 0 to max.
  void initStepSlider(
      std::atomic<int> &value,
      int max,
      int step,
      std::string label) {

    addSlider([&value, max, step, label = std::move(label)] {
      // Slide over the step number, but show the value.
      int index = value.load() / step;
      const std::string shown = std::to_string(value.load());

      if (ImGui::SliderInt(
              label.c_str(), &index, 0, max / step,
              shown.c_str(), ImGuiSliderFlags_NoInput)) {
        value.store(index * step);
      }
    });
  }

private:
  GameWindow();
  ~GameWindow();

  bool grabInput();
  void releaseInput();

  void addSlider(std::function<void()> slider);
  void drawSliders(double render_tps);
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
  static void scrollCallback(GLFWwindow *, double, double);
  static void focusCallback(GLFWwindow *, int);
  static void framebufferCallback(GLFWwindow *, int, int);

  GLFWwindow *window = nullptr;

  bool cuda_gl_interop = false;
  bool gl_initialized = false;

  GLuint framebuffer = 0;
  GLuint color_buffer = 0;
  GLuint depth_buffer = 0;

  std::thread::id gl_thread;

  int frame_width = 0;
  int frame_height = 0;
  std::atomic<int> framebuffer_width{0};
  std::atomic<int> framebuffer_height{0};

  // Only the main thread accesses cursor bookkeeping.
  bool raw_mouse_motion = true;
  bool center_mouse = false;
  bool recentring_mouse = false;
  // Written by the event thread, read by the render thread.
  std::atomic<bool> captured{false};
  bool have_cursor = false;

  double last_x = 0;
  double last_y = 0;

  std::mutex input_mutex;
  std::bitset<256> held_keys;

  std::pair<double, double> pending_move{0, 0};
  std::pair<bool, bool> pending_clicks{false, false};
  double pending_scroll = 0;
  double pending_shift_scroll = 0;

  std::atomic<int> selected_material{1};
  std::atomic<int> placement_radius{1};
  std::atomic<const char *> placement_status{"Scroll: element | Shift+scroll: size | Left click: place"};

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
  std::atomic<float> ui_top{45};
  std::atomic<float> ui_right{350};
  std::atomic<float> ui_bottom{165};

  std::mutex sliders_mutex;
  std::vector<std::function<void()>> sliders;

  std::chrono::steady_clock::time_point ui_last_frame;
};
