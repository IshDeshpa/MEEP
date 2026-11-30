#pragma once

#include <GL/glew.h>
#include <EGL/egl.h>
#include <vector>
#include "mouse/mouse.hpp"
#include <X11/Xutil.h>
#include <bitset>
#include <atomic>
#include <chrono>
#include <mutex>
#include <thread>
#include <unordered_set>
#include <utility>


class GameWindow {
public:
  static GameWindow &instance();

  GameWindow(const GameWindow &) = delete;
  GameWindow &operator=(const GameWindow &) = delete;

  // to be used by render thread
  void initGL();
  void shutdownGL();
  void bindFramebuffer();
  void present();
  // Call only while context initialization and shutdown are not running.
  bool isGLContextCurrent() const;

  std::bitset<256> pressedKeys();
  static bool isPressed(char c, const std::bitset<256>& state, bool shift = false);
  void join();
  MouseInput::Movement consumeMouseMove();
  std::pair<bool, bool> consumeMouseClicks();
  int tickSpeed() const { return tick_speed.load(); }

private:
  GameWindow();
  ~GameWindow();
  bool grabInput();
  void releaseInput();

  Display *disp = nullptr;
  int screen = 0;
  Window window = 0;
  GC gc = nullptr;
  XImage *image = nullptr;
  EGLDisplay egl_display = EGL_NO_DISPLAY;
  EGLContext gl_context = EGL_NO_CONTEXT;
  EGLSurface egl_surface = EGL_NO_SURFACE;
  GLuint framebuffer = 0;
  GLuint color_buffer = 0;
  GLuint depth_buffer = 0;
  std::vector<unsigned char> pixels;
  std::thread::id gl_thread;
  Atom wm_delete = None;
  MouseInput mouse;
  bool focused = false;
  bool detectable_repeat = false;
  struct UIEvent { int type; float x; float y; int button; bool down; };
  std::mutex ui_mutex;
  std::vector<UIEvent> ui_events;
  std::atomic<float> ui_left{10}, ui_top{10}, ui_right{310}, ui_bottom{110};
  bool ui_dragging = false;
  std::atomic<int> tick_speed{1};
  std::chrono::steady_clock::time_point ui_last_frame;

  std::mutex pressed_keys_mutex;
  std::bitset<256> held_keys;
  const std::unordered_set<unsigned int> VALID_KEYSYMS = {
      XK_W, XK_A, XK_S, XK_D, XK_space, XK_Shift_L, XK_Shift_R};
  std::bitset<256> valid_keys;

};
