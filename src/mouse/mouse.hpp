#pragma once

#include "config.hpp"
#include <X11/Xlib.h>
#include <X11/extensions/XInput2.h>
#include <mutex>
#include <unordered_map>
#include <utility>

// The window owns the X display and dispatches events on its event thread.
class MouseInput {
public:
  using Movement = std::pair<int, int>;
  void initialize(Display *display, int screen_number);
  void handleEvent(XEvent &event, bool focused);
  void recordClick(unsigned int button);
  void onGrab();
  void onRelease();
  void resetAbsolutePosition();
  Movement consumeMouseMove();
  std::pair<bool, bool> consumeMouseClicks();

private:
  Display *d = nullptr;
  int screen = 0;
  int xi_opcode = 0;
  std::mutex mouse_move_mutex;
  Movement pending_mouse_move{0, 0};
  std::mutex mouse_click_mutex;
  bool pending_left_click = false;
  bool pending_right_click = false;
};
