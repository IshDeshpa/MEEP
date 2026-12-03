#include "mouse/mouse.hpp"
#include <stdexcept>
#include <string_view>
#include <utility>

void MouseInput::initialize(Display *display, int screen_number){
  d = display;
  screen = screen_number;
  // xinput stuff
  int event_base, error_base;
  if (!XQueryExtension(d, "XInputExtension",
                      &xi_opcode, &event_base, &error_base)) {
    throw std::runtime_error("XInput extension is unavailable");
  }

  int major = 2;
  int minor = 0;
  if (XIQueryVersion(d, &major, &minor) != Success) {
    throw std::runtime_error("XInput2 is unavailable");
  }

  // Raw events are selected on the root window.
  unsigned char mask_bytes[XIMaskLen(XI_RawMotion)] = {};
  XISetMask(mask_bytes, XI_RawMotion);

  XIEventMask mask{};
  mask.deviceid = XIAllMasterDevices;
  mask.mask_len = sizeof(mask_bytes);
  mask.mask = mask_bytes;

  XISelectEvents(d, DefaultRootWindow(d), &mask, 1);
  XFlush(d);

}

void MouseInput::onGrab(){
}

void MouseInput::onRelease(){
  std::lock_guard lock(mouse_move_mutex);
  pending_mouse_move = {0, 0};
}

void MouseInput::resetAbsolutePosition(){
}

void MouseInput::recordClick(unsigned int button){
  std::lock_guard lock(mouse_click_mutex);
  if (button == Button1) pending_left_click = true;
  if (button == Button3) pending_right_click = true;
}

std::pair<int, int> MouseInput::consumeMouseMove(){
  std::lock_guard lock(mouse_move_mutex);
  return std::exchange(pending_mouse_move, {});
}

std::pair<bool, bool> MouseInput::consumeMouseClicks(){
  std::lock_guard lock(mouse_click_mutex);
  return {std::exchange(pending_left_click, false),
          std::exchange(pending_right_click, false)};
}


void MouseInput::handleEvent(XEvent &e, bool focused){
  if (e.type == GenericEvent &&
        e.xcookie.extension == xi_opcode &&
        XGetEventData(d, &e.xcookie)) {


      if (e.xcookie.evtype == XI_RawMotion && focused) {
        const auto* motion =
            static_cast<const XIRawEvent*>(e.xcookie.data);


        double dx = 0.0;
        double dy = 0.0;
        const double* value = motion->raw_values;

        // raw_values is packed: it contains one value for each set bit.
        for (int axis = 0; axis < motion->valuators.mask_len * 8; ++axis) {
          if (!XIMaskIsSet(motion->valuators.mask, axis)) {
            continue;
          }

          if (axis == 0) {
            dx = *value;
          }
          if (axis == 1) {
            dy = *value;
          }
          ++value;
        }


        std::lock_guard lock(mouse_move_mutex);
        pending_mouse_move.first += dx;
        pending_mouse_move.second += dy;
      }

      XFreeEventData(d, &e.xcookie);
    }

}
