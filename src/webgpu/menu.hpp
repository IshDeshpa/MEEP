#pragma once

#include "config.hpp"
#include "gpu.hpp"
#include "state/element.hpp"

#include <string>

// What the menus show and change.
struct Settings {
  int ticks_per_second = 0; // Starts paused.
  unsigned render_distance = RENDER_DISTANCE;
  double mouse_sensitivity = MOUSE_SENSITIVITY;

  Element element = Element::WATER;
  int radius = 1;
  std::string status = "Scroll: element | Shift+scroll: size | Left click: place";
};

class Window;

// The settings menu and the crosshair, drawn with Dear ImGui.
class Menu {
public:
  Menu(const Gpu& gpu, const Window& window);
  ~Menu();
  Menu(const Menu&) = delete;
  Menu& operator=(const Menu&) = delete;

  // Records drawing over target.
  void render(WGPUCommandEncoder encoder, WGPUTextureView target, Settings& settings);

private:
  const Window& window;
};
