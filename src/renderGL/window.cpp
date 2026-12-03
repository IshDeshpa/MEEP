#include "renderGL/window.hpp"
#include "config.hpp"

#include <cuda_runtime_api.h>
#include <cuda_gl_interop.h>

#include "imgui_impl_opengl3.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <stdexcept>

#ifndef MEEP_FORCE_HOST_COPY
#define MEEP_FORCE_HOST_COPY 0
#endif

#ifndef MEEP_SWAP_INTERVAL
#define MEEP_SWAP_INTERVAL 1
#endif

GameWindow& GameWindow::instance() {
  static GameWindow instance;
  return instance;
}

GameWindow& GameWindow::from(GLFWwindow* w) {
  return *static_cast<GameWindow*>(
      glfwGetWindowUserPointer(w)
  );
}

GameWindow::GameWindow() {
  glfwSetErrorCallback(
      [](int code, const char* message) {
        std::fprintf(
            stderr,
            "GLFW error %d: %s\n",
            code,
            message
        );
      }
  );

  if (!glfwInit())
    throw std::runtime_error("Unable to initialize GLFW");

  glfwWindowHint(GLFW_CONTEXT_VERSION_MAJOR, 3);
  glfwWindowHint(GLFW_CONTEXT_VERSION_MINOR, 3);

  glfwWindowHint(
      GLFW_OPENGL_PROFILE,
      GLFW_OPENGL_CORE_PROFILE
  );

  glfwWindowHint(
      GLFW_CONTEXT_CREATION_API,
      GLFW_NATIVE_CONTEXT_API
  );

  glfwWindowHint(GLFW_RESIZABLE, GLFW_TRUE);

  window = glfwCreateWindow(
      SCREEN_WIDTH,
      SCREEN_HEIGHT,
      "Powder Game 3D",
      nullptr,
      nullptr
  );

  if (!window) {
    glfwTerminate();

    throw std::runtime_error(
        "Unable to create native OpenGL 3.3 window"
    );
  }

  glfwSetWindowUserPointer(window, this);
  glfwSetKeyCallback(window, keyCallback);
  glfwSetCursorPosCallback(window, cursorCallback);
  glfwSetMouseButtonCallback(window, buttonCallback);
  glfwSetScrollCallback(window, scrollCallback);
  glfwSetWindowFocusCallback(window, focusCallback);

  glfwSetFramebufferSizeCallback(
      window,
      framebufferCallback
  );

  int width;
  int height;

  glfwGetFramebufferSize(window, &width, &height);

  framebuffer_width.store(width);
  framebuffer_height.store(height);
}

GameWindow::~GameWindow() {
  releaseInput();
  glfwDestroyWindow(window);
  glfwTerminate();
}

int GameWindow::keySlot(int key) {
  if (key == GLFW_KEY_LEFT_SHIFT)
    return 16;

  if (key == GLFW_KEY_RIGHT_SHIFT)
    return 17;

  if (key == GLFW_KEY_LEFT_CONTROL)
    return 18;

  if (key == GLFW_KEY_RIGHT_CONTROL)
    return 19;

  return key >= 0 && key < 256 ? key : -1;
}

void GameWindow::keyCallback(
    GLFWwindow* w,
    int key,
    int,
    int action,
    int
) {
  auto& self = from(w);

  if (
      key == GLFW_KEY_ESCAPE &&
      action == GLFW_PRESS
  ) {
    self.releaseInput();
    return;
  }

  const int slot = keySlot(key);

  if (slot < 0)
    return;

  std::lock_guard lock(self.input_mutex);

  if (action == GLFW_RELEASE)
    self.held_keys.reset(slot);
  else if (self.captured)
    self.held_keys.set(slot);
}

void GameWindow::cursorCallback(
    GLFWwindow* w,
    double x,
    double y
) {
  auto& self = from(w);

  if (self.captured) {
    if (self.recentring_mouse)
      return;

    if (self.center_mouse) {
      int width;
      int height;

      glfwGetWindowSize(w, &width, &height);

      if (width <= 0 || height <= 0)
        return;

      const double center_x = width / 2;
      const double center_y = height / 2;

      {
        std::lock_guard lock(self.input_mutex);

        self.pending_move.first += x - center_x;
        self.pending_move.second += y - center_y;
      }

      if (x != center_x || y != center_y) {
        self.recentring_mouse = true;
        glfwSetCursorPos(w, center_x, center_y);
        self.recentring_mouse = false;
      }

      return;
    }

    if (self.have_cursor) {
      std::lock_guard lock(self.input_mutex);

      self.pending_move.first += x - self.last_x;
      self.pending_move.second += y - self.last_y;
    }

    self.last_x = x;
    self.last_y = y;
    self.have_cursor = true;
  } else {
    int width;
    int height;

    glfwGetWindowSize(w, &width, &height);

    if (width > 0) {
      x *= static_cast<double>(
          self.framebuffer_width.load()
      ) / width;
    }

    if (height > 0) {
      y *= static_cast<double>(
          self.framebuffer_height.load()
      ) / height;
    }

    std::lock_guard lock(self.ui_mutex);

    self.ui_events.push_back({
        UIEventType::Motion,
        static_cast<float>(x),
        static_cast<float>(y),
        0,
        false
    });
  }
}

void GameWindow::buttonCallback(
    GLFWwindow* w,
    int button,
    int action,
    int
) {
  auto& self = from(w);

  if (!self.captured) {
    double x;
    double y;

    glfwGetCursorPos(w, &x, &y);

    int width;
    int height;

    glfwGetWindowSize(w, &width, &height);

    if (width > 0) {
      x *= static_cast<double>(
          self.framebuffer_width.load()
      ) / width;
    }

    if (height > 0) {
      y *= static_cast<double>(
          self.framebuffer_height.load()
      ) / height;
    }

    const bool over_ui =
        x >= self.ui_left.load() &&
        x < self.ui_right.load() &&
        y >= self.ui_top.load() &&
        y < self.ui_bottom.load();

    if (
        button == GLFW_MOUSE_BUTTON_LEFT &&
        action == GLFW_PRESS &&
        !over_ui
    ) {
      self.grabInput();
      return;
    }

    if (button >= 0 && button < 5) {
      std::lock_guard lock(self.ui_mutex);

      self.ui_events.push_back({
          UIEventType::Button,
          static_cast<float>(x),
          static_cast<float>(y),
          button,
          action != GLFW_RELEASE
      });
    }
  } else if (action == GLFW_PRESS) {
    std::lock_guard lock(self.input_mutex);

    if (button == GLFW_MOUSE_BUTTON_LEFT)
      self.pending_clicks.first = true;

    if (button == GLFW_MOUSE_BUTTON_RIGHT)
      self.pending_clicks.second = true;
  }
}

void GameWindow::scrollCallback(
    GLFWwindow* w,
    double,
    double y
) {
  auto& self = from(w);

  if (!self.captured || !std::isfinite(y))
    return;

  std::lock_guard lock(self.input_mutex);

  self.pending_scroll = std::clamp(
      self.pending_scroll + y,
      -1000.0,
      1000.0
  );
}

int GameWindow::consumeScroll() {
  std::lock_guard lock(input_mutex);

  const int steps =
      static_cast<int>(pending_scroll);

  pending_scroll -= steps;

  return steps;
}

void GameWindow::focusCallback(
    GLFWwindow* w,
    int focused
) {
  auto& self = from(w);

  if (!focused)
    self.releaseInput();

  std::lock_guard lock(self.ui_mutex);

  self.ui_events.push_back({
      UIEventType::Focus,
      0,
      0,
      0,
      focused != 0
  });
}

void GameWindow::framebufferCallback(
    GLFWwindow* w,
    int width,
    int height
) {
  auto& self = from(w);

  self.framebuffer_width.store(width);
  self.framebuffer_height.store(height);
}

bool GameWindow::grabInput() {
  have_cursor = false;

  glfwSetInputMode(
      window,
      GLFW_CURSOR,
      raw_mouse_motion
          ? GLFW_CURSOR_DISABLED
          : GLFW_CURSOR_HIDDEN
  );

  if (glfwRawMouseMotionSupported()) {
    glfwSetInputMode(
        window,
        GLFW_RAW_MOUSE_MOTION,
        raw_mouse_motion ? GLFW_TRUE : GLFW_FALSE
    );
  }

  glfwGetCursorPos(window, &last_x, &last_y);

  have_cursor = true;
  captured = true;

  if (center_mouse) {
    int width;
    int height;

    glfwGetWindowSize(window, &width, &height);

    if (width > 0 && height > 0) {
      recentring_mouse = true;

      glfwSetCursorPos(
          window,
          width / 2,
          height / 2
      );

      recentring_mouse = false;
    }
  }

  return true;
}

void GameWindow::releaseInput() {
  captured = false;
  have_cursor = false;

  glfwSetInputMode(
      window,
      GLFW_CURSOR,
      GLFW_CURSOR_NORMAL
  );

  {
    std::lock_guard lock(input_mutex);

    held_keys.reset();
    pending_move = {0, 0};
    pending_scroll = 0;
    pending_clicks = {false, false};
  }

  std::lock_guard lock(ui_mutex);

  ui_events.push_back({
      UIEventType::Button,
      0,
      0,
      0,
      false
  });

  ui_events.push_back({
      UIEventType::Button,
      0,
      0,
      1,
      false
  });
}

std::bitset<256> GameWindow::pressedKeys() {
  std::lock_guard lock(input_mutex);
  return held_keys;
}

bool GameWindow::isPressed(
    char c,
    const std::bitset<256>& state,
    bool shift
) {
  int key = static_cast<unsigned char>(c);

  if (key >= 'a' && key <= 'z')
    key -= 'a' - 'A';

  return state.test(key) &&
         (!shift || state.test(16) || state.test(17));
}

std::pair<double, double>
GameWindow::consumeMouseMove() {
  std::lock_guard lock(input_mutex);

  return std::exchange(
      pending_move,
      {0.0, 0.0}
  );
}

std::pair<bool, bool>
GameWindow::consumeMouseClicks() {
  std::lock_guard lock(input_mutex);

  return std::exchange(
      pending_clicks,
      {false, false}
  );
}

void GameWindow::join() {
  while (!glfwWindowShouldClose(window))
    glfwWaitEventsTimeout(0.05);

  releaseInput();
}

void GameWindow::initGL() {
  if (gl_initialized)
    throw std::runtime_error("OpenGL is already initialized");

  glfwMakeContextCurrent(window);

  if (!isGLContextCurrent()) {
    throw std::runtime_error(
        "Unable to activate OpenGL context"
    );
  }

  bool imgui_created = false;
  bool imgui_backend = false;

  try {
    glewExperimental = GL_TRUE;

    const GLenum status = glewInit();

    if (status != GLEW_OK) {
      throw std::runtime_error(
          reinterpret_cast<const char*>(
              glewGetErrorString(status)
          )
      );
    }

    if (!GLEW_VERSION_3_3)
      throw std::runtime_error("OpenGL 3.3 is unavailable");

    glGetError();
    glfwSwapInterval(MEEP_SWAP_INTERVAL);

    int cuda_device = 0;

    if (cudaGetDevice(&cuda_device) != cudaSuccess) {
      throw std::runtime_error(
          "Unable to query CUDA device"
      );
    }

    cuda_gl_interop = false;

#if !MEEP_FORCE_HOST_COPY
    unsigned count = 0;
    int devices[32];

    const auto device_status = cudaGLGetDevices(
        &count,
        devices,
        32,
        cudaGLDeviceListAll
    );

    if (device_status == cudaSuccess) {
      for (unsigned i = 0; i < count && i < 32; ++i) {
        if (devices[i] == cuda_device)
          cuda_gl_interop = true;
      }
    } else {
      cudaGetLastError();
    }

    if (cuda_gl_interop) {
      GLuint probe = 0;
      cudaGraphicsResource* resource = nullptr;

      glGenBuffers(1, &probe);
      glBindBuffer(GL_ARRAY_BUFFER, probe);

      glBufferData(
          GL_ARRAY_BUFFER,
          4,
          nullptr,
          GL_DYNAMIC_DRAW
      );

      const auto registered =
          cudaGraphicsGLRegisterBuffer(
              &resource,
              probe,
              cudaGraphicsRegisterFlagsNone
          );

      if (registered == cudaSuccess) {
        const auto released =
            cudaGraphicsUnregisterResource(resource);

        glDeleteBuffers(1, &probe);

        if (released != cudaSuccess) {
          throw std::runtime_error(
              "CUDA interop probe cleanup failed"
          );
        }
      } else {
        cudaGetLastError();
        glDeleteBuffers(1, &probe);
        cuda_gl_interop = false;
      }
    }
#endif

    std::fprintf(
        stderr,
        "Presentation: GLFW / native OpenGL\n"
        "OpenGL renderer: %s\n"
        "OpenGL version: %s\n"
        "Buffer transfer: %s\n",
        reinterpret_cast<const char*>(
            glGetString(GL_RENDERER)
        ),
        reinterpret_cast<const char*>(
            glGetString(GL_VERSION)
        ),
        cuda_gl_interop ? "CUDA interop" : "host copy"
    );

    frame_width = SCREEN_WIDTH;
    frame_height = SCREEN_HEIGHT;

    glGenFramebuffers(1, &framebuffer);

    glBindFramebuffer(
        GL_FRAMEBUFFER,
        framebuffer
    );

    glGenTextures(1, &color_buffer);
    glBindTexture(GL_TEXTURE_2D, color_buffer);

    glTexImage2D(
        GL_TEXTURE_2D,
        0,
        GL_RGBA8,
        SCREEN_WIDTH,
        SCREEN_HEIGHT,
        0,
        GL_RGBA,
        GL_UNSIGNED_BYTE,
        nullptr
    );

    glTexParameteri(
        GL_TEXTURE_2D,
        GL_TEXTURE_MIN_FILTER,
        GL_NEAREST
    );

    glTexParameteri(
        GL_TEXTURE_2D,
        GL_TEXTURE_MAG_FILTER,
        GL_NEAREST
    );

    glFramebufferTexture2D(
        GL_FRAMEBUFFER,
        GL_COLOR_ATTACHMENT0,
        GL_TEXTURE_2D,
        color_buffer,
        0
    );

    glGenRenderbuffers(1, &depth_buffer);

    glBindRenderbuffer(
        GL_RENDERBUFFER,
        depth_buffer
    );

    glRenderbufferStorage(
        GL_RENDERBUFFER,
        GL_DEPTH_COMPONENT24,
        SCREEN_WIDTH,
        SCREEN_HEIGHT
    );

    glFramebufferRenderbuffer(
        GL_FRAMEBUFFER,
        GL_DEPTH_ATTACHMENT,
        GL_RENDERBUFFER,
        depth_buffer
    );

    if (
        glCheckFramebufferStatus(GL_FRAMEBUFFER) !=
        GL_FRAMEBUFFER_COMPLETE
    ) {
      throw std::runtime_error(
          "Offscreen OpenGL framebuffer is incomplete"
      );
    }

    glViewport(
        0,
        0,
        SCREEN_WIDTH,
        SCREEN_HEIGHT
    );

    glEnable(GL_DEPTH_TEST);
    glEnable(GL_CULL_FACE);
    glFrontFace(GL_CW);

    IMGUI_CHECKVERSION();
    ImGui::CreateContext();
    imgui_created = true;

    ImGui::GetIO().IniFilename = nullptr;

    ImGui::GetIO().BackendPlatformName =
        "meep_glfw_queued";

    if (!ImGui_ImplOpenGL3_Init("#version 330 core")) {
      throw std::runtime_error(
          "Unable to initialize ImGui OpenGL backend"
      );
    }

    imgui_backend = true;

    ui_last_frame =
        std::chrono::steady_clock::now();

    gl_thread = std::this_thread::get_id();
    gl_initialized = true;
  } catch (...) {
    if (imgui_backend)
      ImGui_ImplOpenGL3_Shutdown();

    if (imgui_created)
      ImGui::DestroyContext();

    deleteFramebuffer();
    glfwMakeContextCurrent(nullptr);

    throw;
  }
}

bool GameWindow::isGLContextCurrent() const {
  return glfwGetCurrentContext() == window;
}

void GameWindow::bindFramebuffer() {
  if (!isGLContextCurrent()) {
    throw std::runtime_error(
        "OpenGL context is not current"
    );
  }

  glBindFramebuffer(
      GL_FRAMEBUFFER,
      framebuffer
  );

  glViewport(
      0,
      0,
      frame_width,
      frame_height
  );
}

void GameWindow::updateFrameSize() {
  const int width = framebuffer_width.load();
  const int height = framebuffer_height.load();

  if (
      width <= 0 ||
      height <= 0 ||
      (width == frame_width && height == frame_height)
  ) {
    return;
  }

  glBindTexture(GL_TEXTURE_2D, color_buffer);

  glTexImage2D(
      GL_TEXTURE_2D,
      0,
      GL_RGBA8,
      width,
      height,
      0,
      GL_RGBA,
      GL_UNSIGNED_BYTE,
      nullptr
  );

  glBindRenderbuffer(
      GL_RENDERBUFFER,
      depth_buffer
  );

  glRenderbufferStorage(
      GL_RENDERBUFFER,
      GL_DEPTH_COMPONENT24,
      width,
      height
  );

  glBindFramebuffer(
      GL_FRAMEBUFFER,
      framebuffer
  );

  if (
      glCheckFramebufferStatus(GL_FRAMEBUFFER) !=
      GL_FRAMEBUFFER_COMPLETE
  ) {
    throw std::runtime_error(
        "Resized OpenGL framebuffer is incomplete"
    );
  }

  frame_width = width;
  frame_height = height;
}

void GameWindow::addSlider(
    std::function<void()> slider
) {
  std::lock_guard lock(sliders_mutex);
  sliders.push_back(std::move(slider));
}

void GameWindow::drawSliders(double render_tps) {
  auto& io = ImGui::GetIO();

  io.DisplaySize = ImVec2(
      static_cast<float>(frame_width),
      static_cast<float>(frame_height)
  );

  io.DisplayFramebufferScale = ImVec2(1, 1);

  const auto now =
      std::chrono::steady_clock::now();

  io.DeltaTime = std::max(
      0.000001f,
      std::chrono::duration<float>(
          now - ui_last_frame
      ).count()
  );

  ui_last_frame = now;

  {
    std::lock_guard lock(ui_mutex);

    for (const auto& event : ui_events) {
      if (event.type == UIEventType::Focus) {
        io.AddFocusEvent(event.down);
      } else {
        io.AddMousePosEvent(event.x, event.y);

        if (event.type == UIEventType::Button) {
          io.AddMouseButtonEvent(
              event.button,
              event.down
          );
        }
      }
    }

    ui_events.clear();
  }

  ImGui_ImplOpenGL3_NewFrame();
  ImGui::NewFrame();

  ImGui::SetNextWindowPos(
      ImVec2(10, 10),
      ImGuiCond_Always
  );

  ImGui::SetNextWindowBgAlpha(0.5f);

  ImGui::Begin(
      "Render TPS",
      nullptr,
      ImGuiWindowFlags_NoDecoration |
      ImGuiWindowFlags_AlwaysAutoResize |
      ImGuiWindowFlags_NoSavedSettings |
      ImGuiWindowFlags_NoInputs
  );

  ImGui::Text("Render: %.1f TPS", render_tps);
  ImGui::End();

  ImGui::SetNextWindowPos(
      ImVec2(10, 45),
      ImGuiCond_FirstUseEver
  );

  ImGui::SetNextWindowSize(
      ImVec2(300, 100),
      ImGuiCond_FirstUseEver
  );

  ImGui::Begin("Settings");

  const auto pos = ImGui::GetWindowPos();
  const auto size = ImGui::GetWindowSize();

  ui_left.store(pos.x);
  ui_top.store(pos.y);
  ui_right.store(pos.x + size.x);
  ui_bottom.store(pos.y + size.y);

  {
    std::lock_guard lock(sliders_mutex);

    for (auto& slider : sliders)
      slider();
  }

  ImGui::End();

  if (captured.load(std::memory_order_relaxed)) {
    const ImGuiViewport* viewport =
        ImGui::GetMainViewport();

    const ImVec2 center(
        viewport->Pos.x + viewport->Size.x * 0.5F,
        viewport->Pos.y + viewport->Size.y * 0.5F
    );

    ImDrawList* draw =
        ImGui::GetForegroundDrawList();

    constexpr float arm = 8.0F;

    const ImU32 outline =
        IM_COL32(0, 0, 0, 220);

    const ImU32 color =
        IM_COL32(255, 255, 255, 240);

    const ImVec2 left(
        center.x - arm,
        center.y
    );

    const ImVec2 right(
        center.x + arm,
        center.y
    );

    const ImVec2 top(
        center.x,
        center.y - arm
    );

    const ImVec2 bottom(
        center.x,
        center.y + arm
    );

    draw->AddLine(left, right, outline, 3.0F);
    draw->AddLine(top, bottom, outline, 3.0F);
    draw->AddLine(left, right, color, 3.0F);
    draw->AddLine(top, bottom, color, 3.0F);

    static constexpr const char* names[] = {
        "AIR", "WATER", "EARTH", "LAVA",
        "NATURE", "STEAM", "FIRE", "ACID",
        "ICE", "HOTAIR", "EXPLOSION", "SAND",
        "BOMB", "BLOCK", "EMITTER", "VOID"
    };

    const int selected =
        std::clamp(selected_material.load(), 0, 15);

    const char* label = names[selected];

    const ImVec2 label_size =
        ImGui::CalcTextSize(label);

    const ImVec2 label_pos(
        center.x - label_size.x * 0.5F,
        center.y + 18.0F
    );

    draw->AddText(
        ImVec2(label_pos.x + 1, label_pos.y + 1),
        IM_COL32(0, 0, 0, 255),
        label
    );

    draw->AddText(
        label_pos,
        IM_COL32(101, 210, 154, 255),
        label
    );

    const char* status =
        placement_status.load();

    const ImVec2 status_size =
        ImGui::CalcTextSize(status);

    const ImVec2 status_pos(
        center.x - status_size.x * 0.5F,
        label_pos.y + label_size.y + 5.0F
    );

    draw->AddText(
        ImVec2(status_pos.x + 1, status_pos.y + 1),
        IM_COL32(0, 0, 0, 255),
        status
    );

    draw->AddText(
        status_pos,
        IM_COL32(255, 255, 255, 240),
        status
    );
  }

  ImGui::Render();

  bindFramebuffer();

  ImGui_ImplOpenGL3_RenderDrawData(
      ImGui::GetDrawData()
  );
}

void GameWindow::present(
    RendererGL&,
    double render_tps
) {
  if (!isGLContextCurrent()) {
    throw std::runtime_error(
        "OpenGL context is not current"
    );
  }

  drawSliders(render_tps);

  const int width = framebuffer_width.load();
  const int height = framebuffer_height.load();

  if (width <= 0 || height <= 0)
    return;

  glBindFramebuffer(
      GL_READ_FRAMEBUFFER,
      framebuffer
  );

  glBindFramebuffer(
      GL_DRAW_FRAMEBUFFER,
      0
  );

  glDrawBuffer(GL_BACK);

  glBlitFramebuffer(
      0,
      0,
      frame_width,
      frame_height,
      0,
      0,
      width,
      height,
      GL_COLOR_BUFFER_BIT,
      GL_NEAREST
  );

  glfwSwapBuffers(window);
}

void GameWindow::deleteFramebuffer() {
  if (depth_buffer)
    glDeleteRenderbuffers(1, &depth_buffer);

  if (color_buffer)
    glDeleteTextures(1, &color_buffer);

  if (framebuffer)
    glDeleteFramebuffers(1, &framebuffer);

  framebuffer = 0;
  color_buffer = 0;
  depth_buffer = 0;
}

void GameWindow::shutdownGL() {
  if (!gl_initialized)
    return;

  if (
      gl_thread != std::this_thread::get_id() ||
      !isGLContextCurrent()
  ) {
    throw std::runtime_error(
        "OpenGL must be shut down on its owning render thread"
    );
  }

  ImGui_ImplOpenGL3_Shutdown();
  ImGui::DestroyContext();

  deleteFramebuffer();

  gl_initialized = false;
  gl_thread = {};

  glfwMakeContextCurrent(nullptr);
}