#ifdef _WIN32

#include "renderGL/window.hpp"
#include "config.hpp"

#include <cuda_runtime_api.h>
#include <cuda_gl_interop.h>

#include "imgui_impl_opengl3.h"

#include <algorithm>
#include <cstdio>
#include <stdexcept>

#ifndef MEEP_FORCE_HOST_COPY
#define MEEP_FORCE_HOST_COPY 0
#endif

#ifndef MEEP_SWAP_INTERVAL
#define MEEP_SWAP_INTERVAL 1
#endif

GameWindow &GameWindow::instance() {
  static GameWindow instance;
  return instance;
}

GameWindow &GameWindow::from(GLFWwindow *w) {
  return *static_cast<GameWindow *>(
      glfwGetWindowUserPointer(w));
}

GameWindow::GameWindow() {
  glfwSetErrorCallback([](int code, const char *message) {
    std::fprintf(stderr, "GLFW error %d: %s\n", code, message);
  });

  if (!glfwInit()) {
    throw std::runtime_error("Unable to initialize GLFW");
  }

  glfwWindowHint(GLFW_CONTEXT_VERSION_MAJOR, 3);
  glfwWindowHint(GLFW_CONTEXT_VERSION_MINOR, 3);
  glfwWindowHint(GLFW_OPENGL_PROFILE, GLFW_OPENGL_CORE_PROFILE);
  glfwWindowHint(
      GLFW_CONTEXT_CREATION_API, GLFW_NATIVE_CONTEXT_API);
  glfwWindowHint(GLFW_RESIZABLE, GLFW_FALSE);

  window = glfwCreateWindow(
      SCREEN_WIDTH,
      SCREEN_HEIGHT,
      "Powder Game 3D",
      nullptr,
      nullptr);

  if (!window) {
    glfwTerminate();
    throw std::runtime_error(
        "Unable to create native OpenGL 3.3 window");
  }

  glfwSetWindowUserPointer(window, this);
  glfwSetKeyCallback(window, keyCallback);
  glfwSetCursorPosCallback(window, cursorCallback);
  glfwSetMouseButtonCallback(window, buttonCallback);
  glfwSetWindowFocusCallback(window, focusCallback);
  glfwSetFramebufferSizeCallback(window, framebufferCallback);

  int width, height;
  glfwGetFramebufferSize(window, &width, &height);

  framebuffer_width.store(width);
  framebuffer_height.store(height);

  // The context is made current by initGL() on the render thread.
}

GameWindow::~GameWindow() {
  // main.cpp stops and joins the rendering thread before destruction.
  releaseInput();
  glfwDestroyWindow(window);
  glfwTerminate();
}

int GameWindow::keySlot(int key) {
  // GLFW shift key values exceed our 256-bit snapshot.
  if (key == GLFW_KEY_LEFT_SHIFT) return 16;
  if (key == GLFW_KEY_RIGHT_SHIFT) return 17;

  return key >= 0 && key < 256 ? key : -1;
}

void GameWindow::keyCallback(
    GLFWwindow *w, int key, int, int action, int) {

  auto &self = from(w);

  if (key == GLFW_KEY_ESCAPE && action == GLFW_PRESS) {
    self.releaseInput();
    return;
  }

  const int slot = keySlot(key);
  if (slot < 0) return;

  std::lock_guard lock(self.input_mutex);

  if (action == GLFW_RELEASE) {
    self.held_keys.reset(slot);
  } else if (self.captured) {
    self.held_keys.set(slot);
  }
}

void GameWindow::cursorCallback(
    GLFWwindow *w, double x, double y) {

  auto &self = from(w);

  if (self.captured) {
    if (self.have_cursor) {
      std::lock_guard lock(self.input_mutex);

      self.pending_move.first += x - self.last_x;
      self.pending_move.second += y - self.last_y;
    }

    self.last_x = x;
    self.last_y = y;
    self.have_cursor = true;
  } else {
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
    GLFWwindow *w, int button, int action, int) {

  auto &self = from(w);

  if (!self.captured) {
    double x, y;
    glfwGetCursorPos(w, &x, &y);

    const bool over_ui =
        x >= self.ui_left.load() &&
        x < self.ui_right.load() &&
        y >= self.ui_top.load() &&
        y < self.ui_bottom.load();

    if (button == GLFW_MOUSE_BUTTON_LEFT &&
        action == GLFW_PRESS &&
        !over_ui) {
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

    if (button == GLFW_MOUSE_BUTTON_LEFT) {
      self.pending_clicks.first = true;
    }

    if (button == GLFW_MOUSE_BUTTON_RIGHT) {
      self.pending_clicks.second = true;
    }
  }
}

void GameWindow::focusCallback(GLFWwindow *w, int focused) {
  auto &self = from(w);

  if (!focused) {
    self.releaseInput();
  }

  std::lock_guard lock(self.ui_mutex);

  self.ui_events.push_back({
      UIEventType::Focus, 0, 0, 0, focused != 0
  });
}

void GameWindow::framebufferCallback(
    GLFWwindow *w, int width, int height) {

  auto &self = from(w);

  self.framebuffer_width.store(width);
  self.framebuffer_height.store(height);
}

bool GameWindow::grabInput() {
  have_cursor = false;

  glfwSetInputMode(window, GLFW_CURSOR, GLFW_CURSOR_DISABLED);

  if (glfwRawMouseMotionSupported()) {
    glfwSetInputMode(
        window, GLFW_RAW_MOUSE_MOTION, GLFW_TRUE);
  }

  glfwGetCursorPos(window, &last_x, &last_y);

  have_cursor = true;
  captured = true;

  return true;
}

void GameWindow::releaseInput() {
  captured = false;
  have_cursor = false;

  glfwSetInputMode(window, GLFW_CURSOR, GLFW_CURSOR_NORMAL);

  {
    std::lock_guard lock(input_mutex);

    held_keys.reset();
    pending_move = {0, 0};
    pending_clicks = {false, false};
  }

  std::lock_guard lock(ui_mutex);

  ui_events.push_back({
      UIEventType::Button, 0, 0, 0, false
  });

  ui_events.push_back({
      UIEventType::Button, 0, 0, 1, false
  });
}

std::bitset<256> GameWindow::pressedKeys() {
  std::lock_guard lock(input_mutex);
  return held_keys;
}

bool GameWindow::isPressed(
    char c,
    const std::bitset<256>& state,
    bool shift) {

  int key = static_cast<unsigned char>(c);

  if (key >= 'a' && key <= 'z') {
    key -= 'a' - 'A';
  }

  return state.test(key) &&
         (!shift || state.test(16) || state.test(17));
}

std::pair<double, double> GameWindow::consumeMouseMove() {
  std::lock_guard lock(input_mutex);
  return std::exchange(pending_move, {0.0, 0.0});
}

std::pair<bool, bool> GameWindow::consumeMouseClicks() {
  std::lock_guard lock(input_mutex);
  return std::exchange(pending_clicks, {false, false});
}

void GameWindow::join() {
  while (!glfwWindowShouldClose(window)) {
    glfwWaitEventsTimeout(0.05);
  }

  releaseInput();
}

void GameWindow::initGL() {
  if (gl_initialized) {
    throw std::runtime_error("OpenGL is already initialized");
  }

  glfwMakeContextCurrent(window);

  if (!isGLContextCurrent()) {
    throw std::runtime_error(
        "Unable to activate OpenGL context");
  }

  bool imgui_created = false;
  bool imgui_backend = false;

  try {
    glewExperimental = GL_TRUE;

    const GLenum status = glewInit();

    if (status != GLEW_OK) {
      throw std::runtime_error(
          reinterpret_cast<const char *>(
              glewGetErrorString(status)));
    }

    if (!GLEW_VERSION_3_3) {
      throw std::runtime_error("OpenGL 3.3 is unavailable");
    }

    glGetError();
    glfwSwapInterval(MEEP_SWAP_INTERVAL);

    int cuda_device = 0;

    if (cudaGetDevice(&cuda_device) != cudaSuccess) {
      throw std::runtime_error(
          "Unable to query CUDA device");
    }

    cuda_gl_interop = false;

#if !MEEP_FORCE_HOST_COPY
    unsigned count = 0;
    int devices[32];

    const auto device_status = cudaGLGetDevices(
        &count, devices, 32, cudaGLDeviceListAll);

    if (device_status == cudaSuccess) {
      for (unsigned i = 0; i < count && i < 32; ++i) {
        if (devices[i] == cuda_device) {
          cuda_gl_interop = true;
        }
      }
    } else {
      cudaGetLastError();
    }

    if (cuda_gl_interop) {
      GLuint probe = 0;
      cudaGraphicsResource *resource = nullptr;

      glGenBuffers(1, &probe);
      glBindBuffer(GL_ARRAY_BUFFER, probe);
      glBufferData(
          GL_ARRAY_BUFFER, 4, nullptr, GL_DYNAMIC_DRAW);

      const auto registered = cudaGraphicsGLRegisterBuffer(
          &resource, probe, cudaGraphicsRegisterFlagsNone);

      if (registered == cudaSuccess) {
        const auto released =
            cudaGraphicsUnregisterResource(resource);

        glDeleteBuffers(1, &probe);

        if (released != cudaSuccess) {
          throw std::runtime_error(
              "CUDA interop probe cleanup failed");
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
        "Presentation: GLFW / native WGL\n"
        "OpenGL renderer: %s\n"
        "OpenGL version: %s\n"
        "Buffer transfer: %s\n",
        reinterpret_cast<const char *>(
            glGetString(GL_RENDERER)),
        reinterpret_cast<const char *>(
            glGetString(GL_VERSION)),
        cuda_gl_interop ? "CUDA interop" : "host copy");

    glGenFramebuffers(1, &framebuffer);
    glBindFramebuffer(GL_FRAMEBUFFER, framebuffer);

    glGenTextures(1, &color_buffer);
    glBindTexture(GL_TEXTURE_2D, color_buffer);

    glTexImage2D(
        GL_TEXTURE_2D, 0, GL_RGBA8,
        SCREEN_WIDTH, SCREEN_HEIGHT,
        0, GL_RGBA, GL_UNSIGNED_BYTE, nullptr);

    glTexParameteri(
        GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST);

    glTexParameteri(
        GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_NEAREST);

    glFramebufferTexture2D(
        GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0,
        GL_TEXTURE_2D, color_buffer, 0);

    glGenRenderbuffers(1, &depth_buffer);
    glBindRenderbuffer(GL_RENDERBUFFER, depth_buffer);

    glRenderbufferStorage(
        GL_RENDERBUFFER, GL_DEPTH_COMPONENT24,
        SCREEN_WIDTH, SCREEN_HEIGHT);

    glFramebufferRenderbuffer(
        GL_FRAMEBUFFER, GL_DEPTH_ATTACHMENT,
        GL_RENDERBUFFER, depth_buffer);

    if (glCheckFramebufferStatus(GL_FRAMEBUFFER) !=
        GL_FRAMEBUFFER_COMPLETE) {
      throw std::runtime_error(
          "Offscreen OpenGL framebuffer is incomplete");
    }

    glViewport(0, 0, SCREEN_WIDTH, SCREEN_HEIGHT);
    glEnable(GL_DEPTH_TEST);
    glEnable(GL_CULL_FACE);
    glFrontFace(GL_CW);

    IMGUI_CHECKVERSION();
    ImGui::CreateContext();
    imgui_created = true;

    ImGui::GetIO().IniFilename = nullptr;
    ImGui::GetIO().BackendPlatformName = "meep_glfw_queued";

    if (!ImGui_ImplOpenGL3_Init("#version 330 core")) {
      throw std::runtime_error(
          "Unable to initialize ImGui OpenGL backend");
    }

    imgui_backend = true;

    ui_last_frame = std::chrono::steady_clock::now();
    gl_thread = std::this_thread::get_id();
    gl_initialized = true;
  } catch (...) {
    if (imgui_backend) {
      ImGui_ImplOpenGL3_Shutdown();
    }

    if (imgui_created) {
      ImGui::DestroyContext();
    }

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
        "OpenGL context is not current");
  }

  glBindFramebuffer(GL_FRAMEBUFFER, framebuffer);
  glViewport(0, 0, SCREEN_WIDTH, SCREEN_HEIGHT);
}

void GameWindow::addSlider(std::function<void()> slider) {
  std::lock_guard lock(sliders_mutex);
  sliders.push_back(std::move(slider));
}

void GameWindow::drawSliders() {
  auto &io = ImGui::GetIO();

  io.DisplaySize = ImVec2(SCREEN_WIDTH, SCREEN_HEIGHT);
  io.DisplayFramebufferScale = ImVec2(1, 1);

  const auto now = std::chrono::steady_clock::now();

  io.DeltaTime = std::max(
      0.000001f,
      std::chrono::duration<float>(
          now - ui_last_frame).count());

  ui_last_frame = now;

  {
    std::lock_guard lock(ui_mutex);

    for (const auto &event : ui_events) {
      if (event.type == UIEventType::Focus) {
        io.AddFocusEvent(event.down);
      } else {
        io.AddMousePosEvent(event.x, event.y);

        if (event.type == UIEventType::Button) {
          io.AddMouseButtonEvent(event.button, event.down);
        }
      }
    }

    ui_events.clear();
  }

  ImGui_ImplOpenGL3_NewFrame();
  ImGui::NewFrame();

  ImGui::SetNextWindowPos(
      ImVec2(10, 10), ImGuiCond_FirstUseEver);

  ImGui::SetNextWindowSize(
      ImVec2(300, 100), ImGuiCond_FirstUseEver);

  ImGui::Begin("Settings");

  const auto pos = ImGui::GetWindowPos();
  const auto size = ImGui::GetWindowSize();

  ui_left.store(pos.x);
  ui_top.store(pos.y);
  ui_right.store(pos.x + size.x);
  ui_bottom.store(pos.y + size.y);

  {
    std::lock_guard lock(sliders_mutex);

    for (auto &slider : sliders) {
      slider();
    }
  }

  ImGui::End();
  ImGui::Render();

  bindFramebuffer();
  ImGui_ImplOpenGL3_RenderDrawData(ImGui::GetDrawData());
}

void GameWindow::present(RendererGL &) {
  if (!isGLContextCurrent()) {
    throw std::runtime_error(
        "OpenGL context is not current");
  }

  drawSliders();

  const int width = framebuffer_width.load();
  const int height = framebuffer_height.load();

  if (width <= 0 || height <= 0) {
    return;
  }

  glBindFramebuffer(GL_READ_FRAMEBUFFER, framebuffer);
  glBindFramebuffer(GL_DRAW_FRAMEBUFFER, 0);

  glDrawBuffer(GL_BACK);

  glBlitFramebuffer(
      0, 0, SCREEN_WIDTH, SCREEN_HEIGHT,
      0, 0, width, height,
      GL_COLOR_BUFFER_BIT, GL_NEAREST);

  glfwSwapBuffers(window);
}

void GameWindow::deleteFramebuffer() {
  if (depth_buffer) {
    glDeleteRenderbuffers(1, &depth_buffer);
  }

  if (color_buffer) {
    glDeleteTextures(1, &color_buffer);
  }

  if (framebuffer) {
    glDeleteFramebuffers(1, &framebuffer);
  }

  framebuffer = color_buffer = depth_buffer = 0;
}

void GameWindow::shutdownGL() {
  if (!gl_initialized) {
    return;
  }

  if (gl_thread != std::this_thread::get_id() ||
      !isGLContextCurrent()) {
    throw std::runtime_error(
        "OpenGL must be shut down on its owning render thread");
  }

  ImGui_ImplOpenGL3_Shutdown();
  ImGui::DestroyContext();

  deleteFramebuffer();

  gl_initialized = false;
  gl_thread = {};

  glfwMakeContextCurrent(nullptr);
}

#else

#include "renderGL/window.hpp"
#include "renderGL/renderGL.hpp"
#include "config.hpp"
#include <GL/glew.h>
#include <GL/glx.h>
#include <GL/glxext.h>
#include <EGL/eglext.h>
#include <cuda_runtime_api.h>
#include <cuda_gl_interop.h>
#include <cstdlib>
#include <cstdio>
#include <bit>
#include <cstring>
#include <vector>
#include <X11/X.h>
#include <X11/Xlib.h>
#include <X11/Xutil.h>
#include <X11/XKBlib.h>
#include <stdexcept>
#include <string>

#include "imgui.h"
#include "imgui_impl_opengl3.h"

GameWindow &GameWindow::instance(){
   static GameWindow window;
   return window;
}

GameWindow::GameWindow(){
   if (XInitThreads() == 0) {
      throw std::runtime_error("Unable to initialize Xlib threads!");
   }

   this->disp = XOpenDisplay(nullptr);
   if (!this->disp) {
      throw std::runtime_error("Cannot open X Display!");
   }

   this->screen = DefaultScreen(this->disp);
   window_width = SCREEN_WIDTH;
   window_height = SCREEN_HEIGHT;
   // XCreateSimpleWindow inherits the root window's default visual.
   const Visual *visual = DefaultVisual(disp, screen);
   auto colorChannel = [](unsigned long mask) {
      ColorChannel channel{};
      if (mask) {
         while ((mask & 1UL) == 0) { mask >>= 1; ++channel.shift; }
         while (mask) { channel.bits += mask & 1UL; mask >>= 1; }
      }
      return channel;
   };

   red = colorChannel(visual->red_mask);
   green = colorChannel(visual->green_mask);
   blue = colorChannel(visual->blue_mask);

   for (unsigned int key : VALID_KEYSYMS) {
      const KeyCode code = XKeysymToKeycode(this->disp, key);
      if (code != 0) valid_keys.set(code);
   }
   Bool repeat_supported = False;
   XkbSetDetectableAutoRepeat(this->disp, True, &repeat_supported);
   detectable_repeat = repeat_supported;

   window = XCreateSimpleWindow(disp, RootWindow(disp, screen), 0, 0,
                                window_width, window_height, 0,
                                BlackPixel(disp, screen), BlackPixel(disp, screen));
   if (!window) {
      XCloseDisplay(disp);
      throw std::runtime_error("Unable to create X window");
   }
   XSelectInput(disp, window, StructureNotifyMask | PointerMotionMask |
                ButtonPressMask | ButtonReleaseMask | KeyPressMask | KeyReleaseMask | FocusChangeMask);
   gc = XCreateGC(disp, window, 0, nullptr);
   image = XCreateImage(disp, DefaultVisual(disp, screen), DefaultDepth(disp, screen),
                        ZPixmap, 0, nullptr, window_width, window_height, 32, 0);
   if (!gc || !image || !(image->data = static_cast<char *>(std::calloc(image->bytes_per_line, image->height)))) {
      if (image) XDestroyImage(image);
      if (gc) XFreeGC(disp, gc);
      XDestroyWindow(disp, window);
      XCloseDisplay(disp);
      throw std::runtime_error("Unable to create X11 presentation image");
   }
   try {
      mouse.initialize(disp, screen);
   } catch (...) {
      XDestroyImage(image);
      XFreeGC(disp, gc);
      XDestroyWindow(disp, window);
      XCloseDisplay(disp);
      throw;
   }

   this->wm_delete = XInternAtom(this->disp, "WM_DELETE_WINDOW", False);
   XSetWMProtocols(this->disp, this->window, &this->wm_delete, 1);
   XClassHint hint{
      .res_name = const_cast<char *>("powder-game-3d"),
      .res_class = const_cast<char *>("PowderGame3D")
   };
   XSetClassHint(this->disp, this->window, &hint);
   XStoreName(this->disp, this->window, "Powder Game 3D");
   XMapWindow(this->disp, this->window);
   XFlush(this->disp);

   XEvent event;
   do {
      XNextEvent(this->disp, &event);
      if (event.type == ConfigureNotify && event.xconfigure.window == window) {
         window_width = event.xconfigure.width;
         window_height = event.xconfigure.height;
      }
   } while (event.type != MapNotify || event.xmap.window != this->window);
}

GameWindow::~GameWindow(){
  releaseInput();
  if (image) XDestroyImage(image);
  if (gc) XFreeGC(disp, gc);
  XDestroyWindow(disp, window);
  XCloseDisplay(disp);
}

void GameWindow::initGL(){
  if (gl_context != EGL_NO_CONTEXT || glx_context) throw std::runtime_error("GL context is already initialized");

  int cuda_device = 0;
  if (cudaGetDevice(&cuda_device) != cudaSuccess)
    throw std::runtime_error("Unable to query the current CUDA device");
#if !MEEP_FORCE_GLX
  try {
    egl_display = eglGetDisplay(reinterpret_cast<EGLNativeDisplayType>(disp));
    if (egl_display == EGL_NO_DISPLAY || !eglInitialize(egl_display, nullptr, nullptr))
      throw std::runtime_error("Unable to initialize EGL for the X11 display");
    if (!eglBindAPI(EGL_OPENGL_API)) throw std::runtime_error("Unable to bind EGL OpenGL API");
    const EGLint attributes[] = { EGL_SURFACE_TYPE, EGL_WINDOW_BIT, EGL_RENDERABLE_TYPE,
      EGL_OPENGL_BIT, EGL_RED_SIZE, 8, EGL_GREEN_SIZE, 8, EGL_BLUE_SIZE, 8, EGL_NONE };
    EGLint count = 0;
    if (!eglChooseConfig(egl_display, attributes, nullptr, 0, &count) || count <= 0)
      throw std::runtime_error("No EGL window configuration found");
    std::vector<EGLConfig> configs(count);
    if (!eglChooseConfig(egl_display, attributes, configs.data(), count, &count))
      throw std::runtime_error("Unable to enumerate EGL window configurations");
    EGLConfig config = nullptr;
    const VisualID visual_id = XVisualIDFromVisual(DefaultVisual(disp, screen));
    for (EGLint i = 0; i < count; ++i) {
      EGLint id = 0;
      if (eglGetConfigAttrib(egl_display, configs[i], EGL_NATIVE_VISUAL_ID, &id) &&
          static_cast<VisualID>(id) == visual_id) { config = configs[i]; break; }
    }
    if (!config) throw std::runtime_error("No EGL configuration matches the X11 window visual");
    const EGLint context_attributes[] = { EGL_CONTEXT_MAJOR_VERSION, 3, EGL_CONTEXT_MINOR_VERSION, 3,
      EGL_CONTEXT_OPENGL_PROFILE_MASK, EGL_CONTEXT_OPENGL_CORE_PROFILE_BIT, EGL_NONE };
    gl_context = eglCreateContext(egl_display, config, EGL_NO_CONTEXT, context_attributes);
    if (gl_context == EGL_NO_CONTEXT) throw std::runtime_error("Unable to create EGL OpenGL 3.3 context");
    egl_surface = eglCreateWindowSurface(egl_display, config, static_cast<EGLNativeWindowType>(window), nullptr);
    if (egl_surface == EGL_NO_SURFACE || !eglMakeCurrent(egl_display, egl_surface, egl_surface, gl_context))
      throw std::runtime_error("Unable to create or activate EGL window surface");
  } catch (const std::exception &error) {
    std::fprintf(stderr, "EGL presentation unavailable (%s); falling back to GLX\n", error.what());
    destroyGLContext();
  }
#endif

  if (gl_context == EGL_NO_CONTEXT) {
    // set up with regular glx context
    printf("No EGL found; falling back to GLX\n");

    const int fb_attributes[] = {
    GLX_X_RENDERABLE,   True,
    GLX_DRAWABLE_TYPE,  GLX_PBUFFER_BIT,
    GLX_RENDER_TYPE,    GLX_RGBA_BIT,
    GLX_RED_SIZE,       8,
    GLX_GREEN_SIZE,     8,
    GLX_BLUE_SIZE,      8,
    None
    };

    int count = 0;
    GLXFBConfig* configs = glXChooseFBConfig(
        this->disp, this->screen, fb_attributes, &count
    );

    if(count == 0 || configs == nullptr){
      throw std::runtime_error("No GLX valid config found");
    }

    auto create_context = reinterpret_cast<PFNGLXCREATECONTEXTATTRIBSARBPROC>(
        glXGetProcAddressARB(reinterpret_cast<const GLubyte *>("glXCreateContextAttribsARB")));
    const char *extensions = glXQueryExtensionsString(disp, screen);
    const std::string extension_list = extensions ? std::string(" ") + extensions + " " : "";
    if (!create_context || extension_list.find(" GLX_ARB_create_context ") == std::string::npos ||
        extension_list.find(" GLX_ARB_create_context_profile ") == std::string::npos) {
      XFree(configs);
      throw std::runtime_error("GLX context creation or core profile extension unavailable");
    }
    const int context_attribs[] = {
      GLX_CONTEXT_MAJOR_VERSION_ARB, 3,
      GLX_CONTEXT_MINOR_VERSION_ARB, 3,
      GLX_CONTEXT_PROFILE_MASK_ARB, GLX_CONTEXT_CORE_PROFILE_BIT_ARB,
      None
    };

    const int pbuffer_attribs[] = { GLX_PBUFFER_WIDTH, 1, GLX_PBUFFER_HEIGHT, 1, None };

    glx_pbuffer = glXCreatePbuffer(disp, configs[0], pbuffer_attribs);
    if (glx_pbuffer)
      glx_context = create_context(disp, configs[0], nullptr, True, context_attribs);

    XFree(configs);

    if (!glx_pbuffer || !glx_context || !glXMakeContextCurrent(disp, glx_pbuffer, glx_pbuffer, glx_context)) {
      destroyGLContext();
      throw std::runtime_error("Unable to create or activate GLX OpenGL 3.3 context");
    }
  }

  try {
    unsigned int gl_device_count = 0;
    int gl_devices[32];
    const cudaError_t device_status = cudaGLGetDevices(&gl_device_count, gl_devices, 32, cudaGLDeviceListAll);
    if (device_status != cudaSuccess) cudaGetLastError();
    bool cuda_matches = false;
    if (device_status == cudaSuccess) {
      for (unsigned int i = 0; i < gl_device_count && i < 32; ++i)
        if (gl_devices[i] == cuda_device) cuda_matches = true;
    }
    glewExperimental = GL_TRUE;
    const GLenum status = glewInit();
    // Standard Linux GLEW also initializes GLX, which has no current context here.
    if (status != GLEW_OK && status != GLEW_ERROR_NO_GLX_DISPLAY)
      throw std::runtime_error(std::string("GLEW initialization failed: ") +
                               reinterpret_cast<const char *>(glewGetErrorString(status)));
    if (!GLEW_VERSION_3_3) throw std::runtime_error("OpenGL 3.3 is unavailable");
    glGetError(); // GLEW may leave an error in core contexts.
#if MEEP_FORCE_HOST_COPY
    cuda_matches = false;
#endif
    if (cuda_matches) {
      GLuint probe = 0;
      cudaGraphicsResource *resource = nullptr;
      glGenBuffers(1, &probe);
      glBindBuffer(GL_ARRAY_BUFFER, probe);
      glBufferData(GL_ARRAY_BUFFER, 4, nullptr, GL_DYNAMIC_DRAW);
      const cudaError_t probe_status = cudaGraphicsGLRegisterBuffer(&resource, probe, cudaGraphicsRegisterFlagsNone);
      if (probe_status == cudaSuccess) {
        if (cudaGraphicsUnregisterResource(resource) != cudaSuccess) {
          glDeleteBuffers(1, &probe);
          throw std::runtime_error("Unable to unregister CUDA-OpenGL probe buffer");
        }
      } else {
        cuda_matches = false;
        cudaGetLastError();
      }
      glDeleteBuffers(1, &probe);
    }
    cuda_gl_interop = cuda_matches;
    const auto gl_string = [](GLenum name) {
      const auto *value = glGetString(name);
      return value ? reinterpret_cast<const char *>(value) : "unavailable";
    };
    std::fprintf(stderr,
                 "Display configuration:\n"
                 "  X display: %s (screen %d)\n"
                 "  Presentation: %s\n"
                 "  OpenGL vendor: %s\n"
                 "  OpenGL renderer: %s\n"
                 "  OpenGL version: %s\n"
                 "  Render size: %d x %d\n"
                 "  CUDA device: %d\n"
                 "  OpenGL buffer transfer: %s\n",
                 DisplayString(disp), screen,
                 usesEglPresentation() ? "EGL window surface" : "GLX pbuffer",
                 gl_string(GL_VENDOR), gl_string(GL_RENDERER), gl_string(GL_VERSION),
                 SCREEN_WIDTH, SCREEN_HEIGHT, cuda_device,
                 cuda_gl_interop ? "CUDA interop" : "host copy");

    glGenFramebuffers(1, &framebuffer);
    frame_width = SCREEN_WIDTH;
    frame_height = SCREEN_HEIGHT;
    glBindFramebuffer(GL_FRAMEBUFFER, framebuffer);
    glGenTextures(1, &color_buffer);
    glBindTexture(GL_TEXTURE_2D, color_buffer);
    glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA8, SCREEN_WIDTH, SCREEN_HEIGHT, 0, GL_RGBA, GL_UNSIGNED_BYTE, nullptr);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_NEAREST);
    glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, color_buffer, 0);
    glGenRenderbuffers(1, &depth_buffer);
    glBindRenderbuffer(GL_RENDERBUFFER, depth_buffer);
    glRenderbufferStorage(GL_RENDERBUFFER, GL_DEPTH_COMPONENT24, SCREEN_WIDTH, SCREEN_HEIGHT);
    glFramebufferRenderbuffer(GL_FRAMEBUFFER, GL_DEPTH_ATTACHMENT, GL_RENDERBUFFER, depth_buffer);
    if (glCheckFramebufferStatus(GL_FRAMEBUFFER) != GL_FRAMEBUFFER_COMPLETE)
      throw std::runtime_error("Offscreen OpenGL framebuffer is incomplete");
    if (!usesEglPresentation())
      packed_pixels.resize(static_cast<std::size_t>(SCREEN_WIDTH) * SCREEN_HEIGHT);
    glViewport(0, 0, SCREEN_WIDTH, SCREEN_HEIGHT);
    glEnable(GL_DEPTH_TEST);
    glEnable(GL_CULL_FACE);
    glFrontFace(GL_CW);
    IMGUI_CHECKVERSION();
    ImGui::CreateContext();
    ImGui::GetIO().IniFilename = nullptr;
    if (!ImGui_ImplOpenGL3_Init("#version 330 core")) {
      ImGui::DestroyContext();
      throw std::runtime_error("Unable to initialize ImGui OpenGL backend");
    }
    ui_last_frame = std::chrono::steady_clock::now();
    gl_thread = std::this_thread::get_id();
  } catch (...) {
    if (isGLContextCurrent()) {
      if (depth_buffer) glDeleteRenderbuffers(1, &depth_buffer);
      if (color_buffer) glDeleteTextures(1, &color_buffer);
      if (framebuffer) glDeleteFramebuffers(1, &framebuffer);
    }
    destroyGLContext();
    framebuffer = color_buffer = depth_buffer = 0;
    throw;
  }
}

bool GameWindow::isGLContextCurrent() const {
  return (gl_context != EGL_NO_CONTEXT && eglGetCurrentContext() == gl_context) ||
         (glx_context && glXGetCurrentContext() == glx_context);
}

void GameWindow::bindFramebuffer(){
  if (!isGLContextCurrent()) throw std::runtime_error("OpenGL context is not current on this thread");
  glBindFramebuffer(GL_FRAMEBUFFER, framebuffer);
  glViewport(0, 0, frame_width, frame_height);
}

void GameWindow::updateFrameSize(){
  int width, height;
  {
    std::lock_guard lock(dimensions_mutex);
    width = window_width;
    height = window_height;
  }
  if (width == frame_width && height == frame_height) return;
  glBindTexture(GL_TEXTURE_2D, color_buffer);
  glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA8, width, height, 0, GL_RGBA, GL_UNSIGNED_BYTE, nullptr);
  glBindRenderbuffer(GL_RENDERBUFFER, depth_buffer);
  glRenderbufferStorage(GL_RENDERBUFFER, GL_DEPTH_COMPONENT24, width, height);
  glBindFramebuffer(GL_FRAMEBUFFER, framebuffer);
  if (glCheckFramebufferStatus(GL_FRAMEBUFFER) != GL_FRAMEBUFFER_COMPLETE)
    throw std::runtime_error("Resized OpenGL framebuffer is incomplete");
  if (!usesEglPresentation()) packed_pixels.resize(static_cast<std::size_t>(width) * height);
  frame_width = width;
  frame_height = height;
}

void GameWindow::drawSliders(double render_tps){
  ImGuiIO &io = ImGui::GetIO();
  io.DisplaySize = ImVec2(frame_width, frame_height);
  const auto now = std::chrono::steady_clock::now();
  io.DeltaTime = std::chrono::duration<float>(now - ui_last_frame).count();
  if (io.DeltaTime <= 0.0f) io.DeltaTime = 1.0f / 60.0f;
  ui_last_frame = now;
  {
    std::lock_guard lock(ui_mutex);
    for (const auto &event : ui_events) {
      if (event.type == MotionNotify) io.AddMousePosEvent(event.x, event.y);
      else if (event.type == FocusOut) io.AddFocusEvent(false);
      else if (event.type == FocusIn) io.AddFocusEvent(true);
      else {
        io.AddMousePosEvent(event.x, event.y);
        io.AddMouseButtonEvent(event.button, event.down);
      }
    }
    ui_events.clear();
  }
  ImGui_ImplOpenGL3_NewFrame();
  ImGui::NewFrame();
  ImGui::SetNextWindowPos(ImVec2(10, 10), ImGuiCond_Always);
  ImGui::SetNextWindowBgAlpha(0.5f);
  ImGui::Begin("Render TPS", nullptr, ImGuiWindowFlags_NoDecoration | ImGuiWindowFlags_AlwaysAutoResize |
               ImGuiWindowFlags_NoSavedSettings | ImGuiWindowFlags_NoInputs);
  ImGui::Text("Render: %.1f TPS", render_tps);
  ImGui::End();
  ImGui::SetNextWindowPos(ImVec2(10, 45), ImGuiCond_FirstUseEver);
  ImGui::SetNextWindowSize(ImVec2(300, 100), ImGuiCond_FirstUseEver);
  ImGui::Begin("Settings");
  const ImVec2 pos = ImGui::GetWindowPos();
  const ImVec2 size = ImGui::GetWindowSize();
  ui_left.store(pos.x); ui_top.store(pos.y);
  ui_right.store(pos.x + size.x); ui_bottom.store(pos.y + size.y);
  {
    std::lock_guard lock(sliders_mutex);
    for (auto &slider : sliders) slider();
  }
  ImGui::End();
  ImGui::Render();
  bindFramebuffer();
  ImGui_ImplOpenGL3_RenderDrawData(ImGui::GetDrawData());
}

void GameWindow::present(RendererGL &renderer, double render_tps){
  if (!isGLContextCurrent()) throw std::runtime_error("OpenGL context is not current on this thread");
  const int window_width = frame_width, window_height = frame_height;
  drawSliders(render_tps);
  if (gl_context != EGL_NO_CONTEXT) {
    glBindFramebuffer(GL_READ_FRAMEBUFFER, framebuffer);
    glBindFramebuffer(GL_DRAW_FRAMEBUFFER, 0);
    glBlitFramebuffer(0, 0, window_width, window_height, 0, 0, window_width, window_height,
                      GL_COLOR_BUFFER_BIT, GL_NEAREST);
    if (!eglSwapBuffers(egl_display, egl_surface))
      throw std::runtime_error("Unable to present EGL window surface");
  } else {
    if (image->width != window_width || image->height != window_height) {
      XImage *resized = XCreateImage(disp, DefaultVisual(disp, screen), DefaultDepth(disp, screen),
                                    ZPixmap, 0, nullptr, window_width, window_height, 32, 0);
      if (!resized || !(resized->data = static_cast<char *>(std::calloc(resized->bytes_per_line, resized->height)))) {
        if (resized) XDestroyImage(resized);
        throw std::runtime_error("Unable to resize X11 presentation image");
      }
      XDestroyImage(image);
      image = resized;
    }
    renderer.packFrame(window_width, window_height);
    glReadBuffer(GL_COLOR_ATTACHMENT0);
    glPixelStorei(GL_PACK_ALIGNMENT, 4);
    glReadPixels(0, 0, window_width, window_height, GL_RED_INTEGER, GL_UNSIGNED_INT, packed_pixels.data());
    const bool matching_byte_order =
        (std::endian::native == std::endian::little && image->byte_order == LSBFirst) ||
        (std::endian::native == std::endian::big && image->byte_order == MSBFirst);
    if (image->bits_per_pixel == 32 && sizeof(GLuint) == 4 && matching_byte_order &&
        image->bytes_per_line >= window_width * 4) {
      for (int y = 0; y < window_height; ++y) {
        const auto *source = packed_pixels.data() +
            static_cast<std::size_t>(window_height - 1 - y) * window_width;
        std::memcpy(image->data + static_cast<std::size_t>(y) * image->bytes_per_line,
                    source, static_cast<std::size_t>(window_width) * sizeof(GLuint));
      }
    } else {
      for (int y = 0; y < window_height; ++y)
        for (int x = 0; x < window_width; ++x)
          XPutPixel(image, x, y, packed_pixels[static_cast<std::size_t>(window_height - 1 - y) * window_width + x]);
    }
    XPutImage(disp, window, gc, image, 0, 0, 0, 0, window_width, window_height);
    XFlush(disp);
  }
}

void GameWindow::addSlider(std::function<void()> slider){
  std::lock_guard lock(sliders_mutex);
  sliders.push_back(std::move(slider));
}

void GameWindow::shutdownGL(){
  if (gl_context == EGL_NO_CONTEXT && !glx_context) return;
  if (gl_thread != std::this_thread::get_id() || !isGLContextCurrent())
    throw std::runtime_error("OpenGL context must be current on its owning thread");
  ImGui_ImplOpenGL3_Shutdown();
  ImGui::DestroyContext();
  glDeleteRenderbuffers(1, &depth_buffer);
  glDeleteTextures(1, &color_buffer);
  glDeleteFramebuffers(1, &framebuffer);
  framebuffer = color_buffer = depth_buffer = 0;
  destroyGLContext();
  gl_thread = {};
}

void GameWindow::destroyGLContext(){
  if (glx_context) {
    if (glXGetCurrentContext() == glx_context) glXMakeContextCurrent(disp, None, None, nullptr);
    glXDestroyContext(disp, glx_context);
    glx_context = nullptr;
  }
  if (glx_pbuffer) { glXDestroyPbuffer(disp, glx_pbuffer); glx_pbuffer = 0; }
  if (egl_display != EGL_NO_DISPLAY) {
    if (gl_context != EGL_NO_CONTEXT && eglGetCurrentContext() == gl_context)
      eglMakeCurrent(egl_display, EGL_NO_SURFACE, EGL_NO_SURFACE, EGL_NO_CONTEXT);
    if (gl_context != EGL_NO_CONTEXT) eglDestroyContext(egl_display, gl_context);
    if (egl_surface != EGL_NO_SURFACE) eglDestroySurface(egl_display, egl_surface);
    eglTerminate(egl_display);
    gl_context = EGL_NO_CONTEXT; egl_surface = EGL_NO_SURFACE; egl_display = EGL_NO_DISPLAY;
  }
}

bool GameWindow::isPressed(char c, const std::bitset<256>& state, bool shift){
  KeySym symbol = c == ' ' ? XK_space : XStringToKeysym(std::string(1, c).c_str());
  KeySym lower = NoSymbol, upper = NoSymbol;
  XConvertCase(symbol, &lower, &upper);
  if (lower == NoSymbol) return false;
  Display *display = instance().disp;
  const KeyCode key = XKeysymToKeycode(display, lower);
  const KeyCode left = XKeysymToKeycode(display, XK_Shift_L);
  const KeyCode right = XKeysymToKeycode(display, XK_Shift_R);
  return key != 0 && state.test(key) &&
         (!shift || (left != 0 && state.test(left)) ||
                    (right != 0 && state.test(right)));
}

bool GameWindow::grabInput(){
  if(XGrabPointer(disp, window, True, PointerMotionMask | ButtonPressMask,
                  GrabModeAsync, GrabModeAsync, window, None, CurrentTime) != GrabSuccess){
    return false;
  }

  if(XGrabKeyboard(disp, window, True, GrabModeAsync, GrabModeAsync, CurrentTime) != GrabSuccess){
    XUngrabPointer(disp, CurrentTime);
    XFlush(disp);
    return false;
  }

  mouse.onGrab();
  return true;
}

void GameWindow::releaseInput(){
  mouse.onRelease();
  {
    std::lock_guard lock(pressed_keys_mutex);
    held_keys.reset();
  }
  XUngrabPointer(disp, CurrentTime);
  XUngrabKeyboard(disp, CurrentTime);
  XFlush(disp);
}

std::bitset<256> GameWindow::pressedKeys(){
  std::lock_guard lock(pressed_keys_mutex);
  return held_keys;
}

MouseInput::Movement GameWindow::consumeMouseMove(){
  return mouse.consumeMouseMove();
}

std::pair<bool, bool> GameWindow::consumeMouseClicks(){
  return mouse.consumeMouseClicks();
}

void GameWindow::join(){
  XEvent e;
  while(true){
    XNextEvent(this->disp, &e); // blocking call
    XEvent mouse_event = e;

    if (e.type == ConfigureNotify && e.xconfigure.window == window &&
        e.xconfigure.width > 0 && e.xconfigure.height > 0) {
      std::lock_guard lock(dimensions_mutex);
      window_width = e.xconfigure.width;
      window_height = e.xconfigure.height;
      continue;
    }

    if(e.type == DestroyNotify){
      return;
    }

    if(e.type == ClientMessage && static_cast<Atom>(e.xclient.data.l[0]) == this->wm_delete){
      return;
    }

    if (e.type == FocusOut && e.xfocus.mode != NotifyGrab && e.xfocus.mode != NotifyUngrab) {
      focused = false;
      ui_dragging = false;
      releaseInput();
    }

    if (e.type == ButtonPress && e.xbutton.button == Button1 &&
        e.xbutton.x >= ui_left.load() && e.xbutton.x < ui_right.load() &&
        e.xbutton.y >= ui_top.load() && e.xbutton.y < ui_bottom.load()) {
      if (focused) {
        focused = false;
        mouse.resetAbsolutePosition();
        releaseInput();
      }
      ui_dragging = true;
    }

    if ((e.type == MotionNotify || e.type == ButtonPress || e.type == ButtonRelease) && !focused) {
      std::lock_guard lock(ui_mutex);
      if (e.type == MotionNotify)
        ui_events.push_back({MotionNotify, static_cast<float>(e.xmotion.x), static_cast<float>(e.xmotion.y), 0, false});
      else if (ui_dragging && e.xbutton.button == Button1)
        ui_events.push_back({e.type, static_cast<float>(e.xbutton.x), static_cast<float>(e.xbutton.y), e.xbutton.button == Button1 ? 0 : 1, e.type == ButtonPress});
    }
    if ((e.type == FocusIn || e.type == FocusOut) && e.xfocus.mode != NotifyGrab && e.xfocus.mode != NotifyUngrab) {
      std::lock_guard lock(ui_mutex);
      ui_events.push_back({e.type, 0, 0, 0, false});
    }

    if (ui_dragging && (e.type == ButtonPress || e.type == ButtonRelease || e.type == MotionNotify)) {
      if (e.type == ButtonRelease && e.xbutton.button == Button1) ui_dragging = false;
      continue;
    }

    mouse.handleEvent(mouse_event, focused);

    if (e.type == ButtonPress) {
      if (e.xbutton.button == Button1) {
        if(!this->focused){
          // if we're not focused and we detect a click event in the window, refocus and intercept the click event
          this->focused = grabInput();
        }

        mouse.recordClick(Button1);
      } else if (e.xbutton.button == Button3) {
        mouse.recordClick(Button3);
      }
    }

    if (e.type == KeyRelease) {
      if (!detectable_repeat && XEventsQueued(disp, QueuedAfterReading) > 0) {
        XEvent next;
        XPeekEvent(disp, &next);
        if (next.type == KeyPress && next.xkey.keycode == e.xkey.keycode &&
            next.xkey.time == e.xkey.time) continue;
      }
      std::lock_guard lock(pressed_keys_mutex);
      held_keys.reset(e.xkey.keycode);
    }

    if (e.type == KeyPress ) {
      if (focused && valid_keys.test(e.xkey.keycode)) {
        std::lock_guard lock(pressed_keys_mutex);
        held_keys.set(e.xkey.keycode);
      }

      if(XLookupKeysym(&e.xkey, 0) == XK_Escape){
        this->focused = false;
        mouse.resetAbsolutePosition();
        releaseInput();
      }
    }

  }
}

#endif