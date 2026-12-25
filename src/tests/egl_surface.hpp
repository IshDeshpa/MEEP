#pragma once

// Offscreen OpenGL 3.3 core context for headless benches. Linux uses an NVIDIA
// EGL device, so it needs no X server or GLFW; Windows uses a hidden GLFW window.

#include "renderGL/render_surface.hpp"

#ifdef _WIN32
#include <GLFW/glfw3.h>
#else
#include <EGL/egl.h>
#include <EGL/eglext.h>
#endif
#include <cuda_runtime.h>

#include <algorithm>
#include <cstdio>
#include <stdexcept>
#include <string>
#include <vector>

// Offscreen context with a color/depth framebuffer the renderer draws into.
class EglSurface final : public RenderSurface {
public:
    EglSurface(int width, int height) : width_(width), height_(height) {
        initContext();
        initFramebuffer();
        initInterop();
    }

    ~EglSurface() override {
        if (isGLContextCurrent()) {
            if (framebuffer_) glDeleteFramebuffers(1, &framebuffer_);
            if (color_buffer_) glDeleteTextures(1, &color_buffer_);
            if (depth_buffer_) glDeleteRenderbuffers(1, &depth_buffer_);
        }
#ifdef _WIN32
        if (window_) {
            glfwMakeContextCurrent(nullptr);
            glfwDestroyWindow(window_);
            glfwTerminate();
        }
#else
        if (display_ != EGL_NO_DISPLAY) {
            eglMakeCurrent(display_, EGL_NO_SURFACE, EGL_NO_SURFACE, EGL_NO_CONTEXT);
            if (context_) eglDestroyContext(display_, context_);
            if (surface_) eglDestroySurface(display_, surface_);
            eglTerminate(display_);
        }
#endif
    }

    EglSurface(const EglSurface &) = delete;
    EglSurface &operator=(const EglSurface &) = delete;

    std::pair<int, int> frameSize() const override { return {width_, height_}; }
    void updateFrameSize() override {}
    void bindFramebuffer() override {
        if (!isGLContextCurrent()) throw std::runtime_error("OpenGL context is not current");
        glBindFramebuffer(GL_FRAMEBUFFER, framebuffer_);
        glViewport(0, 0, width_, height_);
    }
#ifdef _WIN32
    bool isGLContextCurrent() const override { return window_ && glfwGetCurrentContext() == window_; }
#else
    bool isGLContextCurrent() const override { return context_ && eglGetCurrentContext() == context_; }
#endif
    bool usesCudaGLInterop() const override { return interop_; }
    GLuint sceneColorTexture() const override { return color_buffer_; }
    std::array<GLuint, 3> colorBits() const override { return {8, 8, 8}; }
    std::array<GLuint, 3> colorShifts() const override { return {16, 8, 0}; }

    const char *deviceVendor() const { return vendor_.c_str(); }

private:
#ifdef _WIN32
    void initContext() {
        if (!glfwInit()) throw std::runtime_error("Unable to initialize GLFW");
        glfwWindowHint(GLFW_CONTEXT_VERSION_MAJOR, 3);
        glfwWindowHint(GLFW_CONTEXT_VERSION_MINOR, 3);
        glfwWindowHint(GLFW_OPENGL_PROFILE, GLFW_OPENGL_CORE_PROFILE);
        glfwWindowHint(GLFW_VISIBLE, GLFW_FALSE);
        // The renderer's framebuffer is offscreen, so the window size is irrelevant.
        window_ = glfwCreateWindow(16, 16, "MEEP bench", nullptr, nullptr);
        if (!window_) {
            glfwTerminate();
            throw std::runtime_error("Unable to create a hidden OpenGL 3.3 window");
        }
        glfwMakeContextCurrent(window_);

        glewExperimental = GL_TRUE;
        const GLenum status = glewInit();
        if (status != GLEW_OK)
            throw std::runtime_error(std::string("glewInit failed: ") +
                                     reinterpret_cast<const char *>(glewGetErrorString(status)));
        if (!GLEW_VERSION_3_3) throw std::runtime_error("OpenGL 3.3 is unavailable");
        glGetError();
        vendor_ = reinterpret_cast<const char *>(glGetString(GL_VENDOR));

        std::fprintf(stderr,
                     "Presentation: none (hidden GLFW window)\n"
                     "OpenGL renderer: %s\n"
                     "OpenGL version: %s\n",
                     reinterpret_cast<const char *>(glGetString(GL_RENDERER)),
                     reinterpret_cast<const char *>(glGetString(GL_VERSION)));
    }
#else
    void initContext() {
        auto query_devices = reinterpret_cast<PFNEGLQUERYDEVICESEXTPROC>(
            eglGetProcAddress("eglQueryDevicesEXT"));
        auto get_platform_display = reinterpret_cast<PFNEGLGETPLATFORMDISPLAYEXTPROC>(
            eglGetProcAddress("eglGetPlatformDisplayEXT"));
        if (!query_devices || !get_platform_display)
            throw std::runtime_error("EGL device platform is unavailable");

        EGLint device_count = 0;
        if (!query_devices(0, nullptr, &device_count) || device_count == 0)
            throw std::runtime_error("No EGL devices found");
        std::vector<EGLDeviceEXT> devices(static_cast<std::size_t>(device_count));
        query_devices(device_count, devices.data(), &device_count);

        // Prefer an NVIDIA device; fall back to the first one that initializes.
        EGLDisplay fallback = EGL_NO_DISPLAY;
        std::string fallback_vendor;
        for (EGLDeviceEXT device : devices) {
            const EGLDisplay display = get_platform_display(EGL_PLATFORM_DEVICE_EXT, device, nullptr);
            if (display == EGL_NO_DISPLAY || !eglInitialize(display, nullptr, nullptr)) continue;
            const char *vendor = eglQueryString(display, EGL_VENDOR);
            const std::string vendor_name = vendor ? vendor : "";
            if (vendor_name.find("NVIDIA") != std::string::npos) {
                display_ = display;
                vendor_ = vendor_name;
                break;
            }
            if (fallback == EGL_NO_DISPLAY) {
                fallback = display;
                fallback_vendor = vendor_name;
            } else {
                eglTerminate(display);
            }
        }
        if (display_ == EGL_NO_DISPLAY) {
            display_ = fallback;
            vendor_ = fallback_vendor;
        }
        if (display_ == EGL_NO_DISPLAY) throw std::runtime_error("No EGL device could be initialized");

        if (!eglBindAPI(EGL_OPENGL_API)) throw std::runtime_error("Unable to bind the OpenGL API");

        const EGLint config_attribs[] = {
            EGL_SURFACE_TYPE, EGL_PBUFFER_BIT,
            EGL_RENDERABLE_TYPE, EGL_OPENGL_BIT,
            EGL_RED_SIZE, 8, EGL_GREEN_SIZE, 8, EGL_BLUE_SIZE, 8, EGL_ALPHA_SIZE, 8,
            EGL_DEPTH_SIZE, 24,
            EGL_NONE};
        EGLConfig config = nullptr;
        EGLint config_count = 0;
        if (!eglChooseConfig(display_, config_attribs, &config, 1, &config_count) || config_count < 1)
            throw std::runtime_error("No EGL config for an OpenGL pbuffer");

        // The context needs a surface to be current on; the renderer's framebuffer
        // is offscreen, so a 1x1 pbuffer is enough.
        const EGLint pbuffer_attribs[] = {EGL_WIDTH, 1, EGL_HEIGHT, 1, EGL_NONE};
        surface_ = eglCreatePbufferSurface(display_, config, pbuffer_attribs);
        if (surface_ == EGL_NO_SURFACE) throw std::runtime_error("Unable to create an EGL pbuffer");

        const EGLint context_attribs[] = {
            EGL_CONTEXT_MAJOR_VERSION, 3,
            EGL_CONTEXT_MINOR_VERSION, 3,
            EGL_CONTEXT_OPENGL_PROFILE_MASK, EGL_CONTEXT_OPENGL_CORE_PROFILE_BIT,
            EGL_NONE};
        context_ = eglCreateContext(display_, config, EGL_NO_CONTEXT, context_attribs);
        if (context_ == EGL_NO_CONTEXT) throw std::runtime_error("Unable to create an OpenGL 3.3 EGL context");

        if (!eglMakeCurrent(display_, surface_, surface_, context_))
            throw std::runtime_error("Unable to make the EGL context current");

        glewExperimental = GL_TRUE;
        // GLEW reports GLEW_ERROR_NO_GLX_DISPLAY when no X display exists. That only
        // affects its GLX loader; the core GL entry points are already loaded, which
        // is all the renderer uses. Any other status is a real failure.
        const GLenum status = glewInit();
        if (status != GLEW_OK && status != GLEW_ERROR_NO_GLX_DISPLAY)
            throw std::runtime_error(std::string("glewInit failed: ") +
                                     reinterpret_cast<const char *>(glewGetErrorString(status)));
        if (!GLEW_VERSION_3_3) throw std::runtime_error("OpenGL 3.3 is unavailable");
        glGetError();

        std::fprintf(stderr,
                     "Presentation: none (headless EGL)\n"
                     "EGL vendor: %s\n"
                     "OpenGL renderer: %s\n"
                     "OpenGL version: %s\n",
                     vendor_.c_str(),
                     reinterpret_cast<const char *>(glGetString(GL_RENDERER)),
                     reinterpret_cast<const char *>(glGetString(GL_VERSION)));
    }

#endif

    void initFramebuffer() {
        glGenFramebuffers(1, &framebuffer_);
        glBindFramebuffer(GL_FRAMEBUFFER, framebuffer_);

        glGenTextures(1, &color_buffer_);
        glBindTexture(GL_TEXTURE_2D, color_buffer_);
        glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA8, width_, height_, 0, GL_RGBA, GL_UNSIGNED_BYTE, nullptr);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_NEAREST);
        glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, color_buffer_, 0);

        glGenRenderbuffers(1, &depth_buffer_);
        glBindRenderbuffer(GL_RENDERBUFFER, depth_buffer_);
        glRenderbufferStorage(GL_RENDERBUFFER, GL_DEPTH_COMPONENT24, width_, height_);
        glFramebufferRenderbuffer(GL_FRAMEBUFFER, GL_DEPTH_ATTACHMENT, GL_RENDERBUFFER, depth_buffer_);

        if (glCheckFramebufferStatus(GL_FRAMEBUFFER) != GL_FRAMEBUFFER_COMPLETE)
            throw std::runtime_error("Offscreen OpenGL framebuffer is incomplete");

        // Same state GameWindow::initGL sets for the renderer.
        glViewport(0, 0, width_, height_);
        glEnable(GL_DEPTH_TEST);
        glEnable(GL_CULL_FACE);
        glFrontFace(GL_CW);
    }

    // CUDA-GL interop if this context's device is a CUDA device that can register GL
    // buffers, the same check GameWindow::initGL performs.
    void initInterop() {
        int cuda_device = 0;
        if (cudaGetDevice(&cuda_device) != cudaSuccess)
            throw std::runtime_error("Unable to query CUDA device");

        unsigned count = 0;
        int devices[32];
        if (cudaGLGetDevices(&count, devices, 32, cudaGLDeviceListAll) == cudaSuccess) {
            for (unsigned i = 0; i < count && i < 32; ++i)
                if (devices[i] == cuda_device) interop_ = true;
        } else {
            cudaGetLastError();
        }

        if (interop_) {
            GLuint probe = 0;
            cudaGraphicsResource *resource = nullptr;
            glGenBuffers(1, &probe);
            glBindBuffer(GL_ARRAY_BUFFER, probe);
            glBufferData(GL_ARRAY_BUFFER, 4, nullptr, GL_DYNAMIC_DRAW);
            if (cudaGraphicsGLRegisterBuffer(&resource, probe, cudaGraphicsRegisterFlagsNone) == cudaSuccess) {
                cudaGraphicsUnregisterResource(resource);
            } else {
                cudaGetLastError();
                interop_ = false;
            }
            glDeleteBuffers(1, &probe);
        }
        std::fprintf(stderr, "Buffer transfer: %s\n", interop_ ? "CUDA interop" : "host copy");
    }

    int width_;
    int height_;
#ifdef _WIN32
    GLFWwindow *window_ = nullptr;
#else
    EGLDisplay display_ = EGL_NO_DISPLAY;
    EGLSurface surface_ = EGL_NO_SURFACE;
    EGLContext context_ = EGL_NO_CONTEXT;
#endif
    std::string vendor_;
    bool interop_ = false;
    GLuint framebuffer_ = 0;
    GLuint color_buffer_ = 0;
    GLuint depth_buffer_ = 0;
};
