#pragma once

#include <GL/glew.h>

#include <array>
#include <utility>

// Where RendererGL draws: the framebuffer it renders into, its size, and the
// color layout. GameWindow implements this for the interactive app; other
// hosts (such as render_bench) can supply their own context.
class RenderSurface {
public:
  virtual ~RenderSurface() = default;

  virtual std::pair<int, int> frameSize() const = 0;
  virtual void updateFrameSize() = 0;
  virtual void bindFramebuffer() = 0;
  virtual bool isGLContextCurrent() const = 0;
  virtual bool usesCudaGLInterop() const = 0;
  virtual GLuint sceneColorTexture() const = 0;
  virtual std::array<GLuint, 3> colorBits() const = 0;
  virtual std::array<GLuint, 3> colorShifts() const = 0;
};
