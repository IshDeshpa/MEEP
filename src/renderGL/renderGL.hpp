#pragma once

#include "extra/device_resources.hpp"
#include "state/state.hpp"
#include "state/visual.hpp"
#include <memory>
#include <mutex>
#include <stop_token>
#include <string>
#include <vector>

class GameWindow;
class RendererGL;
class TickSource;

struct RenderMeshGL{
  RenderMeshGL(std::vector<float> verts, std::vector<unsigned> indices);
  ~RenderMeshGL();
  GLuint vao = 0;
  GLuint vbo = 0;
  GLuint ebo = 0;
};

// Call on the thread that owns the current OpenGL context.
void renderTick(std::stop_token stop_token, GameWindow &window,
                RendererGL &renderer, WorldState &world,
                std::mutex &world_mutex, TickSource &render_tick);

struct CellInstance {
  // integer coords
  Coord coord;
  // color
  Color color;
  // which faces to display for this instance in particular
  // bitmask; ordered by Direction enum starting with LSB
  uint8_t facemask;

  // any other data that may need to be associated with a SPECIFIC instance of a cell for rendering
};

class RendererGL{
public:
  void render(WorldState &w);
  bool isGLContextCurrent() const;
  bool buildVisibleCells(WorldState &ws);
  static RendererGL &instance();
  static void shutdown();
  // Call with a current OpenGL context. The caller owns the returned object.
  static GLuint compileShader(GLenum type, const std::string &source);
  static GLuint createProgram(const std::string &vertexSource,
                              const std::string &fragmentSource);

  RendererGL(const RendererGL &) = delete;
  RendererGL &operator=(const RendererGL &) = delete;
  ~RendererGL();

  cudaStream_t render_stream = nullptr;
  RenderMeshGL cube;

private:
  RendererGL();
  static std::unique_ptr<RendererGL> &threadInstance();

  GLuint program = 0;
  std::unique_ptr<DeviceVector<CellInstance>> instances;
};

