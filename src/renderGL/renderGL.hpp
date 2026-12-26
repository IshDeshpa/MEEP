#pragma once

#include "config.hpp"
#include "extra/device_resources.hpp"
#include "renderGL/render_surface.hpp"
#include "renderGL/sort.hpp"
#include "state/state.hpp"
#include "state/visual.hpp"
#include <functional>
#include <glm/ext/matrix_float4x4.hpp>
#include <glm/ext/vector_float3.hpp>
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
                std::mutex &world_mutex, TickSource &render_tick,
                const std::function<void()> &move_camera);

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

template<typename T>
using DeviceBufferPtr = std::unique_ptr<DeviceBuffer<T>>;

template<typename T>
DeviceBufferPtr<T> makeDeviceBuffer(std::size_t count){
  return std::make_unique<DeviceBuffer<T>>(count);
}

template<typename T>
using DeviceVectorPtr = std::unique_ptr<DeviceVector<T>>;

template<typename T>
DeviceVectorPtr<T> makeDeviceVector(std::size_t cap, cudaStream_t stream){
  return std::make_unique<DeviceVector<T>>(cap, stream);
}

struct LightSource {
  float ambient;
  float intensity;
  glm::vec3 loc;
};

class RendererGL{
public:
  // move_camera, if given, runs as late as possible before the view is fixed, so
  // each frame shows the newest input.
  void render(WorldState &w, std::mutex &world_mutex,
              const std::function<void()> &move_camera = {});
  void packFrame(int width, int height);
  bool isGLContextCurrent() const;
  // Cells within render_distance of player_pos (x/z); floor not included.
  DeviceBufferPtr<CellInstance> buildVisibleCells(WorldState &ws,
                                                  glm::dvec3 player_pos,
                                                  unsigned render_distance);
  static RendererGL &instance();
  static void shutdown();
  // Surface used by this thread's renderer. Defaults to GameWindow; call
  // setSurface before the first instance() to render somewhere else.
  static void setSurface(RenderSurface &surface);
  static RenderSurface &surface();
  // Call with a current OpenGL context. The caller owns the returned object.
  static GLuint compileShader(GLenum type, const std::string &source);
  static GLuint createProgram(const std::string &vertex_source,
                              const std::string &fragment_source);

  RendererGL(const RendererGL &) = delete;
  RendererGL &operator=(const RendererGL &) = delete;
  ~RendererGL();

  cudaStream_t render_stream = nullptr;
  RenderMeshGL cube;

private:
  RendererGL();
  static std::unique_ptr<RendererGL> &threadInstance();
  DeviceBufferPtr<CellInstance> splitTransparentCells(DeviceBufferPtr<CellInstance> visible_instances);
  void sortTransparentCells(DeviceBufferPtr<CellInstance> transparent_instances, glm::mat4 view);
  // One quad for the floor below the world, covering render_distance.
  void drawFloor(const glm::mat4 &vp, glm::dvec3 player_pos,
                 unsigned render_distance);

  GLuint main_program = 0;
  GLuint copy_program = 0;
  GLuint copy_framebuffer = 0;
  GLuint copy_texture = 0;
  GLuint copy_vao = 0;
  GLuint floor_program = 0;
  GLuint floor_vao = 0;

  DeviceVectorPtr<CellInstance> opaque_instances;
  DeviceVectorPtr<CellInstance> transparent_instances_sorted;
  meep::sort::Scratch sort_scratch;

  LightSource ls{
    LIGHT_SOURCE_AMBIENT,
    LIGHT_SOURCE_INTENSITY,
    LIGHT_SOURCE_POS
  };
};

