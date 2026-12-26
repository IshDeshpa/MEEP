#include "renderGL/renderGL.hpp"
#include "extra/device_resources.hpp"
#include "renderGL/cube.hpp"
#include "renderGL/window.hpp"
#include "renderGL/camera.hpp"
#include "tick/tick.hpp"

#include <cuda_gl_interop.h>
#include <cmath>
#include <cstddef>
#include <fstream>
#include <glm/ext/matrix_float4x4.hpp>
#include <glm/gtc/type_ptr.hpp>
#include <iterator>
#include <limits>
#include <stdexcept>
#include <utility>

// Validate runtime counts before narrowing to OpenGL's signed count type.
static GLsizei checkedGLsizei(std::size_t count) {
  if (count > static_cast<std::size_t>(
                  std::numeric_limits<GLsizei>::max())) {
    throw std::length_error(
        "OpenGL count exceeds GLsizei capacity");
  }

  return static_cast<GLsizei>(count);
}

static GLsizeiptr checkedGLBufferBytes(
    std::size_t count,
    std::size_t element_size) {
  const std::size_t max_bytes =
      static_cast<std::size_t>(
          std::numeric_limits<GLsizeiptr>::max());

  if (element_size != 0 && count > max_bytes / element_size) {
    throw std::length_error(
        "OpenGL buffer exceeds GLsizeiptr capacity");
  }

  return static_cast<GLsizeiptr>(count * element_size);
}

static_assert(
    sizeof(CellInstance) <=
    static_cast<std::size_t>(
        std::numeric_limits<GLsizei>::max()));

static constexpr GLsizei INSTANCE_STRIDE =
    static_cast<GLsizei>(sizeof(CellInstance));

static constexpr GLsizei VERTEX_STRIDE =
    static_cast<GLsizei>(6 * sizeof(float));

static std::string loadShaderSource(const char *path) {
  std::ifstream file(path, std::ios::binary);

  if (!file)
    throw std::runtime_error(
        std::string("Unable to open shader: ") + path);

  std::string source(
      (std::istreambuf_iterator<char>(file)),
      std::istreambuf_iterator<char>());

  if (file.bad())
    throw std::runtime_error(
        std::string("Unable to read shader: ") + path);

  return source;
}

void renderTick(
    std::stop_token stop_token,
    GameWindow &window,
    RendererGL &renderer,
    WorldState &world,
    std::mutex &world_mutex,
    TickSource &render_tick,
    const std::function<void()> &move_camera) {
  if (!window.isGLContextCurrent())
    throw std::runtime_error(
        "renderTick requires a current OpenGL context");

  while (!stop_token.stop_requested()) {
    const auto start = Clock::now();

    window.updateFrameSize();
    window.bindFramebuffer();

    glClearColor(
        25 / 255.0F,
        25 / 255.0F,
        25 / 255.0F,
        1.0F);

    glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT);

    renderer.render(world, world_mutex, move_camera);
    window.present(renderer, render_tick.averageTPS(120));
    render_tick.incAndWait(start);
  }
}

bool RendererGL::isGLContextCurrent() const {
  return RendererGL::surface().isGLContextCurrent();
}

void RendererGL::render(
    WorldState &ws,
    std::mutex &world_mutex,
    const std::function<void()> &move_camera) {
  DeviceBufferPtr<CellInstance> visible_instances;

  // Snapshot once so cell visibility and the floor agree.
  const unsigned render_distance =
      RENDER_DISTANCE.load(std::memory_order_relaxed);

  const glm::dvec3 player_pos = CameraGL::instance().getPos();

  {
    std::lock_guard lock(world_mutex);
    visible_instances =
        buildVisibleCells(ws, player_pos, render_distance);

    // Finish world reads before allowing updates or buffer swaps.
    CUDA_CHECK(cudaStreamSynchronize(render_stream));
  }

  if (move_camera)
    move_camera();

  glm::mat4 view = glm::mat4(CameraGL::instance().getV());

  if (visible_instances) {
    auto transparent =
        splitTransparentCells(std::move(visible_instances));

    sortTransparentCells(std::move(transparent), view);
  } else {
    opaque_instances->setSize(0);
    transparent_instances_sorted->setSize(0);
  }

  const GLsizei index_count =
      checkedGLsizei(Cube::indices.size());

  const GLsizei opaque_count =
      checkedGLsizei(opaque_instances->size());

  const GLsizei transparent_count =
      checkedGLsizei(transparent_instances_sorted->size());

  glUseProgram(main_program);

  const auto [width, height] =
      RendererGL::surface().frameSize();

  const auto &camera = CameraGL::instance();

  const float aspect =
      static_cast<float>(width) /
      static_cast<float>(height);

  glm::mat4 vp =
      glm::mat4(makeCameraGLProjection(
          camera.A, camera.B, camera.S, aspect)) * view;

  GLint vp_location =
      glGetUniformLocation(main_program, "uVP");

  glUniformMatrix4fv(
      vp_location, 1, GL_FALSE, glm::value_ptr(vp));

  glm::vec3 light_loc = ls.loc;

  GLint light_loc_location =
      glGetUniformLocation(main_program, "uLightLoc");

  GLint light_ambient_location =
      glGetUniformLocation(main_program, "uLightAmbient");

  GLint light_intensity_location =
      glGetUniformLocation(main_program, "uLightIntensity");

  glUniform3fv(
      light_loc_location, 1, glm::value_ptr(light_loc));

  glUniform1f(light_ambient_location, ls.ambient);
  glUniform1f(light_intensity_location, ls.intensity);

  glBindVertexArray(cube.vao);

  auto bind_instances = [](GLuint buffer) {
    glBindBuffer(GL_ARRAY_BUFFER, buffer);

    glVertexAttribIPointer(
        2, 3, GL_INT, INSTANCE_STRIDE,
        reinterpret_cast<void *>(offsetof(CellInstance, coord)));

    glVertexAttribIPointer(
        3, 4, GL_UNSIGNED_BYTE, INSTANCE_STRIDE,
        reinterpret_cast<void *>(offsetof(CellInstance, color)));

    glVertexAttribIPointer(
        4, 1, GL_UNSIGNED_BYTE, INSTANCE_STRIDE,
        reinterpret_cast<void *>(offsetof(CellInstance, facemask)));
  };

  glEnable(GL_DEPTH_TEST);
  glEnable(GL_CULL_FACE);
  glDepthMask(GL_TRUE);
  glDisable(GL_BLEND);

  bind_instances(opaque_instances->buffer());

  glDrawElementsInstanced(
      GL_TRIANGLES,
      index_count,
      GL_UNSIGNED_INT,
      nullptr,
      opaque_count);

  // Opaque, so it goes before the transparent pass.
  drawFloor(vp, player_pos, render_distance);

  glUseProgram(main_program);
  glBindVertexArray(cube.vao);

  glDisable(GL_CULL_FACE);
  glEnable(GL_BLEND);
  glBlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA);
  glDepthMask(GL_FALSE);

  bind_instances(transparent_instances_sorted->buffer());

  glDrawElementsInstanced(
      GL_TRIANGLES,
      index_count,
      GL_UNSIGNED_INT,
      nullptr,
      transparent_count);

  glDepthMask(GL_TRUE);
  glDisable(GL_BLEND);
  glBindVertexArray(0);
  glUseProgram(0);
}

void RendererGL::drawFloor(
    const glm::mat4 &vp,
    glm::dvec3 player_pos,
    unsigned render_distance) {
  // Same extent as the old per-cell floor: cells at y = -1 for every x/z
  // within render_distance of the player. Their top faces lie at y = -0.5.
  const double radius = static_cast<double>(render_distance);
  const double center_x = std::floor(player_pos.x);
  const double center_z = std::floor(player_pos.z);

  const glm::vec2 floor_min(
      static_cast<float>(center_x - radius - 0.5),
      static_cast<float>(center_z - radius - 0.5));

  const glm::vec2 floor_max(
      static_cast<float>(center_x + radius + 0.5),
      static_cast<float>(center_z + radius + 0.5));

  const glm::vec4 floor_color =
      glm::vec4(
          PADDING_FLOOR_COLOR.r,
          PADDING_FLOOR_COLOR.g,
          PADDING_FLOOR_COLOR.b,
          PADDING_FLOOR_COLOR.a) / 255.0F;

  glUseProgram(floor_program);

  glUniformMatrix4fv(
      glGetUniformLocation(floor_program, "uVP"),
      1, GL_FALSE, glm::value_ptr(vp));

  glUniform2fv(
      glGetUniformLocation(floor_program, "uFloorMin"),
      1, glm::value_ptr(floor_min));

  glUniform2fv(
      glGetUniformLocation(floor_program, "uFloorMax"),
      1, glm::value_ptr(floor_max));

  glUniform1f(
      glGetUniformLocation(floor_program, "uFloorY"), -0.5F);

  glUniform4fv(
      glGetUniformLocation(floor_program, "uFloorColor"),
      1, glm::value_ptr(floor_color));

#ifdef MEEP_FEATURE_LIGHTING
  const glm::vec3 light_loc = ls.loc;

  glUniform3fv(
      glGetUniformLocation(floor_program, "uLightLoc"),
      1, glm::value_ptr(light_loc));

  glUniform1f(
      glGetUniformLocation(floor_program, "uLightAmbient"),
      ls.ambient);

  glUniform1f(
      glGetUniformLocation(floor_program, "uLightIntensity"),
      ls.intensity);
#endif

  glEnable(GL_DEPTH_TEST);
  glEnable(GL_CULL_FACE);
  glDepthMask(GL_TRUE);
  glDisable(GL_BLEND);

  glBindVertexArray(floor_vao);
  glDrawArrays(GL_TRIANGLES, 0, 6);
}

void RendererGL::packFrame(int width, int height) {
  glBindFramebuffer(GL_FRAMEBUFFER, copy_framebuffer);
  glBindTexture(GL_TEXTURE_2D, copy_texture);

  GLint current_width = 0;
  GLint current_height = 0;

  glGetTexLevelParameteriv(
      GL_TEXTURE_2D, 0, GL_TEXTURE_WIDTH, &current_width);

  glGetTexLevelParameteriv(
      GL_TEXTURE_2D, 0, GL_TEXTURE_HEIGHT, &current_height);

  if (current_width != width || current_height != height) {
    glTexImage2D(
        GL_TEXTURE_2D, 0, GL_R32UI,
        width, height, 0,
        GL_RED_INTEGER, GL_UNSIGNED_INT, nullptr);
  }

  glViewport(0, 0, width, height);
  glDisable(GL_DEPTH_TEST);
  glDisable(GL_BLEND);
  glDisable(GL_CULL_FACE);

  glUseProgram(copy_program);
  glActiveTexture(GL_TEXTURE0);
  glBindTexture(
      GL_TEXTURE_2D,
      RendererGL::surface().sceneColorTexture());

  glUniform1i(
      glGetUniformLocation(copy_program, "uScene"), 0);

  glBindVertexArray(copy_vao);
  glDrawArrays(GL_TRIANGLES, 0, 3);

  glBindVertexArray(0);
  glBindTexture(GL_TEXTURE_2D, 0);
  glUseProgram(0);

  glEnable(GL_DEPTH_TEST);
  glEnable(GL_CULL_FACE);
}

RendererGL &RendererGL::instance() {
  auto &renderer = threadInstance();

  if (!renderer)
    renderer.reset(new RendererGL());

  return *renderer;
}

std::unique_ptr<RendererGL> &RendererGL::threadInstance() {
  static thread_local std::unique_ptr<RendererGL> renderer;
  return renderer;
}

void RendererGL::shutdown() {
  threadInstance().reset();
}

namespace {
thread_local RenderSurface *surface_override = nullptr;
}

void RendererGL::setSurface(RenderSurface &surface) {
  surface_override = &surface;
}

RenderSurface &RendererGL::surface() {
  return surface_override ? *surface_override : GameWindow::instance();
}

GLuint RendererGL::compileShader(
    GLenum type,
    const std::string &source) {
  const auto version_end = source.find('\n');

  if (version_end == std::string::npos)
    throw std::runtime_error(
        "Shader source is missing a #version line");

  std::string constants;

  if (type == GL_FRAGMENT_SHADER) {
    const auto bits = RendererGL::surface().colorBits();
    const auto shifts = RendererGL::surface().colorShifts();

    auto declaration = [](
        const char *name,
        const std::array<GLuint, 3> &values) {
      return std::string("const uvec3 ") + name +
          " = uvec3(" +
          std::to_string(values[0]) + "u, " +
          std::to_string(values[1]) + "u, " +
          std::to_string(values[2]) + "u);\n";
    };

    constants =
        declaration("uColorBits", bits) +
        declaration("uColorShifts", shifts);
  }

  const std::string shader_source =
      source.substr(0, version_end + 1) +
      MEEP_SHADER_DEFINES "\n" +
      constants +
      "#line 2\n" +
      source.substr(version_end + 1);

  GLuint shader = glCreateShader(type);

  if (!shader)
    throw std::runtime_error("Unable to create shader");

  const char *text = shader_source.c_str();

  glShaderSource(shader, 1, &text, nullptr);
  glCompileShader(shader);

  GLint success = GL_FALSE;
  glGetShaderiv(shader, GL_COMPILE_STATUS, &success);

  if (!success) {
    GLint length = 0;
    glGetShaderiv(shader, GL_INFO_LOG_LENGTH, &length);

    std::vector<char> log(length > 0 ? length : 1, '\0');

    glGetShaderInfoLog(
        shader, checkedGLsizei(log.size()), nullptr, log.data());

    glDeleteShader(shader);

    throw std::runtime_error(
        std::string("Shader compilation failed: ") + log.data());
  }

  return shader;
}

GLuint RendererGL::createProgram(
    const std::string &vertex_source,
    const std::string &fragment_source) {
  GLuint vertex = compileShader(GL_VERTEX_SHADER, vertex_source);
  GLuint fragment = 0;

  try {
    fragment = compileShader(GL_FRAGMENT_SHADER, fragment_source);
  } catch (...) {
    glDeleteShader(vertex);
    throw;
  }

  GLuint program = glCreateProgram();

  if (!program) {
    glDeleteShader(vertex);
    glDeleteShader(fragment);
    throw std::runtime_error("Unable to create shader program");
  }

  glAttachShader(program, vertex);
  glAttachShader(program, fragment);
  glLinkProgram(program);

  glDeleteShader(vertex);
  glDeleteShader(fragment);

  GLint success = GL_FALSE;
  glGetProgramiv(program, GL_LINK_STATUS, &success);

  if (!success) {
    GLint length = 0;
    glGetProgramiv(program, GL_INFO_LOG_LENGTH, &length);

    std::vector<char> log(length > 0 ? length : 1, '\0');

    glGetProgramInfoLog(
        program, checkedGLsizei(log.size()), nullptr, log.data());

    glDeleteProgram(program);

    throw std::runtime_error(
        std::string("Shader linking failed: ") + log.data());
  }

  return program;
}

RendererGL::RendererGL()
    : cube(Cube::vertices, Cube::indices) {
  CUDA_CHECK(cudaStreamCreate(&render_stream));

  try {
    opaque_instances =
        std::make_unique<DeviceVector<CellInstance>>(
            64,
            render_stream,
            RendererGL::surface().usesCudaGLInterop());

    transparent_instances_sorted =
        std::make_unique<DeviceVector<CellInstance>>(
            64,
            render_stream,
            RendererGL::surface().usesCudaGLInterop());

    const auto vertex_source = loadShaderSource(
        MEEP_SRC_DIR "/renderGL/shaders/vert.glsl");

    const auto fragment_source = loadShaderSource(
        MEEP_SRC_DIR "/renderGL/shaders/frag.glsl");

    const auto vertex_source_2 = loadShaderSource(
        MEEP_SRC_DIR "/renderGL/shaders/vert2.glsl");

    const auto fragment_source_2 = loadShaderSource(
        MEEP_SRC_DIR "/renderGL/shaders/frag2.glsl");

    main_program =
        createProgram(vertex_source, fragment_source);

    copy_program =
        createProgram(vertex_source_2, fragment_source_2);

    floor_program = createProgram(
        loadShaderSource(
            MEEP_SRC_DIR "/renderGL/shaders/floor_vert.glsl"),
        loadShaderSource(
            MEEP_SRC_DIR "/renderGL/shaders/floor_frag.glsl"));

    // The floor quad is generated from gl_VertexID; core GL still needs a VAO.
    glGenVertexArrays(1, &floor_vao);

    glGenVertexArrays(1, &copy_vao);
    glGenFramebuffers(1, &copy_framebuffer);
    glBindFramebuffer(GL_FRAMEBUFFER, copy_framebuffer);

    glGenTextures(1, &copy_texture);
    glBindTexture(GL_TEXTURE_2D, copy_texture);

    glTexImage2D(
        GL_TEXTURE_2D, 0, GL_R32UI,
        SCREEN_WIDTH, SCREEN_HEIGHT, 0,
        GL_RED_INTEGER, GL_UNSIGNED_INT, nullptr);

    glTexParameteri(
        GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST);

    glTexParameteri(
        GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_NEAREST);

    glFramebufferTexture2D(
        GL_FRAMEBUFFER,
        GL_COLOR_ATTACHMENT0,
        GL_TEXTURE_2D,
        copy_texture,
        0);

    if (glCheckFramebufferStatus(GL_FRAMEBUFFER) !=
        GL_FRAMEBUFFER_COMPLETE) {
      throw std::runtime_error(
          "Copy framebuffer is incomplete");
    }

    RendererGL::surface().bindFramebuffer();
  } catch (...) {
    if (floor_vao)
      glDeleteVertexArrays(1, &floor_vao);

    if (floor_program)
      glDeleteProgram(floor_program);

    if (copy_vao)
      glDeleteVertexArrays(1, &copy_vao);

    if (copy_texture)
      glDeleteTextures(1, &copy_texture);

    if (copy_framebuffer)
      glDeleteFramebuffers(1, &copy_framebuffer);

    if (copy_program)
      glDeleteProgram(copy_program);

    if (main_program)
      glDeleteProgram(main_program);

    opaque_instances.reset();
    transparent_instances_sorted.reset();

    cudaStreamDestroy(render_stream);
    throw;
  }

  glBindVertexArray(cube.vao);
  glBindBuffer(GL_ARRAY_BUFFER, cube.vbo);

  // Vertex positions in the shared cube mesh.
  glVertexAttribPointer(
      0, 3, GL_FLOAT, GL_FALSE, VERTEX_STRIDE, nullptr);

  glEnableVertexAttribArray(0);
  glVertexAttribDivisor(0, 0);

  // Face normals in the shared cube mesh.
  glVertexAttribPointer(
      1, 3, GL_FLOAT, GL_FALSE, VERTEX_STRIDE,
      reinterpret_cast<void *>(3 * sizeof(float)));

  glEnableVertexAttribArray(1);
  glVertexAttribDivisor(1, 0);

  glBindBuffer(GL_ARRAY_BUFFER, opaque_instances->buffer());

  glVertexAttribIPointer(
      2, 3, GL_INT, INSTANCE_STRIDE,
      reinterpret_cast<void *>(offsetof(CellInstance, coord)));

  glEnableVertexAttribArray(2);
  glVertexAttribDivisor(2, 1);

  glVertexAttribIPointer(
      3, 4, GL_UNSIGNED_BYTE, INSTANCE_STRIDE,
      reinterpret_cast<void *>(offsetof(CellInstance, color)));

  glEnableVertexAttribArray(3);
  glVertexAttribDivisor(3, 1);

  glVertexAttribIPointer(
      4, 1, GL_UNSIGNED_BYTE, INSTANCE_STRIDE,
      reinterpret_cast<void *>(offsetof(CellInstance, facemask)));

  glEnableVertexAttribArray(4);
  glVertexAttribDivisor(4, 1);

  glBindVertexArray(0);
  glBindBuffer(GL_ARRAY_BUFFER, 0);
}

RendererGL::~RendererGL() {
  if (floor_vao)
    glDeleteVertexArrays(1, &floor_vao);

  if (floor_program)
    glDeleteProgram(floor_program);

  if (copy_vao)
    glDeleteVertexArrays(1, &copy_vao);

  if (copy_texture)
    glDeleteTextures(1, &copy_texture);

  if (copy_framebuffer)
    glDeleteFramebuffers(1, &copy_framebuffer);

  if (main_program)
    glDeleteProgram(main_program);

  if (copy_program)
    glDeleteProgram(copy_program);

  opaque_instances.reset();
  transparent_instances_sorted.reset();

  if (render_stream)
    cudaStreamDestroy(render_stream);
}

RenderMeshGL::~RenderMeshGL() {
  if (ebo)
    glDeleteBuffers(1, &ebo);

  if (vbo)
    glDeleteBuffers(1, &vbo);

  if (vao)
    glDeleteVertexArrays(1, &vao);
}

RenderMeshGL::RenderMeshGL(
    std::vector<float> verts,
    std::vector<unsigned> indices) {
  if (!RendererGL::surface().isGLContextCurrent()) {
    throw std::runtime_error(
        "Trying to construct a RenderEntityGL "
        "while not on the render thread!");
  }

  const GLsizeiptr vertex_bytes =
      checkedGLBufferBytes(verts.size(), sizeof(float));

  const GLsizeiptr index_bytes =
      checkedGLBufferBytes(indices.size(), sizeof(unsigned));

  glGenVertexArrays(1, &vao);
  glGenBuffers(1, &vbo);
  glGenBuffers(1, &ebo);

  glBindVertexArray(vao);

  glBindBuffer(GL_ARRAY_BUFFER, vbo);
  glBufferData(
      GL_ARRAY_BUFFER,
      vertex_bytes,
      verts.data(),
      GL_STATIC_DRAW);

  glBindBuffer(GL_ELEMENT_ARRAY_BUFFER, ebo);
  glBufferData(
      GL_ELEMENT_ARRAY_BUFFER,
      index_bytes,
      indices.data(),
      GL_STATIC_DRAW);

  glBindVertexArray(0);
}