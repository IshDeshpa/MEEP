#include "renderGL/camera.hpp"

const glm::dvec3 CameraGL::UP(0.0, 1.0, 0.0);

CameraGL &CameraGL::instance(){
  static CameraGL camera;
  return camera;
}
