#pragma once

#include <glm/glm.hpp>
#include <glm/gtc/matrix_transform.hpp>
#include <glm/gtx/rotate_vector.hpp>

#include <algorithm>
#include <cmath>
#include <mutex>
#include <utility>

#include "config.hpp"

static constexpr glm::dmat4x4 makeCameraGLProjection(
    float a,
    float b,
    float s,
    float aspect
) {
  return {
      s / aspect, 0, 0, 0,
      0, s, 0, 0,
      0, 0, a, -1,
      0, 0, b, 0
  };
}

class CameraGL {
public:
  static CameraGL& instance();

  CameraGL(const CameraGL&) = delete;
  CameraGL& operator=(const CameraGL&) = delete;

  static const glm::dvec3 UP;

  void setPose(
      const glm::dvec3& new_pos,
      const glm::dvec3& new_look_dir
  ) {
    std::lock_guard lock(pose_mutex);

    pos = new_pos;
    look_dir = new_look_dir;
  }

  void moveForward(double distance) {
    std::lock_guard lock(pose_mutex);

    const glm::dvec3 horizontal(
        look_dir.x,
        0.0,
        look_dir.z
    );

    const double length =
        glm::length(horizontal);

    if (length > 1e-12)
      pos += horizontal * (distance / length);
  }

  void moveRight(double distance) {
    std::lock_guard lock(pose_mutex);

    const glm::dvec3 horizontal(
        look_dir.x,
        0.0,
        look_dir.z
    );

    const double length =
        glm::length(horizontal);

    if (length > 1e-12) {
      pos +=
          -glm::cross(horizontal / length, UP)
          * distance;
    }
  }

  void moveUp(double distance) {
    std::lock_guard lock(pose_mutex);

    const double length = glm::length(UP);

    if (length > 1e-12)
      pos += UP * distance;
  }

  void rotateLookDir(
      double dx,
      double dy,
      double mouse_sensitivity
  ) {
    std::lock_guard lock(pose_mutex);

    glm::dvec3 forward =
        glm::normalize(look_dir);

    forward = glm::rotate(
        forward,
        -dx * mouse_sensitivity,
        UP
    );

    const glm::dvec3 right =
        glm::normalize(
            glm::cross(forward, UP)
        );

    const double pitch = std::asin(
        std::clamp(
            glm::dot(forward, UP),
            -1.0,
            1.0
        )
    );

    const double pitch_limit =
        std::asin(0.99);

    const double next_pitch = std::clamp(
        pitch - dy * mouse_sensitivity,
        -pitch_limit,
        pitch_limit
    );

    forward = glm::normalize(
        glm::rotate(
            forward,
            next_pitch - pitch,
            right
        )
    );

    look_dir = forward;
  }

  std::pair<glm::dvec3, glm::dvec3> getPose() const {
    std::lock_guard lock(pose_mutex);
    return {pos, look_dir};
  }

  glm::dvec3 getPos() const {
    std::lock_guard lock(pose_mutex);
    return pos;
  }

  const float Z_NEAR = CAMERA_Z_NEAR;
  const float Z_FAR = CAMERA_Z_FAR;
  const float FOV_DEG = CAMERA_FOV_DEG;

  const float A =
      -(Z_FAR + Z_NEAR) / (Z_FAR - Z_NEAR);

  const float B =
      -(2.0F * Z_FAR * Z_NEAR) /
      (Z_FAR - Z_NEAR);

  const float S =
      1.0F /
      std::tan(glm::radians(FOV_DEG) / 2.0F);

  const float ASPECT =
      static_cast<float>(SCREEN_WIDTH) /
      static_cast<float>(SCREEN_HEIGHT);

  const glm::dmat4x4 P =
      makeCameraGLProjection(A, B, S, ASPECT);

  const glm::dmat4x4 getV() const {
#ifdef __CUDA_ARCH__
    return glm::lookAt(
        pos,
        pos + look_dir,
        glm::dvec3(0.0, 1.0, 0.0)
    );
#else
    std::lock_guard lock(pose_mutex);

    return glm::lookAt(
        pos,
        pos + look_dir,
        UP
    );
#endif
  }

  constexpr glm::dmat4x4 getP() const {
    return P;
  }

  const glm::dmat4x4 getVP() const {
    return getP() * getV();
  }

private:
  CameraGL() = default;

  mutable std::mutex pose_mutex;

  glm::dvec3 pos{0.0, 0.0, 0.0};
  glm::dvec3 look_dir{0.0, 0.0, 1.0};
};