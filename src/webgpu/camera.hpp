#pragma once

#include "config.hpp"

#include <glm/glm.hpp>
#include <glm/gtc/matrix_transform.hpp>
#include <glm/gtx/rotate_vector.hpp>

#include <algorithm>
#include <cmath>

class Camera {
public:
  void setPose(const glm::dvec3& new_position, const glm::dvec3& new_direction) {
    position = new_position;
    direction = glm::normalize(new_direction);
  }

  const glm::dvec3& getPosition() const { return position; }
  const glm::dvec3& getDirection() const { return direction; }

  // Moves by a distance along the ground (forward, left) and up.
  void move(double forward, double left, double up) {
    // Never straight up or down: turn() limits the pitch.
    const glm::dvec3 ahead = glm::normalize(glm::dvec3(direction.x, 0.0, direction.z));
    position += ahead * forward - glm::cross(ahead, UP) * left + UP * up;
  }

  // Turns by radians.
  void turn(double right, double down) {
    const double pitch = std::asin(std::clamp(glm::dot(direction, UP), -1.0, 1.0));
    const double new_pitch = std::clamp(pitch - down, -MAX_PITCH, MAX_PITCH);
    direction = glm::rotate(direction, -right, UP);
    direction = glm::normalize(
        glm::rotate(direction, new_pitch - pitch, glm::normalize(glm::cross(direction, UP))));
  }

  // For WebGPU's depth range, 0 to 1.
  glm::dmat4 viewProjection(double aspect) const {
    return glm::perspectiveRH_ZO(glm::radians(double{CAMERA_FOV_DEG}), aspect, double{CAMERA_Z_NEAR},
                                 double{CAMERA_Z_FAR}) *
           glm::lookAtRH(position, position + direction, UP);
  }

private:
  static constexpr glm::dvec3 UP{0.0, 1.0, 0.0};
  static constexpr double MAX_PITCH = 1.429; // About 82 degrees.

  glm::dvec3 position{0.0}, direction{0.0, 0.0, 1.0};
};
