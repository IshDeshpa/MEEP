#version 330 core

// One quad covering the floor, generated from gl_VertexID (6 vertices).
uniform mat4 uVP;
uniform vec2 uFloorMin; // world x, z
uniform vec2 uFloorMax; // world x, z
uniform float uFloorY;

out vec3 vWorldPos;

// Corner order and winding match the cube mesh Y_PLUS face (clockwise front).
const int CORNER[6] = int[6](0, 1, 2, 0, 2, 3);

void main() {
  int corner = CORNER[gl_VertexID];
  float x = (corner == 1 || corner == 2) ? uFloorMax.x : uFloorMin.x;
  float z = (corner >= 2) ? uFloorMax.y : uFloorMin.y;

  vWorldPos = vec3(x, uFloorY, z);
  gl_Position = uVP * vec4(vWorldPos, 1.0);
}
