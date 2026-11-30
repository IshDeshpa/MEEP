#version 330 core

layout(location = 0) in vec3 aCubePosition;
layout(location = 1) in ivec3 aInstancePosition;
layout(location = 2) in uvec4 aInstanceColor;
layout(location = 3) in uint aInstanceFacemask;

uniform mat4 uVP;

precision mediump float;

flat out uvec4 vColor; // interpolates based on pixel being processed
flat out uint vFacemask; // does not interpolate

void main () {
  vec3 worldPosition = aCubePosition + aInstancePosition;
  
  gl_Position = uVP * vec4(worldPosition, 1.0);
  
  vColor = aInstanceColor;
  vFacemask = aInstanceFacemask;
}
