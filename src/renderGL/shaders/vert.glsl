#version 330 core

layout(location = 0) in vec3 aCubePosition;
layout(location = 1) in vec3 aNormal;
layout(location = 2) in ivec3 aInstancePosition;
layout(location = 3) in uvec4 aInstanceColor;
layout(location = 4) in uint aInstanceFacemask;

#ifdef MEEP_FEATURE_LIGHTING
uniform vec3 uLightLoc;
#endif
uniform mat4 uVP;

precision mediump float;

flat out uvec4 vColor;
flat out uint vFacemask;
#ifdef MEEP_FEATURE_LIGHTING
flat out vec3 vLightDir;
#endif

flat out vec3 vNormal;

void main () {
  vec3 worldPosition = aCubePosition + aInstancePosition;
  
  gl_Position = uVP * vec4(worldPosition, 1.0);
  
  vColor = aInstanceColor;
  vFacemask = aInstanceFacemask;

  vNormal = aNormal;

#ifdef MEEP_FEATURE_LIGHTING
  vec3 faceCenter = vec3(aInstancePosition) + 0.5 * aNormal;
  vLightDir = uLightLoc - faceCenter;
#endif
}
