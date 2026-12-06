#version 330 core

in vec3 vWorldPos;

uniform vec4 uFloorColor;
#ifdef MEEP_FEATURE_LIGHTING
uniform vec3 uLightLoc;
uniform float uLightAmbient;
uniform float uLightIntensity;
#endif

out vec4 fragColor;

void main() {
  vec4 color = uFloorColor;
#ifdef MEEP_FEATURE_LIGHTING
  // Flat per-cell shading, as when the floor was one cube per cell: light
  // from the center of this cell's top face.
  vec2 cell = floor(vWorldPos.xz + 0.5);
  vec3 face_center = vec3(cell.x, vWorldPos.y, cell.y);
  float diffuse = max(normalize(uLightLoc - face_center).y, 0.0);
  color.rgb *= uLightAmbient + uLightIntensity * diffuse;
#endif
  color.a = 1.0;
  fragColor = color;
}
