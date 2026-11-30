#version 330 core

flat in uvec4 vColor;
flat in uint vFacemask;
flat in vec3 vNormal;
flat in vec3 vLightDir;

uniform float uLightAmbient;
uniform float uLightIntensity;

out vec4 fragColor;

void main()
{
    if (vColor.a == 0u)
        discard;

    float diffuse = max(dot(vNormal, normalize(vLightDir)), 0.0);
    float brightness = uLightAmbient + uLightIntensity * diffuse;
    vec4 fragColorRaw = vec4(vColor)/255.0;
    fragColor = vec4(fragColorRaw.rgb * brightness, fragColorRaw.a);
}
