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

#ifdef MEEP_FEATURE_FACEMASK
    uint faceIndex;
    if      (vNormal.x >  0.5) faceIndex = 0u; // X_PLUS
    else if (vNormal.x < -0.5) faceIndex = 1u; // X_MINUS
    else if (vNormal.y >  0.5) faceIndex = 2u; // Y_PLUS
    else if (vNormal.y < -0.5) faceIndex = 3u; // Y_MINUS
    else if (vNormal.z >  0.5) faceIndex = 4u; // Z_PLUS
    else                       faceIndex = 5u; // Z_MINUS

    if ((vFacemask & (1u << faceIndex)) == 0u)
        discard;
#endif

    float diffuse = max(dot(vNormal, normalize(vLightDir)), 0.0);
    float brightness = uLightAmbient + uLightIntensity * diffuse;
    vec4 fragColorRaw = vec4(vColor)/255.0;
    fragColor = vec4(fragColorRaw.rgb * brightness, fragColorRaw.a);
}
