#version 330 core

flat in uvec4 vColor;
flat in uint vFacemask;
flat in vec3 vNormal;
#ifdef MEEP_FEATURE_LIGHTING
flat in vec3 vLightDir;
uniform float uLightAmbient;
uniform float uLightIntensity;
#endif

out vec4 fragColor;

void main()
{
#ifdef MEEP_FEATURE_TRANSPARENCY
    if (vColor.a == 0u)
        discard;
#endif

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

    vec4 fragColorRaw = vec4(vColor)/255.0;
#ifdef MEEP_FEATURE_LIGHTING
    float diffuse = max(dot(vNormal, normalize(vLightDir)), 0.0);
    float brightness = uLightAmbient + uLightIntensity * diffuse;
    fragColorRaw.rgb *= brightness;
#endif
#ifndef MEEP_FEATURE_TRANSPARENCY
    fragColorRaw.a = 1.0;
#endif
    fragColor = fragColorRaw;
}
