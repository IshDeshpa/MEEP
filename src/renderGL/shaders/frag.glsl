#version 330 core

flat in uvec4 vColor;
flat in uint vFaceMask;

out vec4 fragColor;

void main()
{
    if (vColor.a == 0u)
        discard;

    fragColor = vec4(vColor)/255.0;
}
