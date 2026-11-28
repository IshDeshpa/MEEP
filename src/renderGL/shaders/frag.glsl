#version 330 core

in vec4 vColor;
flat in uint vFaceMask;

out vec4 fragColor;

void main()
{
    fragColor = vColor;
}
