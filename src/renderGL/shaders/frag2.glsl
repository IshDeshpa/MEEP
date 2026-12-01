#version 330 core

in vec2 vUV;

uniform sampler2D uScene;

layout(location = 0) out uint packedColor;

uint packChannel(float value, uint bits, uint shift) {
    if (bits == 0u) return 0u;
    uint maxValue = bits == 32u ? 0xffffffffu : (1u << bits) - 1u;
    if (value >= 1.0) return maxValue << shift;
    uint channel = uint(round(clamp(value, 0.0, 1.0) * float(maxValue)));
    return channel << shift;
}

void main() {
    vec3 color = texture(uScene, vUV).rgb;
    packedColor = packChannel(color.r, uColorBits.r, uColorShifts.r) |
                  packChannel(color.g, uColorBits.g, uColorShifts.g) |
                  packChannel(color.b, uColorBits.b, uColorShifts.b);
}
