#version 450

layout(binding = 0) uniform UniformBufferObject {
    mat4 view;
    mat4 proj;
} ubo;

layout(location = 0) in vec3 inPos;
layout(location = 1) in vec3 inNormal;
layout(location = 2) in vec2 inUV;
layout(location = 3) in vec3 inOffset;
layout(location = 4) in vec3 inColor;

layout(location = 0) out vec3 fragNormal;
layout(location = 1) out vec3 fragColor;
layout(location = 2) out vec3 fragWorldPos;

void main() {
    vec3 worldPos = inPos + inOffset;

    fragNormal = normalize(inNormal);
    fragColor = inColor;
    fragWorldPos = worldPos;

    gl_Position = ubo.proj * ubo.view * vec4(worldPos, 1.0);
}