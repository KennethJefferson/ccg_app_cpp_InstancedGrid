#version 450

layout(location = 0) in vec3 fragNormal;
layout(location = 1) in vec3 fragColor;
layout(location = 2) in vec3 fragWorldPos;

layout(location = 0) out vec4 outColor;

void main() {
    vec3 normal = normalize(fragNormal);
    vec3 lightDir = normalize(vec3(0.4, 0.8, 0.3));

    float diffuse = max(dot(normal, lightDir), 0.0);
    float ambient = 0.25;

    vec3 color = fragColor * (ambient + diffuse * 0.75);
    outColor = vec4(color, 1.0);
}