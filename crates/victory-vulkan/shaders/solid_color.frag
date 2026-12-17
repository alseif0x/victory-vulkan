#version 460

layout(push_constant) uniform PushData {
    vec4 color;
} pc;

layout(location = 0) out vec4 out_frag;

void main() {
    out_frag = pc.color;
}
