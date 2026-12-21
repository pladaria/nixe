#version 450
// Use the same 2D engine coordinates as the color blit, including fractional
// origins and strides that cannot be expressed as integer blit endpoints.
layout(set=0,binding=0) uniform sampler2D source_image;
layout(location=0) in vec2 texcoord;
void main() { gl_FragDepth = textureLod(source_image, texcoord, 0.0).r; }
