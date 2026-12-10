#version 300 es
// Parallax ("window") pass, run on the source frame before it is upscaled. A source-sized copy is written, stored top row first
// like the cleanup target. Keep this in step with ParallaxMath.displace (Java replica, unit tested).
//
// Near content (depth 1) is read further along the eye direction, so it appears to move against the eye; far content the other way;
// depth 0.5 is the screen plane and does not move. Two steps: the second reads depth where the first landed, so an edge does not
// pull the wrong layer across it. A slight zoom about the centre keeps every read inside the picture, and revealed gaps stretch
// from the nearest background pixel because reads are clamped to the edge.
precision highp float;
uniform highp sampler2D ps0;   // colour, top row first
uniform highp sampler2D ps1;   // depth, one channel 0..1 (1 = near), top row first, any size (sampled bilinearly)
uniform vec2 uEye;             // head offset, -1..1 on each axis
uniform float uStrength;       // user strength times the motion gate, 0..1
uniform float uMaxShift;       // uv shift scale: displacement = uStrength * uMaxShift * uEye * (depth - 0.5)
in highp vec4 in_TEXCOORD0;
out vec4 outColor;

void main()
{
	// The quad flips v when drawing into a framebuffer; undo it so the output is top row first.
	vec2 uv = vec2(in_TEXCOORD0.x, 1.0 - in_TEXCOORD0.y);
	float k = uStrength * uMaxShift;
	float z = 1.0 - k;
	vec2 base = 0.5 + (uv - 0.5) * z;
	float d1 = textureLod(ps1, base, 0.0).r - 0.5;
	vec2 u1 = base + k * uEye * d1;
	float d2 = textureLod(ps1, u1, 0.0).r - 0.5;
	vec2 u2 = clamp(base + k * uEye * d2, 0.0, 1.0);
	outColor = vec4(textureLod(ps0, u2, 0.0).rgb, 1.0);
}
