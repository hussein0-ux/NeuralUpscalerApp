#version 300 es
// Parallax ("window") pass, run on the source frame before it is upscaled. A source-sized copy is written, stored top row first
// like the cleanup target. Keep this in step with ParallaxMath.displace (Java replica, unit tested).
//
// Two passes. uPass 0: sharpen the depth map at twice its size, weighting neighbours by how close their colour is (joint bilateral).
// uPass 1: warp. March from near to far for the first surface that lands on this pixel; where none does (a revealed gap),
// take the farthest sample seen, so the gap fills from background. Depth 0.5 is the screen plane.
// ParallaxMath.displace is the earlier two-step warp and no longer matches this.
precision highp float;
uniform highp sampler2D ps0;   // colour, top row first
uniform highp sampler2D ps1;   // depth, one channel 0..1 (1 = near), top row first, any size (sampled bilinearly)
uniform vec2 uEye;             // head offset, -1..1 on each axis
uniform float uStrength;       // user strength times the motion gate, 0..1
uniform float uMaxShift;       // uv shift scale: displacement = uStrength * uMaxShift * uEye * (depth - 0.5)
uniform int uPass;
uniform vec2 uDepthSize;
in highp vec4 in_TEXCOORD0;
out vec4 outColor;

float refine(vec2 uv)
{
	vec3 here = textureLod(ps0, uv, 0.0).rgb;
	vec2 p = uv * uDepthSize;
	vec2 cell = floor(p) + 0.5;
	float sum = 0.0, total = 0.0;
	for (int y = -1; y <= 1; y++) {
		for (int x = -1; x <= 1; x++) {
			vec2 q = cell + vec2(x, y);
			vec3 dc = textureLod(ps0, q / uDepthSize, 0.0).rgb - here;
			vec2 dp = q - p;
			float w = exp(-dot(dp, dp) / 1.28 - dot(dc, dc) / 0.02) + 1e-5;
			sum += w * textureLod(ps1, q / uDepthSize, 0.0).r;
			total += w;
		}
	}
	float d = sum / total;
	// Grow the foreground by about 1.5 depth texels, so the subject's mixed-colour fringe moves with the subject.
	vec2 o = 1.5 / uDepthSize;
	float m = max(max(textureLod(ps1, uv + vec2(o.x, 0.0), 0.0).r, textureLod(ps1, uv - vec2(o.x, 0.0), 0.0).r),
	              max(textureLod(ps1, uv + vec2(0.0, o.y), 0.0).r, textureLod(ps1, uv - vec2(0.0, o.y), 0.0).r));
	return m - d > 0.15 ? m : d;
}

void main()
{
	// The quad flips v when drawing into a framebuffer; undo it so the output is top row first.
	vec2 uv = vec2(in_TEXCOORD0.x, 1.0 - in_TEXCOORD0.y);
	if (uPass == 0) {
		outColor = vec4(vec3(refine(uv)), 1.0);
		return;
	}
	float k = uStrength * uMaxShift;
	vec2 base = 0.5 + (uv - 0.5) * (1.0 - k);
	vec2 shift = k * uEye;
	vec2 hit = base, far = base;
	float farDepth = 2.0;
	bool found = false;
	for (int i = 0; i <= 12; i++) {
		float t = 1.0 - float(i) / 12.0;
		vec2 u = base + shift * (t - 0.5);
		float d = textureLod(ps1, u, 0.0).r;
		if (d < farDepth) { farDepth = d; far = u; }
		if (d >= t && d - t <= 0.15) {
			hit = base + shift * (d - 0.5);
			if (abs(textureLod(ps1, hit, 0.0).r - d) > 0.1) hit = u;
			found = true;
			break;
		}
	}
	outColor = vec4(textureLod(ps0, clamp(found ? hit : far, 0.0, 1.0), 0.0).rgb, 1.0);
}
