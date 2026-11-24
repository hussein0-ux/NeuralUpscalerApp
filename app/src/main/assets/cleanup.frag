#version 300 es
// GSR source cleanup, run on the decoded frame before GSR upscales it: edge anti-aliasing (FXAA 3 console variant),
// dither / 1 px mesh cleanup, and small-detail sharpen. Written to a texture stored top row first, like the source.
precision highp float;
uniform highp sampler2D ps0;
uniform vec2 uTexel;    // one source texel in uv units
uniform float uAa;      // edge anti-aliasing strength, 0 = off
uniform float uDither;  // dither / 1 px mesh cleanup strength, 0 = off
uniform float uDetail;  // small-detail sharpen strength, 0 = off
in highp vec4 in_TEXCOORD0;
out vec4 outColor;

vec2 baseUv;
float luma(vec3 c) { return dot(c, vec3(0.299, 0.587, 0.114)); }
vec3 tap(vec2 o) { return texture(ps0, baseUv + o * uTexel).rgb; }

// 1 px alternation along one axis (two sign reversals in a row). a..e = luma at -2..+2.
float alternation(float a, float b, float c, float d, float e)
{
	float dm = b - a, d0 = c - b, d1 = d - c, dp = e - d;
	float p = (dm * d0 < 0.0 && d0 * d1 < 0.0) ? min(abs(dm), min(abs(d0), abs(d1))) : 0.0;
	float q = (d0 * d1 < 0.0 && d1 * dp < 0.0) ? min(abs(d0), min(abs(d1), abs(dp))) : 0.0;
	return max(p, q);
}

void main()
{
	// The quad flips v when drawing into a framebuffer; undo it so the output is top row first.
	baseUv = vec2(in_TEXCOORD0.x, 1.0 - in_TEXCOORD0.y);
	vec3 m = tap(vec2(0.0));
	vec3 col = m;

	// Edge anti-aliasing. Only high-contrast pixels are touched, so texture detail is kept.
	if (uAa > 0.0)
	{
		float nw = luma(tap(vec2(-1.0, -1.0)));
		float ne = luma(tap(vec2( 1.0, -1.0)));
		float sw = luma(tap(vec2(-1.0,  1.0)));
		float se = luma(tap(vec2( 1.0,  1.0)));
		float lm = luma(m);
		float lumaMin = min(lm, min(min(nw, ne), min(sw, se)));
		float lumaMax = max(lm, max(max(nw, ne), max(sw, se)));
		if (lumaMax - lumaMin >= max(0.0312, lumaMax * 0.125))
		{
			vec2 dir = vec2(-((nw + ne) - (sw + se)), (nw + sw) - (ne + se));
			float dirReduce = max((nw + ne + sw + se) * 0.25 * 0.125, 1.0 / 128.0);
			float rcp = 1.0 / (min(abs(dir.x), abs(dir.y)) + dirReduce);
			dir = clamp(dir * rcp, vec2(-8.0), vec2(8.0));
			vec3 a = 0.5 * (tap(dir * (1.0 / 3.0 - 0.5)) + tap(dir * (2.0 / 3.0 - 0.5)));
			vec3 b = a * 0.5 + 0.25 * (tap(-dir * 0.5) + tap(dir * 0.5));
			float lb = luma(b);
			vec3 aa = (lb < lumaMin || lb > lumaMax) ? a : b;
			col = mix(m, aa, uAa);
		}
	}

	if (uDither > 0.0 || uDetail > 0.0)
	{
		vec3 n = tap(vec2(0.0, -1.0));
		vec3 s = tap(vec2(0.0,  1.0));
		vec3 w = tap(vec2(-1.0, 0.0));
		vec3 e = tap(vec2( 1.0, 0.0));
		float mask = 0.0;
		// Dither / mesh: smooth only pixels that alternate light-dark every pixel.
		if (uDither > 0.0)
		{
			float lm = luma(m);
			float ax = alternation(luma(tap(vec2(-2.0, 0.0))), luma(w), lm, luma(e), luma(tap(vec2(2.0, 0.0))));
			float ay = alternation(luma(tap(vec2(0.0, -2.0))), luma(n), lm, luma(s), luma(tap(vec2(0.0, 2.0))));
			mask = smoothstep(0.06, 0.18, max(ax, ay));
			col = mix(col, (2.0 * m + n + s + w + e) / 6.0, mask * uDither);
		}
		// Small detail (text, thin strokes): CAS-style sharpen, skipped where the dither cleanup acted.
		if (uDetail > 0.0)
		{
			vec3 mn = min(m, min(min(n, s), min(w, e)));
			vec3 mx = max(m, max(max(n, s), max(w, e)));
			vec3 amp = sqrt(clamp(min(mn, 1.0 - mx) / max(mx, vec3(1e-4)), 0.0, 1.0));
			vec3 wt = amp * -0.2;
			vec3 cas = clamp((wt * (n + s + w + e) + m) / (4.0 * wt + 1.0), 0.0, 1.0);
			col = clamp(col + (cas - m) * uDetail * (1.0 - mask), 0.0, 1.0);
		}
	}
	outColor = vec4(col, 1.0);
}
