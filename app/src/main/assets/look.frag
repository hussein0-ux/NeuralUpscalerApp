#version 300 es
// Final look pass: vibrance, clarity, then a 3D colour LUT. Runs on the finished output frame, so it works after
// GSR, bicubic and neural upscaling alike. Reads the frame at the same pixel it writes, so FBO orientation does not matter.
precision highp float;
uniform highp sampler2D ps0;
uniform highp sampler3D uLut;
uniform vec2 uRes;       // output size in pixels
uniform float uClarity;  // 0 = off
uniform float uVibrance; // 0 = off
uniform float uLutAmt;   // 0 = off, 1 = full LUT
uniform vec2 uLutMap;    // col * x + y maps 0..1 onto the LUT's texel centres
uniform float uGrain;    // 0 = off
uniform float uFrame;    // changes every presented frame, so the grain is new each frame
out vec4 outColor;

float hash12(vec2 p)
{
	vec3 p3 = fract(vec3(p.xyx) * 0.1031);
	p3 += dot(p3, p3.yzx + 33.33);
	return fract((p3.x + p3.y) * p3.z);
}

// Zero-mean noise with standard deviation about 1 and grains about 1.5 pixels across.
// Bilinear blend of a hash lattice; the blend lowers the deviation to 0.667 of the hash's, so scale it back up.
float grainNoise(vec2 p, vec2 seed)
{
	vec2 q = p / 1.5;
	vec2 i = floor(q) + seed;
	vec2 f = fract(q);
	float v = mix(mix(hash12(i), hash12(i + vec2(1.0, 0.0)), f.x),
	              mix(hash12(i + vec2(0.0, 1.0)), hash12(i + vec2(1.0, 1.0)), f.x), f.y);
	return (v - 0.5) * 3.4641 * 1.5; // uniform [0,1] has deviation 0.2887, so 3.4641 makes it 1
}

void main()
{
	vec2 uv = gl_FragCoord.xy / uRes;
	vec3 c = textureLod(ps0, uv, 0.0).rgb;
	vec3 lw = vec3(0.299, 0.587, 0.114);

	if (uVibrance > 0.0)
	{
		float sat = max(c.x, max(c.y, c.z)) - min(c.x, min(c.y, c.z));
		float l = dot(c, lw);
		c = clamp(vec3(l) + (c - vec3(l)) * (1.0 + uVibrance * (1.0 - sat)), 0.0, 1.0);
	}

	if (uClarity > 0.0)
	{
		// Local contrast: pixel luma minus a wide blur of the frame around it (4 bilinear taps, 1.5 pixels out).
		vec2 o = 1.5 / uRes;
		float blurLuma = 0.25 * (dot(textureLod(ps0, uv + vec2( o.x,  o.y), 0.0).rgb, lw)
		                       + dot(textureLod(ps0, uv + vec2(-o.x,  o.y), 0.0).rgb, lw)
		                       + dot(textureLod(ps0, uv + vec2( o.x, -o.y), 0.0).rgb, lw)
		                       + dot(textureLod(ps0, uv + vec2(-o.x, -o.y), 0.0).rgb, lw));
		c = clamp(c + vec3((dot(c, lw) - blurLuma) * uClarity), 0.0, 1.0);
	}

	if (uLutAmt > 0.0)
	{
		c = mix(c, texture(uLut, c * uLutMap.x + uLutMap.y).rgb, uLutAmt);
	}

	// Anti-plastic grain: new every frame, strongest in the midtones, same on all channels (luma grain).
	if (uGrain > 0.0)
	{
		float l = dot(c, lw);
		float n = grainNoise(gl_FragCoord.xy, vec2(uFrame * 13.37, uFrame * 7.77));
		c = clamp(c + vec3(n * uGrain * 0.03 * (0.3 + 0.7 * 4.0 * l * (1.0 - l))), 0.0, 1.0);
	}

	outColor = vec4(c, 1.0);
}
