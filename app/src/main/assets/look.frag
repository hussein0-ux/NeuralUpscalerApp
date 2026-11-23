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
out vec4 outColor;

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

	outColor = vec4(c, 1.0);
}
