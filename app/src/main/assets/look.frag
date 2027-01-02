#version 300 es
// Final look pass: vibrance, clarity, then a 3D colour LUT. Runs on the finished output frame, so it works after
// GSR, bicubic and neural upscaling alike. Reads the frame at the same pixel it writes, so FBO orientation does not matter.
precision highp float;
uniform highp sampler2D ps0;
uniform highp sampler3D uLut;   // LUT A (unit 3)
uniform highp sampler3D uLutB;  // LUT B (unit 4)
uniform vec2 uRes;       // output size in pixels
uniform float uClarity;  // 0 = off
uniform float uVibrance; // 0 = off
uniform float uLutAmt;   // 0 = off, 1 = full LUT
uniform vec2 uLutMap;    // col * x + y maps 0..1 onto LUT A's texel centres (trilinear lookup)
uniform vec2 uLutMapB;   // the same for LUT B
uniform float uLutSizeA; // LUT edge lengths, for the tetrahedral lookup
uniform float uLutSizeB;
uniform float uHasB;     // 1 = blend LUT B in
uniform float uBlend;    // 0 = LUT A only, 1 = LUT B only
uniform float uTetra;    // 1 = tetrahedral interpolation, 0 = trilinear (the GPU's own filtering)
uniform float uSat;      // 1 = unchanged
uniform float uLum;      // stops, 0 = unchanged
uniform float uSplit;    // A/B: the left part of the screen (x fraction) shows the frame before this pass; < 0 = off
uniform float uCas;      // 0 = off. Contrast adaptive sharpening
uniform float uGrain;    // 0 = off
// Screen-space imitations, all 0 = off. They only see the finished picture, not the scene's geometry or materials.
uniform float uBloom;    // glow around bright areas (needs mipmaps on ps0)
uniform float uRain;     // streaks falling over the picture
uniform float uFog;      // haze in a band around the horizon
uniform float uRelief;   // fake surface depth from brightness
uniform float uGloss;    // fake specular highlights from brightness
uniform float uReflect;  // fake wet floor mirroring the picture above the horizon
uniform float uTime;     // seconds
uniform float uFrame;    // changes every presented frame, so the grain is new each frame
uniform float uSkin;     // 0 = off. Pore-scale texture added to smooth skin-toned areas
uniform float uDeband;   // 0 = off. Smooths 8-bit gradient steps, then dithers the result
uniform float uRange;    // deband search radius in output pixels
out vec4 outColor;

float luma(vec3 v) { return dot(v, vec3(0.299, 0.587, 0.114)); }

// Value noise 0..1.
float smoothNoise(vec2 p)
{
	vec2 i = floor(p), f = fract(p);
	f = f * f * (3.0 - 2.0 * f);
	vec3 a = fract(vec3(i.xyx) * 0.1031); a += dot(a, a.yzx + 33.33);
	float n00 = fract((a.x + a.y) * a.z);
	vec3 b = fract(vec3(i.xyx + vec3(1.0, 0.0, 1.0)) * 0.1031); b += dot(b, b.yzx + 33.33);
	float n10 = fract((b.x + b.y) * b.z);
	vec3 c = fract(vec3(i.xyx + vec3(0.0, 1.0, 0.0)) * 0.1031); c += dot(c, c.yzx + 33.33);
	float n01 = fract((c.x + c.y) * c.z);
	vec3 d = fract(vec3(i.xyx + vec3(1.0, 1.0, 1.0)) * 0.1031); d += dot(d, d.yzx + 33.33);
	float n11 = fract((d.x + d.y) * d.z);
	return mix(mix(n00, n10, f.x), mix(n01, n11, f.x), f.y);
}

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

// Tetrahedral interpolation: split the cell into six tetrahedra by the order of the fractional r, g, b and interpolate
// along the edges of the one the colour is in. Neutral greys stay exactly neutral and hue lines do not bend as they can with trilinear.
// The texture holds the .cube data with red varying fastest, so texel (r, g, b) is texelFetch(t, ivec3(r, g, b)).
vec3 lutTetra(highp sampler3D t, float n, vec3 c)
{
	vec3 p = clamp(c, 0.0, 1.0) * (n - 1.0);
	vec3 b = min(floor(p), vec3(n - 2.0));
	vec3 f = p - b;
	ivec3 i = ivec3(b);
	vec3 c000 = texelFetch(t, i, 0).rgb;
	vec3 c111 = texelFetch(t, i + ivec3(1, 1, 1), 0).rgb;
	if (f.r > f.g)
	{
		if (f.g > f.b)
		{
			vec3 c100 = texelFetch(t, i + ivec3(1, 0, 0), 0).rgb, c110 = texelFetch(t, i + ivec3(1, 1, 0), 0).rgb;
			return c000 + f.r * (c100 - c000) + f.g * (c110 - c100) + f.b * (c111 - c110);
		}
		if (f.r > f.b)
		{
			vec3 c100 = texelFetch(t, i + ivec3(1, 0, 0), 0).rgb, c101 = texelFetch(t, i + ivec3(1, 0, 1), 0).rgb;
			return c000 + f.r * (c100 - c000) + f.b * (c101 - c100) + f.g * (c111 - c101);
		}
		vec3 c001 = texelFetch(t, i + ivec3(0, 0, 1), 0).rgb, c101 = texelFetch(t, i + ivec3(1, 0, 1), 0).rgb;
		return c000 + f.b * (c001 - c000) + f.r * (c101 - c001) + f.g * (c111 - c101);
	}
	if (f.b > f.g)
	{
		vec3 c001 = texelFetch(t, i + ivec3(0, 0, 1), 0).rgb, c011 = texelFetch(t, i + ivec3(0, 1, 1), 0).rgb;
		return c000 + f.b * (c001 - c000) + f.g * (c011 - c001) + f.r * (c111 - c011);
	}
	if (f.b > f.r)
	{
		vec3 c010 = texelFetch(t, i + ivec3(0, 1, 0), 0).rgb, c011 = texelFetch(t, i + ivec3(0, 1, 1), 0).rgb;
		return c000 + f.g * (c010 - c000) + f.b * (c011 - c010) + f.r * (c111 - c011);
	}
	vec3 c010 = texelFetch(t, i + ivec3(0, 1, 0), 0).rgb, c110 = texelFetch(t, i + ivec3(1, 1, 0), 0).rgb;
	return c000 + f.g * (c010 - c000) + f.r * (c110 - c010) + f.b * (c111 - c110);
}

vec3 lutLookup(highp sampler3D t, vec2 map, float n, vec3 c)
{
	return uTetra > 0.5 ? lutTetra(t, n, c) : texture(t, c * map.x + map.y).rgb;
}

void main()
{
	vec2 uv = gl_FragCoord.xy / uRes;
	vec3 c = textureLod(ps0, uv, 0.0).rgb;
	vec3 c0 = c; // the frame as it arrives, for the A/B split
	vec3 lw = vec3(0.299, 0.587, 0.114);

	// Contrast Adaptive Sharpening, 5 taps, after AMD FidelityFX CAS (MIT, see CAS_LICENSE.txt). Sharpens less where the
	// local contrast is already high, so strong edges do not ring.
	if (uCas > 0.0)
	{
		vec2 o = 1.0 / uRes;
		vec3 n = textureLod(ps0, uv + vec2(0.0,  o.y), 0.0).rgb, s = textureLod(ps0, uv + vec2(0.0, -o.y), 0.0).rgb;
		vec3 w = textureLod(ps0, uv + vec2(-o.x, 0.0), 0.0).rgb, e = textureLod(ps0, uv + vec2( o.x, 0.0), 0.0).rgb;
		vec3 mn = min(c, min(min(n, s), min(w, e))), mx = max(c, max(max(n, s), max(w, e)));
		vec3 amp = sqrt(clamp(min(mn, 1.0 - mx) / max(mx, vec3(1e-4)), 0.0, 1.0));
		vec3 k = -amp / mix(8.0, 5.0, uCas);
		vec3 sharpened = clamp((c + (n + s + w + e) * k) / (1.0 + 4.0 * k), 0.0, 1.0);
		c = mix(c, sharpened, min(1.0, uCas * 2.0)); // fade in over the lower half of the slider
	}

	if (uDeband > 0.0)
	{
		// Banding is a flat area with a step of one or two levels. Average 6 taps along a random direction (fixed per pixel,
		// so it does not shimmer); use the average only if every tap is within a few levels of the centre, so real edges stay.
		float ang = hash12(gl_FragCoord.xy + 17.0) * 6.2831853;
		vec2 dir = vec2(cos(ang), sin(ang)) / uRes;
		vec3 sum = c;
		float spread = 0.0;
		for (int i = 1; i <= 3; i++)
		{
			vec2 o = dir * (uRange * (float(i) / 3.0));
			vec3 a = textureLod(ps0, uv + o, 0.0).rgb;
			vec3 b = textureLod(ps0, uv - o, 0.0).rgb;
			sum += a + b;
			spread = max(spread, max(dot(abs(a - c), vec3(1.0)), dot(abs(b - c), vec3(1.0))));
		}
		float thr = (3.0 + 9.0 * uDeband) / 255.0; // summed over R, G, B
		c = mix(sum / 7.0, c, smoothstep(thr, 2.0 * thr, spread));
	}

	// Fake geometry and materials: read brightness as height, light it from the top left.
	if (uRelief > 0.0 || uGloss > 0.0)
	{
		vec2 o = 2.0 / uRes;
		vec2 grad = vec2(luma(textureLod(ps0, uv + vec2(o.x, 0.0), 0.0).rgb) - luma(textureLod(ps0, uv - vec2(o.x, 0.0), 0.0).rgb),
		                 luma(textureLod(ps0, uv + vec2(0.0, o.y), 0.0).rgb) - luma(textureLod(ps0, uv - vec2(0.0, o.y), 0.0).rgb));
		c = clamp(c * (1.0 + uRelief * 1.2 * dot(grad, vec2(0.707, -0.707))), 0.0, 1.0);
		if (uGloss > 0.0)
		{
			vec3 nrm = normalize(vec3(-grad * 1.5, 1.0)), h = normalize(vec3(-0.5, 0.5, 0.7));
			float spec = max(0.0, pow(max(dot(nrm, h), 0.0), 8.0) - pow(h.z, 8.0)); // nothing on flat areas
			c += (1.0 - c) * spec * uGloss * luma(c);
		}
	}

	// Fake wet floor: below the horizon, mirror what is above it, with ripples. Bright things reflect most.
	const float HORIZON = 0.4;
	if (uReflect > 0.0 && uv.y < HORIZON)
	{
		float ripple = (smoothNoise(vec2(uv.x * 40.0, uv.y * 120.0 + uTime * 2.0)) - 0.5) * 0.012;
		vec3 r = textureLod(ps0, vec2(uv.x + ripple, 2.0 * HORIZON - uv.y), 0.0).rgb;
		c += (1.0 - c) * r * r * uReflect * 0.7 * smoothstep(0.0, HORIZON, uv.y);
	}

	// Fake volumetric fog: a drifting haze where distant things usually are.
	if (uFog > 0.0)
	{
		float d = (uv.y - 0.55) / 0.22;
		float drift = 0.7 + 0.6 * smoothNoise(uv * vec2(4.0, 6.0) + vec2(uTime * 0.15, 0.0));
		c = mix(c, vec3(0.65, 0.69, 0.74), clamp(exp(-d * d) * drift * uFog * 0.6, 0.0, 1.0));
	}

	// Bloom: the bright parts of three small mip levels, added back on top.
	if (uBloom > 0.0)
	{
		vec3 glow = vec3(0.0);
		for (int level = 3; level <= 5; level++)
		{
			vec2 o = exp2(float(level)) * 0.75 / uRes;
			vec3 a = 0.25 * (textureLod(ps0, uv + o, float(level)).rgb + textureLod(ps0, uv - o, float(level)).rgb
			               + textureLod(ps0, uv + vec2(o.x, -o.y), float(level)).rgb + textureLod(ps0, uv + vec2(-o.x, o.y), float(level)).rgb);
			glow += a * smoothstep(0.15, 0.7, luma(a));
		}
		c += (1.0 - c) * clamp(glow * uBloom * 1.2, 0.0, 1.0);
	}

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
		vec3 g = lutLookup(uLut, uLutMap, uLutSizeA, c);
		if (uHasB > 0.5) g = mix(g, lutLookup(uLutB, uLutMapB, uLutSizeB, c), uBlend);
		c = mix(c, g, uLutAmt);
	}

	// Saturation and luminance, independent of the LUT: saturation scales the colour away from its own luma, luminance is a gain in stops.
	if (uSat != 1.0 || uLum != 0.0)
	{
		float l = dot(c, lw);
		c = clamp((vec3(l) + (c - vec3(l)) * uSat) * exp2(uLum), 0.0, 1.0);
	}

	// Synthetic skin texture: an upscaled face is smooth where real skin has pores, so add fine luma noise where the pixel is skin-toned
	// AND locally flat. Hair, edges and everything else get none. This is invented texture, not recovered detail.
	if (uSkin > 0.0)
	{
		float y0 = dot(c0, lw);
		float cb = 0.5 + dot(c, vec3(-0.168736, -0.331264, 0.5));
		float cr = 0.5 + dot(c, vec3(0.5, -0.418688, -0.081312));
		float yc = dot(c, lw);
		float skin = smoothstep(0.28, 0.31, cb) * (1.0 - smoothstep(0.49, 0.52, cb))
		           * smoothstep(0.50, 0.53, cr) * (1.0 - smoothstep(0.66, 0.70, cr))
		           * smoothstep(0.08, 0.20, yc) * (1.0 - smoothstep(0.85, 0.95, yc));
		vec2 o = 2.0 / uRes;
		float m = 0.25 * (dot(textureLod(ps0, uv + vec2( o.x, 0.0), 0.0).rgb, lw) + dot(textureLod(ps0, uv + vec2(-o.x, 0.0), 0.0).rgb, lw)
		                + dot(textureLod(ps0, uv + vec2(0.0,  o.y), 0.0).rgb, lw) + dot(textureLod(ps0, uv + vec2(0.0, -o.y), 0.0).rgb, lw));
		float flatArea = 1.0 - smoothstep(0.01, 0.05, abs(y0 - m));
		float n = grainNoise(gl_FragCoord.xy * 0.7, vec2(uFrame * 3.1 + 91.0, uFrame * 5.9 + 17.0));
		c = clamp(c + vec3(n * uSkin * 0.04 * skin * flatArea), 0.0, 1.0);
	}

	// Rain: two layers of slanted streaks falling at different speeds.
	if (uRain > 0.0)
	{
		vec2 p = gl_FragCoord.xy / uRes.y;
		p.x += p.y * 0.12;
		float drops = 0.0;
		for (int layer = 0; layer < 2; layer++)
		{
			float columns = 90.0 + 70.0 * float(layer);
			float x = p.x * columns;
			float seed = hash12(vec2(floor(x), float(layer) + 3.0));
			float y = p.y * (7.0 + 3.0 * float(layer)) + uTime * (11.0 + 5.0 * seed) + seed * 17.0;
			float present = step(hash12(vec2(floor(x), floor(y)) + 5.0), 0.3);
			float tail = smoothstep(0.55, 0.75, fract(y)) * (1.0 - smoothstep(0.9, 1.0, fract(y)));
			drops += present * tail * (1.0 - smoothstep(0.1, 0.45, abs(fract(x) - 0.5))) * (1.0 - 0.35 * float(layer));
		}
		c += (1.0 - c) * vec3(0.6, 0.66, 0.75) * clamp(drops, 0.0, 1.0) * uRain;
	}

	// Anti-plastic grain: new every frame, strongest in the midtones, same on all channels (luma grain).
	if (uGrain > 0.0)
	{
		float l = dot(c, lw);
		float n = grainNoise(gl_FragCoord.xy, vec2(uFrame * 13.37, uFrame * 7.77));
		c = clamp(c + vec3(n * uGrain * 0.03 * (0.3 + 0.7 * 4.0 * l * (1.0 - l))), 0.0, 1.0);
	}

	// Output dither: the averaged gradient has fractional levels, and an 8-bit screen would round them back into bands.
	// Triangular noise of +-1 level, independent per channel, new each frame.
	if (uDeband > 0.0)
	{
		vec2 p = gl_FragCoord.xy + vec2(uFrame * 5.13, uFrame * 3.71);
		vec3 d = vec3(hash12(p), hash12(p + 41.7), hash12(p + 83.3)) + vec3(hash12(p + 127.1), hash12(p + 171.9), hash12(p + 213.5)) - 1.0;
		c = clamp(c + d / 255.0, 0.0, 1.0);
	}

	// A/B split: left of the divider shows the untouched frame, with a thin white line at the divider.
	if (uSplit >= 0.0)
	{
		float x = gl_FragCoord.x / uRes.x;
		if (x < uSplit) c = c0;
		if (abs(x - uSplit) < 1.5 / uRes.x) c = vec3(1.0);
	}

	outColor = vec4(c, 1.0);
}
