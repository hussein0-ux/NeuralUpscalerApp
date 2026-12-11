#version 300 es
// uPass 1: normals + occlusion. 2: lighting delta. 3: temporal. 4: composite. Textures are top row first.
precision highp float;
uniform highp sampler2D ps0;   // pass 1: depth. 2: geometry. 4: colour
uniform highp sampler2D ps1;   // pass 4: lighting
uniform int uPass, uFaces;
uniform vec4 uM[4];            // frame px to 512 face space
uniform vec2 uCap, uRad;
uniform float uStructure, uTone, uKeep;
uniform highp sampler2D ps2, ps3;   // pass 3: flow (current to previous in .ba), colour
uniform vec2 uStep;
in highp vec4 in_TEXCOORD0;
out vec4 outColor;
float D(vec2 u) { return textureLod(ps0, u, 0.0).r; }
void main() {
	vec2 uv = vec2(in_TEXCOORD0.x, 1.0 - in_TEXCOORD0.y);
	if (uPass == 1) {
		vec2 px = 1.0 / vec2(textureSize(ps0, 0));
		float d = D(uv);
		vec2 o = 4.0 * px;
		vec2 g = vec2(D(uv + vec2(o.x, 0)) - D(uv - vec2(o.x, 0)), D(uv + vec2(0, o.y)) - D(uv - vec2(0, o.y)));
		g *= step(abs(g), vec2(0.2));   // no slope across silhouettes
		vec3 n = normalize(vec3(-g * 12.0, 1.0));
		for (int i = 0; i < uFaces; i++) {
			vec2 p = uv * uCap;
			vec2 q = vec2(uM[i].x * p.x - uM[i].y * p.y, uM[i].y * p.x + uM[i].x * p.y) + uM[i].zw;
			vec2 e = (q - vec2(256.0, 282.0)) / uRad;
			float r = length(e);
			if (r >= 1.0) continue;
			vec2 nose = (q - vec2(256.0, 300.0)) / vec2(30.0, 55.0);
			vec2 s = e * 0.8 + nose * exp(-dot(nose, nose)) * 0.6;
			vec2 a = normalize(uM[i].xy);
			vec3 dome = normalize(vec3(a.x * s.x + a.y * s.y, a.x * s.y - a.y * s.x, sqrt(1.0 - r * r) + 0.3));
			n = normalize(mix(n, dome, 0.7 * (1.0 - smoothstep(0.6, 1.0, r))));
		}
		float ao = 0.0;
		for (int i = 0; i < 8; i++) {
			float a = float(i) * 0.7854;
			float best = 0.0;
			for (int j = 1; j <= 4; j++) {
				float rise = D(uv + vec2(cos(a), sin(a)) * px * float(j * 6)) - d;
				if (rise < 0.15) best = max(best, (rise - 0.01) * 12.0 / float(j));
			}
			ao += clamp(best, 0.0, 1.0);
		}
		outColor = vec4(n, ao / 8.0);
	} else if (uPass == 2) {
		vec4 geo = textureLod(ps0, uv, 0.0);
		vec3 L = normalize(vec3(-0.5, -0.6, 0.62));
		float key = dot(normalize(geo.xyz), L) - L.z;   // 0 on a flat surface
		float bounce = max(geo.y, 0.0);                 // faces downward
		outColor = vec4(key, geo.a, bounce, 1.0);
	} else if (uPass == 3) {
		vec3 now = textureLod(ps0, uv, 0.0).rgb;
		float y = dot(textureLod(ps3, uv, 0.0).rgb, vec3(0.299, 0.587, 0.114));
		vec2 from = uv + textureLod(ps2, uv, 0.0).ba * uStep;
		vec4 old = textureLod(ps1, from, 0.0);
		vec3 lo = now, hi = now;
		vec2 px = 1.0 / vec2(textureSize(ps0, 0));
		for (int i = 0; i < 4; i++) {
			vec3 q = textureLod(ps0, uv + px * 2.0 * vec2(i < 2 ? float(i * 2 - 1) : 0.0, i < 2 ? 0.0 : float(i * 2 - 5)), 0.0).rgb;
			lo = min(lo, q);
			hi = max(hi, q);
		}
		float dy = y - old.a;
		float keep = uKeep * exp(-dy * dy / 0.003) * step(abs(from.x - 0.5), 0.5) * step(abs(from.y - 0.5), 0.5);
		outColor = vec4(mix(now, clamp(old.rgb, lo - 0.05, hi + 0.05), keep), y);
	} else {
		vec3 c = textureLod(ps0, uv, 0.0).rgb;
		vec3 l = textureLod(ps1, uv, 0.0).rgb;
		c *= 1.0 + uStructure * (0.5 * l.r - 0.7 * l.g);
		c += uTone * (max(l.r, 0.0) * vec3(0.20, 0.13, 0.07) + l.b * vec3(0.07, 0.05, 0.04)) * c * (1.0 - c) * 3.0;
		outColor = vec4(clamp(c, 0.0, 1.0), 1.0);
	}
}
