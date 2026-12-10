package com.neuralupscaler.app;

import java.util.Arrays;

/**
 * Pure maths for the parallax ("window") effect, kept free of Android so it can be unit tested.
 *
 * Pieces: a One-Euro filter, a head offset from device tilt, depth normalising and blending, a motion/cut gate that
 * weakens the effect during fast pans and cuts, and a Java replica of the per-pixel offset the fragment shader applies.
 */
public final class ParallaxMath {
    private ParallaxMath() {}

    /** Size of the luminance thumbnail the motion gate compares. */
    public static final int THUMB_W = 32, THUMB_H = 18;

    // ------------------------------------------------------------------ One-Euro filter
    /** Casiez et al.'s 1 Euro filter: smooths hard while the signal is slow, follows quickly when it moves. */
    public static final class OneEuro {
        private final float minCutoff, beta, dCutoff;
        private boolean init;
        private float xHat, dxHat, xPrev;
        private long tPrev;

        public OneEuro(float minCutoffHz, float beta, float dCutoffHz) { minCutoff = minCutoffHz; this.beta = beta; dCutoff = dCutoffHz; }

        private static float alpha(float cutoffHz, float dt) {
            float tau = 1f / (2f * (float) Math.PI * cutoffHz);
            return 1f / (1f + tau / dt);
        }

        public float filter(float x, long tNs) {
            if (!init) { init = true; xHat = x; xPrev = x; dxHat = 0f; tPrev = tNs; return x; }
            float dt = (tNs - tPrev) / 1e9f;
            if (dt <= 0f) return xHat;
            float dx = (x - xPrev) / dt;
            dxHat += alpha(dCutoff, dt) * (dx - dxHat);
            float cutoff = minCutoff + beta * Math.abs(dxHat);
            xHat += alpha(cutoff, dt) * (x - xHat);
            xPrev = x; tPrev = tNs;
            return xHat;
        }

        public void reset() { init = false; }
    }

    // ------------------------------------------------------------------ head offset from tilt
    /**
     * Turns the phone's tilt (roll and pitch, radians) into an eye offset in -1..1. The reference angle follows the measured one
     * with a time constant, so holding the phone at a new angle fades the offset back to zero and only changes in tilt count.
     */
    public static final class Head {
        private final float full, dead, tau;
        private final OneEuro fx = new OneEuro(1f, 4f, 1f), fy = new OneEuro(1f, 4f, 1f);
        private boolean init;
        private float refR, refP, x, y;
        private long tPrev;

        public Head(float fullTiltRad, float deadzoneRad, float recentreSec) { full = fullTiltRad; dead = deadzoneRad; tau = recentreSec; }

        private float shape(float a) {
            float s = Math.abs(a);
            if (s <= dead) return 0f;
            float v = Math.min(1f, (s - dead) / (full - dead));
            return a < 0 ? -v : v;
        }

        public void update(float rollRad, float pitchRad, long tNs) {
            if (!init) { init = true; refR = rollRad; refP = pitchRad; tPrev = tNs; x = 0f; y = 0f; fx.filter(0f, tNs); fy.filter(0f, tNs); return; }
            float dt = Math.max(0f, (tNs - tPrev) / 1e9f);
            float rx = shape(rollRad - refR), ry = shape(pitchRad - refP);
            float k = 1f - (float) Math.exp(-dt / tau);
            refR += (rollRad - refR) * k;
            refP += (pitchRad - refP) * k;
            x = clamp1(fx.filter(rx, tNs));
            y = clamp1(fy.filter(ry, tNs));
            tPrev = tNs;
        }

        public float x() { return x; }
        public float y() { return y; }

        public void reset() { init = false; x = 0f; y = 0f; fx.reset(); fy.reset(); }
    }

    private static float clamp1(float v) { return v < -1f ? -1f : (v > 1f ? 1f : v); }

    // ------------------------------------------------------------------ depth: normalise and blend
    /** Per-frame 0..1 (1 = near) from the 2nd to the 98th percentile, so a model's arbitrary scale and offset drop out. A flat map becomes 0.5. */
    public static void normalise(float[] depth, float[] out) {
        if (out.length != depth.length) throw new IllegalArgumentException("size mismatch");
        int stride = Math.max(1, depth.length / 8192);
        float[] s = new float[(depth.length + stride - 1) / stride];
        for (int i = 0, j = 0; i < depth.length; i += stride) s[j++] = depth[i];
        Arrays.sort(s);
        float lo = s[Math.min(s.length - 1, (int) (0.02f * s.length))];
        float hi = s[Math.min(s.length - 1, (int) (0.98f * s.length))];
        float range = hi - lo;
        if (!(range > 1e-9f * Math.max(1f, Math.abs(hi)))) { Arrays.fill(out, 0.5f); return; }
        float inv = 1f / range;
        for (int i = 0; i < depth.length; i++) {
            float v = (depth[i] - lo) * inv;
            out[i] = v < 0f ? 0f : (v > 1f ? 1f : v);
        }
    }

    /** 0..1 floats to 0..255 bytes for the renderer's R8 depth texture. Out-of-range values clamp; NaN becomes the screen plane (0.5). */
    public static void toBytes(float[] norm, byte[] out) {
        if (out.length < norm.length) throw new IllegalArgumentException("size mismatch");
        for (int i = 0; i < norm.length; i++) {
            float v = norm[i];
            if (v != v) v = 0.5f;
            v = v < 0f ? 0f : (v > 1f ? 1f : v);
            out[i] = (byte) (int) (v * 255f + 0.5f);
        }
    }

    /** acc = a * fresh + (1 - a) * acc. Smooths the 8 Hz depth maps over time. */
    public static void blend(float[] acc, float[] fresh, float a) {
        if (acc.length != fresh.length) throw new IllegalArgumentException("size mismatch");
        for (int i = 0; i < acc.length; i++) acc[i] = a * fresh[i] + (1f - a) * acc[i];
    }

    // ------------------------------------------------------------------ motion / cut gate
    /**
     * Watches a small luminance thumbnail of each video frame. Fast motion (a whip pan) weakens the effect quickly and lets it
     * come back slowly; a cut zeroes it at once and reports {@link #cut()} for that frame so the depth map can be reset.
     * Thresholds come from the Boston Legal test clip: calm talking measured 0.003 to 0.006 mean luminance change per frame,
     * a whip pan 0.1, hard cuts 0.28 to 0.32 with correlation near 0.
     */
    public static final class MotionGate {
        public static final float CALM = 0.015f, FAST = 0.05f, CUT_CORR = 0.5f, CUT_ENERGY = 0.2f;
        private static final float ATTACK_S = 0.08f, RELEASE_S = 0.5f;
        private float[] prev;
        private float strength = 1f;
        private boolean cut;
        private long tPrev;

        public float update(float[] thumb, long tNs) {
            cut = false;
            if (prev == null) { prev = thumb.clone(); tPrev = tNs; return strength; }
            if (thumb.length != prev.length) throw new IllegalArgumentException("thumbnail size changed");
            int n = thumb.length;
            double sa = 0, sb = 0, sd = 0;
            for (int i = 0; i < n; i++) { sa += prev[i]; sb += thumb[i]; sd += Math.abs(thumb[i] - prev[i]); }
            float energy = (float) (sd / n);
            double ma = sa / n, mb = sb / n, saa = 0, sbb = 0, sab = 0;
            for (int i = 0; i < n; i++) { double a = prev[i] - ma, b = thumb[i] - mb; saa += a * a; sbb += b * b; sab += a * b; }
            boolean flatA = saa / n < 1e-10, flatB = sbb / n < 1e-10;
            float corr = (flatA && flatB) ? 1f : (flatA || flatB) ? 0f : (float) (sab / Math.sqrt(saa * sbb));
            float dt = Math.max(1e-3f, (tNs - tPrev) / 1e9f);
            if (corr < CUT_CORR || energy > CUT_ENERGY) {
                cut = true; strength = 0f;
            } else {
                float t = (energy - CALM) / (FAST - CALM);
                t = t < 0f ? 0f : (t > 1f ? 1f : t);
                float target = 1f - t * t * (3f - 2f * t);
                float tc = target < strength ? ATTACK_S : RELEASE_S;
                strength += (target - strength) * (1f - (float) Math.exp(-dt / tc));
            }
            System.arraycopy(thumb, 0, prev, 0, n);
            tPrev = tNs;
            return strength;
        }

        /** True only for the update that detected a cut. */
        public boolean cut() { return cut; }
        public float strength() { return strength; }
    }

    // ------------------------------------------------------------------ the per-pixel offset (replica of the shader)
    public interface DepthField { float at(float u, float v); }

    /** Scale applied about the picture centre so that no sample leaves the picture however the offset points. */
    public static float zoomScale(float strength, float maxShift) { return 1f - strength * maxShift; }

    /**
     * Where to read the video for output pixel (u, v), uv in 0..1. Depth is 0..1 with 1 = near and 0.5 the screen plane.
     * Near content is read further along the eye direction, so it appears to move against it. Two steps: the second step reads depth
     * where the first one landed, which keeps edges from sampling the wrong layer. maxShift is the displacement for e = 1 at |depth - 0.5| = 0.5 doubled.
     */
    public static void displace(DepthField depth, float u, float v, float ex, float ey, float strength, float maxShift, float[] out) {
        float z = zoomScale(strength, maxShift);
        float bu = 0.5f + (u - 0.5f) * z, bv = 0.5f + (v - 0.5f) * z;
        float k = strength * maxShift;
        float d1 = depth.at(bu, bv) - 0.5f;
        float u1 = bu + k * ex * d1, v1 = bv + k * ey * d1;
        float d2 = depth.at(u1, v1) - 0.5f;
        out[0] = bu + k * ex * d2;
        out[1] = bv + k * ey * d2;
    }
}
