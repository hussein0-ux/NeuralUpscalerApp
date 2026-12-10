package com.neuralupscaler.app;

import static org.junit.Assert.*;

import java.util.Random;
import org.junit.Test;

public class ParallaxMathTest {
    private static final long FRAME60 = 16_666_667L;
    private static final long FRAME24 = 41_666_667L;

    // ------------------------------------------------------------------ One-Euro filter
    @Test public void oneEuroPassesAConstantUnchanged() {
        ParallaxMath.OneEuro f = new ParallaxMath.OneEuro(1f, 4f, 1f);
        float y = 0;
        for (int i = 0; i < 100; i++) y = f.filter(0.4f, i * FRAME60);
        assertEquals(0.4f, y, 1e-4f);
    }

    @Test public void oneEuroCutsJitterWhenSlowButFollowsAFastMove() {
        ParallaxMath.OneEuro f = new ParallaxMath.OneEuro(1f, 4f, 1f);
        Random r = new Random(3);
        float maxOut = 0;
        for (int i = 0; i < 240; i++) {
            float y = f.filter(0.5f + (r.nextFloat() - 0.5f) * 0.04f, i * FRAME60);   // +-0.02 sensor jitter
            if (i > 60) maxOut = Math.max(maxOut, Math.abs(y - 0.5f));
        }
        assertTrue("jitter not reduced enough: " + maxOut, maxOut < 0.01f);          // at least half of the +-0.02

        ParallaxMath.OneEuro g = new ParallaxMath.OneEuro(1f, 4f, 1f);
        float y = 0;
        for (int i = 0; i < 12; i++) y = g.filter(i / 11f, i * FRAME60);             // 0 -> 1 in about 0.2 s
        assertTrue("lags a real head move: " + y, y > 0.85f);
    }

    // ------------------------------------------------------------------ head offset from tilt
    private static ParallaxMath.Head head() { return new ParallaxMath.Head(0.35f, 0.01f, 2f); }

    private static void hold(ParallaxMath.Head h, float roll, float pitch, int frames, long[] t) {
        for (int i = 0; i < frames; i++) { h.update(roll, pitch, t[0]); t[0] += FRAME60; }
    }

    @Test public void firstSampleIsTheReferenceSoTheOffsetStartsAtZero() {
        ParallaxMath.Head h = head();
        h.update(0.7f, -0.4f, 0);
        assertEquals(0f, h.x(), 1e-6f);
        assertEquals(0f, h.y(), 1e-6f);
    }

    @Test public void tiltingGivesAnOffsetWithTheRightSign() {
        long[] t = {0};
        ParallaxMath.Head h = head();
        hold(h, 0f, 0f, 30, t);
        hold(h, 0.15f, 0f, 20, t);
        assertTrue(h.x() > 0.2f);
        assertEquals(0f, h.y(), 0.02f);
        hold(h, 0.15f, -0.15f, 20, t);
        assertTrue(h.y() < -0.2f);
        ParallaxMath.Head n = head();
        hold(n, 0f, 0f, 30, t);
        hold(n, -0.15f, 0f, 20, t);
        assertTrue(n.x() < -0.2f);
    }

    @Test public void aHeldTiltFadesBackToCentreSoLyingDownDoesNotLockTheEffect() {
        long[] t = {0};
        ParallaxMath.Head h = head();
        hold(h, 0f, 0f, 30, t);
        hold(h, 0.2f, 0f, 20, t);
        float early = h.x();
        hold(h, 0.2f, 0f, 60 * 20, t);                       // twenty seconds at the same angle, time constant 2 s
        assertTrue(early > 0.3f);
        assertEquals(0f, h.x(), 0.03f);
    }

    @Test public void sensorNoiseInsideTheDeadzoneDoesNothing() {
        long[] t = {0};
        ParallaxMath.Head h = head();
        for (int i = 0; i < 300; i++) h.update((i % 2 == 0 ? 1 : -1) * 0.005f, (i % 3 == 0 ? 1 : -1) * 0.004f, t[0] += FRAME60);
        assertEquals(0f, h.x(), 1e-3f);
        assertEquals(0f, h.y(), 1e-3f);
    }

    @Test public void offsetNeverLeavesMinusOneToOne() {
        long[] t = {0};
        ParallaxMath.Head h = head();
        hold(h, 0f, 0f, 10, t);
        for (int i = 0; i < 40; i++) {
            h.update(1.2f, -1.2f, t[0]); t[0] += FRAME60;
            assertTrue(Math.abs(h.x()) <= 1f && Math.abs(h.y()) <= 1f);
        }
        assertEquals(1f, h.x(), 0.05f);
    }

    // ------------------------------------------------------------------ depth: normalise and blend
    @Test public void normaliseGivesZeroToOneAndIgnoresScaleAndOffset() {
        Random r = new Random(1);
        float[] d = new float[5000], a = new float[5000], b = new float[5000];
        for (int i = 0; i < d.length; i++) d[i] = r.nextFloat();
        float[] e = new float[d.length];
        for (int i = 0; i < d.length; i++) e[i] = d[i] * 7f + 3f;
        ParallaxMath.normalise(d, a); ParallaxMath.normalise(e, b);
        float mn = 9, mx = -9;
        for (int i = 0; i < a.length; i++) { mn = Math.min(mn, a[i]); mx = Math.max(mx, a[i]); assertEquals(a[i], b[i], 1e-3f); }
        assertTrue(mn >= 0f && mx <= 1f && mx > 0.99f);
    }

    @Test public void normaliseOfAFlatMapIsTheScreenPlane() {
        float[] d = new float[100], o = new float[100];
        java.util.Arrays.fill(d, 4.2f);
        ParallaxMath.normalise(d, o);
        for (float v : o) assertEquals(0.5f, v, 1e-6f);
    }

    @Test public void normaliseIgnoresAFewExtremeOutliers() {
        float[] d = new float[10000], o = new float[10000];
        for (int i = 0; i < d.length; i++) d[i] = i / (float) d.length;
        d[0] = -1000f; d[1] = 1000f;                          // two bad pixels must not squash the rest
        ParallaxMath.normalise(d, o);
        assertEquals(0.5f, o[5000], 0.03f);
    }

    @Test public void blendIsAnExponentialAverage() {
        float[] acc = {0f, 1f}, nw = {1f, 0f};
        ParallaxMath.blend(acc, nw, 0.5f);
        assertArrayEquals(new float[]{0.5f, 0.5f}, acc, 1e-6f);
        ParallaxMath.blend(acc, nw, 1f);
        assertArrayEquals(nw, acc, 1e-6f);
    }

    @Test(expected = IllegalArgumentException.class) public void blendRejectsDifferentSizes() {
        ParallaxMath.blend(new float[4], new float[5], 0.5f);
    }

    @Test public void toBytesMapsZeroToZeroOneTo255AndClamps() {
        float[] d = {0f, 1f, 0.5f, -0.3f, 1.7f, Float.NaN};
        byte[] b = new byte[d.length];
        ParallaxMath.toBytes(d, b);
        assertEquals(0, b[0] & 0xFF);
        assertEquals(255, b[1] & 0xFF);
        assertEquals(128, b[2] & 0xFF);          // 0.5 * 255 = 127.5, rounded up
        assertEquals(0, b[3] & 0xFF);
        assertEquals(255, b[4] & 0xFF);
        assertEquals(128, b[5] & 0xFF);          // a broken value reads as the screen plane, never as a spike
    }

    // ------------------------------------------------------------------ motion / cut gate (thresholds from the real clip)
    private static float[] thumb(float base, Random r) {
        float[] t = new float[ParallaxMath.THUMB_W * ParallaxMath.THUMB_H];
        for (int i = 0; i < t.length; i++) t[i] = base + 0.3f * (float) Math.sin(i * 0.37) + (r == null ? 0f : r.nextFloat() * 0.5f);
        return t;
    }

    @Test public void aSteadyPictureKeepsFullStrengthAndNeverCuts() {
        ParallaxMath.MotionGate g = new ParallaxMath.MotionGate();
        float s = 0;
        for (int i = 0; i < 100; i++) { s = g.update(thumb(0.5f, null), i * FRAME24); assertFalse(g.cut()); }
        assertEquals(1f, s, 1e-4f);
    }

    @Test public void smallNoiseLikeCalmDialogueDoesNotDamp() {
        ParallaxMath.MotionGate g = new ParallaxMath.MotionGate();
        float s = 1;
        for (int i = 0; i < 100; i++) s = g.update(thumb(0.5f + (i % 2) * 0.005f, null), i * FRAME24);   // energy 0.005, as in the calm window
        assertTrue(s > 0.98f);
    }

    @Test public void aFastPanDampsQuicklyAndRecoversSlowly() {
        ParallaxMath.MotionGate g = new ParallaxMath.MotionGate();
        long t = 0;
        for (int i = 0; i < 30; i++) g.update(thumb(0.5f, null), t += FRAME24);
        float s = 1;
        for (int i = 0; i < 4; i++) s = g.update(thumb(0.5f + ((i + 1) % 2) * 0.1f, null), t += FRAME24);  // energy 0.1 like the whip pan, every frame
        assertFalse(g.cut());
        assertTrue("slow to damp: " + s, s < 0.2f);
        for (int i = 0; i < 12; i++) s = g.update(thumb(0.5f, null), t += FRAME24);                      // half a second of calm
        assertTrue("recovered too fast: " + s, s < 0.8f);
        for (int i = 0; i < 40; i++) s = g.update(thumb(0.5f, null), t += FRAME24);
        assertTrue("never recovers: " + s, s > 0.9f);
    }

    @Test public void aHardCutZeroesStrengthAtOnceAndSaysSoForOneFrame() {
        ParallaxMath.MotionGate g = new ParallaxMath.MotionGate();
        long t = 0;
        for (int i = 0; i < 20; i++) g.update(thumb(0.5f, null), t += FRAME24);
        float[] next = new float[ParallaxMath.THUMB_W * ParallaxMath.THUMB_H];     // an unrelated picture: a different pattern
        for (int i = 0; i < next.length; i++) next[i] = 0.2f + 0.3f * (float) Math.cos(i * 1.31);
        float s = g.update(next, t += FRAME24);
        assertTrue(g.cut());
        assertEquals(0f, s, 1e-6f);
        g.update(next, t += FRAME24);                                   // the same new picture again: no longer a cut
        assertFalse(g.cut());
    }

    // ------------------------------------------------------------------ the per-pixel offset the shader will apply
    private static final ParallaxMath.DepthField NEAR = (u, v) -> 1f;
    private static final ParallaxMath.DepthField FAR = (u, v) -> 0f;
    private static final ParallaxMath.DepthField SCREEN = (u, v) -> 0.5f;

    @Test public void aPointAtTheScreenPlaneDoesNotMove() {
        float[] o = new float[2];
        ParallaxMath.displace(SCREEN, 0.5f, 0.5f, 1f, 1f, 1f, 0.02f, o);
        assertEquals(0.5f, o[0], 1e-6f); assertEquals(0.5f, o[1], 1e-6f);
    }

    @Test public void nearAndFarMoveOppositeWaysAndZeroStrengthMeansNoMovement() {
        float[] n = new float[2], f = new float[2], z = new float[2];
        ParallaxMath.displace(NEAR, 0.5f, 0.5f, 1f, 0f, 1f, 0.04f, n);
        ParallaxMath.displace(FAR, 0.5f, 0.5f, 1f, 0f, 1f, 0.04f, f);
        ParallaxMath.displace(NEAR, 0.5f, 0.5f, 1f, 0f, 0f, 0.04f, z);
        assertEquals(0.5f + 0.02f, n[0], 1e-5f);      // near content (depth 1): maxShift * e * (1 - 0.5); sampled further right, so it appears to move left
        assertEquals(0.5f - 0.02f, f[0], 1e-5f);
        assertEquals(0.5f, z[0], 1e-6f);
        assertEquals(0.5f, n[1], 1e-6f);
    }

    @Test public void theSecondStepReadsDepthWhereTheFirstStepLanded() {
        // depth is far at u = 0.49 but near at u = 0.51: the second step must use the depth found at the first step's position
        ParallaxMath.DepthField edge = (u, v) -> u < 0.5f ? 0f : 1f;
        float[] o = new float[2];
        ParallaxMath.displace(edge, 0.49f, 0.5f, -1f, 0f, 1f, 0.04f, o);
        // zoom = 1 - 0.04 = 0.96, base = 0.5 + (0.49-0.5)*0.96 = 0.4904
        // step 1: d(0.4904) = 0 -> shift = k*e*(0-0.5) = 0.04*-1*-0.5 = +0.02 -> 0.5104 (near side)
        // step 2: d(0.5104) = 1 -> shift = 0.04*-1*0.5 = -0.02 -> 0.4704
        assertEquals(0.4704f, o[0], 1e-4f);
    }

    @Test public void zoomKeepsEverySampleInsideThePicture() {
        Random r = new Random(9);
        float[] o = new float[2];
        for (int i = 0; i < 20000; i++) {
            final float dv = r.nextFloat();
            float u = r.nextFloat(), v = r.nextFloat();
            ParallaxMath.displace((x, y) -> dv, u, v, r.nextFloat() * 2 - 1, r.nextFloat() * 2 - 1, r.nextFloat(), 0.03f, o);
            assertTrue(o[0] >= -1e-6f && o[0] <= 1f + 1e-6f && o[1] >= -1e-6f && o[1] <= 1f + 1e-6f);
        }
    }

    @Test public void zoomScaleShrinksWithStrength() {
        assertEquals(1f, ParallaxMath.zoomScale(0f, 0.03f), 1e-6f);
        assertEquals(0.97f, ParallaxMath.zoomScale(1f, 0.03f), 1e-6f);
    }
}
