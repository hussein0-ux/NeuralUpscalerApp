package com.neuralupscaler.app;

import static org.junit.Assert.assertEquals;
import static org.junit.Assert.assertSame;
import static org.junit.Assert.assertTrue;

import java.util.ArrayList;
import java.util.List;

import org.junit.Test;

public class FaceMathTest {
    private static final float EPS = 1e-3f;

    private static float[] framePointsFor(float[] pose) {
        float[] src = new float[10];
        for (int i = 0; i < 5; i++) {
            float[] p = FaceMath.faceToFrame(pose, FaceMath.TEMPLATE[2 * i], FaceMath.TEMPLATE[2 * i + 1]);
            src[2 * i] = p[0]; src[2 * i + 1] = p[1];
        }
        return src;
    }

    @Test public void similarityOfIdenticalPointsIsIdentity() {
        float[] m = FaceMath.fitSimilarity(FaceMath.TEMPLATE, FaceMath.TEMPLATE);
        assertEquals(1f, m[0], EPS); assertEquals(0f, m[1], EPS); assertEquals(0f, m[2], 0.01f); assertEquals(0f, m[3], 0.01f);
    }

    @Test public void similarityRecoversRotationScaleAndShift() {
        float[] truth = {0.5f, 0.2f, 10f, -20f};
        float[] m = FaceMath.fitSimilarity(framePointsFor(truth), FaceMath.TEMPLATE);
        for (int i = 0; i < 4; i++) assertEquals(truth[i], m[i], 0.01f);
        assertEquals(0f, FaceMath.residual(m, framePointsFor(truth), FaceMath.TEMPLATE), 0.01f);
    }

    @Test public void faceToFrameInvertsThePose() {
        float[] m = {0.4f, -0.1f, 30f, 50f};
        float[] p = FaceMath.faceToFrame(m, 123f, 321f);
        assertEquals(123f, m[0] * p[0] - m[1] * p[1] + m[2], EPS);
        assertEquals(321f, m[1] * p[0] + m[0] * p[1] + m[3], EPS);
    }

    @Test public void faceInputReadsTheFrameAndPadsOutsideIt() {
        final int w = 512, h = 512;
        byte[] rgba = new byte[w * h * 4];
        for (int y = 0; y < h; y++) for (int x = 0; x < w; x++) {
            int o = (y * w + x) * 4;
            rgba[o] = (byte) 200; rgba[o + 1] = (byte) 100; rgba[o + 2] = (byte) 50; rgba[o + 3] = (byte) 255;
        }
        float[] out = new float[3 * FaceMath.FACE * FaceMath.FACE];
        FaceMath.faceInput(rgba, w, h, new float[]{1f, 0f, 0f, 0f}, out);
        int plane = FaceMath.FACE * FaceMath.FACE, mid = 256 * FaceMath.FACE + 256;
        assertEquals(200f / 127.5f - 1f, out[mid], EPS);
        assertEquals(100f / 127.5f - 1f, out[plane + mid], EPS);
        assertEquals(50f / 127.5f - 1f, out[2 * plane + mid], EPS);
        // shift the pose so the left half of the crop lies left of the frame: grey there
        FaceMath.faceInput(rgba, w, h, new float[]{1f, 0f, 200f, 0f}, out);
        assertEquals(135f / 127.5f - 1f, out[256 * FaceMath.FACE + 100], EPS);   // crop column 100 lies at frame x = -100
        assertEquals(200f / 127.5f - 1f, out[mid], EPS);
    }

    @Test public void faceOutputMapsRangeToBytes() {
        float[] chw = new float[3 * FaceMath.FACE * FaceMath.FACE];
        int plane = FaceMath.FACE * FaceMath.FACE;
        chw[0] = -1f; chw[plane] = 1f; chw[2 * plane] = 5f;      // beyond the range: clamped
        byte[] rgba = new byte[plane * 4];
        FaceMath.faceOutput(chw, rgba);
        assertEquals(0, rgba[0] & 255); assertEquals(255, rgba[1] & 255); assertEquals(255, rgba[2] & 255); assertEquals(255, rgba[3] & 255);
        assertEquals(128, rgba[4] & 255);   // 0.0 -> 127.5 -> 128
    }

    @Test public void yunetInputIsLetterboxedBgr() {
        final int w = 320, h = 160;
        byte[] rgba = new byte[w * h * 4];
        for (int i = 0; i < w * h; i++) { rgba[i * 4] = (byte) 200; rgba[i * 4 + 1] = (byte) 100; rgba[i * 4 + 2] = (byte) 50; rgba[i * 4 + 3] = (byte) 255; }
        float[] out = new float[3 * FaceMath.DET * FaceMath.DET];
        float scale = FaceMath.yunetInput(rgba, w, h, out);
        int plane = FaceMath.DET * FaceMath.DET;
        assertEquals(2f, scale, EPS);
        assertEquals(50f, out[0], EPS);            // blue plane first
        assertEquals(100f, out[plane], EPS);
        assertEquals(200f, out[2 * plane], EPS);   // red last
        assertEquals(0f, out[400 * FaceMath.DET + 10], EPS);   // below the 320 rows of picture: padding
    }

    @Test public void decodeStrideFindsOneAnchor() {
        final int stride = 8, n = 80 * 80;
        float[] cls = new float[n], obj = new float[n], bbox = new float[n * 4], kps = new float[n * 10];
        int idx = 2 * 80 + 3;   // row 2, column 3
        cls[idx] = 0.81f; obj[idx] = 1f;
        bbox[idx * 4] = 0.5f; bbox[idx * 4 + 1] = 0.5f; bbox[idx * 4 + 2] = (float) Math.log(2); bbox[idx * 4 + 3] = (float) Math.log(4);
        kps[idx * 10] = 0.1f; kps[idx * 10 + 1] = 0.2f;
        List<float[]> out = new ArrayList<>();
        FaceMath.decodeStride(cls, obj, bbox, kps, stride, FaceMath.DET, 0.6f, out);
        assertEquals(1, out.size());
        float[] d = out.get(0);
        assertEquals(20f, d[0], EPS); assertEquals(4f, d[1], EPS); assertEquals(36f, d[2], EPS); assertEquals(36f, d[3], EPS);
        assertEquals(0.9f, d[4], EPS);
        assertEquals((3 + 0.1f) * 8f, d[5], EPS); assertEquals((2 + 0.2f) * 8f, d[6], EPS);
    }

    @Test public void decodeStrideAppliesSigmoidToLogits() {
        final int n = 80 * 80;
        float[] cls = new float[n], obj = new float[n], bbox = new float[n * 4], kps = new float[n * 10];
        java.util.Arrays.fill(cls, -9f); java.util.Arrays.fill(obj, -9f);
        cls[5] = 3f; obj[5] = 3f;
        List<float[]> out = new ArrayList<>();
        FaceMath.decodeStride(cls, obj, bbox, kps, 8, FaceMath.DET, 0.6f, out);
        assertEquals(1, out.size());
        assertEquals(FaceMath.sigmoid(3f), out.get(0)[4], EPS);
    }

    @Test public void nmsKeepsTheBestOfOverlappingBoxes() {
        List<float[]> in = new ArrayList<>();
        in.add(new float[]{0, 0, 10, 10, 0.7f});
        in.add(new float[]{1, 1, 11, 11, 0.9f});
        in.add(new float[]{50, 50, 60, 60, 0.8f});
        List<float[]> kept = FaceMath.nms(in, 0.3f);
        assertEquals(2, kept.size());
        assertEquals(0.9f, kept.get(0)[4], EPS);
        assertEquals(0.8f, kept.get(1)[4], EPS);
    }

    private static float[] det(float x0, float y0, float x1, float y1, float score, float cx, float cy) {
        float[] d = new float[15];
        d[0] = x0; d[1] = y0; d[2] = x1; d[3] = y1; d[4] = score;
        for (int i = 0; i < 5; i++) { d[5 + 2 * i] = cx; d[6 + 2 * i] = cy; }
        return d;
    }

    @Test public void nmsDropsABoxNestedInsideABigOne() {
        List<float[]> in = new ArrayList<>();
        in.add(det(0, 0, 100, 100, 0.9f, 50, 50));
        in.add(det(30, 30, 70, 70, 0.8f, 50, 50));    // IoU 0.16 but fully inside
        assertEquals(1, FaceMath.nms(in, 0.3f).size());
    }

    @Test public void nmsDropsBoxesWithTheSameLandmarkCentre() {
        List<float[]> in = new ArrayList<>();
        in.add(det(0, 0, 100, 100, 0.9f, 50, 50));
        in.add(det(40, -20, 140, 80, 0.8f, 52, 51));
        assertEquals(1, FaceMath.nms(in, 0.5f).size());
    }

    @Test public void nmsKeepsTwoSeparateFaces() {
        List<float[]> in = new ArrayList<>();
        in.add(det(0, 0, 100, 100, 0.9f, 50, 50));
        in.add(det(300, 0, 400, 100, 0.8f, 350, 50));
        assertEquals(2, FaceMath.nms(in, 0.3f).size());
    }

    @Test public void agreementTellsAShiftedFaceFromAnAlignedOne() {
        int plane = FaceMath.FACE * FaceMath.FACE;
        float[] in = new float[3 * plane], same = new float[3 * plane], shifted = new float[3 * plane];
        for (int y = 0; y < FaceMath.FACE; y++) for (int x = 0; x < FaceMath.FACE; x++) {
            float v = (float) Math.sin(x / 23.0) * (float) Math.cos(y / 31.0);
            float w = (float) Math.sin((x - 40) / 23.0) * (float) Math.cos(y / 31.0);
            for (int c = 0; c < 3; c++) { in[c * plane + y * FaceMath.FACE + x] = v; same[c * plane + y * FaceMath.FACE + x] = 0.9f * v + 0.02f; shifted[c * plane + y * FaceMath.FACE + x] = w; }
        }
        assertTrue(FaceMath.agreement(in, same) > 0.99f);
        assertTrue(FaceMath.agreement(in, shifted) < 0.88f);
        assertEquals(1f, FaceMath.matchWeight(0.99f), EPS);
        assertEquals(0f, FaceMath.matchWeight(0.80f), EPS);
    }

    /** A smooth face-like crop, and a restoration of it that is right everywhere except a bright vertical band. */
    @Test public void aBandOfGarbageInsideAGoodRestorationIsRejected() {
        int F = FaceMath.FACE, plane = F * F;
        float[] in = new float[3 * plane], out = new float[3 * plane];
        for (int y = 0; y < F; y++) for (int x = 0; x < F; x++) {
            float v = 0.2f * (float) Math.sin(x / 40.0) + 0.3f * (float) Math.cos(y / 55.0) - 0.3f;   // dark, lit unevenly
            boolean band = x >= 250 && x < 290 && y >= 100 && y < 400;                                   // ~12% of the face
            for (int c = 0; c < 3; c++) { in[c * plane + y * F + x] = v; out[c * plane + y * F + x] = band ? 0.9f : v + 0.03f; }
        }
        float m = FaceMath.agreement(in, out);
        assertEquals("a restoration with a bright band is not a restoration of this face", 0f, FaceMath.matchWeight(m), EPS);
    }

    /** A skin-coloured disc (0.4 in [-1,1]) on a dark background (-0.6), centred at (cx, 256) with radius 150. */
    private static float[] disc(float cx) {
        int F = FaceMath.FACE, plane = F * F;
        float[] a = new float[3 * plane];
        for (int y = 0; y < F; y++) for (int x = 0; x < F; x++) {
            float v = Math.hypot(x - cx, y - 256) < 150 ? 0.4f : -0.6f;
            for (int c = 0; c < 3; c++) a[c * plane + y * F + x] = v;
        }
        return a;
    }
    private static int alphaAt(byte[] rgba, int x, int y) { return rgba[(y * FaceMath.FACE + x) * 4 + 3] & 255; }

    @Test public void aRestoredContourDrawnElsewhereLosesItsTrust() {
        byte[] rgba = new byte[FaceMath.FACE * FaceMath.FACE * 4];
        FaceMath.trustAlpha(disc(256), disc(290), rgba);      // the restored jaw sits 34 px to the right of the real one
        assertEquals("deep inside both: trusted", 255, alphaAt(rgba, 256, 256));
        assertTrue("where the real face is but the restoration is background", alphaAt(rgba, 128, 256) < 40);
        assertTrue("where the restoration drew skin over real background", alphaAt(rgba, 418, 256) < 40);
    }

    @Test public void aRestorationThatLinesUpKeepsFullTrustEvenWithNewDetailAndAToneShift() {
        float[] in = disc(256), out = disc(256);
        java.util.Random rnd = new java.util.Random(1);
        for (int i = 0; i < out.length; i++) out[i] += 0.08f + (rnd.nextBoolean() ? 0.3f : -0.3f);   // grain-like invented detail plus a slight lift
        byte[] rgba = new byte[FaceMath.FACE * FaceMath.FACE * 4];
        FaceMath.trustAlpha(in, out, rgba);
        for (int y = 40; y < 470; y += 37) for (int x = 40; x < 470; x += 41) assertTrue("at " + x + "," + y, alphaAt(rgba, x, y) >= 250);
    }

    @Test public void displayTrustFallsWithColourDifference() {
        assertEquals(1f, FaceMath.displayTrust(0f), EPS);
        assertEquals(1f, FaceMath.displayTrust(FaceMath.TRUST_LO), EPS);
        assertEquals(0f, FaceMath.displayTrust(FaceMath.TRUST_HI), EPS);
        assertEquals(0f, FaceMath.displayTrust(0.5f), EPS);
        float prev = 1f;
        for (float d = 0f; d <= 0.1f; d += 0.005f) { float t = FaceMath.displayTrust(d); assertTrue(t <= prev + 1e-6f); prev = t; }
    }

    @Test public void frameSamplesSpreadWithTheFaceSizeWithinLimits() {
        assertEquals(2f, FaceMath.tapSpacing(new float[]{50f, 0f, 0f, 0f}), EPS);        // tiny face: never below 2 px
        assertEquals(12f, FaceMath.tapSpacing(new float[]{0.01f, 0f, 0f, 0f}), EPS);     // huge face: never above 12 px
        assertEquals(15f * 0.5f, FaceMath.tapSpacing(new float[]{2f, 0f, 0f, 0f}), EPS); // 0.5 frame px per face px
    }

    @Test public void lostFacesFadeOut() {
        assertEquals(1f, FaceMath.faceWeight(0f, 0f, 100f, 1f), EPS);
        assertEquals(0f, FaceMath.faceWeight(0f, 0f, 400f, 1f), EPS);
    }

    @Test public void channelsFirstIsTransposed() {
        float[] cf = {1, 2, 3, 10, 20, 30};     // 2 channels, 3 anchors
        float[] rm = FaceMath.channelsFirstToRowMajor(cf, 3, 2);
        assertEquals(1f, rm[0], 0f); assertEquals(10f, rm[1], 0f); assertEquals(2f, rm[2], 0f); assertEquals(30f, rm[5], 0f);
    }

    @Test public void extrapolationFollowsMotionAndIsCapped() {
        float[] last = {1f, 0f, 10f, 0f}, prev = {1f, 0f, 0f, 0f};
        assertEquals(15f, FaceMath.extrapolate(last, prev, 100, 0, 150, 1000)[2], EPS);
        assertEquals(12f, FaceMath.extrapolate(last, prev, 100, 0, 150, 20)[2], EPS);     // capped
        assertEquals(5f, FaceMath.extrapolate(last, prev, 100, 0, 50, 1000)[2], EPS);     // between detections: interpolates
        assertEquals(0f, FaceMath.extrapolate(last, prev, 100, 0, -500, 1000)[2], EPS);  // never before the previous detection
        assertSame(last, FaceMath.extrapolate(last, null, 100, 0, 150, 1000));
    }

    @Test public void weightFadesWithAgeAndMotion() {
        assertEquals(1f, FaceMath.faceWeight(0f, 0f, 0f, 1f), EPS);
        assertEquals(1f, FaceMath.faceWeight(200f, 0f, 0f, 1f), EPS);
        assertEquals(0f, FaceMath.faceWeight(600f, 0f, 0f, 1f), EPS);
        assertEquals(0.35f, FaceMath.faceWeight(0f, 0.5f, 0f, 1f), EPS);
        assertTrue(FaceMath.faceWeight(400f, 0.05f, 0f, 1f) < FaceMath.faceWeight(400f, 0f, 0f, 1f));
    }

    @Test public void rigidMotionHasNoResidualButMouthMotionDoes() {
        float[] a = framePointsFor(new float[]{0.5f, 0.1f, 5f, 7f});
        float[] b = framePointsFor(new float[]{0.55f, 0.15f, 9f, 3f});     // moved, rotated, zoomed
        float[] self = FaceMath.fitSimilarity(a, b);
        assertEquals(0f, FaceMath.residual(self, a, b), 0.05f);
        float[] c = b.clone(); c[7] += 8f; c[9] += 8f;                       // mouth corners drop
        float[] self2 = FaceMath.fitSimilarity(a, c);
        assertTrue(FaceMath.residual(self2, a, c) > 1f);
    }

    @Test public void maskGrowsWithInventionAndStaysInsideTheCrop() {
        float[] small = FaceMath.maskRadii(0f), big = FaceMath.maskRadii(1f);
        assertTrue(big[0] > small[0] && big[1] >= small[1]);   // vertical is capped by the texture
        assertEquals(190f, small[0], EPS);
        assertEquals(240f, big[0], EPS);
        float[] rect = FaceMath.maskRect(1f);
        assertTrue(rect[0] >= 0f && rect[2] <= FaceMath.FACE);   // the sideways extent never leaves the 512 crop
        assertTrue(rect[1] < rect[3]);
    }

    /** Past the texture edge the sampler repeats the last row or column, which draws streaks; the old mask reached y=532 at full invention. */
    @Test public void maskNeverReachesPastTheTextureAtAnyInvention() {
        for (float rep = 0f; rep <= 1.001f; rep += 0.1f) {
            float[] r = FaceMath.maskRadii(rep);
            assertTrue("bottom at rep " + rep, FaceMath.MASK_CY + r[1] <= FaceMath.FACE - 2f);
            assertTrue("top at rep " + rep, FaceMath.MASK_CY - r[1] >= 2f);
            assertTrue("sides at rep " + rep, FaceMath.MASK_CX + r[0] <= FaceMath.FACE - 2f && FaceMath.MASK_CX - r[0] >= 2f);
        }
    }

    @Test public void passStrengthsTradeReplaceForExtraDetail() {
        float[] none = FaceMath.passStrengths(0.8f, 0f, 1f);
        assertEquals(0f, none[0], EPS);                 // no invention: only the detail pass
        assertEquals(0.8f, none[1], EPS);
        float[] full = FaceMath.passStrengths(1f, 1f, 1f);
        assertEquals(1f, full[0], EPS);                 // full replacement
        assertEquals(0.25f, full[1], EPS);              // plus a quarter of the extra detail
        float[] stale = FaceMath.passStrengths(1f, 1f, 0.5f);
        assertEquals(0.5f, stale[0], EPS);              // everything fades with age
    }

    @Test public void probabilityNoiseFromHalfPrecisionIsNotTreatedAsLogits() {
        final int n = 80 * 80;
        float[] cls = new float[n], obj = new float[n], bbox = new float[n * 4], kps = new float[n * 10];
        java.util.Arrays.fill(cls, 0.001f); java.util.Arrays.fill(obj, 0.001f);
        cls[0] = -0.002f; obj[1] = 1.003f;                 // out-of-range noise, still probabilities
        cls[100] = 0.9f; obj[100] = 0.95f;                  // the one real face
        List<float[]> out = new ArrayList<>();
        FaceMath.decodeStride(cls, obj, bbox, kps, 8, FaceMath.DET, 0.5f, out);
        assertEquals(1, out.size());                        // before the fix a sigmoid made every anchor score 0.5
        assertTrue(!FaceMath.needsSigmoid(cls) && FaceMath.needsSigmoid(new float[]{-4f, 0.2f}));
    }
}
