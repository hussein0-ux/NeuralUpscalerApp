package com.neuralupscaler.app;

import static org.junit.Assert.*;

import org.junit.Test;

public class DepthInputTest {
    private static final int PIXELS = DepthInput.WIDTH * DepthInput.HEIGHT;

    private static byte[] rgba() { return new byte[PIXELS * 4]; }

    private static void paint(byte[] rgba, int x, int y, int r, int g, int b, int a) {
        int i = (y * DepthInput.WIDTH + x) * 4;
        rgba[i] = (byte) r; rgba[i + 1] = (byte) g; rgba[i + 2] = (byte) b; rgba[i + 3] = (byte) a;
    }

    @Test public void sizeMatchesTheFixedModel() {
        assertEquals(518, DepthInput.WIDTH);
        assertEquals(294, DepthInput.HEIGHT);
        assertEquals(3 * PIXELS, DepthInput.LENGTH);
    }

    @Test public void writesPlanesInRgbOrderWithImageNetNormalisation() {
        byte[] in = rgba();
        paint(in, 5, 7, 255, 128, 0, 255);
        float[] out = new float[DepthInput.LENGTH];
        DepthInput.fromRgba(in, out);
        int p = 7 * DepthInput.WIDTH + 5;
        assertEquals((1f - 0.485f) / 0.229f, out[p], 1e-6f);
        assertEquals((128f / 255f - 0.456f) / 0.224f, out[PIXELS + p], 1e-6f);
        assertEquals((0f - 0.406f) / 0.225f, out[2 * PIXELS + p], 1e-6f);
    }

    @Test public void keepsRowOrderAndIgnoresAlpha() {
        byte[] in = rgba();
        paint(in, DepthInput.WIDTH - 1, DepthInput.HEIGHT - 1, 255, 255, 255, 0);
        float[] out = new float[DepthInput.LENGTH];
        DepthInput.fromRgba(in, out);
        assertEquals((0f - 0.485f) / 0.229f, out[0], 1e-6f);
        assertEquals((1f - 0.485f) / 0.229f, out[PIXELS - 1], 1e-6f);
    }

    @Test public void thumbnailIsLuminanceInPictureOrder() {
        byte[] in = rgba();
        for (int y = 0; y < DepthInput.HEIGHT / 2; y++)
            for (int x = 0; x < DepthInput.WIDTH; x++) paint(in, x, y, 255, 255, 255, 255);
        float[] thumb = DepthInput.thumbnail(in);
        assertEquals(ParallaxMath.THUMB_W * ParallaxMath.THUMB_H, thumb.length);
        assertEquals(1f, thumb[0], 1e-4f);
        assertEquals(0f, thumb[thumb.length - 1], 1e-4f);
    }

    @Test(expected = IllegalArgumentException.class) public void rejectsAWrongInputSize() {
        DepthInput.fromRgba(new byte[16], new float[DepthInput.LENGTH]);
    }

    @Test(expected = IllegalArgumentException.class) public void rejectsAWrongOutputSize() {
        DepthInput.fromRgba(rgba(), new float[16]);
    }
}
