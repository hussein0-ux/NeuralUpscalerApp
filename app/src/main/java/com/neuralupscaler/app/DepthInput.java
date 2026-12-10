package com.neuralupscaler.app;

/** Turns an RGBA frame already scaled to the depth model's size into its input tensor. Free of Android so it can be unit tested. */
public final class DepthInput {
    private DepthInput() {}

    /** Must match tools/parallax/fix_depth_model.py. */
    public static final int WIDTH = 392, HEIGHT = 224;
    public static final int LENGTH = 3 * WIDTH * HEIGHT;

    // ImageNet statistics, which Depth Anything was trained with. One table per channel avoids a division per pixel.
    private static final float[] RED = table(0.485f, 0.229f), GREEN = table(0.456f, 0.224f), BLUE = table(0.406f, 0.225f);

    private static float[] table(float mean, float std) {
        float[] values = new float[256];
        for (int i = 0; i < 256; i++) values[i] = (i / 255f - mean) / std;
        return values;
    }

    /** Writes planar (channel-first) RGB. Rows stay in the order given, so pass the picture top row first. Alpha is ignored. */
    public static void fromRgba(byte[] rgba, float[] out) {
        int pixels = WIDTH * HEIGHT;
        if (rgba.length != pixels * 4 || out.length != LENGTH) throw new IllegalArgumentException("size mismatch");
        for (int p = 0; p < pixels; p++) {
            out[p] = RED[rgba[p * 4] & 0xff];
            out[pixels + p] = GREEN[rgba[p * 4 + 1] & 0xff];
            out[2 * pixels + p] = BLUE[rgba[p * 4 + 2] & 0xff];
        }
    }
}
