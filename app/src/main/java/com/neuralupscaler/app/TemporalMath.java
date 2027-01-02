package com.neuralupscaler.app;

/**
 * Reference maths for the motion-compensated temporal denoise. The shader mirrors these functions, which keeps them testable
 * without a device. Flow is in flow-grid pixels, as FlowEngine returns it.
 *
 * One blend only: the shader replaces its old 3x3 block search with the flow lookup and keeps the single mix below,
 * so a pixel is never blended twice.
 */
public final class TemporalMath {
    private TemporalMath() {}

    /** Largest share of the previous frame in the output; the same 0.85 the current shader uses. */
    public static final float MAX_BLEND = 0.85f;

    // Starting values for the flow trust test. They need tuning on the phone.
    private static final float ERROR_BASE = 0.5f;   // pixels of disagreement always allowed
    private static final float ERROR_SPEED = 0.1f;  // extra allowance per pixel of motion

    public static float smoothstep(float e0, float e1, float x) {
        float t = Math.max(0f, Math.min(1f, (x - e0) / (e1 - e0)));
        return t * t * (3f - 2f * t);
    }

    /**
     * Forward-backward check. (bx, by) is the flow from this pixel back to the previous frame. (fx, fy) is the forward flow
     * sampled where that points. For a good match they cancel. Result 1 = trusted, 0 = occluded or wrong.
     */
    public static float confidence(float fx, float fy, float bx, float by) {
        float error = (float) Math.hypot(fx + bx, fy + by);
        float speed = (float) Math.hypot(bx, by) + (float) Math.hypot(fx, fy);
        float limit = ERROR_BASE + ERROR_SPEED * speed;
        return 1f - smoothstep(limit, 2f * limit, error);
    }

    /**
     * Share of the warped previous frame to mix in. [lumaDiff] is the difference of the neighbourhood luma averages,
     * [sad] the patch difference after the warp, as the current shader measures them.
     */
    public static float weight(float temporal, float confidence, float lumaDiff, float sad) {
        float colour = (float) Math.exp(-lumaDiff * lumaDiff * 555.5556f);
        return temporal * MAX_BLEND * confidence * colour * (1f - smoothstep(0.15f, 0.40f, sad));
    }

    /** Where to read the previous frame: this pixel's uv moved by the backward flow. */
    public static float warpU(float u, float dx, int gridW) { return u + dx / gridW; }

    /** Flow rows run top to bottom. A framebuffer that is bottom-up needs the vertical part flipped. */
    public static float warpV(float v, float dy, int gridH, boolean bottomUp) { return v + (bottomUp ? -dy : dy) / gridH; }
}
