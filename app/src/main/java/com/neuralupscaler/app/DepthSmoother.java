package com.neuralupscaler.app;

/** Raw model depth to the renderer's bytes: normalise, blend with earlier maps, forget them on a cut. */
public final class DepthSmoother {
    private final float[] fresh, history;
    private final float weight;
    private boolean empty = true;

    public DepthSmoother(int size, float weight) {
        this.fresh = new float[size];
        this.history = new float[size];
        this.weight = weight;
    }

    /** As add, without rounding to 8 bits. Returns a copy. */
    public float[] addFloats(float[] raw) { add(raw); return history.clone(); }

    public byte[] add(float[] raw) {
        ParallaxMath.normalise(raw, fresh);
        if (empty) System.arraycopy(fresh, 0, history, 0, fresh.length);
        else ParallaxMath.blend(history, fresh, weight);
        empty = false;
        byte[] bytes = new byte[history.length];
        ParallaxMath.toBytes(history, bytes);
        return bytes;
    }

    public void reset() { empty = true; }
}
