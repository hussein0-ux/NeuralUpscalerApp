package com.neuralupscaler.app;

/** Decides when a shader preset is too slow to keep up: the average over a window exceeds the frame budget. */
public final class ShaderBudget {
    private final float limitMs;
    private final int warmup, window;
    private int seen, n;
    private float sum, average;

    public ShaderBudget(float limitMs, int warmup, int window) {
        this.limitMs = limitMs; this.warmup = warmup; this.window = window;
    }

    /** Adds one frame's time. True when a full window has just averaged over the limit. */
    public boolean add(float ms) {
        if (seen < warmup) { seen++; return false; }
        sum += ms;
        if (++n < window) return false;
        average = sum / n;
        sum = 0f; n = 0;
        return average > limitMs;
    }

    public float averageMs() { return average; }

    public void reset() { seen = 0; n = 0; sum = 0f; average = 0f; }
}
