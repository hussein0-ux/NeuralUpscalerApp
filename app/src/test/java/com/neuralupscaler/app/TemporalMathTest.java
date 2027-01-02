package com.neuralupscaler.app;

import static org.junit.Assert.*;

import org.junit.Test;

public class TemporalMathTest {
    private static final float EPS = 1e-4f;

    @Test public void smoothstepClampsAndIsHalfwayInTheMiddle() {
        assertEquals(0f, TemporalMath.smoothstep(0.15f, 0.40f, 0.0f), EPS);
        assertEquals(1f, TemporalMath.smoothstep(0.15f, 0.40f, 1.0f), EPS);
        assertEquals(0.5f, TemporalMath.smoothstep(0.15f, 0.40f, 0.275f), EPS);
    }

    @Test public void consistentFlowIsFullyTrusted() {
        // forward flow at the matched pixel exactly undoes the backward flow
        assertEquals(1f, TemporalMath.confidence(-3f, 2f, 3f, -2f), EPS);
    }

    @Test public void flowThatDisagreesIsNotTrusted() {
        assertEquals(0f, TemporalMath.confidence(5f, 0f, 5f, 0f), EPS);
    }

    @Test public void confidenceFallsAsTheFlowErrorGrows() {
        // 1.0 px and 1.5 px of disagreement, both inside the fall-off range for this speed
        float small = TemporalMath.confidence(-1f, 0f, 2.0f, 0f);
        float large = TemporalMath.confidence(-1f, 0f, 2.5f, 0f);
        assertTrue(small > large);
        assertTrue(small < 1f && large > 0f);
    }

    @Test public void fastMotionAllowsMoreErrorThanSlowMotion() {
        // the same 1 px mismatch matters less when the pixel moved 20 px
        assertTrue(TemporalMath.confidence(-20f, 0f, 21f, 0f) > TemporalMath.confidence(-1f, 0f, 2f, 0f));
    }

    @Test public void weightMatchesTheExistingStaticBlendWhenFlowIsTrusted() {
        // the shader's current weight: temporal * 0.85 * exp(-d^2 * 555.5556) * (1 - smoothstep(0.15, 0.40, sad))
        assertEquals(0.85f, TemporalMath.weight(1f, 1f, 0f, 0f), EPS);
        assertEquals(0.85f * (float) Math.exp(-0.5), TemporalMath.weight(1f, 1f, 0.03f, 0f), 1e-3f);
        assertEquals(0.5f * 0.85f, TemporalMath.weight(0.5f, 1f, 0f, 0f), EPS);
    }

    @Test public void weightIsZeroWhenAnyGateIsClosed() {
        assertEquals(0f, TemporalMath.weight(0f, 1f, 0f, 0f), EPS);   // slider off
        assertEquals(0f, TemporalMath.weight(1f, 0f, 0f, 0f), EPS);   // flow not trusted
        assertEquals(0f, TemporalMath.weight(1f, 1f, 0.2f, 0f), EPS); // colours disagree
        assertEquals(0f, TemporalMath.weight(1f, 1f, 0f, 0.5f), EPS); // patch does not match
    }

    @Test public void thereIsOnlyOneBlendAndItNeverExceedsTheExistingCap() {
        for (float t = 0f; t <= 1f; t += 0.25f)
            for (float c = 0f; c <= 1f; c += 0.25f)
                for (float d = 0f; d <= 0.1f; d += 0.02f)
                    for (float s = 0f; s <= 0.5f; s += 0.1f)
                        assertTrue(TemporalMath.weight(t, c, d, s) <= 0.85f * t + EPS);
    }

    @Test public void flowGridPixelsBecomeUvOffsets() {
        assertEquals(0.5f + 8f / 160f, TemporalMath.warpU(0.5f, 8f, 160), EPS);
        assertEquals(0.25f - 3f / 90f, TemporalMath.warpV(0.25f, -3f, 90, false), EPS);
    }

    @Test public void aBottomUpFramebufferFlipsTheVerticalFlow() {
        assertEquals(0.25f + 3f / 90f, TemporalMath.warpV(0.25f, -3f, 90, true), EPS);
    }
}
