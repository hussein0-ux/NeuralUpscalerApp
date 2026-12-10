package com.neuralupscaler.app;

import static org.junit.Assert.*;

import org.junit.Test;

public class DepthSmootherTest {
    private static final float[] RISING = {0f, 10f}, FALLING = {10f, 0f};

    @Test public void firstMapPassesThroughNormalised() {
        assertArrayEquals(new byte[]{0, (byte) 255}, new DepthSmoother(2, 0.5f).add(RISING));
    }

    @Test public void laterMapsAreBlendedWithTheHistory() {
        DepthSmoother s = new DepthSmoother(2, 0.5f);
        s.add(RISING);
        assertArrayEquals(new byte[]{(byte) 128, (byte) 128}, s.add(FALLING));
    }

    @Test public void resetDropsTheHistory() {
        DepthSmoother s = new DepthSmoother(2, 0.5f);
        s.add(RISING);
        s.reset();
        assertArrayEquals(new byte[]{(byte) 255, 0}, s.add(FALLING));
    }
}
