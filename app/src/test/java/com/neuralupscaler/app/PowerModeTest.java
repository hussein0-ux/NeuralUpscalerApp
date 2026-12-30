package com.neuralupscaler.app;

import static org.junit.Assert.assertFalse;
import static org.junit.Assert.assertTrue;

import org.junit.Test;

/** Burst costs power and heat, so it is kept only for a real gain, judged by the middle run of each set. */
public class PowerModeTest {
    @Test public void keptWhenClearlyFaster() {
        assertTrue(PowerMode.keepBurst(new float[]{31, 31, 32, 31, 30}, new float[]{27, 28, 28, 27, 28}));
    }

    @Test public void droppedWhenTheGainIsNoise() {
        assertFalse(PowerMode.keepBurst(new float[]{31, 31, 32, 31, 30}, new float[]{30, 31, 30, 31, 30}));
        assertFalse(PowerMode.keepBurst(new float[]{31, 31, 31, 31, 31}, new float[]{33, 33, 33, 33, 33}));
    }

    @Test public void oneStrayRunDecidesNothing() {
        assertFalse(PowerMode.keepBurst(new float[]{90, 31, 31, 31, 31}, new float[]{31, 31, 5, 31, 31}));
    }
}
