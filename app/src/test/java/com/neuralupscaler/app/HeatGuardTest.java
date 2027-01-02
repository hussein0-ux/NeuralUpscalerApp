package com.neuralupscaler.app;

import static org.junit.Assert.assertEquals;

import org.junit.Test;

/** Heat acts at once, cooling gives back one step per calm minute. Status 2 = moderate, 3 = severe. */
public class HeatGuardTest {
    private final HeatGuard guard = new HeatGuard();
    private long t = 1_000;

    /** One reading every 2 s, as HeatWatch takes them; returns the level after the last. */
    private int feed(int seconds, int status, float headroom) {
        int level = -1;
        for (int i = 0; i < seconds / 2; i++, t += 2_000) level = guard.update(status, headroom, t);
        return level;
    }

    @Test public void aCoolPhoneChangesNothing() {
        assertEquals(0, feed(10, 0, 0.5f));
        assertEquals(0, feed(10, 1, Float.NaN));     // light throttling, no headroom reported
    }

    @Test public void warmSwitchesOffEffectsAndHotSwitchesOffAiAtOnce() {
        assertEquals(1, feed(2, 2, Float.NaN));
        assertEquals(2, feed(2, 3, Float.NaN));
        HeatGuard byHeadroom = new HeatGuard();
        assertEquals(1, byHeadroom.update(0, 0.92f, 0));
        assertEquals(2, byHeadroom.update(0, 1.03f, 2_000));
    }

    @Test public void comesBackOneStepPerCalmMinute() {
        feed(2, 3, Float.NaN);
        assertEquals(2, feed(58, 0, 0.5f));
        assertEquals(1, feed(6, 0, 0.5f));
        assertEquals(1, feed(54, 0, 0.5f));
        assertEquals(0, feed(10, 0, 0.5f));
    }

    @Test public void aWarmBlipRestartsTheCoolDown() {
        feed(2, 2, Float.NaN);
        feed(40, 0, 0.5f);
        feed(2, 2, Float.NaN);
        assertEquals(1, feed(58, 0, 0.5f));
    }

    @Test public void startsOverAfterNotBeingWatched() {
        feed(2, 3, Float.NaN);
        t += 600_000;                                 // the app sat in the background
        assertEquals(0, guard.update(0, 0.5f, t));
    }
}
