package com.neuralupscaler.app;

import static org.junit.Assert.*;

import org.junit.Test;

public class OverlayGeometryTest {
    @Test public void fullSizeIsTheScreen() {
        assertArrayEquals(new int[]{3120, 1440}, OverlayGeometry.captureSize(3120, 1440, 100));
    }

    @Test public void scalesBothSidesAndKeepsTheAspect() {
        assertArrayEquals(new int[]{1560, 720}, OverlayGeometry.captureSize(3120, 1440, 50));
        assertArrayEquals(new int[]{2340, 1080}, OverlayGeometry.captureSize(3120, 1440, 75));
    }

    @Test public void sizesAreEvenBecauseVideoSurfacesNeedThat() {
        int[] size = OverlayGeometry.captureSize(2341, 1081, 75);
        assertEquals(0, size[0] % 2);
        assertEquals(0, size[1] % 2);
    }

    @Test public void thePercentageIsKeptInASaneRange() {
        assertArrayEquals(new int[]{3120, 1440}, OverlayGeometry.captureSize(3120, 1440, 400));
        assertArrayEquals(new int[]{780, 360}, OverlayGeometry.captureSize(3120, 1440, 1));
    }

    @Test public void aTinyScreenStillGivesAUsableSize() {
        int[] size = OverlayGeometry.captureSize(2, 2, 25);
        assertTrue(size[0] >= 2 && size[1] >= 2);
    }

    @Test public void touchesPassThroughOnlyBelowTheAndroidLimit() {
        // Android 12+ drops touches under overlays whose COMBINED opacity is above 0.8. The overlay is two surfaces,
        // the window and the GLSurfaceView's own layer, both at this alpha.
        float a = OverlayGeometry.PASS_THROUGH_ALPHA;
        assertTrue("combined " + (1 - (1 - a) * (1 - a)), 1 - (1 - a) * (1 - a) <= 0.8f);
        assertTrue(a > 0.5f);
    }

    @Test public void theStatusTextShowsFramePacingAndLag() {
        assertEquals("frames 900 | median gap 16.7 ms\nlag 38.2 ms", OverlayGeometry.hud("frames 900 | median gap 16.7 ms", 38.24f));
    }

    @Test public void anImpossibleLagIsShownAsUnavailable() {
        assertEquals("p\nlag n/a", OverlayGeometry.hud("p", 0f));
        assertEquals("p\nlag n/a", OverlayGeometry.hud("p", -3f));
        assertEquals("p\nlag n/a", OverlayGeometry.hud("p", 90000f));
    }

    @Test public void statusSaysWhereFramesStop() {
        assertEquals("in 0 drawn 0 | 1440x3120 | capture starting | app visible",
                OverlayGeometry.status(0, 0, 1440, 3120, false, true));
        assertEquals("in 7 drawn 3 | 720x1560 | capture on | app hidden",
                OverlayGeometry.status(7, 3, 720, 1560, true, false));
    }
}
