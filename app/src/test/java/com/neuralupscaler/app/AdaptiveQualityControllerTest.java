package com.neuralupscaler.app;

import org.junit.Test;
import static org.junit.Assert.*;

public class AdaptiveQualityControllerTest {
    @Test public void candidatesAreDescendingAndAspectPreserving() {
        int[][] sizes = AdaptiveQualityController.candidateSizes(3840, 2160);
        assertTrue(sizes.length >= 2);
        for (int i = 1; i < sizes.length; i++) {
            assertTrue(sizes[i][0] * sizes[i][1] <= sizes[i - 1][0] * sizes[i - 1][1]);
        }
        for (int[] size : sizes) {
            assertEquals(0, size[0] % 4);
            assertEquals(0, size[1] % 2);
            assertTrue(size[0] >= 480 && size[1] >= 270);
            assertEquals(16f / 9f, (float) size[0] / size[1], 0.02f);
        }
    }

    @Test public void invalidDimensionsReturnNoCandidates() {
        assertEquals(0, AdaptiveQualityController.candidateSizes(0, 1080).length);
    }
}
