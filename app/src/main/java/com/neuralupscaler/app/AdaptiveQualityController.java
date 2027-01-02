package com.neuralupscaler.app;

import java.util.ArrayList;
import java.util.List;

/**
 * Device-independent quality candidates for real-time AI upscaling.
 * MainActivity benchmarks each candidate on the actual device; no chipset whitelist is used.
 */
public final class AdaptiveQualityController {
    private AdaptiveQualityController() {}

    private static final int[] PIXEL_BUDGETS = {
            1280 * 720, // advanced
            960 * 540,  // balanced
            640 * 360,  // lightweight
            480 * 270   // compatibility floor supported by the bundled ArtCNN model
    };

    public static int[][] candidateSizes(int videoW, int videoH) {
        if (videoW <= 0 || videoH <= 0) return new int[0][];
        List<int[]> result = new ArrayList<>();
        for (int budget : PIXEL_BUDGETS) {
            int[] size = OnnxSize.modelSize(videoW, videoH, budget);
            boolean duplicate = false;
            for (int[] existing : result) {
                if (existing[0] == size[0] && existing[1] == size[1]) {
                    duplicate = true;
                    break;
                }
            }
            if (!duplicate) result.add(size);
        }
        return result.toArray(new int[result.size()][]);
    }
}
