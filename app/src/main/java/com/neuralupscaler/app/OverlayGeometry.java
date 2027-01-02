package com.neuralupscaler.app;

import java.util.Locale;

/** Sizes and status text for the game overlay. Free of Android so it can be unit tested. */
public final class OverlayGeometry {
    private OverlayGeometry() {}

    /**
     * Window opacity of the overlay. Android 12 and newer drop touches that pass through another app's overlays when
     * their combined opacity is above 0.8. The GLSurfaceView has its own layer on top of the window's, so both count:
     * 1 - (1 - 0.55)^2 = 0.7975.
     */
    public static final float PASS_THROUGH_ALPHA = 0.55f;

    /** Capture size as a percentage of the screen, rounded down to even numbers. Returns {width, height}. */
    public static int[] captureSize(int screenW, int screenH, int percent) {
        int pct = Math.max(25, Math.min(100, percent));
        return new int[]{even(screenW * pct / 100), even(screenH * pct / 100)};
    }

    private static int even(int value) { return Math.max(2, value & ~1); }

    /** Where captured frames stop: none arriving, or arriving but not drawn. */
    public static String status(int framesIn, int framesDrawn, int w, int h, boolean capturing, boolean appVisible) {
        return "in " + framesIn + " drawn " + framesDrawn + " | " + w + "x" + h
                + " | capture " + (capturing ? "on" : "starting") + " | app " + (appVisible ? "visible" : "hidden");
    }

    /** Two lines for the on-screen status: the frame pacing summary and the capture-to-draw delay. */
    public static String hud(String pacing, float lagMs) {
        String lag = lagMs > 0f && lagMs < 5000f ? String.format(Locale.US, "lag %.1f ms", lagMs) : "lag n/a";
        return pacing + "\n" + lag;
    }
}
