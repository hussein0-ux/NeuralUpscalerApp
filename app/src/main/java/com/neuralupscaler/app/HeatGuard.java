package com.neuralupscaler.app;

/**
 * How much to switch off as the phone heats up: nothing, the effects, or the effects and AI upscaling.
 * Hotter readings act at once; a level is left one step at a time, after a calm minute. Pure, so it can be tested.
 */
final class HeatGuard {
    static final int NORMAL = 0, NO_EFFECTS = 1, NO_AI = 2;
    private static final long COOL_MS = 60_000, STALE_MS = 30_000;
    // android.os.PowerManager.THERMAL_STATUS_MODERATE and _SEVERE
    private static final int MODERATE = 2, SEVERE = 3;

    private int level;
    private long calmSince = -1, seenAt = -1;

    /**
     * @param status   PowerManager.getCurrentThermalStatus()
     * @param headroom PowerManager.getThermalHeadroom(): 1.0 means severe throttling, NaN that the phone does not say
     */
    int update(int status, float headroom, long nowMs) {
        if (seenAt >= 0 && nowMs - seenAt > STALE_MS) { level = NORMAL; calmSince = -1; }   // not watched for a while
        seenAt = nowMs;
        final int now = status >= SEVERE || headroom >= 1f ? NO_AI
                : status >= MODERATE || headroom >= 0.9f ? NO_EFFECTS : NORMAL;
        if (now >= level) { level = now; calmSince = -1; }
        else if (calmSince < 0) calmSince = nowMs;
        else if (nowMs - calmSince >= COOL_MS) { level--; calmSince = -1; }
        return level;
    }

    /** What to tell the user when the level becomes {@code level}. */
    static String message(int level) {
        return level >= NO_AI ? "Phone is hot: effects and AI upscaling are off until it cools"
                : level == NO_EFFECTS ? "Phone is warm: effects are off until it cools"
                : "Phone has cooled: effects are back on";
    }
}
