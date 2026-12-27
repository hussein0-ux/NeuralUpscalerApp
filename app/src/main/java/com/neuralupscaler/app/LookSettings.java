package com.neuralupscaler.app;

import java.util.Map;

/** The player's saved look settings in the units the renderer takes. Free of Android so it can be unit tested. */
final class LookSettings {
    final String lutA, lutB;
    final float sharp, lut, blend, clarity, vibrance, aa, dither, detail, denoise, grain, deband, temporal, deblock, saturation, luminance, skin, cas;

    /** Saved keys of the screen-space effects, in the order the renderer takes them. */
    static final String[] FX_KEYS = {"bloomPct", "rainPct", "fogPct", "reliefPct", "glossPct", "reflectPct"};
    final float[] fx = new float[FX_KEYS.length];

    private LookSettings(Map<String, ?> p) {
        for (int i = 0; i < fx.length; i++) fx[i] = pct(p, FX_KEYS[i], 0);
        lutA = text(p, "lutKeyA");
        lutB = text(p, "lutKeyB");
        sharp = pct(p, "sharp", 80);
        lut = pct(p, "lutPct", 100);
        blend = pct(p, "blendPct", 0);
        clarity = pct(p, "clarityPct", 0);
        vibrance = pct(p, "vibrancePct", 0);
        aa = pct(p, "aaPct", 0);
        dither = pct(p, "ditherPct", 0);
        detail = pct(p, "detailPct", 0);
        denoise = pct(p, "denoisePct", 0);
        grain = pct(p, "grainPct", 0);
        deband = pct(p, "debandPct", 0);
        temporal = pct(p, "temporalPct", 0);
        deblock = pct(p, "deblockPct", 0);
        saturation = pct(p, "satPct", 50) * 2f;
        luminance = pct(p, "lumPct", 50) * 2f - 1f;
        skin = pct(p, "skinPct", 0);
        cas = pct(p, "casPct", 0);
    }

    static LookSettings from(Map<String, ?> prefs) { return new LookSettings(prefs); }

    private static String text(Map<String, ?> p, String key) {
        Object v = p.get(key);
        return v instanceof String && !((String) v).isEmpty() ? (String) v : null;
    }

    private static float pct(Map<String, ?> p, String key, int fallback) {
        Object v = p.get(key);
        return (v instanceof Integer ? (Integer) v : fallback) / 100f;
    }
}
