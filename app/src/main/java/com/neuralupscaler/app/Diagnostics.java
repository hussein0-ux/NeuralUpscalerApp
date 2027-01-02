package com.neuralupscaler.app;

import android.content.ContentResolver;
import android.content.ContentValues;
import android.content.Context;
import android.graphics.Bitmap;
import android.net.Uri;
import android.os.Build;
import android.provider.MediaStore;

import java.io.OutputStream;
import java.text.SimpleDateFormat;
import java.util.Arrays;
import java.util.Date;
import java.util.Locale;
import java.util.Map;

/** Frame-pacing statistics and a report saved to Downloads/NeuralUpscaler. Everything stays on the phone until the user shares it. */
final class Diagnostics {
    private static final int KEEP = 900;
    private final long[] gaps = new long[KEEP];
    private int count;
    private long last;
    private long presented;

    /** GL thread. Call once per new decoded frame. */
    synchronized void onNewFrame(long nowNs) {
        if (last != 0) gaps[count++ % KEEP] = nowNs - last;
        last = nowNs;
        presented++;
    }

    synchronized void reset() { count = 0; last = 0; presented = 0; }

    synchronized String pacing() {
        final int n = Math.min(count, KEEP);
        if (n < 10) return "frame pacing: not enough frames yet";
        final long[] s = Arrays.copyOf(gaps, n);
        Arrays.sort(s);
        final double median = s[n / 2] / 1e6, p95 = s[(int) (n * 0.95)] / 1e6, max = s[n - 1] / 1e6;
        int slow = 0;
        for (long g : s) if (g / 1e6 > 1.5 * median) slow++;
        return String.format(Locale.US, "frames %d (last %d) | median gap %.1f ms | p95 %.1f ms | worst %.1f ms | slow frames %d (%.1f%%)",
                presented, n, median, p95, max, slow, 100.0 * slow / n);
    }

    /** Saves the report and, when given, the before and after frames. Any thread but GL. Returns the folder description. */
    static String save(Context ctx, String report, int[] before, int bw, int bh, int[] after, int aw, int ah) throws Exception {
        final String stamp = new SimpleDateFormat("yyyyMMdd-HHmmss", Locale.US).format(new Date());
        write(ctx, "diag-" + stamp + ".txt", "text/plain", out -> out.write(report.getBytes("UTF-8")));
        if (before != null) png(ctx, "diag-" + stamp + "-before.png", before, bw, bh);
        if (after != null) png(ctx, "diag-" + stamp + "-after.png", after, aw, ah);
        return "Downloads/NeuralUpscaler (diag-" + stamp + ")";
    }

    static String header(Context ctx, Map<String, ?> prefs) {
        final StringBuilder b = new StringBuilder("NeuralUpscaler diagnostics\n");
        b.append(Build.MANUFACTURER).append(' ').append(Build.MODEL).append(" | SoC ").append(Build.SOC_MODEL)
                .append(" | Android ").append(Build.VERSION.RELEASE).append(" (API ").append(Build.VERSION.SDK_INT).append(")\n");
        b.append("settings:");
        new java.util.TreeMap<>(prefs).forEach((k, v) -> b.append("\n  ").append(k).append(" = ").append(v));
        return b.append('\n').toString();
    }

    private interface Writer { void to(OutputStream out) throws Exception; }

    private static void png(Context ctx, String name, int[] argb, int w, int h) throws Exception {
        final Bitmap bmp = Bitmap.createBitmap(argb, w, h, Bitmap.Config.ARGB_8888);
        write(ctx, name, "image/png", out -> bmp.compress(Bitmap.CompressFormat.PNG, 100, out));
        bmp.recycle();
    }

    private static void write(Context ctx, String name, String mime, Writer w) throws Exception {
        final ContentResolver cr = ctx.getContentResolver();
        final ContentValues v = new ContentValues();
        v.put(MediaStore.MediaColumns.DISPLAY_NAME, name);
        v.put(MediaStore.MediaColumns.MIME_TYPE, mime);
        v.put(MediaStore.MediaColumns.RELATIVE_PATH, "Download/NeuralUpscaler");
        final Uri uri = cr.insert(MediaStore.Downloads.EXTERNAL_CONTENT_URI, v);
        if (uri == null) throw new IllegalStateException("Could not create " + name);
        try (OutputStream out = cr.openOutputStream(uri)) { w.to(out); }
    }
}
