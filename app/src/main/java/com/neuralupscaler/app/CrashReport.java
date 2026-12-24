package com.neuralupscaler.app;

import java.io.File;
import java.io.FileInputStream;
import java.io.FileOutputStream;
import java.io.IOException;
import java.io.PrintWriter;
import java.io.StringWriter;
import java.nio.charset.StandardCharsets;

/** Why the app last died, as text. Free of Android so it can be unit tested. */
final class CrashReport {
    private CrashReport() {}

    private static final int MAX_TRACE = 6000;
    /** ActivityManager.RunningAppProcessInfo.IMPORTANCE_VISIBLE: on screen or running a foreground service. */
    private static final int IN_USE = 200;

    /** reason and importance are ApplicationExitInfo values. Returns null when the last exit was not a failure. */
    static String message(int reason, int importance, String description, String trace) {
        String why = null;
        switch (reason) {
            case 4: why = "Java crash"; break;
            case 5: why = "Native crash (graphics driver or AI library)"; break;
            case 6: why = "App froze (not responding)"; break;
            case 7: why = "Failed to start"; break;
            case 9: why = "Android stopped it for using too many resources"; break;
            case 2: if (importance <= IN_USE) why = "Killed by a system signal"; break;
            case 3: if (importance <= IN_USE) why = "Killed for low memory"; break;
            default: break;
        }
        if (why == null && trace == null) return null;
        StringBuilder b = new StringBuilder(why == null ? "Java crash" : why);
        if (description != null && !description.isEmpty()) b.append('\n').append(description);
        if (trace != null) b.append("\n\n").append(trace);
        return b.toString();
    }

    static void save(File file, String thread, Throwable error) {
        StringWriter text = new StringWriter();
        text.write("thread " + thread + "\n");
        error.printStackTrace(new PrintWriter(text, true));
        String s = text.toString();
        // Keep the start (what was thrown) and the end (the root cause).
        if (s.length() > MAX_TRACE) s = s.substring(0, MAX_TRACE / 2) + "\n...\n" + s.substring(s.length() - MAX_TRACE / 2);
        try (FileOutputStream out = new FileOutputStream(file)) {
            out.write(s.getBytes(StandardCharsets.UTF_8));
        } catch (IOException ignored) { }   // the app is already dying
    }

    /** Returns the saved trace and deletes it, or null if there is none. */
    static String take(File file) {
        if (!file.isFile()) return null;
        try (FileInputStream in = new FileInputStream(file)) {
            byte[] data = new byte[(int) file.length()];
            int n = 0, r;
            while (n < data.length && (r = in.read(data, n, data.length - n)) > 0) n += r;
            return new String(data, 0, n, StandardCharsets.UTF_8);
        } catch (IOException e) {
            return null;
        } finally {
            file.delete();
        }
    }
}
