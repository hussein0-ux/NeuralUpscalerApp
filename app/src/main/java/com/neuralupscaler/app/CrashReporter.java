package com.neuralupscaler.app;

import android.app.Activity;
import android.app.ActivityManager;
import android.app.AlertDialog;
import android.app.ApplicationExitInfo;
import android.content.ClipData;
import android.content.ClipboardManager;
import android.content.Context;
import android.content.SharedPreferences;

import java.io.File;
import java.util.List;

/** Records Java crashes and, on the next start, shows why the app died. Nothing leaves the phone. */
final class CrashReporter {
    private CrashReporter() {}

    private static boolean installed;

    private static File file(Context c) { return new File(c.getFilesDir(), "last_crash.txt"); }

    static void install(Context context) {
        if (installed) return;
        installed = true;
        final File target = file(context.getApplicationContext());
        final Thread.UncaughtExceptionHandler next = Thread.getDefaultUncaughtExceptionHandler();
        Thread.setDefaultUncaughtExceptionHandler((thread, error) -> {
            CrashReport.save(target, thread.getName(), error);
            if (next != null) next.uncaughtException(thread, error);
        });
    }

    static void showLast(Activity activity, SharedPreferences prefs) {
        String trace = CrashReport.take(file(activity));
        List<ApplicationExitInfo> exits = activity.getSystemService(ActivityManager.class).getHistoricalProcessExitReasons(null, 0, 1);
        ApplicationExitInfo exit = exits.isEmpty() ? null : exits.get(0);
        if (exit != null && exit.getTimestamp() == prefs.getLong("crashSeen", 0)) exit = null;
        if (exit != null) prefs.edit().putLong("crashSeen", exit.getTimestamp()).apply();
        final String text = exit == null ? CrashReport.message(0, 0, null, trace)
                : CrashReport.message(exit.getReason(), exit.getImportance(), exit.getDescription(), trace);
        if (text == null) return;
        new AlertDialog.Builder(activity)
                .setTitle("The app closed unexpectedly")
                .setMessage(text)
                .setPositiveButton("Copy", (d, w) -> activity.getSystemService(ClipboardManager.class)
                        .setPrimaryClip(ClipData.newPlainText("crash report", text)))
                .setNegativeButton("Close", null)
                .show();
    }
}
