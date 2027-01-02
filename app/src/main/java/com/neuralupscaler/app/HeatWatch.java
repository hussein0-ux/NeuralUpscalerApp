package com.neuralupscaler.app;

import android.content.Context;
import android.os.Build;
import android.os.Handler;
import android.os.Looper;
import android.os.PowerManager;
import android.os.SystemClock;
import java.util.function.IntConsumer;

/** Reads the phone's temperature every two seconds on the main thread and reports when {@link HeatGuard}'s level changes. */
final class HeatWatch implements Runnable {
    private static final long PERIOD_MS = 2000;   // getThermalHeadroom returns NaN if asked much more than once a second

    private final Handler main = new Handler(Looper.getMainLooper());
    private final PowerManager power;
    private final HeatGuard guard = new HeatGuard();
    private final IntConsumer changed;
    private int level;

    HeatWatch(Context context, IntConsumer changed) {
        power = context.getSystemService(PowerManager.class);
        this.changed = changed;
    }

    void start() { main.removeCallbacks(this); main.post(this); }

    void stop() { main.removeCallbacks(this); }

    @Override public void run() {
        final int status = Build.VERSION.SDK_INT >= 29 ? power.getCurrentThermalStatus() : 0;
        final float headroom = Build.VERSION.SDK_INT >= 30 ? power.getThermalHeadroom(10) : Float.NaN;
        final int now = guard.update(status, headroom, SystemClock.elapsedRealtime());
        if (now != level) { level = now; changed.accept(now); }
        main.postDelayed(this, PERIOD_MS);
    }
}
