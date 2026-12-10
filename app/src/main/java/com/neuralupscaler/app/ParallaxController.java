package com.neuralupscaler.app;

import android.app.Activity;
import android.content.Context;
import android.content.SharedPreferences;
import android.hardware.Sensor;
import android.hardware.SensorEvent;
import android.hardware.SensorEventListener;
import android.hardware.SensorManager;
import android.opengl.GLSurfaceView;
import android.os.Handler;
import android.os.Looper;
import android.view.Surface;
import android.view.ViewGroup;
import android.widget.LinearLayout;
import android.widget.SeekBar;
import android.widget.TextView;

import com.google.android.material.materialswitch.MaterialSwitch;

/** Parallax controls, tilt sensor and the DepthRunner's lifetime. UI thread, except the depth callback. */
final class ParallaxController implements SensorEventListener {
    private static final float MAX_SHIFT = 0.03f;

    private final Activity activity;
    private final UpscaleRenderer renderer;
    private final GLSurfaceView view;
    private final SharedPreferences prefs;
    private final SensorManager sensors;
    private final Handler handler = new Handler(Looper.getMainLooper());
    private final ParallaxMath.Head head = new ParallaxMath.Head(0.26f, 0.009f, 3f);

    private boolean on, invertY, resumed;
    private volatile boolean flipDepth;
    private int strength;
    private volatile DepthRunner runner;
    private TextView status;

    private final Runnable showStatus = new Runnable() {
        @Override public void run() {
            DepthRunner r = runner;
            if (r == null) return;
            status.setText(r.getStatus() + "\nWorks with GSR, bicubic, bilinear and full-frame or tiled neural models.");
            handler.postDelayed(this, 500);
        }
    };

    ParallaxController(Activity activity, UpscaleRenderer renderer, GLSurfaceView view, SharedPreferences prefs) {
        this.activity = activity;
        this.renderer = renderer;
        this.view = view;
        this.prefs = prefs;
        sensors = (SensorManager) activity.getSystemService(Context.SENSOR_SERVICE);
        on = prefs.getBoolean("parOn", false);
        invertY = prefs.getBoolean("parInvertY", false);
        flipDepth = prefs.getBoolean("parFlipDepth", false);
        strength = prefs.getInt("parStrength", 50);
    }

    void addTo(ViewGroup parent, int index) {
        LinearLayout box = new LinearLayout(activity);
        box.setOrientation(LinearLayout.VERTICAL);
        box.addView(toggle("Parallax (tilt to look around)", on, v -> {
            on = v;
            prefs.edit().putBoolean("parOn", v).apply();
            if (v) start(); else stop();
        }));
        final TextView label = new TextView(activity);
        label.setText("Parallax strength: " + strength + "%");
        box.addView(label);
        SeekBar bar = new SeekBar(activity);
        bar.setMax(100);
        bar.setProgress(strength);
        bar.setOnSeekBarChangeListener(new SeekBar.OnSeekBarChangeListener() {
            @Override public void onProgressChanged(SeekBar s, int p, boolean fromUser) {
                strength = p;
                label.setText("Parallax strength: " + p + "%");
                prefs.edit().putInt("parStrength", p).apply();
                apply();
            }
            @Override public void onStartTrackingTouch(SeekBar s) { }
            @Override public void onStopTrackingTouch(SeekBar s) { }
        });
        box.addView(bar);
        box.addView(toggle("Invert Vertical Tilt", invertY, v -> {
            invertY = v;
            prefs.edit().putBoolean("parInvertY", v).apply();
            apply();
        }));
        box.addView(toggle("Flip Depth Y", flipDepth, v -> {
            flipDepth = v;
            prefs.edit().putBoolean("parFlipDepth", v).apply();
            renderer.clearParallaxDepth();
        }));
        status = new TextView(activity);
        status.setTextSize(12f);
        status.setText("Depth: off");
        box.addView(status);
        parent.addView(box, index);
    }

    private interface Change { void to(boolean value); }

    private MaterialSwitch toggle(String text, boolean checked, Change change) {
        MaterialSwitch s = new MaterialSwitch(activity);
        s.setText(text);
        s.setChecked(checked);
        s.setOnCheckedChangeListener((b, v) -> change.to(v));
        return s;
    }

    void resume() { resumed = true; if (on) start(); }

    void pause() { resumed = false; stop(); }

    private void start() {
        if (!resumed || runner != null) return;
        Sensor sensor = sensors.getDefaultSensor(Sensor.TYPE_GRAVITY);
        if (sensor == null) sensor = sensors.getDefaultSensor(Sensor.TYPE_ACCELEROMETER);
        head.reset();
        if (sensor != null) sensors.registerListener(this, sensor, SensorManager.SENSOR_DELAY_GAME);
        runner = new DepthRunner(activity, (depth, w, h) -> {
            if (runner != null) {
                renderer.setParallaxDepth(flipDepth ? flipRows(depth, w, h) : depth, w, h);
                view.requestRender();
            }
            return kotlin.Unit.INSTANCE;
        });
        renderer.setDepthRunner(runner);
        apply();
        handler.post(showStatus);
    }

    private void stop() {
        sensors.unregisterListener(this);
        handler.removeCallbacks(showStatus);
        renderer.setDepthRunner(null);
        if (runner != null) runner.close();
        runner = null;
        renderer.setParallax(0f, 0f, 0f, MAX_SHIFT);
        renderer.clearParallaxDepth();
        if (status != null) status.setText("Depth: off");
        view.requestRender();
    }

    private void apply() {
        if (runner == null) return;
        renderer.setParallax(strength / 100f, head.x(), invertY ? -head.y() : head.y(), MAX_SHIFT);
        view.requestRender();
    }

    private static byte[] flipRows(byte[] in, int w, int h) {
        byte[] out = new byte[w * h];
        for (int y = 0; y < h; y++) System.arraycopy(in, y * w, out, (h - 1 - y) * w, w);
        return out;
    }

    @Override public void onSensorChanged(SensorEvent e) {
        float x = e.values[0], y = e.values[1], z = e.values[2];
        float sx = x, sy = y;
        switch (activity.getWindowManager().getDefaultDisplay().getRotation()) {
            case Surface.ROTATION_90: sx = -y; sy = x; break;
            case Surface.ROTATION_180: sx = -x; sy = -y; break;
            case Surface.ROTATION_270: sx = y; sy = -x; break;
            default: break;
        }
        head.update((float) Math.atan2(sx, Math.hypot(sy, z)), (float) Math.atan2(sy, z), e.timestamp);
        apply();
    }

    @Override public void onAccuracyChanged(Sensor sensor, int accuracy) { }
}
