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

    private boolean on, relight, resumed;
    private int structure, tone;
    private int strength;
    private volatile DepthRunner runner;
    private TextView status;
    private android.widget.Button saveBtn;

    private void saveReport() {
        final DepthRunner r = runner;
        final String text = Diagnostics.header(activity, prefs.getAll()) + renderer.diagReport(r == null ? "off" : r.getStatus());
        saveBtn.setEnabled(false);
        renderer.captureNextFrame(px -> new Thread(() -> {
            String msg;
            try {
                msg = "Saved to " + (px == null ? Diagnostics.save(activity, text, null, 0, 0, null, 0, 0)
                        : Diagnostics.save(activity, text, px[0], px[1][0], px[1][1], px[2], px[3][0], px[3][1]));
            } catch (Exception e) { msg = "Could not save: " + e.getMessage(); }
            final String shown = msg;
            activity.runOnUiThread(() -> { saveBtn.setEnabled(true); android.widget.Toast.makeText(activity, shown, android.widget.Toast.LENGTH_LONG).show(); });
        }).start());
        view.requestRender();
    }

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
        strength = prefs.getInt("parStrength", 50);
        relight = prefs.getBoolean("relightOn", false);
        structure = prefs.getInt("relightStructure", 25);
        tone = prefs.getInt("relightTone", 25);
    }

    void addTo(ViewGroup parent, int index) {
        LinearLayout box = new LinearLayout(activity);
        box.setOrientation(LinearLayout.VERTICAL);
        box.addView(toggle("Parallax (tilt to look around)", on, v -> {
            on = v;
            prefs.edit().putBoolean("parOn", v).apply();
            refresh();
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
        box.addView(toggle("3D relighting", relight, v -> {
            relight = v;
            prefs.edit().putBoolean("relightOn", v).apply();
            refresh();
        }));
        slider(box, "Structure Intensity", "relightStructure", structure, p -> structure = p);
        slider(box, "Tone Intensity", "relightTone", tone, p -> tone = p);
        box.addView(toggle("Remove interlace combing", prefs.getBoolean("deinterlace", false), v -> {
            prefs.edit().putBoolean("deinterlace", v).apply();
            renderer.setDeinterlace(v);
            view.requestRender();
        }));
        renderer.setDeinterlace(prefs.getBoolean("deinterlace", false));
        box.addView(toggle("Diagnostics", false, v -> { if (v) renderer.resetDiagnostics(); saveBtn.setEnabled(v); }));
        saveBtn = new android.widget.Button(activity);
        saveBtn.setText("Save diagnostic report");
        saveBtn.setEnabled(false);
        saveBtn.setOnClickListener(b -> saveReport());
        box.addView(saveBtn);
        status = new TextView(activity);
        status.setTextSize(12f);
        status.setText("Depth: off");
        box.addView(status);
        parent.addView(box, index);
    }

    private void slider(LinearLayout box, String name, String key, int value, java.util.function.IntConsumer set) {
        final TextView label = new TextView(activity);
        label.setText(name + ": " + value + "%");
        box.addView(label);
        SeekBar bar = new SeekBar(activity);
        bar.setMax(100);
        bar.setProgress(value);
        bar.setOnSeekBarChangeListener(new SeekBar.OnSeekBarChangeListener() {
            @Override public void onProgressChanged(SeekBar s, int p, boolean fromUser) {
                set.accept(p);
                label.setText(name + ": " + p + "%");
                prefs.edit().putInt(key, p).apply();
                apply();
            }
            @Override public void onStartTrackingTouch(SeekBar s) { }
            @Override public void onStopTrackingTouch(SeekBar s) { }
        });
        box.addView(bar);
    }

    private void refresh() {
        if (on || relight) { start(); apply(); } else stop();
    }

    private interface Change { void to(boolean value); }

    private MaterialSwitch toggle(String text, boolean checked, Change change) {
        MaterialSwitch s = new MaterialSwitch(activity);
        s.setText(text);
        s.setChecked(checked);
        s.setOnCheckedChangeListener((b, v) -> change.to(v));
        return s;
    }

    void resume() { resumed = true; if (on || relight) start(); }

    void pause() { resumed = false; stop(); }

    private void start() {
        if (!resumed || runner != null) return;
        Sensor sensor = sensors.getDefaultSensor(Sensor.TYPE_GRAVITY);
        if (sensor == null) sensor = sensors.getDefaultSensor(Sensor.TYPE_ACCELEROMETER);
        head.reset();
        if (sensor != null) sensors.registerListener(this, sensor, SensorManager.SENSOR_DELAY_GAME);
        runner = new DepthRunner(activity, (depth, w, h) -> {
            if (runner != null) {
                renderer.setParallaxDepth(depth, w, h);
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
        renderer.setRelight(relight ? structure / 100f : 0f, relight ? tone / 100f : 0f);
        renderer.setParallax(on ? strength / 100f : 0f, head.x(), head.y(), MAX_SHIFT);
        view.requestRender();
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
