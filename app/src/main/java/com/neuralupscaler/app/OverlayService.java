package com.neuralupscaler.app;

import android.app.Notification;
import android.app.NotificationChannel;
import android.app.NotificationManager;
import android.app.PendingIntent;
import android.app.Service;
import android.content.Intent;
import android.content.pm.ServiceInfo;
import android.content.res.Configuration;
import android.graphics.Color;
import android.graphics.PixelFormat;
import android.graphics.Rect;
import android.graphics.drawable.Icon;
import android.hardware.display.DisplayManager;
import android.hardware.display.VirtualDisplay;
import android.media.projection.MediaProjection;
import android.media.projection.MediaProjectionManager;
import android.opengl.GLSurfaceView;
import android.os.Handler;
import android.os.IBinder;
import android.os.Looper;
import android.view.Gravity;
import android.view.Surface;
import android.view.View;
import android.view.ViewGroup;
import android.view.WindowManager;
import android.widget.FrameLayout;
import android.widget.TextView;

/**
 * Experimental game overlay: captures one app's screen, runs the frames through the upscaling renderer, and draws the
 * result over the game in a click-through window. Meant for measuring what is possible, not as a finished feature.
 */
public final class OverlayService extends Service implements UpscaleRenderer.Callback {
    static final String EXTRA_CODE = "code", EXTRA_DATA = "data", EXTRA_SCALE = "scale";
    private static final String ACTION_STOP = "stop", ACTION_TOGGLE = "toggle";
    private static final String CHANNEL = "overlay";
    private static final int NOTIFICATION_ID = 41;
    private static final long HUD_INTERVAL_MS = 500;

    private final Handler main = new Handler(Looper.getMainLooper());
    private WindowManager windowManager;
    private FrameLayout root;
    private GLSurfaceView glView;
    private TextView hud;
    private UpscaleRenderer renderer;
    private MediaProjection projection;
    private VirtualDisplay display;
    private HeatWatch heatWatch;
    private String heatLine = "";
    private int scalePercent = 100, captureW, captureH, dpi;
    private boolean userHidden, capturedAppVisible = true, stopping;

    private final Runnable hudTick = new Runnable() {
        @Override public void run() {
            if (renderer != null && hud != null) {
                String pacing = renderer.diagReport("").split("\n")[0];
                hud.setText(OverlayGeometry.hud(pacing, renderer.captureLagMs) + "\n" + OverlayGeometry.status(
                        renderer.framesIn, renderer.framesDrawn, captureW, captureH, display != null, capturedAppVisible) + heatLine);
            }
            main.postDelayed(this, HUD_INTERVAL_MS);
        }
    };

    @Override public IBinder onBind(Intent intent) { return null; }

    @Override public int onStartCommand(Intent intent, int flags, int startId) {
        String action = intent == null ? null : intent.getAction();
        if (ACTION_STOP.equals(action)) { stopSelf(); return START_NOT_STICKY; }
        if (ACTION_TOGGLE.equals(action)) { userHidden = !userHidden; applyVisibility(); return START_NOT_STICKY; }
        if (projection != null || intent == null) return START_NOT_STICKY;   // already running, or restarted without a capture permission

        scalePercent = intent.getIntExtra(EXTRA_SCALE, 100);
        startForeground(NOTIFICATION_ID, buildNotification(), ServiceInfo.FOREGROUND_SERVICE_TYPE_MEDIA_PROJECTION);
        try {
            MediaProjectionManager manager = getSystemService(MediaProjectionManager.class);
            projection = manager.getMediaProjection(intent.getIntExtra(EXTRA_CODE, 0), (Intent) intent.getParcelableExtra(EXTRA_DATA));
        } catch (RuntimeException e) {
            stopSelf();
            return START_NOT_STICKY;
        }
        if (projection == null) { stopSelf(); return START_NOT_STICKY; }
        projection.registerCallback(new MediaProjection.Callback() {
            @Override public void onStop() { stopSelf(); }
            @Override public void onCapturedContentVisibilityChanged(boolean visible) {   // Android 14+, when one app is shared
                capturedAppVisible = visible;
                applyVisibility();
            }
        }, main);
        showOverlay();
        return START_NOT_STICKY;
    }

    private void showOverlay() {
        windowManager = getSystemService(WindowManager.class);
        dpi = getResources().getConfiguration().densityDpi;
        updateCaptureSize();

        glView = new GLSurfaceView(this);
        glView.setEGLContextClientVersion(3);
        renderer = new UpscaleRenderer(this, glView, this);
        glView.setRenderer(renderer);   // first: the setters below ask for a render, which needs the GL thread
        renderer.setCaptureSize(captureW, captureH);
        renderer.setMode(UpscaleRenderer.MODE_GSR);
        applyLook(LookSettings.from(getSharedPreferences("settings", MODE_PRIVATE).getAll()));
        glView.setRenderMode(GLSurfaceView.RENDERMODE_WHEN_DIRTY);

        hud = new TextView(this);
        hud.setTextColor(Color.WHITE);
        hud.setBackgroundColor(0x99000000);
        hud.setTextSize(11);
        hud.setPadding(12, 6, 12, 6);

        root = new FrameLayout(this);
        root.addView(glView, new FrameLayout.LayoutParams(ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.MATCH_PARENT));
        root.addView(hud, new FrameLayout.LayoutParams(ViewGroup.LayoutParams.WRAP_CONTENT, ViewGroup.LayoutParams.WRAP_CONTENT, Gravity.TOP | Gravity.START));

        WindowManager.LayoutParams params = new WindowManager.LayoutParams(
                ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.MATCH_PARENT,
                WindowManager.LayoutParams.TYPE_APPLICATION_OVERLAY,
                WindowManager.LayoutParams.FLAG_NOT_FOCUSABLE | WindowManager.LayoutParams.FLAG_NOT_TOUCHABLE
                        | WindowManager.LayoutParams.FLAG_LAYOUT_IN_SCREEN | WindowManager.LayoutParams.FLAG_LAYOUT_NO_LIMITS,
                PixelFormat.TRANSLUCENT);
        params.alpha = OverlayGeometry.PASS_THROUGH_ALPHA;   // above this Android blocks taps from reaching the game
        params.gravity = Gravity.TOP | Gravity.START;
        params.layoutInDisplayCutoutMode = WindowManager.LayoutParams.LAYOUT_IN_DISPLAY_CUTOUT_MODE_ALWAYS;
        windowManager.addView(root, params);
        main.post(hudTick);
        heatWatch = new HeatWatch(this, level -> {
            renderer.setHeat(level);
            heatLine = level == HeatGuard.NORMAL ? "" : "\n" + HeatGuard.message(level);
        });
        heatWatch.start();
    }

    /** The player's saved look, read once when the overlay starts. */
    private void applyLook(LookSettings s) {
        renderer.setSharpness(s.sharp);
        renderer.setLook(s.lut, s.clarity, s.vibrance, s.aa, s.dither, s.detail, s.denoise, s.grain);
        renderer.setClean(s.deband, s.temporal, s.deblock);
        renderer.setLut(s.lutA, s.lutB, s.blend, false);
        renderer.setGrade(s.saturation, s.luminance);
        renderer.setSkin(s.skin);
        renderer.setCas(s.cas);
        renderer.setFx(s.fx);
    }

    private void updateCaptureSize() {
        Rect bounds = windowManager.getMaximumWindowMetrics().getBounds();
        int[] size = OverlayGeometry.captureSize(bounds.width(), bounds.height(), scalePercent);
        captureW = size[0];
        captureH = size[1];
    }

    /** Called on the GL thread when the renderer's input surface exists. */
    @Override public void onSurfaceReady(final Surface surface) {
        main.post(() -> {
            if (projection == null) return;
            if (display != null) {
                display.setSurface(surface);   // a capture session may only create one virtual display, so reuse it
            } else {
                display = projection.createVirtualDisplay("game-overlay", captureW, captureH, dpi,
                        DisplayManager.VIRTUAL_DISPLAY_FLAG_AUTO_MIRROR, surface, null, main);
            }
        });
    }

    @Override public void onGlInfo(boolean gsrSupported, String rendererName, String gsrError) { }

    @Override public void onConfigurationChanged(Configuration newConfig) {   // the game rotated
        super.onConfigurationChanged(newConfig);
        if (display == null || windowManager == null) return;
        updateCaptureSize();
        display.resize(captureW, captureH, dpi);
        renderer.setCaptureSize(captureW, captureH);
    }

    private void applyVisibility() {
        if (root != null) root.setVisibility(!userHidden && capturedAppVisible ? View.VISIBLE : View.INVISIBLE);
    }

    private Notification buildNotification() {
        NotificationManager manager = getSystemService(NotificationManager.class);
        manager.createNotificationChannel(new NotificationChannel(CHANNEL, "Game overlay", NotificationManager.IMPORTANCE_LOW));
        return new Notification.Builder(this, CHANNEL)
                .setSmallIcon(android.R.drawable.ic_menu_view)
                .setContentTitle("Game overlay running")
                .setContentText("Use the buttons to hide it for a comparison, or stop it.")
                .setOngoing(true)
                .addAction(new Notification.Action.Builder(Icon.createWithResource(this, android.R.drawable.ic_menu_view), "Show / hide", action(ACTION_TOGGLE)).build())
                .addAction(new Notification.Action.Builder(Icon.createWithResource(this, android.R.drawable.ic_menu_close_clear_cancel), "Stop", action(ACTION_STOP)).build())
                .build();
    }

    private PendingIntent action(String name) {
        Intent intent = new Intent(this, OverlayService.class).setAction(name);
        return PendingIntent.getService(this, name.hashCode(), intent, PendingIntent.FLAG_IMMUTABLE | PendingIntent.FLAG_UPDATE_CURRENT);
    }

    @Override public void onDestroy() {
        if (!stopping) {
            stopping = true;
            main.removeCallbacks(hudTick);
            if (heatWatch != null) heatWatch.stop();
            if (display != null) display.release();
            if (projection != null) projection.stop();
            if (root != null && windowManager != null) {
                try { windowManager.removeView(root); } catch (RuntimeException ignored) { }
            }
            stopForeground(STOP_FOREGROUND_REMOVE);
        }
        super.onDestroy();
    }
}
