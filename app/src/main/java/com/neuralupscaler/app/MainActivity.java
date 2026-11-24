package com.neuralupscaler.app;

import android.content.Intent;
import android.content.SharedPreferences;
import android.content.pm.ActivityInfo;
import android.content.res.Configuration;
import android.database.Cursor;
import android.net.Uri;
import android.opengl.GLSurfaceView;
import android.os.Build;
import android.os.Bundle;
import android.os.Handler;
import android.os.Looper;
import android.provider.OpenableColumns;
import android.util.DisplayMetrics;
import android.view.GestureDetector;
import android.view.Gravity;
import android.view.MotionEvent;
import android.view.Surface;
import android.view.SurfaceHolder;
import android.view.View;
import android.view.ViewGroup;
import android.view.WindowManager;
import android.widget.EditText;
import android.widget.FrameLayout;
import android.widget.LinearLayout;
import android.widget.ScrollView;
import android.widget.TextView;
import android.widget.Toast;

import androidx.activity.result.ActivityResultLauncher;
import androidx.activity.result.contract.ActivityResultContracts;
import androidx.appcompat.app.AppCompatActivity;
import androidx.core.view.WindowCompat;
import androidx.media3.common.AudioAttributes;
import androidx.media3.common.C;
import androidx.media3.common.Format;
import androidx.media3.common.MediaItem;
import androidx.media3.common.MimeTypes;
import androidx.media3.common.PlaybackException;
import androidx.media3.common.Player;
import androidx.media3.common.Tracks;
import androidx.media3.common.TrackSelectionOverride;
import androidx.media3.common.TrackSelectionParameters;
import androidx.media3.common.VideoSize;
import androidx.media3.common.text.Cue;
import androidx.media3.common.text.CueGroup;
import androidx.media3.exoplayer.ExoPlayer;

import com.google.android.material.bottomsheet.BottomSheetBehavior;
import com.google.android.material.bottomsheet.BottomSheetDialog;
import com.google.android.material.button.MaterialButton;
import com.google.android.material.button.MaterialButtonToggleGroup;
import com.google.android.material.chip.Chip;
import com.google.android.material.chip.ChipGroup;
import com.google.android.material.dialog.MaterialAlertDialogBuilder;
import com.google.android.material.materialswitch.MaterialSwitch;
import com.google.android.material.progressindicator.CircularProgressIndicator;
import com.google.android.material.slider.Slider;

import java.util.ArrayList;
import java.util.List;
import java.util.Locale;

public class MainActivity extends AppCompatActivity implements UpscaleRenderer.Callback {

    private static final String SAMPLE_URL = "https://www.w3schools.com/html/mov_bbb.mp4";
    private static final int REQ_VIDEO = 1, REQ_SUBS = 2;
    private static final int[] RES_H = {0, 1080, 1440, 2160, 4320};
    private static final String[] RES_NAMES = {"Screen", "1080p", "1440p", "4K", "8K"};
    private static final float[] SPEEDS = {0.5f, 0.75f, 1f, 1.25f, 1.5f, 2f};
    private static final String[] ASPECTS = {"Fit", "Fill", "Stretch"};
    private static final String[] MODE_NAMES = {"Off (bilinear)", "Bicubic", "Snapdragon GSR", "Custom TFLite"};

    private final Handler handler = new Handler(Looper.getMainLooper());
    private SharedPreferences prefs;
    private ExoPlayer player;
    private GLSurfaceView glView;
    private UpscaleRenderer renderer;

    // views
    private LinearLayout rootLayout;
    private FrameLayout playerFrame, videoBox, controls;
    private ScrollView settingsScroll;
    private View emptyState;
    private TextView subtitleText, seekHint, titleText, posText, durText, pipelineInfo, sharpLabel;
    private CircularProgressIndicator spinner;
    private Slider seekSlider, sharpSlider;
    private MaterialButton playPauseBtn, settingsBtn, speedBtn, aspectBtn, ccBtn, fsBtn, audioBtn, subsBtn, compareBtn;
    private MaterialButtonToggleGroup algoGroup;
    private MaterialButton algoGsrBtn;
    private ChipGroup resGroup, speedGroup, lutGroup;
    private final List<Integer> resIds = new ArrayList<>(), speedIds = new ArrayList<>(), lutIds = new ArrayList<>();

    // state
    private boolean interpOn;
    private TextView interpInfoTv;
    private int modeIndex = UpscaleRenderer.MODE_GSR, resIndex = 0, sharpPct = 80, aspectMode = 0, speedIndex = 2;
    // Look settings. lutUi 0 = no LUT, 1.. = LUT_LABELS[lutUi] (index lutUi - 1 in UpscaleRenderer.LUT_ASSETS). Percentages, all off by default.
    /**
     * Look presets: {denoise, temporal denoise, LUT strength, clarity, vibrance, edge AA, dither, detail, grain, deband, upscale sharpness}.
     * Order matches the rows added in setupLookSettings(); the last value is the sharpness slider, not a look row.
     */
    private static final String[] PRESET_NAMES = {"Live action", "Animation", "Heavy compression", "Reset"};
    private static final int[][] PRESET_VALUES = {
            {25, 50, 100, 20, 10, 40, 0, 0, 20, 40, 50},
            {0, 0, 100, 0, 10, 40, 30, 30, 0, 50, 50},
            {45, 60, 100, 10, 0, 40, 30, 0, 30, 60, 50},
            {0, 0, 100, 0, 0, 0, 0, 0, 0, 0, 80},
    };
    private static final int PRESET_LIVE = 0, PRESET_HEAVY = 2;
    /** Below this many bits per pixel per frame (bitrate / (width * height * fps)) a video counts as heavily compressed. Untested starting point. */
    private static final float HEAVY_BPP = 0.15f;
    private boolean autoPreset;
    private Object autoPresetDone; // the media item the auto preset already ran for
    private final List<Slider> lookSliders = new ArrayList<>();
    private static final String[] LUT_LABELS = {"Off", "HyperReal Rec709", "Punchy Rec709", "Apple Log (clips highlights)", "Punchy Apple Log (clips highlights)"};
    private int lutUi = 0, lutPct = 100, clarityPct = 0, vibrancePct = 0, aaPct = 0, ditherPct = 0, detailPct = 0, denoisePct = 0, grainPct = 0, debandPct = 0, temporalPct = 0;
    private boolean fullscreen, scrubbing, syncing, gsrSupported, glInfoShown, sheetShowing, hasMedia;
    private int srcW, srcH;
    private float srcPar = 1f;
    private long sliderMax = -1;
    private long lastSeekTime = 0;
    private int viewW, viewH, containerW, containerH;
    private String glRenderer = "";
    private String gsrError;
    private BottomSheetDialog sheet;

    private final ActivityResultLauncher<String> videoModelPicker =
            registerForActivityResult(new ActivityResultContracts.GetContent(), uri -> {
                if (uri == null) return;
                final int w = srcW, h = srcH;
                final int dw = renderer.getOutW(), dh = renderer.getOutH();
                final float fps = videoFps();
                Toast.makeText(this, "Loading and benchmarking model\u2026", Toast.LENGTH_SHORT).show();
                // Load + benchmark off the GL thread so playback never stalls.
                new Thread(() -> {
                    SrEngine engine = null;
                    try {
                        engine = new SrEngine(this, uri, true);
                        final String verdict = engine.realtimeVerdict(w, h, dw, dh, fps);
                        if (verdict != null) {
                            engine.close();
                            runOnUiThread(() -> {
                                android.widget.TextView tv = new android.widget.TextView(this);
                                tv.setText(verdict);
                                tv.setTextIsSelectable(true);
                                tv.setPadding(48, 32, 48, 0);
                                new android.app.AlertDialog.Builder(this)
                                        .setTitle("Model not used")
                                        .setView(tv)
                                        .setPositiveButton("OK", null)
                                        .show();
                            });
                            return;
                        }
                        final SrEngine ok = engine;
                        final float budget = 1000f / Math.max(1f, fps) * 0.7f;
                        String t = "";
                        if (ok.isFullFrame()) { // benchmark is cached by realtimeVerdict, so this is instant
                            ModelRunner r = ok.npuRunner();
                            t = String.format(Locale.US, "\nModel input %dx%d -> %dx%d\n%.1f ms/frame [write %.1f | NPU %.1f | read %.1f]",
                                    ok.tileW, ok.tileH, ok.tileW * ok.scale, ok.tileH * ok.scale,
                                    ok.benchmarkFullFrameMs(), r.getTWrite(), r.getTRun(), r.getTRead());
                            if (ok.isTiled(w, h))
                                t += String.format(Locale.US, "\nTILED: %d native-resolution tiles -> %dx%d output, ~%.0f ms/frame (budget %.0f)",
                                        ok.tileCount(w, h), w * ok.scale, h * ok.scale, ok.tileCount(w, h) * ok.benchmarkFullFrameMs(), 1000f / Math.max(1f, fps) * 0.85f);
                            else
                                t += String.format(Locale.US, "\nSINGLE TILE: frame rescaled to %dx%d first", ok.tileW, ok.tileH);
                        }
                        final String readyMsg = String.format(Locale.US, "Neural ready: %dx, %s\n%s", ok.scale, ok.backend, ok.modelInfo) + t;
                        glView.queueEvent(() -> {
                            SrEngine old = renderer.getNeuralEngine();
                            renderer.setNeuralEngine(ok, budget);
                            if (old != null) old.close();
                            modeIndex = UpscaleRenderer.MODE_NEURAL;
                            renderer.setMode(modeIndex);
                            runOnUiThread(() -> {
                                saveSettings();
                                syncSettingsUi();
                                android.widget.TextView tv = new android.widget.TextView(this);
                                tv.setText(readyMsg);
                                tv.setTextIsSelectable(true);
                                tv.setPadding(48, 32, 48, 0);
                                new android.app.AlertDialog.Builder(this).setTitle("Neural ready").setView(tv)
                                        .setPositiveButton("OK", null).show();
                            });
                        });
                    } catch (Throwable e) {
                        if (engine != null) engine.close();
                        final String msg = e.getMessage();
                        runOnUiThread(() -> Toast.makeText(this, "Failed to load model: " + msg, Toast.LENGTH_LONG).show());
                    }
                }, "sr-load").start();
            });

    private float videoFps() {
        Format f = player != null ? player.getVideoFormat() : null;
        return (f != null && f.frameRate > 0) ? f.frameRate : 30f;
    }

    private final Runnable tick = new Runnable() {
        @Override
        public void run() {
            updateProgress();
            String why = renderer.takeNeuralDemotion();
            if (why != null) {
                modeIndex = UpscaleRenderer.MODE_GSR;
                renderer.setMode(modeIndex);
                saveSettings();
                syncSettingsUi();
                Toast.makeText(MainActivity.this, why, Toast.LENGTH_LONG).show();
            }
            handler.postDelayed(this, 250);
        }
    };

    private final Runnable hideControls = new Runnable() {
        @Override
        public void run() {
            if (player != null && player.isPlaying() && !scrubbing)
                controls.setVisibility(View.GONE);
        }
    };

    @Override
    protected void onCreate(Bundle b) {
        super.onCreate(b);
        WindowCompat.setDecorFitsSystemWindows(getWindow(), false);
        prefs = getSharedPreferences("settings", MODE_PRIVATE);
        if (Build.VERSION.SDK_INT >= 28) {
            WindowManager.LayoutParams a = getWindow().getAttributes();
            a.layoutInDisplayCutoutMode = WindowManager.LayoutParams.LAYOUT_IN_DISPLAY_CUTOUT_MODE_SHORT_EDGES;
            getWindow().setAttributes(a);
        }
        setContentView(R.layout.activity_main);
        bindViews();
        loadSettings();
        glView.setEGLContextClientVersion(3);
        renderer = new UpscaleRenderer(this, glView, this);
        glView.setRenderer(renderer);
        glView.setRenderMode(GLSurfaceView.RENDERMODE_WHEN_DIRTY);
        createPlayer();
        setupControls();
        setupSettingsPanel();
        applySettingsToRenderer();

        playerFrame.addOnLayoutChangeListener((v, l, t, r, bt, ol, ot, or, ob) -> {
            int w = r - l, h = bt - t;
            if (w > 0 && h > 0 && (w != containerW || h != containerH)) {
                containerW = w;
                containerH = h;
                layoutVideo();
            }
        });

        applyLayoutMode();
        if (!handleIntent(getIntent())) resumeLast();
    }

    @Override
    protected void onNewIntent(Intent intent) {
        super.onNewIntent(intent);
        setIntent(intent);
        handleIntent(intent);
    }

    @Override
    protected void onResume() {
        super.onResume();
        glView.onResume();
        handler.post(tick);
    }

    @Override
    protected void onPause() {
        handler.removeCallbacks(tick);
        saveLast();
        saveSettings();
        if (player != null) {
            player.pause();
            player.clearVideoSurface();
        }
        glView.onPause();
        super.onPause();
    }

    @Override
    protected void onDestroy() {
        if (player != null) {
            player.release();
            player = null;
        }
        super.onDestroy();
    }

    @Override
    public void onConfigurationChanged(Configuration newConfig) {
        super.onConfigurationChanged(newConfig);
        applyLayoutMode();
    }

    private void bindViews() {
        rootLayout = findViewById(R.id.rootLayout);
        playerFrame = findViewById(R.id.playerFrame);
        videoBox = findViewById(R.id.videoBox);
        glView = findViewById(R.id.glView);
        controls = findViewById(R.id.controls);
        settingsScroll = findViewById(R.id.settingsScroll);
        emptyState = findViewById(R.id.emptyState);
        subtitleText = findViewById(R.id.subtitleText);
        seekHint = findViewById(R.id.seekHint);
        titleText = findViewById(R.id.titleText);
        posText = findViewById(R.id.posText);
        durText = findViewById(R.id.durText);
        pipelineInfo = findViewById(R.id.pipelineInfo);
        sharpLabel = findViewById(R.id.sharpLabel);
        spinner = findViewById(R.id.spinner);
        seekSlider = findViewById(R.id.seekSlider);
        sharpSlider = findViewById(R.id.sharpSlider);
        playPauseBtn = findViewById(R.id.playPauseBtn);
        settingsBtn = findViewById(R.id.settingsBtn);
        speedBtn = findViewById(R.id.speedBtn);
        aspectBtn = findViewById(R.id.aspectBtn);
        ccBtn = findViewById(R.id.ccBtn);
        fsBtn = findViewById(R.id.fsBtn);
        compareBtn = findViewById(R.id.compareBtn);
        audioBtn = findViewById(R.id.audioBtn);
        subsBtn = findViewById(R.id.subsBtn);
        algoGroup = findViewById(R.id.algoGroup);
        algoGsrBtn = findViewById(R.id.algoGsr);
        resGroup = findViewById(R.id.resGroup);
        speedGroup = findViewById(R.id.speedGroup);
        lutGroup = findViewById(R.id.lutGroup);
    }

    private void createPlayer() {
        player = new ExoPlayer.Builder(this).build();
        player.setAudioAttributes(new AudioAttributes.Builder()
                .setUsage(C.USAGE_MEDIA).setContentType(C.AUDIO_CONTENT_TYPE_MOVIE).build(), true);
        player.setHandleAudioBecomingNoisy(true);
        player.addListener(new Player.Listener() {
            @Override
            public void onIsPlayingChanged(boolean isPlaying) {
                glView.setKeepScreenOn(isPlaying);
                updatePlayButton();
                scheduleHide();
            }

            @Override
            public void onPlaybackStateChanged(int state) {
                spinner.setVisibility(state == Player.STATE_BUFFERING ? View.VISIBLE : View.GONE);
                updatePlayButton();
                if (state == Player.STATE_ENDED) showControls();
            }

            @Override
            public void onPlayWhenReadyChanged(boolean playWhenReady, int reason) {
                updatePlayButton();
            }

            @Override
            public void onVideoSizeChanged(VideoSize vs) {
                srcW = vs.width;
                srcH = vs.height;
                srcPar = vs.pixelWidthHeightRatio > 0 ? vs.pixelWidthHeightRatio : 1f;
                renderer.setSourceSize(srcW, srcH);
                applyLayoutMode();
                maybeAutoPreset();
                hintFrameRate();
            }

            @Override
            public void onCues(CueGroup cueGroup) {
                StringBuilder sb = new StringBuilder();
                for (Cue c : cueGroup.cues) {
                    if (c.text != null) {
                        if (sb.length() > 0) sb.append('\n');
                        sb.append(c.text);
                    }
                }
                if (sb.length() == 0) subtitleText.setVisibility(View.GONE);
                else {
                    subtitleText.setText(sb);
                    subtitleText.setVisibility(View.VISIBLE);
                }
            }

            @Override
            public void onTracksChanged(Tracks tracks) {
                boolean on = tracks.isTypeSelected(C.TRACK_TYPE_TEXT);
                ccBtn.setTextColor(on ? 0xFF4DE1F5 : 0xFFFFFFFF);
                if (!on) subtitleText.setVisibility(View.GONE);
                maybeAutoPreset();
                hintFrameRate();
            }

            @Override
            public void onPlayerError(PlaybackException e) {
                Toast.makeText(MainActivity.this, "Playback error: " + e.getErrorCodeName(), Toast.LENGTH_LONG).show();
            }
        });
        player.setPlaybackSpeed(SPEEDS[speedIndex]);
    }

    private void setupControls() {
        playPauseBtn.setOnClickListener(v -> {
            togglePlay();
            scheduleHide();
        });
        findViewById(R.id.rewindBtn).setOnClickListener(v -> seekBy(-10000));
        findViewById(R.id.forwardBtn).setOnClickListener(v -> seekBy(10000));
        speedBtn.setOnClickListener(v -> {
            setSpeed((speedIndex + 1) % SPEEDS.length);
            scheduleHide();
        });
        aspectBtn.setOnClickListener(v -> {
            aspectMode = (aspectMode + 1) % ASPECTS.length;
            aspectBtn.setText(ASPECTS[aspectMode]);
            layoutVideo();
            scheduleHide();
        });
        ccBtn.setOnClickListener(v -> showTrackDialog(C.TRACK_TYPE_TEXT));
        // Hold to see the video without denoise, cleanup or look (the upscaler stays on); release for the enhanced picture.
        compareBtn.setOnTouchListener((v, e) -> {
            switch (e.getActionMasked()) {
                case MotionEvent.ACTION_DOWN:
                    handler.removeCallbacks(hideControls);
                    renderer.setCompare(true);
                    return true;
                case MotionEvent.ACTION_UP:
                case MotionEvent.ACTION_CANCEL:
                    renderer.setCompare(false);
                    scheduleHide();
                    return true;
                default:
                    return true;
            }
        });
        fsBtn.setOnClickListener(v -> toggleFullscreen());
        settingsBtn.setOnClickListener(v -> showSettingsSheet());
        settingsScroll.findViewById(R.id.neuralLabBtn).setOnClickListener(v -> startActivity(new Intent(this, NeuralLabActivity.class)));
        findViewById(R.id.emptyOpen).setOnClickListener(v -> pick("video/*", REQ_VIDEO));
        findViewById(R.id.emptySample).setOnClickListener(v -> openUri(Uri.parse(SAMPLE_URL), true, 0));

        aspectBtn.setText(ASPECTS[aspectMode]);
        speedBtn.setText(speedLabel(SPEEDS[speedIndex]));

        seekSlider.addOnChangeListener((s, value, fromUser) -> {
            if (fromUser && sliderMax > 0) {
                long target = (long) ((value / 1000f) * sliderMax);
                posText.setText(fmt(target));
                long now = System.currentTimeMillis();
                if (now - lastSeekTime > 200) {
                    player.seekTo(target);
                    lastSeekTime = now;
                }
            }
        });

        seekSlider.addOnSliderTouchListener(new Slider.OnSliderTouchListener() {
            @Override
            public void onStartTrackingTouch(Slider slider) {
                scrubbing = true;
                handler.removeCallbacks(hideControls);
            }

            @Override
            public void onStopTrackingTouch(Slider slider) {
                if (sliderMax > 0) {
                    long target = (long) ((slider.getValue() / 1000f) * sliderMax);
                    player.seekTo(target);
                }
                scrubbing = false;
                scheduleHide();
            }
        });

        final GestureDetector gd = new GestureDetector(this, new GestureDetector.SimpleOnGestureListener() {
            @Override
            public boolean onDown(MotionEvent e) {
                return true;
            }

            @Override
            public boolean onSingleTapConfirmed(MotionEvent e) {
                if (!hasMedia) return true;
                if (controls.getVisibility() == View.VISIBLE) controls.setVisibility(View.GONE);
                else showControls();
                return true;
            }

            @Override
            public boolean onDoubleTap(MotionEvent e) {
                if (!hasMedia) return true;
                seekBy(e.getX() < playerFrame.getWidth() / 2f ? -10000 : 10000);
                return true;
            }
        });

        playerFrame.setOnTouchListener((v, e) -> gd.onTouchEvent(e));
    }

    private void setupSettingsPanel() {
        algoGroup.addOnButtonCheckedListener((group, checkedId, isChecked) -> {
            if (!isChecked || syncing) return;
            int idx = checkedId == R.id.algoOff ? UpscaleRenderer.MODE_BILINEAR : checkedId == R.id.algoCubic ? UpscaleRenderer.MODE_BICUBIC : UpscaleRenderer.MODE_GSR;
            if (idx == UpscaleRenderer.MODE_GSR && !gsrSupported) {
                Toast.makeText(this, gsrError != null ? "GSR unavailable: " + gsrError : "GSR unavailable", Toast.LENGTH_LONG).show();
                syncSettingsUi();
                return;
            }
            modeIndex = idx;
            renderer.setMode(modeIndex);
            saveSettings();
        });
        
        ViewGroup settingsContent = (ViewGroup) algoGroup.getParent();
        MaterialButton tfliteBtn = new MaterialButton(this, null, com.google.android.material.R.attr.materialButtonOutlinedStyle);
        tfliteBtn.setText("Load custom model for video (.tflite / .onnx / AI Hub .zip)");
        tfliteBtn.setOnClickListener(v -> videoModelPicker.launch("*/*"));
        int index = settingsContent.indexOfChild(algoGroup);
        LinearLayout.LayoutParams lp = new LinearLayout.LayoutParams(ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT);
        lp.setMargins(0, Math.round(8 * getResources().getDisplayMetrics().density), 0, Math.round(16 * getResources().getDisplayMetrics().density));
        settingsContent.addView(tfliteBtn, index + 1, lp);

        MaterialSwitch interpSw = new MaterialSwitch(this);
        interpSw.setText("Frame interpolation (2x frame rate)");
        interpSw.setChecked(interpOn);
        interpInfoTv = new TextView(this);
        interpInfoTv.setTextSize(12f);
        interpInfoTv.setAlpha(0.7f);
        interpInfoTv.setText("Adds one generated frame between each pair. Output lags the sound by about one frame.");
        interpSw.setOnCheckedChangeListener((b, on) -> {
            interpOn = on;
            renderer.setInterpolation(on);
            saveSettings();
            hintFrameRate();
            if (on) interpInfoTv.postDelayed(new Runnable() {
                @Override public void run() {
                    if (!interpOn) return;
                    String prob = renderer.getInterpProblem();
                    if (prob != null) {
                        interpOn = false; b.setChecked(false);
                        interpInfoTv.setText(prob);
                        return;
                    }
                    String info = renderer.getInterpInfo();
                    interpInfoTv.setText(info.isEmpty() ? "Waiting for video frames..." : info);
                    interpInfoTv.postDelayed(this, 1000);
                }
            }, 1000);
        });
        LinearLayout.LayoutParams lp2 = new LinearLayout.LayoutParams(ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT);
        settingsContent.addView(interpSw, index + 2, lp2);
        settingsContent.addView(interpInfoTv, index + 3, lp2);

        for (int i = 0; i < RES_NAMES.length; i++) {
            Chip chip = (Chip) getLayoutInflater().inflate(R.layout.chip_filter, resGroup, false);
            chip.setText(RES_NAMES[i]);
            int id = View.generateViewId();
            chip.setId(id);
            resIds.add(id);
            resGroup.addView(chip);
        }

        resGroup.setOnCheckedStateChangeListener((group, ids) -> {
            if (syncing || ids.isEmpty()) return;
            resIndex = resIds.indexOf(ids.get(0));
            if (resIndex < 0) resIndex = 0;
            if (RES_H[resIndex] >= 4320) {
                Toast.makeText(this, "8K output is very demanding on the GPU", Toast.LENGTH_SHORT).show();
            }
            applyOutputSize();
            saveSettings();
        });

        sharpSlider.addOnChangeListener((s, value, fromUser) -> {
            sharpPct = Math.round(value);
            sharpLabel.setText(sharpPct + "%");
            renderer.setSharpness(sharpPct / 100f);
        });

        for (int i = 0; i < SPEEDS.length; i++) {
            Chip chip = (Chip) getLayoutInflater().inflate(R.layout.chip_filter, speedGroup, false);
            chip.setText(speedLabel(SPEEDS[i]));
            int id = View.generateViewId();
            chip.setId(id);
            speedIds.add(id);
            speedGroup.addView(chip);
        }

        speedGroup.setOnCheckedStateChangeListener((group, ids) -> {
            if (syncing || ids.isEmpty()) return;
            int idx = speedIds.indexOf(ids.get(0));
            if (idx >= 0) setSpeed(idx);
        });

        subsBtn.setOnClickListener(v -> showTrackDialog(C.TRACK_TYPE_TEXT));
        audioBtn.setOnClickListener(v -> showTrackDialog(C.TRACK_TYPE_AUDIO));
        findViewById(R.id.openBtn).setOnClickListener(v -> pick("video/*", REQ_VIDEO));
        findViewById(R.id.urlBtn).setOnClickListener(v -> showUrlDialog());
        setupLookSettings();
        syncSettingsUi();
    }

    /** LUT chips and the look sliders. Rows are built here so adding a setting is one line. */
    private void setupLookSettings() {
        for (String label : LUT_LABELS) {
            Chip chip = (Chip) getLayoutInflater().inflate(R.layout.chip_filter, lutGroup, false);
            chip.setText(label);
            int id = View.generateViewId();
            chip.setId(id);
            lutIds.add(id);
            lutGroup.addView(chip);
        }
        lutGroup.check(lutIds.get(lutUi));
        lutGroup.setOnCheckedStateChangeListener((group, ids) -> {
            if (ids.isEmpty()) return;
            lutUi = Math.max(0, lutIds.indexOf(ids.get(0)));
            applyLook();
            saveSettings();
        });
        LinearLayout rows = findViewById(R.id.lookRows);
        addLookRow(rows, "Denoise (compression noise, all modes)", denoisePct, v -> denoisePct = v);
        addLookRow(rows, "Temporal denoise (static areas, blends with last frame)", temporalPct, v -> temporalPct = v);
        addLookRow(rows, "LUT strength", lutPct, v -> lutPct = v);
        addLookRow(rows, "Clarity", clarityPct, v -> clarityPct = v);
        addLookRow(rows, "Vibrance", vibrancePct, v -> vibrancePct = v);
        addLookRow(rows, "Edge anti-aliasing (GSR only)", aaPct, v -> aaPct = v);
        addLookRow(rows, "Dither / fence cleanup (GSR only)", ditherPct, v -> ditherPct = v);
        addLookRow(rows, "Small-detail sharpen (GSR only)", detailPct, v -> detailPct = v);
        addLookRow(rows, "Grain (keeps skin from looking plastic)", grainPct, v -> grainPct = v);
        addLookRow(rows, "Deband + dither (smooths dark gradient steps)", debandPct, v -> debandPct = v);
        setupPresets();
    }

    private void addLookRow(LinearLayout parent, String label, int initialPct, java.util.function.IntConsumer set) {
        View row = getLayoutInflater().inflate(R.layout.row_slider, parent, false);
        ((TextView) row.findViewById(R.id.rowLabel)).setText(label);
        final TextView value = row.findViewById(R.id.rowValue);
        final Slider slider = row.findViewById(R.id.rowSlider);
        lookSliders.add(slider);
        slider.setValue(initialPct);
        value.setText(initialPct + "%");
        slider.addOnChangeListener((s, v, fromUser) -> {
            int pct = Math.round(v);
            value.setText(pct + "%");
            set.accept(pct);
            applyLook();
        });
        slider.addOnSliderTouchListener(new Slider.OnSliderTouchListener() {
            @Override public void onStartTrackingTouch(Slider s) { }
            @Override public void onStopTrackingTouch(Slider s) { saveSettings(); }
        });
        parent.addView(row);
    }

    /** One chip per preset. A preset only moves sliders; the sliders' own listeners apply and save the result. */
    private void setupPresets() {
        LinearLayout row = findViewById(R.id.presetRow);
        for (int p = 0; p < PRESET_NAMES.length; p++) {
            final int preset = p;
            Chip chip = (Chip) getLayoutInflater().inflate(R.layout.chip_filter, row, false);
            chip.setText(PRESET_NAMES[p]);
            chip.setCheckable(false);
            chip.setOnClickListener(c -> applyPreset(preset));
            row.addView(chip);
        }
        // Optional: pick Live action or Heavy compression by itself when a video starts (see maybeAutoPreset).
        Chip auto = (Chip) getLayoutInflater().inflate(R.layout.chip_filter, row, false);
        auto.setText("Auto by quality");
        auto.setCheckable(true);
        auto.setChecked(autoPreset);
        auto.setOnCheckedChangeListener((b, on) -> {
            autoPreset = on;
            autoPresetDone = null;
            saveSettings();
            if (on) maybeAutoPreset();
        });
        row.addView(auto);
    }

    private void applyPreset(int p) {
        final int[] v = PRESET_VALUES[p];
        for (int i = 0; i < lookSliders.size(); i++) lookSliders.get(i).setValue(v[i]);
        sharpSlider.setValue(v[lookSliders.size()]);
        lutGroup.check(lutIds.get(0)); // presets never use a colour grade
        saveSettings();
    }

    /**
     * Auto preset: bits per pixel per frame = bitrate / (width * height * fps). Heavily compressed video (low bpp) gets
     * Heavy compression, anything else Live action. Runs once per video, only when "Auto by quality" is on and the
     * player knows the bitrate. Animation can't be told apart from this number, so it stays a manual choice.
     */
    private void maybeAutoPreset() {
        if (!autoPreset || player == null) return;
        final Object item = player.getCurrentMediaItem();
        final Format f = player.getVideoFormat();
        if (item == null || item == autoPresetDone || f == null) return;
        final int bitrate = f.averageBitrate != Format.NO_VALUE ? f.averageBitrate : f.bitrate;
        final int w = f.width > 0 ? f.width : srcW, h = f.height > 0 ? f.height : srcH;
        if (bitrate <= 0 || w <= 0 || h <= 0) return; // not known yet; the next track change tries again
        final float bpp = bitrate / (w * (float) h * (f.frameRate > 0 ? f.frameRate : 30f));
        autoPresetDone = item;
        final int p = bpp < HEAVY_BPP ? PRESET_HEAVY : PRESET_LIVE;
        applyPreset(p);
        Toast.makeText(this, String.format(java.util.Locale.US, "Auto: %s (%.2f bits/pixel)", PRESET_NAMES[p], bpp), Toast.LENGTH_SHORT).show();
    }

    /** Tells the display the video's frame rate so it can pick a matching refresh rate (24 fps film judders at 60 Hz). */
    private void hintFrameRate() {
        final Format f = player != null ? player.getVideoFormat() : null;
        if (f == null || f.frameRate <= 0) return;
        final Surface s = glView.getHolder().getSurface();
        if (s == null || !s.isValid()) return;
        try {
            // Interpolation doubles the presented rate; a seamless-only switch avoids a black flash when the panel changes mode.
            final float rate = interpOn && f.frameRate < 30f ? f.frameRate * 2f : f.frameRate;
            s.setFrameRate(rate, Surface.FRAME_RATE_COMPATIBILITY_FIXED_SOURCE, Surface.CHANGE_FRAME_RATE_ONLY_IF_SEAMLESS);
        } catch (RuntimeException e) {
            // the hint is optional
        }
    }

    private void applyLook() {
        renderer.setLook(lutUi - 1, lutPct / 100f, clarityPct / 100f, vibrancePct / 100f,
                aaPct / 100f, ditherPct / 100f, detailPct / 100f, denoisePct / 100f, grainPct / 100f);
        renderer.setClean(debandPct / 100f, temporalPct / 100f);
    }

    private void syncSettingsUi() {
        syncing = true;
        if (modeIndex == UpscaleRenderer.MODE_NEURAL) {
            algoGroup.clearChecked();
        } else {
            int algoId = modeIndex == UpscaleRenderer.MODE_BILINEAR ? R.id.algoOff : modeIndex == UpscaleRenderer.MODE_BICUBIC ? R.id.algoCubic : R.id.algoGsr;
            algoGroup.check(algoId);
        }
        resGroup.check(resIds.get(resIndex));
        speedGroup.check(speedIds.get(speedIndex));
        sharpSlider.setValue(sharpPct);
        sharpLabel.setText(sharpPct + "%");
        algoGsrBtn.setEnabled(true);
        algoGsrBtn.setAlpha(gsrSupported || !glInfoShown ? 1f : 0.45f);
        syncing = false;
    }

    private void applySettingsToRenderer() {
        renderer.setMode(modeIndex);
        renderer.setSharpness(sharpPct / 100f);
        applyLook();
        renderer.setInterpolation(interpOn);
    }

    private void loadSettings() {
        modeIndex = prefs.getInt("mode", UpscaleRenderer.MODE_GSR);
        if (modeIndex == UpscaleRenderer.MODE_NEURAL) modeIndex = UpscaleRenderer.MODE_GSR; // Reset on load since we don't save the Uri
        resIndex = Math.max(0, Math.min(RES_H.length - 1, prefs.getInt("res", 0)));
        sharpPct = prefs.getInt("sharp", 80);
        interpOn = prefs.getBoolean("interp", false);
        aspectMode = Math.max(0, Math.min(2, prefs.getInt("aspect", 0)));
        speedIndex = Math.max(0, Math.min(SPEEDS.length - 1, prefs.getInt("speed", 2)));
        lutUi = Math.max(0, Math.min(LUT_LABELS.length - 1, prefs.getInt("lut", 0)));
        lutPct = prefs.getInt("lutPct", 100);
        clarityPct = prefs.getInt("clarityPct", 0);
        vibrancePct = prefs.getInt("vibrancePct", 0);
        aaPct = prefs.getInt("aaPct", 0);
        ditherPct = prefs.getInt("ditherPct", 0);
        detailPct = prefs.getInt("detailPct", 0);
        denoisePct = prefs.getInt("denoisePct", 0);
        grainPct = prefs.getInt("grainPct", 0);
        debandPct = prefs.getInt("debandPct", 0);
        temporalPct = prefs.getInt("temporalPct", 0);
        autoPreset = prefs.getBoolean("autoPreset", false);
    }

    private void saveSettings() {
        prefs.edit()
                .putInt("mode", modeIndex)
                .putInt("res", resIndex)
                .putInt("sharp", sharpPct)
                .putBoolean("interp", interpOn)
                .putInt("aspect", aspectMode)
                .putInt("speed", speedIndex)
                .putInt("lut", lutUi)
                .putInt("lutPct", lutPct)
                .putInt("clarityPct", clarityPct)
                .putInt("vibrancePct", vibrancePct)
                .putInt("aaPct", aaPct)
                .putInt("ditherPct", ditherPct)
                .putInt("detailPct", detailPct)
                .putInt("denoisePct", denoisePct)
                .putInt("grainPct", grainPct)
                .putInt("debandPct", debandPct)
                .putInt("temporalPct", temporalPct)
                .putBoolean("autoPreset", autoPreset)
                .apply();
    }

    private void saveLast() {
        if (player == null || player.getCurrentMediaItem() == null || player.getCurrentMediaItem().localConfiguration == null)
            return;
        prefs.edit()
                .putString("lastUri", player.getCurrentMediaItem().localConfiguration.uri.toString())
                .putLong("lastPos", player.getCurrentPosition())
                .apply();
    }

    private void resumeLast() {
        String u = prefs.getString("lastUri", null);
        if (u == null) return;
        long pos = prefs.getLong("lastPos", 0);
        openUri(Uri.parse(u), false, pos);
    }

    private boolean handleIntent(Intent intent) {
        if (intent != null && Intent.ACTION_VIEW.equals(intent.getAction()) && intent.getData() != null) {
            openUri(intent.getData(), true, 0);
            return true;
        }
        return false;
    }

    private void openUri(Uri uri, boolean play, long startMs) {
        hasMedia = true;
        emptyState.setVisibility(View.GONE);
        titleText.setText(displayName(uri));
        sliderMax = -1;
        subtitleText.setVisibility(View.GONE);
        player.setMediaItem(MediaItem.fromUri(uri), startMs);
        player.prepare();
        player.setPlayWhenReady(play);
        showControls();
    }

    private void togglePlay() {
        if (!hasMedia) return;
        if (player.getPlaybackState() == Player.STATE_ENDED) {
            player.seekTo(0);
            player.play();
        } else if (player.getPlayWhenReady()) player.pause();
        else player.play();
    }

    private void updatePlayButton() {
        boolean playing = player.getPlayWhenReady() && player.getPlaybackState() != Player.STATE_ENDED;
        playPauseBtn.setIconResource(playing ? R.drawable.ic_pause : R.drawable.ic_play);
    }

    private void seekBy(long deltaMs) {
        long dur = player.getDuration();
        long target = player.getCurrentPosition() + deltaMs;
        if (target < 0) target = 0;
        if (dur != C.TIME_UNSET && target > dur) target = dur;
        player.seekTo(target);
        seekHint.setText(deltaMs < 0 ? "-10 s" : "+10 s");
        seekHint.animate().cancel();
        seekHint.setAlpha(1f);
        seekHint.animate().alpha(0f).setStartDelay(500).setDuration(300).start();
        scheduleHide();
    }

    private void setSpeed(int idx) {
        speedIndex = idx;
        player.setPlaybackSpeed(SPEEDS[idx]);
        speedBtn.setText(speedLabel(SPEEDS[idx]));
        if (!syncing) {
            syncing = true;
            speedGroup.check(speedIds.get(idx));
            syncing = false;
        }
        saveSettings();
    }

    private static String speedLabel(float s) {
        return (s == (int) s ? String.valueOf((int) s) : String.valueOf(s)) + "x";
    }

    private void showControls() {
        if (!hasMedia) return;
        controls.setVisibility(View.VISIBLE);
        scheduleHide();
    }

    private void scheduleHide() {
        handler.removeCallbacks(hideControls);
        if (player != null && player.isPlaying()) handler.postDelayed(hideControls, 3500);
    }

    private void updateProgress() {
        if (player == null) return;
        long dur = player.getDuration();
        long pos = player.getCurrentPosition();
        boolean known = dur != C.TIME_UNSET && dur > 0;
        if (known) {
            if (sliderMax != dur) {
                sliderMax = dur;
                seekSlider.setValueFrom(0f);
                seekSlider.setValueTo(1000f);
                seekSlider.setEnabled(true);
            }
            if (!scrubbing) seekSlider.setValue((pos * 1000f) / dur);
        } else {
            seekSlider.setEnabled(false);
        }
        if (!scrubbing) posText.setText(fmt(pos));
        durText.setText(known ? fmt(dur) : "--:--");
        if (srcW > 0) {
            int ow = renderer.getOutW(), oh = renderer.getOutH();
            float scale = srcH > 0 ? (float) oh / srcH : 1f;
            pipelineInfo.setText(String.format(Locale.US, "Source %dx%d\nOutput %dx%d (%.2fx)\nMode %s\nVideo %.0f fps\nGPU %s",
                    srcW, srcH, ow, oh, scale, MODE_NAMES[effectiveMode()], renderer.getFps(), glRenderer));
        } else {
            pipelineInfo.setText("No video loaded\nGPU " + glRenderer);
        }
    }

    private int effectiveMode() {
        if (modeIndex == UpscaleRenderer.MODE_NEURAL && renderer.getNeuralEngine() == null) return UpscaleRenderer.MODE_BICUBIC;
        return (modeIndex == UpscaleRenderer.MODE_GSR && !gsrSupported) ? UpscaleRenderer.MODE_BICUBIC : modeIndex;
    }

    private static String fmt(long ms) {
        if (ms < 0) ms = 0;
        long t = ms / 1000, h = t / 3600, m = (t % 3600) / 60, s = t % 60;
        return h > 0 ? String.format(Locale.US, "%d:%02d:%02d", h, m, s) : String.format(Locale.US, "%d:%02d", m, s);
    }

    @SuppressWarnings("deprecation")
    private void applyLayoutMode() {
        boolean land = getResources().getConfiguration().orientation == Configuration.ORIENTATION_LANDSCAPE;
        fullscreen = land;
        DisplayMetrics dm = getResources().getDisplayMetrics();
        LinearLayout.LayoutParams lp = (LinearLayout.LayoutParams) playerFrame.getLayoutParams();
        if (land) {
            lp.height = ViewGroup.LayoutParams.MATCH_PARENT;
            if (settingsScroll.getParent() == rootLayout) rootLayout.removeView(settingsScroll);
            settingsBtn.setVisibility(View.VISIBLE);
        } else {
            if (settingsScroll.getParent() == null && !sheetShowing) {
                rootLayout.addView(settingsScroll, new LinearLayout.LayoutParams(ViewGroup.LayoutParams.MATCH_PARENT, 0, 1f));
            }
            float va = (srcW > 0 && srcH > 0) ? srcW * srcPar / srcH : 16f / 9f;
            lp.height = Math.min(Math.round(dm.widthPixels / va), (int) (dm.heightPixels * 0.5f));
            settingsBtn.setVisibility(View.GONE);
        }
        playerFrame.setLayoutParams(lp);
        getWindow().getDecorView().setSystemUiVisibility(land ?
                View.SYSTEM_UI_FLAG_FULLSCREEN | View.SYSTEM_UI_FLAG_HIDE_NAVIGATION | View.SYSTEM_UI_FLAG_IMMERSIVE_STICKY |
                View.SYSTEM_UI_FLAG_LAYOUT_FULLSCREEN | View.SYSTEM_UI_FLAG_LAYOUT_HIDE_NAVIGATION | View.SYSTEM_UI_FLAG_LAYOUT_STABLE :
                View.SYSTEM_UI_FLAG_VISIBLE);
        fsBtn.setIconResource(land ? R.drawable.ic_fullscreen_exit : R.drawable.ic_fullscreen);
        layoutVideo();
    }

    private void layoutVideo() {
        int cw = containerW, ch = containerH;
        if (cw <= 0 || ch <= 0) return;
        float va = (srcW > 0 && srcH > 0) ? srcW * srcPar / srcH : 16f / 9f;
        float ca = (float) cw / ch;
        int w, h;
        if (aspectMode == 0) { // fit
            if (ca > va) {
                h = ch;
                w = Math.round(ch * va);
            } else {
                w = cw;
                h = Math.round(cw / va);
            }
        } else if (aspectMode == 1) { // fill (crop)
            if (ca > va) {
                w = cw;
                h = Math.round(cw / va);
            } else {
                h = ch;
                w = Math.round(ch * va);
            }
        } else {
            w = cw;
            h = ch;
        } // stretch

        FrameLayout.LayoutParams lp = (FrameLayout.LayoutParams) glView.getLayoutParams();
        if (lp.width != w || lp.height != h) {
            lp.width = w;
            lp.height = h;
            lp.gravity = Gravity.CENTER;
            glView.setLayoutParams(lp);
        }
        viewW = w;
        viewH = h;
        applyOutputSize();
    }

    private void applyOutputSize() {
        SurfaceHolder holder = glView.getHolder();
        int target = RES_H[resIndex];
        if (target == 0 || viewW <= 0 || viewH <= 0) {
            holder.setSizeFromLayout();
            return;
        }
        float asp = (float) viewW / viewH;
        int bh = target & ~1;
        int bw = Math.round(bh * asp) & ~1;
        holder.setFixedSize(Math.max(bw, 2), Math.max(bh, 2));
    }

    private void toggleFullscreen() {
        if (fullscreen) {
            setRequestedOrientation(ActivityInfo.SCREEN_ORIENTATION_SENSOR_PORTRAIT);
        } else {
            setRequestedOrientation(ActivityInfo.SCREEN_ORIENTATION_SENSOR_LANDSCAPE);
        }
    }

    private void showSettingsSheet() {
        ViewGroup p = (ViewGroup) settingsScroll.getParent();
        if (p != null) p.removeView(settingsScroll);
        sheetShowing = true;
        sheet = new BottomSheetDialog(this);
        sheet.setContentView(settingsScroll);
        sheet.getBehavior().setState(BottomSheetBehavior.STATE_EXPANDED);
        sheet.getBehavior().setSkipCollapsed(true);
        sheet.setOnDismissListener(d -> {
            sheetShowing = false;
            ViewGroup parent = (ViewGroup) settingsScroll.getParent();
            if (parent != null) parent.removeView(settingsScroll);
            applyLayoutMode();
        });
        sheet.show();
    }

    @Override
    public void onSurfaceReady(final Surface surface) {
        runOnUiThread(() -> {
            if (player != null) player.setVideoSurface(surface);
        });
    }

    @Override
    public void onGlInfo(final boolean supported, final String rendererName, final String error) {
        runOnUiThread(() -> {
            gsrSupported = supported;
            gsrError = error;
            glRenderer = rendererName != null ? rendererName : "";
            glInfoShown = true;
            if (modeIndex == UpscaleRenderer.MODE_GSR && !supported) {
                modeIndex = UpscaleRenderer.MODE_BICUBIC;
                renderer.setMode(modeIndex);
                Toast.makeText(this, "GSR unavailable (" + error + "); using Bicubic", Toast.LENGTH_LONG).show();
            }
            syncSettingsUi();
        });
    }

    private void pick(String type, int req) {
        Intent i = new Intent(Intent.ACTION_OPEN_DOCUMENT);
        i.addCategory(Intent.CATEGORY_OPENABLE);
        i.addFlags(Intent.FLAG_GRANT_READ_URI_PERMISSION | Intent.FLAG_GRANT_PERSISTABLE_URI_PERMISSION);
        i.setType(type);
        try {
            startActivityForResult(i, req);
        } catch (RuntimeException e) {
            Toast.makeText(this, "No file picker available", Toast.LENGTH_SHORT).show();
        }
    }

    @Override
    @SuppressWarnings("deprecation")
    protected void onActivityResult(int req, int res, Intent data) {
        super.onActivityResult(req, res, data);
        if (res != RESULT_OK || data == null || data.getData() == null) return;
        Uri uri = data.getData();
        try {
            getContentResolver().takePersistableUriPermission(uri, Intent.FLAG_GRANT_READ_URI_PERMISSION);
        } catch (RuntimeException ignored) {
        }
        if (req == REQ_VIDEO) openUri(uri, true, 0);
        else if (req == REQ_SUBS) addSubtitle(uri);
    }

    private String displayName(Uri uri) {
        if ("content".equals(uri.getScheme())) {
            try (Cursor c = getContentResolver().query(uri, new String[]{OpenableColumns.DISPLAY_NAME}, null, null, null)) {
                if (c != null && c.moveToFirst()) {
                    String n = c.getString(0);
                    if (n != null) return n;
                }
            } catch (RuntimeException ignored) {
            }
        }
        String last = uri.getLastPathSegment();
        return last != null ? last : uri.toString();
    }

    private void showUrlDialog() {
        final EditText input = new EditText(this);
        input.setHint("https://example.com/video.mp4 or .m3u8");
        input.setSingleLine(true);
        FrameLayout box = new FrameLayout(this);
        int pad = Math.round(20 * getResources().getDisplayMetrics().density);
        box.setPadding(pad, pad / 2, pad, 0);
        box.addView(input);
        new MaterialAlertDialogBuilder(this)
                .setTitle("Open URL")
                .setView(box)
                .setPositiveButton("Play", (d, w) -> {
                    String u = input.getText().toString().trim();
                    if (!u.isEmpty()) openUri(Uri.parse(u), true, 0);
                })
                .setNegativeButton("Cancel", null)
                .show();
    }

    private void showTrackDialog(final int type) {
        if (!hasMedia) {
            Toast.makeText(this, "Open a video first", Toast.LENGTH_SHORT).show();
            return;
        }
        Tracks tracks = player.getCurrentTracks();
        final List<Tracks.Group> groups = new ArrayList<>();
        for (Tracks.Group g : tracks.getGroups())
            if (g.getType() == type && g.isSupported()) groups.add(g);
        final boolean text = type == C.TRACK_TYPE_TEXT;
        if (!text && groups.isEmpty()) {
            Toast.makeText(this, "No audio tracks to choose from", Toast.LENGTH_SHORT).show();
            return;
        }
        List<String> labels = new ArrayList<>();
        int checked = -1;
        if (text) {
            labels.add("Off");
            if (!tracks.isTypeSelected(type)) checked = 0;
        }
        for (int i = 0; i < groups.size(); i++) {
            labels.add(trackLabel(groups.get(i), i));
            if (groups.get(i).isSelected()) checked = labels.size() - 1;
        }
        final int loadIndex = labels.size();
        if (text) labels.add("Load subtitle file...");
        final int offset = text ? 1 : 0;
        new MaterialAlertDialogBuilder(this)
                .setTitle(text ? "Subtitles" : "Audio track")
                .setSingleChoiceItems(labels.toArray(new String[0]), checked, (d, which) -> {
                    d.dismiss();
                    if (text && which == loadIndex) {
                        pick("*/*", REQ_SUBS);
                        return;
                    }
                    TrackSelectionParameters.Builder pb = player.getTrackSelectionParameters().buildUpon();
                    if (text && which == 0) {
                        pb.setTrackTypeDisabled(type, true);
                    } else {
                        Tracks.Group g = groups.get(which - offset);
                        pb.setTrackTypeDisabled(type, false);
                        pb.setOverrideForType(new TrackSelectionOverride(g.getMediaTrackGroup(), 0));
                    }
                    player.setTrackSelectionParameters(pb.build());
                })
                .show();
    }

    private static String trackLabel(Tracks.Group g, int index) {
        Format f = g.getTrackFormat(0);
        String name = f.label;
        if (name == null && f.language != null && !"und".equals(f.language)) {
            name = new Locale(f.language).getDisplayLanguage();
        }
        if (name == null || name.isEmpty()) name = "Track " + (index + 1);
        if (f.channelCount > 0 && g.getType() == C.TRACK_TYPE_AUDIO) name += " (" + f.channelCount + " ch)";
        return name;
    }

    private void addSubtitle(Uri uri) {
        MediaItem cur = player.getCurrentMediaItem();
        if (cur == null || cur.localConfiguration == null) {
            Toast.makeText(this, "Open a video first", Toast.LENGTH_SHORT).show();
            return;
        }
        String name = displayName(uri);
        String lower = name.toLowerCase(Locale.ROOT);
        String mime = lower.endsWith(".vtt") ? MimeTypes.TEXT_VTT : (lower.endsWith(".ass") || lower.endsWith(".ssa")) ? MimeTypes.TEXT_SSA : MimeTypes.APPLICATION_SUBRIP;
        List<MediaItem.SubtitleConfiguration> subs = new ArrayList<>(cur.localConfiguration.subtitleConfigurations);
        subs.add(new MediaItem.SubtitleConfiguration.Builder(uri)
                .setMimeType(mime).setLanguage("und").setLabel(name)
                .setSelectionFlags(C.SELECTION_FLAG_DEFAULT).build());
        MediaItem item = cur.buildUpon().setSubtitleConfigurations(subs).build();
        long pos = player.getCurrentPosition();
        boolean pw = player.getPlayWhenReady();
        player.setTrackSelectionParameters(player.getTrackSelectionParameters().buildUpon()
                .setTrackTypeDisabled(C.TRACK_TYPE_TEXT, false)
                .clearOverridesOfType(C.TRACK_TYPE_TEXT).build());
        player.setMediaItem(item, pos);
        player.prepare();
        player.setPlayWhenReady(pw);
        Toast.makeText(this, "Loaded " + name, Toast.LENGTH_SHORT).show();
    }
}
