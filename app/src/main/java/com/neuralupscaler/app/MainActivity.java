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
import android.provider.DocumentsContract;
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
import androidx.media3.common.audio.AudioProcessor;
import androidx.media3.exoplayer.DefaultRenderersFactory;
import androidx.media3.datasource.DefaultDataSource;
import androidx.media3.datasource.DefaultHttpDataSource;
import androidx.media3.datasource.HttpDataSource;
import androidx.media3.exoplayer.ExoPlayer;
import androidx.media3.exoplayer.source.DefaultMediaSourceFactory;
import androidx.media3.exoplayer.audio.AudioSink;
import androidx.media3.exoplayer.audio.DefaultAudioSink;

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
    private static final int REQ_VIDEO = 1, REQ_SUBS = 2, REQ_FOLDER = 3;
    private static final int[] RES_H = {0, 1080, 1440, 2160, 4320};
    private static final String[] RES_NAMES = {"Screen", "1080p", "1440p", "4K", "8K"};
    private static final float[] SPEEDS = {0.5f, 0.75f, 1f, 1.25f, 1.5f, 2f};
    private static final String[] ASPECTS = {"Fit", "Fill", "Stretch"};
    private static final String[] MODE_NAMES = {"Off (bilinear)", "Bicubic", "Snapdragon GSR", "Custom TFLite", "ArtCNN shader", "Anime4K shader"};

    private final Handler handler = new Handler(Looper.getMainLooper());
    private DefaultHttpDataSource.Factory httpFactory;
    private final List<MaterialButton> shaderButtons = new ArrayList<>();
    private boolean artCnnOn, artCnnLoaded;
    private boolean enhancementEnabled = true;
    private MaterialSwitch enhancementSwitch;
    private volatile int modelLoadToken;      // a newer choice discards a model that is still loading
    private int openToken;   // a newer open cancels the result of an older, slower probe
    private SharedPreferences prefs;
    private ParallaxController parallax;
    private HeatWatch heatWatch;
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
    private static final String[] VIDEO_EXT = {".mp4", ".mkv", ".webm", ".avi", ".mov", ".m4v", ".ts", ".3gp", ".mpg", ".mpeg", ".wmv", ".flv"};
    private final List<Integer> resIds = new ArrayList<>(), speedIds = new ArrayList<>(), lutIds = new ArrayList<>();

    // state
    private boolean interpOn;
    private TextView interpInfoTv;
    private int modeIndex = UpscaleRenderer.MODE_GSR, resIndex = 0, sharpPct = 80, aspectMode = 0, speedIndex = 2;
    // Look settings: percentages, all off (or neutral) by default.
    /**
     * Look presets: {denoise, temporal denoise, LUT strength, clarity, vibrance, edge AA, dither, detail, grain, deband, deblock,
     * LUT blend, saturation (50 = unchanged), luminance (50 = unchanged), upscale sharpness}.
     * Order matches the rows added in setupLookSettings(); the last value is the sharpness slider, not a look row.
     */
    private static final String[] PRESET_NAMES = {"Live action", "Animation", "Heavy compression", "Reset"};
    private static final int[][] PRESET_VALUES = {
            {25, 50, 100, 20, 10, 40, 0, 0, 20, 40, 30, 0, 50, 50, 50},
            {0, 0, 100, 0, 10, 40, 30, 30, 0, 50, 0, 0, 50, 50, 50},
            {45, 60, 100, 10, 0, 40, 30, 0, 30, 60, 70, 0, 50, 50, 50},
            {0, 0, 100, 0, 0, 0, 0, 0, 0, 0, 0, 0, 50, 50, 80},
    };
    private static final int PRESET_LIVE = 0, PRESET_HEAVY = 2;
    /** Below this many bits per pixel per frame (bitrate / (width * height * fps)) a video counts as heavily compressed. Untested starting point. */
    private static final float HEAVY_BPP = 0.15f;
    private boolean autoPreset;
    private Object autoPresetDone; // the media item the auto preset already ran for
    private final List<Slider> lookSliders = new ArrayList<>();
    private static final String[] LUT_LABELS = {"Off", "HyperReal Rec709", "Punchy Rec709", "Apple Log (clips highlights)", "Punchy Apple Log (clips highlights)"};
    // LUT lists: index 0 = none. Keys are "asset:name.cube" or "file:/path.cube" (imported into the app's files folder).
    private final List<String> lutKeys = new ArrayList<>(), lutNames = new ArrayList<>();
    private final List<Integer> lutIdsB = new ArrayList<>();
    private ChipGroup lutGroupB;
    private String lutKeyA, lutKeyB;
    private boolean lutTetra, splitOn, draggingSplit;
    private float splitPos = 0.5f;
    private int deblockPct = 0, blendPct = 0, satPct = 50, lumPct = 50;
    private int neuralPct = 100;   // 100 = model output only; lower blends the plain upscale back in (not part of the presets)
    private int invPct = 100;       // face invention: how much of the face is replaced by the restored one
    private int facePct = 100;      // face restoration strength; 0 = off, not part of the presets
    private FaceRestorer faces;
    private volatile boolean faceLoading;
    private TextView faceInfoTv;
    private final AudioDelay audioDelay = new AudioDelay();   // sound delay that matches the picture lag of the enhancement steps
    private int avPct = 40;         // audio delay, 1% = 2 ms, so 40% = 80 ms
    private int casPct = 0;        // contrast adaptive sharpening; off by default, not part of the presets
    private final int[] fxPct = new int[LookSettings.FX_KEYS.length];   // screen-space effects, all off by default
    private static final String[] FX_LABELS = {"Bloom", "Rain", "Fog (simulated)", "Geometry relief (simulated)",
            "Material gloss, PBR look (simulated)", "Wet-floor reflections (simulated)"};
    private int skinPct = 0;       // synthetic skin texture; off by default, not part of the presets
    // Episodes: the videos of the chosen folder, sorted by name.
    private final List<Uri> folderUris = new ArrayList<>();
    private final List<String> folderNames = new ArrayList<>();
    private int folderIdx = -1;
    private boolean autoNext;
    private MaterialButton prevBtn, nextBtn, epsBtn;
    private int lutPct = 100, clarityPct = 0, vibrancePct = 0, aaPct = 0, ditherPct = 0, detailPct = 0, denoisePct = 0, grainPct = 0, debandPct = 0, temporalPct = 0;
    private boolean fullscreen, scrubbing, syncing, gsrSupported, glInfoShown, sheetShowing, hasMedia;
    private int srcW, srcH;
    private float srcPar = 1f;
    private long sliderMax = -1;
    private long lastSeekTime = 0;
    private int viewW, viewH, containerW, containerH;
    private String glRenderer = "";
    private String gsrError;
    private BottomSheetDialog sheet;

    private final ActivityResultLauncher<String> lutImportPicker =
            registerForActivityResult(new ActivityResultContracts.GetContent(), uri -> {
                if (uri != null) importLut(uri);
            });

    private final ActivityResultLauncher<String> faceModelPicker =
            registerForActivityResult(new ActivityResultContracts.GetMultipleContents(), uris -> {
                if (uris == null || uris.isEmpty()) return;
                faceLoading = true;
                setFaceInfo("Copying face models...");
                new Thread(() -> {
                    try {
                        java.io.File dir = new java.io.File(getFilesDir(), "face");
                        if (!dir.exists() && !dir.mkdirs()) throw new java.io.IOException("Cannot create " + dir);
                        for (android.net.Uri u : uris) {
                            java.io.File tmp = new java.io.File(dir, "incoming.tmp");
                            try (java.io.InputStream in = getContentResolver().openInputStream(u);
                                 java.io.FileOutputStream out = new java.io.FileOutputStream(tmp)) {
                                byte[] buf = new byte[1 << 20];
                                int n;
                                while ((n = in.read(buf)) > 0) out.write(buf, 0, n);
                            }
                            // YuNet is under a megabyte, GFPGAN is hundreds
                            java.io.File dst = new java.io.File(dir, tmp.length() < 16L * 1048576 ? "yunet.tflite" : "gfpgan.tflite");
                            if (dst.exists() && !dst.delete()) throw new java.io.IOException("Cannot replace " + dst.getName());
                            if (!tmp.renameTo(dst)) throw new java.io.IOException("Cannot store " + dst.getName());
                        }
                    } catch (Exception e) {
                        faceLoading = false;
                        setFaceInfo("Could not copy the face models: " + e.getMessage());
                        return;
                    }
                    faceLoading = false;
                    runOnUiThread(() -> { closeFaces(); ensureFaces(); });
                }).start();
            });

    private int overlayScalePct = 100;
    private final ActivityResultLauncher<android.content.Intent> projectionLauncher =
            registerForActivityResult(new ActivityResultContracts.StartActivityForResult(), result -> {
                if (result.getResultCode() != RESULT_OK || result.getData() == null) {
                    Toast.makeText(this, "Screen capture was not allowed.", Toast.LENGTH_LONG).show();
                    return;
                }
                startForegroundService(new android.content.Intent(this, OverlayService.class)
                        .putExtra(OverlayService.EXTRA_CODE, result.getResultCode())
                        .putExtra(OverlayService.EXTRA_DATA, result.getData())
                        .putExtra(OverlayService.EXTRA_SCALE, overlayScalePct));
                moveTaskToBack(true);
            });
    private final ActivityResultLauncher<android.content.Intent> browseLauncher =
            registerForActivityResult(new ActivityResultContracts.StartActivityForResult(), result -> {
                android.content.Intent data = result.getData();
                if (result.getResultCode() != RESULT_OK || data == null) return;
                String media = data.getStringExtra(BrowseActivity.EXTRA_MEDIA);
                if (media != null) playCaptured(media, data.getStringExtra(BrowseActivity.EXTRA_PAGE), data.getStringExtra(BrowseActivity.EXTRA_COOKIE));
            });
    private final ActivityResultLauncher<String> benchPicker =
            registerForActivityResult(new ActivityResultContracts.GetContent(), uri -> {
                if (uri == null) return;
                Toast.makeText(this, "Benchmarking on the NPU…", Toast.LENGTH_SHORT).show();
                new Thread(() -> {
                    String report;
                    try {
                        report = NpuBench.run(this, uri);
                    } catch (Throwable t) {
                        report = "Failed: " + t.getClass().getSimpleName() + ": " + t.getMessage();
                    }
                    final String text = report;
                    runOnUiThread(() -> {
                        android.widget.TextView tv = new android.widget.TextView(this);
                        tv.setText(text);
                        tv.setTextIsSelectable(true);
                        tv.setPadding(48, 32, 48, 0);
                        new android.app.AlertDialog.Builder(this)
                                .setTitle("NPU benchmark")
                                .setView(tv)
                                .setPositiveButton("OK", null)
                                .show();
                    });
                }).start();
            });

    private final ActivityResultLauncher<String> videoModelPicker =
            registerForActivityResult(new ActivityResultContracts.GetContent(), uri -> {
                if (uri == null) return;
                artCnnOn = false;
                loadVideoModel(uri, false);
            });

    /** Loads and benchmarks a video model off the GL thread, then switches to it. [source] is a Uri or an asset name. */
    private void loadVideoModel(final Object source, final boolean artCnn) {
                final int token = ++modelLoadToken;
                final int w = srcW, h = srcH;
                final int dw = renderer.getOutW(), dh = renderer.getOutH();
                final float fps = videoFps();
                Toast.makeText(this, "Loading and benchmarking model\u2026", Toast.LENGTH_SHORT).show();
                // Load + benchmark off the GL thread so playback never stalls.
                new Thread(() -> {
                    SrEngine engine = null;
                    try {
                        Object model = source;
                        String slow = null;
                        if (artCnn) {
                            byte[] bundled = readAssetBytes("models/ArtCNN_C4F16_luma.onnx");
                            int[][] candidates = AdaptiveQualityController.candidateSizes(w, h);
                            String lastReason = "No compatible model input size was found.";
                            for (int[] size : candidates) {
                                SrEngine candidate = null;
                                try {
                                    byte[] resized = OnnxSize.withInputSize(bundled, size[0], size[1], 2);
                                    candidate = new SrEngine(this, resized, true);
                                    String candidateVerdict = candidate.realtimeVerdict(w, h, dw, dh, fps);
                                    if (candidateVerdict == null) {
                                        engine = candidate;
                                        slow = null;
                                        break;
                                    }
                                    lastReason = candidateVerdict + candidate.whereTimeGoes();
                                } catch (Throwable candidateError) {
                                    lastReason = candidateError.getMessage() == null
                                            ? candidateError.getClass().getSimpleName() : candidateError.getMessage();
                                }
                                if (candidate != null) candidate.close();
                            }
                            if (engine == null) slow = lastReason;
                        } else {
                            engine = new SrEngine(this, model, true);
                            slow = engine.realtimeVerdict(w, h, dw, dh, fps);
                            if (slow != null) slow += engine.whereTimeGoes();
                        }
                        final String verdict = slow;
                        if (verdict != null) {
                            if (engine != null) engine.close();
                            runOnUiThread(() -> {
                                if (artCnn && token == modelLoadToken) { artCnnOn = false; saveSettings(); syncSettingsUi(); }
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
                        final String readyMsg = String.format(Locale.US, "Neural ready: %dx, %s\n%s", ok.scale, ok.backend, ok.modelInfo) + t
                                + "\n" + ok.powerNote();
                        glView.queueEvent(() -> {
                            if (token != modelLoadToken) { ok.close(); return; }   // the user chose something else meanwhile
                            SrEngine old = renderer.getNeuralEngine();
                            renderer.setNeuralEngine(ok, budget);
                            if (old != null) old.close();
                            modeIndex = UpscaleRenderer.MODE_NEURAL;
                            renderer.setMode(modeIndex);
                            runOnUiThread(() -> {
                                artCnnOn = artCnn;
                                artCnnLoaded = artCnn;
                                enhancementEnabled = true;
                                if (enhancementSwitch != null) enhancementSwitch.setChecked(true);
                                saveSettings();
                                syncSettingsUi();
                                if (artCnn) {   // reloads on every change of video size, so no dialog
                                    // two short lines: Android cuts a longer toast off
                                    Toast.makeText(this, String.format(Locale.US, "ArtCNN %dx%d: %.1f ms a frame on %s\n%s", ok.tileW, ok.tileH,
                                            ok.benchmarkFullFrameMs(), ok.backend.startsWith("NPU") ? "NPU" : "CPU", ok.powerNote()).trim(), Toast.LENGTH_LONG).show();
                                    return;
                                }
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
                        runOnUiThread(() -> {
                            if (artCnn && token == modelLoadToken) { artCnnOn = false; saveSettings(); syncSettingsUi(); }
                            Toast.makeText(this, "Failed to load model: " + msg, Toast.LENGTH_LONG).show();
                        });
                    }
                }, "sr-load").start();
    }

    /** ArtCNN on the NPU, sized for the current video. */
    private void useArtCnn() {
        enhancementEnabled = true;
        if (enhancementSwitch != null) enhancementSwitch.setChecked(true);
        if (srcW <= 0 || srcH <= 0) {   // loads as soon as a video reports its size
            artCnnOn = true;
            saveSettings();
            Toast.makeText(this, "ArtCNN will load when a video is open", Toast.LENGTH_SHORT).show();
            return;
        }
        artCnnOn = true;
        final int[] want = OnnxSize.modelSize(srcW, srcH);
        final SrEngine now = renderer.getNeuralEngine();
        if (modeIndex == UpscaleRenderer.MODE_NEURAL && now != null && now.tileW == want[0] && now.tileH == want[1] && artCnnLoaded) return;
        loadVideoModel(null, true);
    }

    private byte[] readAssetBytes(String name) throws java.io.IOException {
        try (java.io.InputStream in = getAssets().open(name)) {
            java.io.ByteArrayOutputStream out = new java.io.ByteArrayOutputStream();
            byte[] buf = new byte[8192];
            int n;
            while ((n = in.read(buf)) > 0) out.write(buf, 0, n);
            return out.toByteArray();
        }
    }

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
                artCnnOn = false;
                modeIndex = gsrSupported ? UpscaleRenderer.MODE_GSR : UpscaleRenderer.MODE_BICUBIC;
                enhancementEnabled = true;
                renderer.setMode(modeIndex);
                saveSettings();
                syncSettingsUi();
                Toast.makeText(MainActivity.this, why, Toast.LENGTH_LONG).show();
            }
            String shaderWhy = renderer.takeShaderProblem();   // the choice is kept; GSR draws until it is tapped again
            if (shaderWhy != null) Toast.makeText(MainActivity.this, shaderWhy, Toast.LENGTH_LONG).show();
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
        CrashReporter.install(this);
        WindowCompat.setDecorFitsSystemWindows(getWindow(), false);
        prefs = getSharedPreferences("settings", MODE_PRIVATE);
        if (Build.VERSION.SDK_INT >= 28) {
            WindowManager.LayoutParams a = getWindow().getAttributes();
            a.layoutInDisplayCutoutMode = WindowManager.LayoutParams.LAYOUT_IN_DISPLAY_CUTOUT_MODE_SHORT_EDGES;
            getWindow().setAttributes(a);
        }
        setContentView(R.layout.activity_main);
        bindViews();
        CrashReporter.showLast(this, prefs);
        loadSettings();
        glView.setEGLContextClientVersion(3);
        renderer = new UpscaleRenderer(this, glView, this);
        glView.setRenderer(renderer);
        heatWatch = new HeatWatch(this, level -> {
            renderer.setHeat(level);
            Toast.makeText(this, HeatGuard.message(level), Toast.LENGTH_LONG).show();
        });
        glView.setRenderMode(GLSurfaceView.RENDERMODE_WHEN_DIRTY);
        parallax = new ParallaxController(this, renderer, glView, prefs);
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
        parallax.resume();
        handler.post(tick);
        heatWatch.start();
    }

    @Override
    protected void onPause() {
        handler.removeCallbacks(tick);
        heatWatch.stop();
        saveLast();
        saveSettings();
        if (player != null) {
            player.pause();
            player.clearVideoSurface();
        }
        parallax.pause();
        glView.onPause();
        super.onPause();
    }

    @Override
    protected void onDestroy() {
        closeFaces();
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
        prevBtn = findViewById(R.id.prevBtn);
        nextBtn = findViewById(R.id.nextBtn);
        epsBtn = findViewById(R.id.epsBtn);
        lutGroupB = findViewById(R.id.lutGroupB);
        audioBtn = findViewById(R.id.audioBtn);
        subsBtn = findViewById(R.id.subsBtn);
        algoGroup = findViewById(R.id.algoGroup);
        algoGsrBtn = findViewById(R.id.algoGsr);
        resGroup = findViewById(R.id.resGroup);
        speedGroup = findViewById(R.id.speedGroup);
        lutGroup = findViewById(R.id.lutGroup);
    }

    @androidx.annotation.OptIn(markerClass = androidx.media3.common.util.UnstableApi.class)
    private void createPlayer() {
        final AudioDelay delay = audioDelay;
        DefaultRenderersFactory renderers = new DefaultRenderersFactory(this) {
            @Override
            protected AudioSink buildAudioSink(android.content.Context context, boolean enableFloatOutput,
                                               boolean enableAudioTrackPlaybackParams) {
                return new DefaultAudioSink.Builder(context)
                        .setAudioProcessors(new AudioProcessor[]{delay})
                        .setEnableFloatOutput(enableFloatOutput)
                        .setEnableAudioTrackPlaybackParams(enableAudioTrackPlaybackParams)
                        .build();
            }
        };
        // One HTTP data source for every URL: cross-protocol redirects, a browser-like User-Agent and per-open headers.
        httpFactory = new DefaultHttpDataSource.Factory()
                .setAllowCrossProtocolRedirects(true)
                .setUserAgent(UrlProbe.DEFAULT_UA)
                .setConnectTimeoutMs(15000)
                .setReadTimeoutMs(15000);
        player = new ExoPlayer.Builder(this, renderers)
                .setMediaSourceFactory(new DefaultMediaSourceFactory(new DefaultDataSource.Factory(this, httpFactory)))
                .build();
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
                if (state == Player.STATE_ENDED) {
                    if (autoNext && folderIdx >= 0 && folderIdx + 1 < folderUris.size()) openEpisode(folderIdx + 1);
                    else showControls();
                }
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
                if (artCnnOn && srcW > 0 && srcH > 0) useArtCnn();   // the model is fixed-size: follow the video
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
                String msg = describeError(e);
                android.util.Log.e("NeuralUpscaler", "Playback error: " + msg, e);
                Toast.makeText(MainActivity.this, msg, Toast.LENGTH_LONG).show();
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
        prevBtn.setOnClickListener(v -> { if (folderIdx > 0) openEpisode(folderIdx - 1); });
        nextBtn.setOnClickListener(v -> { if (folderIdx >= 0 && folderIdx + 1 < folderUris.size()) openEpisode(folderIdx + 1); });
        epsBtn.setOnClickListener(v -> showEpisodeList());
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
        settingsScroll.findViewById(R.id.gameOverlayBtn).setOnClickListener(v -> startGameOverlay());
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

        playerFrame.setOnTouchListener((v, e) -> {
            if (splitOn && playerFrame.getWidth() > 0) {
                // A/B split: grab the divider within ~48 dp of the line and drag it; everything else behaves as usual.
                final float frac = Math.max(0f, Math.min(1f, e.getX() / playerFrame.getWidth()));
                final float grab = 48f * getResources().getDisplayMetrics().density;
                if (e.getActionMasked() == MotionEvent.ACTION_DOWN && Math.abs(e.getX() - splitPos * playerFrame.getWidth()) < grab) draggingSplit = true;
                if (draggingSplit) {
                    splitPos = frac;
                    renderer.setSplit(splitPos);
                    if (e.getActionMasked() == MotionEvent.ACTION_UP || e.getActionMasked() == MotionEvent.ACTION_CANCEL) draggingSplit = false;
                    return true;
                }
            }
            return gd.onTouchEvent(e);
        });
    }

    private void setupSettingsPanel() {
        enhancementSwitch = new MaterialSwitch(this);
        enhancementSwitch.setText("AI video enhancement (automatic quality)");
        enhancementSwitch.setChecked(enhancementEnabled);
        ViewGroup settingsContent = (ViewGroup) algoGroup.getParent();
        settingsContent.addView(enhancementSwitch, settingsContent.indexOfChild(algoGroup));
        enhancementSwitch.setOnCheckedChangeListener((button, enabled) -> {
            if (syncing) return;
            enhancementEnabled = enabled;
            if (!enabled) {
                artCnnOn = false;
                modelLoadToken++;
                modeIndex = UpscaleRenderer.MODE_BILINEAR;
                renderer.setMode(UpscaleRenderer.MODE_BILINEAR);
            } else {
                if (modeIndex == UpscaleRenderer.MODE_BILINEAR)
                    modeIndex = gsrSupported ? UpscaleRenderer.MODE_GSR : UpscaleRenderer.MODE_BICUBIC;
                renderer.setMode(modeIndex);
                if (prefs.getBoolean("artcnn", false) && srcW > 0 && srcH > 0) useArtCnn();
            }
            saveSettings();
            syncSettingsUi();
        });
        algoGroup.addOnButtonCheckedListener((group, checkedId, isChecked) -> {
            if (!isChecked || syncing) return;
            int idx = checkedId == R.id.algoOff ? UpscaleRenderer.MODE_BILINEAR : checkedId == R.id.algoCubic ? UpscaleRenderer.MODE_BICUBIC : UpscaleRenderer.MODE_GSR;
            if (idx == UpscaleRenderer.MODE_GSR && !gsrSupported) {
                Toast.makeText(this, gsrError != null ? "GSR unavailable: " + gsrError : "GSR unavailable", Toast.LENGTH_LONG).show();
                syncSettingsUi();
                return;
            }
            modeIndex = idx;
            enhancementEnabled = idx != UpscaleRenderer.MODE_BILINEAR;
            if (enhancementSwitch != null) enhancementSwitch.setChecked(enhancementEnabled);
            artCnnOn = false;
            modelLoadToken++;
            renderer.setMode(enhancementEnabled ? modeIndex : UpscaleRenderer.MODE_BILINEAR);
            saveSettings();
            syncSettingsUi();
        });
        
        addShaderButtons(settingsContent, settingsContent.indexOfChild(algoGroup) + 1);
        MaterialButton tfliteBtn = new MaterialButton(this, null, com.google.android.material.R.attr.materialButtonOutlinedStyle);
        tfliteBtn.setText("Load custom model for video (.tflite / .onnx / AI Hub .zip)");
        tfliteBtn.setOnClickListener(v -> videoModelPicker.launch("*/*"));
        int index = settingsContent.indexOfChild(algoGroup);
        LinearLayout.LayoutParams lp = new LinearLayout.LayoutParams(ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT);
        lp.setMargins(0, Math.round(8 * getResources().getDisplayMetrics().density), 0, Math.round(16 * getResources().getDisplayMetrics().density));
        settingsContent.addView(tfliteBtn, index + 1, lp);

        MaterialButton benchBtn = new MaterialButton(this, null, com.google.android.material.R.attr.materialButtonOutlinedStyle);
        benchBtn.setText("Benchmark any .tflite on the NPU (speed only)");
        benchBtn.setOnClickListener(v -> benchPicker.launch("*/*"));
        settingsContent.addView(benchBtn, index + 2, new LinearLayout.LayoutParams(lp));

        MaterialButton faceBtn = new MaterialButton(this, null, com.google.android.material.R.attr.materialButtonOutlinedStyle);
        faceBtn.setText("Load face models (pick gfpgan_fp16.tflite and yunet_fp16.tflite together)");
        faceBtn.setOnClickListener(v -> faceModelPicker.launch("*/*"));
        settingsContent.addView(faceBtn, index + 3, new LinearLayout.LayoutParams(lp));
        faceInfoTv = new TextView(this);
        faceInfoTv.setTextSize(12f);
        faceInfoTv.setAlpha(0.7f);
        faceInfoTv.setText("Face restoration: models not loaded. It adds detail to faces from a face-restoration network; it redraws features, so identity can drift.");
        settingsContent.addView(faceInfoTv, index + 4, new LinearLayout.LayoutParams(lp));
        parallax.addTo(settingsContent, index + 5);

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
        findViewById(R.id.folderBtn).setOnClickListener(v -> {
            Intent i = new Intent(Intent.ACTION_OPEN_DOCUMENT_TREE);
            i.addFlags(Intent.FLAG_GRANT_READ_URI_PERMISSION | Intent.FLAG_GRANT_PERSISTABLE_URI_PERMISSION | Intent.FLAG_GRANT_PREFIX_URI_PERMISSION);
            try { startActivityForResult(i, REQ_FOLDER); }
            catch (RuntimeException e) { Toast.makeText(this, "No folder picker available", Toast.LENGTH_SHORT).show(); }
        });
        LinearLayout extras = findViewById(R.id.playbackExtras);
        Chip autoChip = (Chip) getLayoutInflater().inflate(R.layout.chip_filter, extras, false);
        autoChip.setText("Play next episode automatically");
        autoChip.setCheckable(true);
        autoChip.setChecked(autoNext);
        autoChip.setOnCheckedChangeListener((b, on) -> { autoNext = on; saveSettings(); });
        extras.addView(autoChip);
        findViewById(R.id.urlBtn).setOnClickListener(v -> showUrlDialog());
        setupLookSettings();
        syncSettingsUi();
    }

    /** LUT chips and the look sliders. Rows are built here so adding a setting is one line. */
    private void setupLookSettings() {
        buildLutChips();
        LinearLayout tools = findViewById(R.id.lutTools);
        Chip tetra = (Chip) getLayoutInflater().inflate(R.layout.chip_filter, tools, false);
        tetra.setText("Tetrahedral interpolation");
        tetra.setCheckable(true);
        tetra.setChecked(lutTetra);
        tetra.setOnCheckedChangeListener((b, on) -> { lutTetra = on; applyLook(); saveSettings(); });
        tools.addView(tetra);
        Chip split = (Chip) getLayoutInflater().inflate(R.layout.chip_filter, tools, false);
        split.setText("A/B split (drag the line)");
        split.setCheckable(true);
        split.setChecked(false);
        split.setOnCheckedChangeListener((b, on) -> {
            splitOn = on;
            draggingSplit = false;
            renderer.setSplit(on ? splitPos : -1f);
        });
        tools.addView(split);
        MaterialButton imp = new MaterialButton(this, null, com.google.android.material.R.attr.materialButtonOutlinedStyle);
        imp.setText("Import .cube");
        imp.setOnClickListener(v -> lutImportPicker.launch("*/*"));
        tools.addView(imp);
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
        addLookRow(rows, "Deblock (softens 8x8 compression blocks, all modes)", deblockPct, v -> deblockPct = v);
        addLookRow(rows, "LUT blend (0 = LUT A, 100 = LUT B)", blendPct, v -> blendPct = v);
        addLookRow(rows, "Saturation (50 = unchanged)", satPct, v -> satPct = v);
        addLookRow(rows, "Luminance (50 = unchanged, +-1 stop)", lumPct, v -> lumPct = v);
        addRow(rows, "Neural strength (100 = model only, lower blends the plain upscale back in to cut the plastic look)", neuralPct, v -> neuralPct = v, false);
        addRow(rows, "Contrast sharpen (CAS, all modes)", casPct, v -> casPct = v, false);
        for (int i = 0; i < fxPct.length; i++) {
            final int effect = i;
            addRow(rows, FX_LABELS[i], fxPct[i], v -> fxPct[effect] = v, false);
        }
        addRow(rows, "Skin texture (adds fine pore-like detail to smooth skin tones; invented, not recovered)", skinPct, v -> skinPct = v, false);
        addRow(rows, "Audio delay (1% = 2 ms; 40% = 80 ms). The generated-frame and neural steps hold the picture back by 1 to 2 frames, raise this until lips match the voice", avPct, v -> avPct = v, false);
        addRow(rows, "Face restoration (0 = off; needs the two face models, uses the NPU, can cost smoothness)", facePct, v -> facePct = v, false);
        addRow(rows, "Face invention (0 = only add real fine detail, 100 = replace the face, hair edge and jaw with the restored one; can look wrong)", invPct, v -> invPct = v, false);
        setupPresets();
    }

    private void setFaceInfo(String text) {
        runOnUiThread(() -> { if (faceInfoTv != null) faceInfoTv.setText(text); });
    }

    private void closeFaces() {
        if (faces != null) {
            renderer.setFaces(null);
            faces.close();
            faces = null;
        }
    }

    /** Loads the face models in the background once the slider is above 0 and both files are on the phone. */
    private void ensureFaces() {
        if (facePct <= 0 || faces != null || faceLoading) return;
        final java.io.File dir = new java.io.File(getFilesDir(), "face");
        final java.io.File gf = new java.io.File(dir, "gfpgan.tflite"), yn = new java.io.File(dir, "yunet.tflite");
        if (!gf.exists() || !yn.exists()) return;
        faceLoading = true;
        setFaceInfo("Face restoration: loading models...");
        new Thread(() -> {
            try {
                final FaceRestorer f = new FaceRestorer(this, gf, yn, this::setFaceInfo);
                runOnUiThread(() -> {
                    faceLoading = false;
                    if (isDestroyed() || faces != null) { f.close(); return; }
                    faces = f;
                    renderer.setFaces(f);
                    pollFaceInfo();
                });
            } catch (Throwable t) {
                faceLoading = false;
                setFaceInfo("Face restoration unavailable: " + t.getClass().getSimpleName() + ": " + t.getMessage());
            }
        }).start();
    }

    private void pollFaceInfo() {
        if (faces == null || faceInfoTv == null) return;
        if (faces.hasFailed()) return;   // the worker already reported why
        faceInfoTv.setText("Face restoration on. " + faces.info());
        faceInfoTv.postDelayed(this::pollFaceInfo, 700);
    }

    private void addLookRow(LinearLayout parent, String label, int initialPct, java.util.function.IntConsumer set) {
        addRow(parent, label, initialPct, set, true);
    }

    /** inPresets: false keeps the slider out of the preset table (a preset never moves it). */
    private void addRow(LinearLayout parent, String label, int initialPct, java.util.function.IntConsumer set, boolean inPresets) {
        View row = getLayoutInflater().inflate(R.layout.row_slider, parent, false);
        ((TextView) row.findViewById(R.id.rowLabel)).setText(label);
        final TextView value = row.findViewById(R.id.rowValue);
        final Slider slider = row.findViewById(R.id.rowSlider);
        if (inPresets) lookSliders.add(slider);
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
        lutKeyA = null; lutKeyB = null; // presets never use a colour grade
        lutGroup.check(lutIds.get(0));
        lutGroupB.check(lutIdsB.get(0));
        applyLook();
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
        renderer.setLook(lutPct / 100f, clarityPct / 100f, vibrancePct / 100f,
                aaPct / 100f, ditherPct / 100f, detailPct / 100f, denoisePct / 100f, grainPct / 100f);
        renderer.setClean(debandPct / 100f, temporalPct / 100f, deblockPct / 100f);
        renderer.setLut(lutKeyA, lutKeyB, blendPct / 100f, lutTetra);
        renderer.setGrade(satPct / 50f, (lumPct - 50) / 50f);
        renderer.setNeuralBlend(1f - neuralPct / 100f);
        renderer.setSkin(skinPct / 100f);
        renderer.setCas(casPct / 100f);
        final float[] effects = new float[fxPct.length];
        for (int i = 0; i < effects.length; i++) effects[i] = fxPct[i] / 100f;
        renderer.setFx(effects);
        renderer.setFaceAmount(facePct / 100f);
        audioDelay.setDelayMs(avPct * 2);
        renderer.setPictureLagMs(avPct * 2);   // the same lag that the sound is delayed by: faces are placed where the picture is
        renderer.setFaceReplace(invPct / 100f);
        ensureFaces();
    }

    /** The two bundled mpv shader presets, as a row under the built-in scalers. */
    private void addShaderButtons(ViewGroup parent, int at) {
        TextView label = new TextView(this);
        label.setText("Neural shaders (GPU)");
        parent.addView(label, at);
        final String[] names = {"ArtCNN: live action (NPU)", "Anime4K: animation (GPU, may be slow)"};
        final int[] modes = {UpscaleRenderer.MODE_ARTCNN, UpscaleRenderer.MODE_ANIME4K};
        for (int i = 0; i < names.length; i++) {
            final int mode = modes[i];
            MaterialButton b = new MaterialButton(this, null, com.google.android.material.R.attr.materialButtonOutlinedStyle);
            b.setText(names[i]);
            b.setOnClickListener(v -> {
                if (mode == UpscaleRenderer.MODE_ARTCNN) { useArtCnn(); return; }
                artCnnOn = false;
                modelLoadToken++;
                modeIndex = mode;
                enhancementEnabled = true;
                if (enhancementSwitch != null) enhancementSwitch.setChecked(true);
                renderer.setMode(modeIndex);
                saveSettings();
                syncSettingsUi();
                Toast.makeText(this, MODE_NAMES[mode] + " on" + (interpOn ? " (turn interpolation off to see it)" : ""), Toast.LENGTH_SHORT).show();
            });
            parent.addView(b, at + 1 + i);
            shaderButtons.add(b);
        }
    }

    private void syncSettingsUi() {
        syncing = true;
        if (enhancementSwitch != null) enhancementSwitch.setChecked(enhancementEnabled);
        for (int i = 0; i < shaderButtons.size(); i++)   // the chosen preset is shown filled in
            shaderButtons.get(i).setAlpha((i == 0 ? artCnnOn && modeIndex == UpscaleRenderer.MODE_NEURAL
                    : modeIndex == UpscaleRenderer.MODE_ANIME4K) ? 1f : 0.55f);
        if (modeIndex >= UpscaleRenderer.MODE_NEURAL) {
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
        renderer.setMode(enhancementEnabled ? modeIndex : UpscaleRenderer.MODE_BILINEAR);
        renderer.setSharpness(sharpPct / 100f);
        applyLook();
        renderer.setInterpolation(interpOn);
    }

    private void loadSettings() {
        modeIndex = prefs.getInt("mode", UpscaleRenderer.MODE_GSR);
        enhancementEnabled = prefs.contains("enhancementEnabled")
                ? prefs.getBoolean("enhancementEnabled", true)
                : modeIndex != UpscaleRenderer.MODE_BILINEAR;
        artCnnOn = prefs.getBoolean("artcnn", false) || modeIndex == UpscaleRenderer.MODE_ARTCNN;   // loads with the first video
        if (modeIndex == UpscaleRenderer.MODE_NEURAL || modeIndex == UpscaleRenderer.MODE_ARTCNN)
            modeIndex = UpscaleRenderer.MODE_GSR; // Reset on load since we don't save the Uri
        resIndex = Math.max(0, Math.min(RES_H.length - 1, prefs.getInt("res", 0)));
        sharpPct = prefs.getInt("sharp", 80);
        interpOn = prefs.getBoolean("interp", false);
        aspectMode = Math.max(0, Math.min(2, prefs.getInt("aspect", 0)));
        speedIndex = Math.max(0, Math.min(SPEEDS.length - 1, prefs.getInt("speed", 2)));
        lutKeyA = prefs.getString("lutKeyA", null);
        if (lutKeyA == null) { // older versions saved an index into the bundled list
            final int old = prefs.getInt("lut", 0);
            if (old > 0 && old <= UpscaleRenderer.LUT_ASSETS.length) lutKeyA = "asset:" + UpscaleRenderer.LUT_ASSETS[old - 1];
        }
        if (lutKeyA != null && lutKeyA.isEmpty()) lutKeyA = null;
        lutKeyB = prefs.getString("lutKeyB", null);
        if (lutKeyB != null && lutKeyB.isEmpty()) lutKeyB = null;
        lutTetra = prefs.getBoolean("lutTetra", false);
        autoNext = prefs.getBoolean("autoNext", false);
        deblockPct = prefs.getInt("deblockPct", 0);
        blendPct = prefs.getInt("blendPct", 0);
        neuralPct = prefs.getInt("neuralPct", 100);
        skinPct = prefs.getInt("skinPct", 0);
        casPct = prefs.getInt("casPct", 0);
        for (int i = 0; i < fxPct.length; i++) fxPct[i] = prefs.getInt(LookSettings.FX_KEYS[i], 0);
        facePct = prefs.getInt("facePct2", 100);
        avPct = prefs.getInt("avPct", 40);
        invPct = prefs.getInt("invPct2", 100);
        satPct = prefs.getInt("satPct", 50);
        lumPct = prefs.getInt("lumPct", 50);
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
        prefs.edit().putBoolean("artcnn", artCnnOn).apply();
        final android.content.SharedPreferences.Editor fxEditor = prefs.edit();
        for (int i = 0; i < fxPct.length; i++) fxEditor.putInt(LookSettings.FX_KEYS[i], fxPct[i]);
        fxEditor.apply();
        prefs.edit()
                .putInt("mode", modeIndex)
                .putBoolean("enhancementEnabled", enhancementEnabled)
                .putInt("res", resIndex)
                .putInt("sharp", sharpPct)
                .putBoolean("interp", interpOn)
                .putInt("aspect", aspectMode)
                .putInt("speed", speedIndex)
                .putString("lutKeyA", lutKeyA == null ? "" : lutKeyA)
                .putString("lutKeyB", lutKeyB == null ? "" : lutKeyB)
                .putBoolean("lutTetra", lutTetra)
                .putBoolean("autoNext", autoNext)
                .putInt("deblockPct", deblockPct)
                .putInt("blendPct", blendPct)
                .putInt("neuralPct", neuralPct)
                .putInt("skinPct", skinPct)
                .putInt("casPct", casPct)
                .putInt("facePct2", facePct)
                .putInt("avPct", avPct)
                .putInt("invPct2", invPct)
                .putInt("satPct", satPct)
                .putInt("lumPct", lumPct)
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
        final String tree = prefs.getString("treeUri", null);
        if (tree != null) loadFolder(Uri.parse(tree), u == null ? null : Uri.parse(u), false);
        if (u == null) return;
        long pos = prefs.getLong("lastPos", 0);
        openUri(Uri.parse(u), false, pos);
    }

    private boolean handleIntent(Intent intent) {
        if (intent == null) return false;
        if (Intent.ACTION_VIEW.equals(intent.getAction()) && intent.getData() != null) {
            // External players pass request headers (a Referer, say) as the "headers" extra: name, value, name, value ...
            java.util.Map<String, String> headers = ExternalLink.headers(intent.getStringArrayExtra("headers"));
            if (headers.isEmpty()) openUri(intent.getData(), true, 0);
            else openUri(intent.getData(), true, 0, headers);
            return true;
        }
        if (Intent.ACTION_SEND.equals(intent.getAction())) {
            String link = ExternalLink.firstUrl(intent.getStringExtra(Intent.EXTRA_TEXT));
            if (link == null) Toast.makeText(this, "No web link in the shared text.", Toast.LENGTH_LONG).show();
            else openUri(Uri.parse(link), true, 0);
            return true;
        }
        return false;
    }

    private void openUri(Uri uri, boolean play, long startMs) {
        if (YoutubeUrl.isYoutube(uri.toString())) { openYoutube(uri, play, startMs); return; }
        String saved = prefs.getString("urlHeaders:" + uri, null);
        openUri(uri, play, startMs, UrlSniffer.parseHeaders(saved));
    }

    private void openUri(Uri uri, boolean play, long startMs, java.util.Map<String, String> headers) {
        if (YoutubeUrl.isYoutube(uri.toString())) { openYoutube(uri, play, startMs); return; }   // YOUTUBE-ENTRY
        if (openDrm(uri, play, startMs, headers)) return;   // DRM-ENTRY
        hasMedia = true;
        folderIdx = folderUris.indexOf(uri); // -1 when this video is not from the chosen folder, so Next / Previous stay off
        updateEpisodeButtons();
        emptyState.setVisibility(View.GONE);
        titleText.setText(displayName(uri));
        sliderMax = -1;
        subtitleText.setVisibility(View.GONE);
        final int token = ++openToken;
        final String url = uri.toString();
        if (!UrlSniffer.isNetwork(url)) {
            startPlayback(MediaItem.fromUri(uri), play, startMs, headers);
            return;
        }
        // A web address: look at what it really is first (off the UI thread), so a wrong extension, a redirect,
        // a DASH or Smooth manifest, or an HTML page is handled instead of failing inside the extractor.
        Toast.makeText(this, "Opening...", Toast.LENGTH_SHORT).show();
        final java.util.Map<String, String> hdr = headers;
        new Thread(() -> {
            final UrlProbe.Result r = UrlProbe.probe(url, hdr, 10000);
            runOnUiThread(() -> {
                if (token != openToken || isFinishing()) return;
                if (r.blocksPlayback() && url.regionMatches(true, 0, "http", 0, 4)) { sniffInWebView(url, r.problem, play, startMs, token); return; }   // WEB-SNIFF
                if (r.blocksPlayback()) {
                    hasMedia = false;
                    emptyState.setVisibility(View.VISIBLE);
                    Toast.makeText(this, r.problem != null ? r.problem : "Cannot play this address.", Toast.LENGTH_LONG).show();
                    return;
                }
                MediaItem.Builder b = new MediaItem.Builder().setUri(r.finalUrl != null ? r.finalUrl : url);
                String mime = UrlSniffer.mimeFor(r.kind);
                if (mime != null) b.setMimeType(mime);
                java.util.Map<String, String> use = new java.util.LinkedHashMap<>();
                if (hdr != null) use.putAll(hdr);
                if (r.pageUrl != null) {   // the video was found inside a web page: the player must ask the way the page did
                    boolean has = false;
                    for (String k : use.keySet()) if (k.equalsIgnoreCase("Referer")) has = true;
                    if (!has) use.put("Referer", r.pageUrl);
                    Toast.makeText(this, "Found the video inside that page", Toast.LENGTH_SHORT).show();
                }
                startPlayback(b.build(), play, startMs, use);
            });
        }, "url-probe").start();
    }

    private void startPlayback(MediaItem item, boolean play, long startMs, java.util.Map<String, String> headers) {
        if (httpFactory != null) httpFactory.setDefaultRequestProperties(headers != null ? headers : new java.util.HashMap<String, String>());
        player.setMediaItem(item, startMs);
        player.prepare();
        player.setPlayWhenReady(play);
        showControls();
    }

    /** Names the real cause (HTTP status, host, manifest vs container) instead of only the Media3 error code. */
    private static String describeError(PlaybackException e) {
        StringBuilder sb = new StringBuilder("Playback error: ").append(e.getErrorCodeName());
        for (Throwable t = e.getCause(); t != null; t = t.getCause()) {
            if (t instanceof HttpDataSource.InvalidResponseCodeException) {
                int code = ((HttpDataSource.InvalidResponseCodeException) t).responseCode;
                String why = UrlSniffer.explainStatus(code);
                return why != null ? why : sb.append(" (HTTP ").append(code).append(")").toString();
            }
            if (t instanceof HttpDataSource.HttpDataSourceException && t.getCause() != null) continue;
            if (t.getMessage() != null && !t.getMessage().isEmpty() && t.getCause() == null) {
                sb.append(": ").append(t.getMessage());
                break;
            }
        }
        if (e.errorCode == PlaybackException.ERROR_CODE_PARSING_CONTAINER_UNSUPPORTED
                || e.errorCode == PlaybackException.ERROR_CODE_PARSING_MANIFEST_UNSUPPORTED)
            sb.append(". This is not a video stream the player can read. Try the direct video link.");
        return sb.toString();
    }

    // ---------------------------------------------------------------------------------------------------
    // Episodes. The chosen folder's videos, sorted by name (numbers compared as numbers, so "Ep 2" comes before "Ep 10").
    // ---------------------------------------------------------------------------------------------------

    /**
     * Lists the videos directly inside [tree] in the background, then updates the buttons. [current] (the video being
     * opened or resumed, may be null) sets the position in the list; with [chooseStart] a list of the episodes is shown to pick one.
     */
    private void loadFolder(Uri tree, Uri current, boolean chooseStart) {
        new Thread(() -> {
            final List<String[]> found = new ArrayList<>(); // {documentId, name}
            try {
                final Uri children = DocumentsContract.buildChildDocumentsUriUsingTree(tree, DocumentsContract.getTreeDocumentId(tree));
                try (Cursor c = getContentResolver().query(children, new String[]{
                        DocumentsContract.Document.COLUMN_DOCUMENT_ID, DocumentsContract.Document.COLUMN_DISPLAY_NAME,
                        DocumentsContract.Document.COLUMN_MIME_TYPE}, null, null, null)) {
                    while (c != null && c.moveToNext()) {
                        final String id = c.getString(0), name = c.getString(1), mime = c.getString(2);
                        if (name == null || DocumentsContract.Document.MIME_TYPE_DIR.equals(mime)) continue;
                        final String low = name.toLowerCase(Locale.US);
                        boolean video = mime != null && mime.startsWith("video/");
                        for (String ext : VIDEO_EXT) if (low.endsWith(ext)) video = true;
                        if (video) found.add(new String[]{id, name});
                    }
                }
            } catch (RuntimeException e) {
                runOnUiThread(() -> Toast.makeText(this, "Could not read the folder: " + e.getMessage(), Toast.LENGTH_LONG).show());
                return;
            }
            java.util.Collections.sort(found, (x, y) -> NaturalOrder.compare(x[1], y[1]));
            runOnUiThread(() -> {
                folderUris.clear();
                folderNames.clear();
                for (String[] f : found) {
                    folderUris.add(DocumentsContract.buildDocumentUriUsingTree(tree, f[0]));
                    folderNames.add(f[1]);
                }
                folderIdx = current == null ? -1 : folderUris.indexOf(current);
                updateEpisodeButtons();
                if (chooseStart) {
                    if (folderUris.isEmpty()) Toast.makeText(this, "No videos found in that folder", Toast.LENGTH_LONG).show();
                    else showEpisodeList();
                }
            });
        }).start();
    }

    private void updateEpisodeButtons() {
        final boolean have = !folderUris.isEmpty();
        epsBtn.setVisibility(have ? View.VISIBLE : View.GONE);
        prevBtn.setVisibility(have ? View.VISIBLE : View.GONE);
        nextBtn.setVisibility(have ? View.VISIBLE : View.GONE);
        prevBtn.setEnabled(folderIdx > 0);
        nextBtn.setEnabled(folderIdx >= 0 && folderIdx + 1 < folderUris.size());
        prevBtn.setAlpha(prevBtn.isEnabled() ? 1f : 0.4f);
        nextBtn.setAlpha(nextBtn.isEnabled() ? 1f : 0.4f);
    }

    private void showEpisodeList() {
        if (folderUris.isEmpty()) return;
        new android.app.AlertDialog.Builder(this)
                .setTitle("Episodes")
                .setSingleChoiceItems(folderNames.toArray(new String[0]), folderIdx, (d, which) -> { d.dismiss(); openEpisode(which); })
                .setNegativeButton("Close", null)
                .show();
    }

    private void openEpisode(int idx) {
        if (idx < 0 || idx >= folderUris.size()) return;
        folderIdx = idx;
        updateEpisodeButtons();
        openUri(folderUris.get(idx), true, 0);
    }

    // ---------------------------------------------------------------------------------------------------
    // LUT chips and .cube import
    // ---------------------------------------------------------------------------------------------------

    /** Rebuilds the bundled + imported LUT list and the chips of both LUT groups. */
    private void buildLutChips() {
        lutKeys.clear(); lutNames.clear();
        lutKeys.add(null); lutNames.add("Off");
        for (int i = 0; i < UpscaleRenderer.LUT_ASSETS.length; i++) {
            lutKeys.add("asset:" + UpscaleRenderer.LUT_ASSETS[i]);
            lutNames.add(LUT_LABELS[i + 1]);
        }
        final java.io.File[] custom = new java.io.File(getFilesDir(), "luts").listFiles();
        if (custom != null) {
            java.util.Arrays.sort(custom, (x, y) -> x.getName().compareToIgnoreCase(y.getName()));
            for (java.io.File f : custom) {
                if (!f.getName().toLowerCase(Locale.US).endsWith(".cube")) continue;
                lutKeys.add("file:" + f.getAbsolutePath());
                lutNames.add(f.getName().substring(0, f.getName().length() - 5));
            }
        }
        if (lutKeyA != null && !lutKeys.contains(lutKeyA)) lutKeyA = null; // an imported file that is gone
        if (lutKeyB != null && !lutKeys.contains(lutKeyB)) lutKeyB = null;
        fillLutGroup(lutGroup, lutIds, true);
        fillLutGroup(lutGroupB, lutIdsB, false);
    }

    private void fillLutGroup(ChipGroup group, List<Integer> ids, boolean isA) {
        group.setOnCheckedStateChangeListener(null);
        group.removeAllViews();
        ids.clear();
        for (String label : lutNames) {
            Chip chip = (Chip) getLayoutInflater().inflate(R.layout.chip_filter, group, false);
            chip.setText(label);
            int id = View.generateViewId();
            chip.setId(id);
            ids.add(id);
            group.addView(chip);
        }
        group.check(ids.get(Math.max(0, lutKeys.indexOf(isA ? lutKeyA : lutKeyB))));
        group.setOnCheckedStateChangeListener((g, checked) -> {
            if (checked.isEmpty()) return;
            final String key = lutKeys.get(Math.max(0, ids.indexOf(checked.get(0))));
            if (isA) lutKeyA = key; else lutKeyB = key;
            applyLook();
            saveSettings();
        });
    }

    /** Copies a picked .cube into the app's files folder after checking it parses, then selects it as LUT A. */
    private void importLut(Uri uri) {
        final String shown = displayName(uri);
        new Thread(() -> {
            try {
                java.io.ByteArrayOutputStream bos = new java.io.ByteArrayOutputStream();
                try (java.io.InputStream in = getContentResolver().openInputStream(uri)) {
                    byte[] buf = new byte[1 << 16];
                    int n;
                    while (in != null && (n = in.read(buf)) > 0) {
                        bos.write(buf, 0, n);
                        if (bos.size() > 64 * 1024 * 1024) throw new IllegalArgumentException("File is too big for a LUT");
                    }
                }
                final byte[] data = bos.toByteArray();
                CubeLutKt.parseCube(new String(data, java.nio.charset.StandardCharsets.UTF_8)); // throws with a readable reason
                String base = shown.replaceAll("(?i)\\.cube$", "").replaceAll("[^A-Za-z0-9 _.-]", "_");
                if (base.isEmpty()) base = "LUT";
                final java.io.File dir = new java.io.File(getFilesDir(), "luts");
                dir.mkdirs();
                final java.io.File out = new java.io.File(dir, base + ".cube");
                try (java.io.FileOutputStream os = new java.io.FileOutputStream(out)) { os.write(data); }
                runOnUiThread(() -> {
                    lutKeyA = "file:" + out.getAbsolutePath();
                    buildLutChips();
                    applyLook();
                    saveSettings();
                    Toast.makeText(this, "Imported " + out.getName() + " and selected it as LUT A", Toast.LENGTH_SHORT).show();
                });
            } catch (Exception e) {
                runOnUiThread(() -> Toast.makeText(this, "Not a usable .cube file: " + e.getMessage(), Toast.LENGTH_LONG).show());
            }
        }).start();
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
                enhancementEnabled = true;
                renderer.setMode(enhancementEnabled ? modeIndex : UpscaleRenderer.MODE_BILINEAR);
                saveSettings();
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
        else if (req == REQ_FOLDER) {
            prefs.edit().putString("treeUri", uri.toString()).apply();
            loadFolder(uri, null, true);
        }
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
        input.setHint("https://example.com/video.mp4 (.m3u8, .mpd, rtsp://, any direct link)");
        input.setSingleLine(true);
        final EditText hdrIn = new EditText(this);
        hdrIn.setHint("Optional headers, one per line:\nReferer: https://site.com/\nUser-Agent: ...");
        hdrIn.setMinLines(2);
        hdrIn.setGravity(android.view.Gravity.TOP);
        LinearLayout box = new LinearLayout(this);
        box.setOrientation(LinearLayout.VERTICAL);
        int pad = Math.round(20 * getResources().getDisplayMetrics().density);
        box.setPadding(pad, pad / 2, pad, 0);
        box.addView(input);
        box.addView(hdrIn);
        new MaterialAlertDialogBuilder(this)
                .setTitle("Open URL")
                .setView(box)
                .setPositiveButton("Play", (d, w) -> {
                    String u = UrlSniffer.normalise(input.getText().toString());
                    if (u.isEmpty()) return;
                    String h = hdrIn.getText().toString();
                    prefs.edit().putString("urlHeaders:" + Uri.parse(u), h).apply();
                    openUri(Uri.parse(u), true, 0, UrlSniffer.parseHeaders(h));
                })
                .setNeutralButton("Browse", (d, w) -> {
                    String u = UrlSniffer.normalise(input.getText().toString());
                    openBrowser(u.isEmpty() ? "https://www.google.com" : u);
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

    private void openYoutube(Uri link, boolean play, long startMs) {
        hasMedia = true;
        emptyState.setVisibility(View.GONE);
        titleText.setText("YouTube: finding the stream...");
        new Thread(() -> {
            try {
                final YoutubeResolver.Streams s = YoutubeResolver.resolve(link.toString());
                runOnUiThread(() -> playYoutube(s, play, startMs, s.video != null && s.audio != null));
            } catch (Exception e) {
                runOnUiThread(() -> titleText.setText("YouTube failed: " + e.getMessage()));
            }
        }).start();
    }

    private void playYoutube(YoutubeResolver.Streams s, boolean play, long startMs, boolean merged) {
        titleText.setText(s.title);
        final androidx.media3.datasource.DefaultHttpDataSource.Factory http = new androidx.media3.datasource.DefaultHttpDataSource.Factory()
                .setAllowCrossProtocolRedirects(true);
        final androidx.media3.exoplayer.source.ProgressiveMediaSource.Factory f = new androidx.media3.exoplayer.source.ProgressiveMediaSource.Factory(http);
        final androidx.media3.exoplayer.source.MediaSource src = merged
                ? new androidx.media3.exoplayer.source.MergingMediaSource(f.createMediaSource(MediaItem.fromUri(s.video)), f.createMediaSource(MediaItem.fromUri(s.audio)))
                : f.createMediaSource(MediaItem.fromUri(s.muxed != null ? s.muxed : s.video));
        player.setMediaSource(src, startMs);
        player.prepare();
        player.setPlayWhenReady(play);
        showControls();
        if (merged && s.muxed != null) {   // separate streams can be refused; fall back once to the single-file stream
            player.addListener(new androidx.media3.common.Player.Listener() {
                @Override public void onPlayerError(androidx.media3.common.PlaybackException error) {
                    player.removeListener(this);
                    playYoutube(s, true, player.getCurrentPosition(), false);
                }
            });
        }
    }

    /** The address is a page the probe could not play: open it in a hidden browser and use the video it requests. */
    private void sniffInWebView(String url, String problem, boolean play, long startMs, int token) {
        Toast.makeText(this, "Reading the page like a browser...", Toast.LENGTH_SHORT).show();
        WebSniffer.sniff(this, url, 25000, (media, headers) -> {
            if (token != openToken || isFinishing()) return;
            if (media == null) {
                hasMedia = false;
                emptyState.setVisibility(View.VISIBLE);
                new MaterialAlertDialogBuilder(this)
                        .setTitle("No video found")
                        .setMessage((problem != null ? problem : "Cannot play this address.") + " The hidden browser saw no video. Open the page yourself and press play?")
                        .setPositiveButton("Browse the page", (d, w) -> openBrowser(url))
                        .setNegativeButton("Cancel", null)
                        .show();
                return;
            }
            final MediaItem.Builder b = new MediaItem.Builder().setUri(media);
            if (media.toLowerCase(java.util.Locale.ROOT).contains(".m3u8")) b.setMimeType(androidx.media3.common.MimeTypes.APPLICATION_M3U8);
            else if (media.toLowerCase(java.util.Locale.ROOT).contains(".mpd")) b.setMimeType(androidx.media3.common.MimeTypes.APPLICATION_MPD);
            titleText.setText(url);
            startPlayback(b.build(), play, startMs, headers);
        });
    }

    /** Experimental: draw the upscaled picture of another app (a game) over it. */
    private void startGameOverlay() {
        if (!android.provider.Settings.canDrawOverlays(this)) {
            Toast.makeText(this, "Allow \"Display over other apps\" for this app, then tap Game overlay again.", Toast.LENGTH_LONG).show();
            startActivity(new Intent(android.provider.Settings.ACTION_MANAGE_OVERLAY_PERMISSION, Uri.parse("package:" + getPackageName())));
            return;
        }
        if (android.os.Build.VERSION.SDK_INT >= 33
                && checkSelfPermission(android.Manifest.permission.POST_NOTIFICATIONS) != android.content.pm.PackageManager.PERMISSION_GRANTED) {
            requestPermissions(new String[]{android.Manifest.permission.POST_NOTIFICATIONS}, 41);   // so the Stop button is visible
        }
        final int[] percents = {100, 75, 50};
        new MaterialAlertDialogBuilder(this)
                .setTitle("Capture size (match the game's render scale)")
                .setItems(new String[]{"100% (game draws at full resolution)", "75%", "50%"}, (d, which) -> {
                    overlayScalePct = percents[which];
                    Toast.makeText(this, "Start the game first. When asked, share ONE app (the game), not the whole screen.", Toast.LENGTH_LONG).show();
                    projectionLauncher.launch(getSystemService(android.media.projection.MediaProjectionManager.class).createScreenCaptureIntent());
                })
                .setNegativeButton("Cancel", null)
                .show();
    }

    private void openBrowser(String url) {
        browseLauncher.launch(new android.content.Intent(this, BrowseActivity.class).putExtra(BrowseActivity.EXTRA_START, url));
    }

    /** The visible browser found a video: play it the way the page would, with its address and cookies. */
    private void playCaptured(String media, String page, String cookie) {
        openToken++;   // cancels any open still in progress
        hasMedia = true;
        emptyState.setVisibility(View.GONE);
        titleText.setText(page != null ? page : media);
        final java.util.Map<String, String> headers = new java.util.LinkedHashMap<>();
        if (page != null) {
            headers.put("Referer", page);
            final Uri p = Uri.parse(page);
            if (p.getScheme() != null && p.getAuthority() != null) headers.put("Origin", p.getScheme() + "://" + p.getAuthority());
        }
        if (cookie != null && !cookie.isEmpty()) headers.put("Cookie", cookie);
        final MediaItem.Builder b = new MediaItem.Builder().setUri(media);
        final String mime = UrlSniffer.mimeFor(UrlSniffer.byUrl(media));
        if (mime != null) b.setMimeType(mime);
        startPlayback(b.build(), true, 0, headers);
    }

    /** Widevine: "https://host/stream.mpd#widevine=<licence URL, encoded>&lh=<Header:Value, encoded>". Returns false for ordinary addresses. */
    private boolean openDrm(Uri uri, boolean play, long startMs, java.util.Map<String, String> headers) {
        final String frag = uri.getEncodedFragment();
        if (frag == null || !frag.contains("widevine=")) return false;
        String license = null;
        final java.util.Map<String, String> licenseHeaders = new java.util.LinkedHashMap<>();
        for (String part : frag.split("&")) {
            final int eq = part.indexOf('=');
            if (eq < 0) continue;
            final String key = part.substring(0, eq), value = Uri.decode(part.substring(eq + 1));
            if (key.equals("widevine")) license = value;
            else if (key.equals("lh")) {
                final int colon = value.indexOf(':');
                if (colon > 0) licenseHeaders.put(value.substring(0, colon).trim(), value.substring(colon + 1).trim());
            }
        }
        if (license == null || license.isEmpty()) return false;
        final String stream = uri.buildUpon().fragment(null).build().toString();
        hasMedia = true;
        emptyState.setVisibility(View.GONE);
        titleText.setText(stream);
        final MediaItem.DrmConfiguration drm = new MediaItem.DrmConfiguration.Builder(C.WIDEVINE_UUID)
                .setLicenseUri(license).setLicenseRequestHeaders(licenseHeaders).setMultiSession(true).build();
        final MediaItem.Builder b = new MediaItem.Builder().setUri(stream).setDrmConfiguration(drm);
        final String lower = stream.toLowerCase(java.util.Locale.ROOT);
        final String known = UrlSniffer.mimeFor(UrlSniffer.byUrl(stream));   // also finds ?format=m3u8 and Smooth Streaming, which the checks below miss
        if (known != null) b.setMimeType(known);
        else if (lower.contains(".m3u8")) b.setMimeType(androidx.media3.common.MimeTypes.APPLICATION_M3U8);
        else if (lower.contains(".mpd")) b.setMimeType(androidx.media3.common.MimeTypes.APPLICATION_MPD);
        startPlayback(b.build(), play, startMs, headers);   // the Referer / User-Agent lines from the dialog apply to protected streams too
        return true;
    }
}
