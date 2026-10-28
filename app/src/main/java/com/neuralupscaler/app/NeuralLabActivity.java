package com.neuralupscaler.app;

import android.content.ContentValues;
import android.graphics.Bitmap;
import android.graphics.BitmapFactory;
import android.net.Uri;
import android.os.Build;
import android.os.Bundle;
import android.os.Handler;
import android.os.Looper;
import android.provider.MediaStore;
import android.view.View;
import android.view.ViewGroup;
import android.widget.ArrayAdapter;
import android.widget.Button;
import android.widget.ImageView;
import android.widget.LinearLayout;
import android.widget.Spinner;
import android.widget.TextView;
import android.widget.Toast;

import androidx.activity.result.ActivityResultLauncher;
import androidx.activity.result.contract.ActivityResultContracts;
import androidx.appcompat.app.AppCompatActivity;

import java.io.InputStream;
import java.io.OutputStream;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;

/** Stills test bench: runs a real w8a8 TFLite super-resolution model on a picked image. */
public class NeuralLabActivity extends AppCompatActivity {
    private static final String[] NAMES = {"QuickSRNet Small (4x)", "XLSR (4x)", "SESR-M5 (4x)", "Real-ESRGAN x4plus"};
    private static final String[] FILES = {"models/quicksrnetsmall.tflite", "models/xlsr.tflite", "models/sesr_m5.tflite", "models/real_esrgan_x4plus.tflite"};
    private static final String[] BACKENDS = {"CPU (XNNPACK)", "NNAPI (NPU if the driver supports it)"};
    private static final int MAX_LONG_SIDE = 960;

    private final ExecutorService exec = Executors.newSingleThreadExecutor();
    private final Handler ui = new Handler(Looper.getMainLooper());
    private Spinner modelSp, backendSp;
    private TextView status;
    private ImageView image;
    private Button runBtn, saveBtn;
    private Uri picked;
    private Bitmap srcBmp, neuralBmp, bilinearBmp;
    private boolean showingNeural = true;

    private final ActivityResultLauncher<String> picker =
            registerForActivityResult(new ActivityResultContracts.GetContent(), uri -> {
                if (uri == null) return;
                picked = uri;
                loadSource();
            });

    @Override protected void onCreate(Bundle b) {
        super.onCreate(b);
        int p = dp(12);
        LinearLayout root = new LinearLayout(this);
        root.setOrientation(LinearLayout.VERTICAL);
        root.setPadding(p, p, p, p);

        modelSp = new Spinner(this);
        modelSp.setAdapter(new ArrayAdapter<>(this, android.R.layout.simple_spinner_dropdown_item, NAMES));
        backendSp = new Spinner(this);
        backendSp.setAdapter(new ArrayAdapter<>(this, android.R.layout.simple_spinner_dropdown_item, BACKENDS));
        Button pickBtn = new Button(this);
        pickBtn.setText("Pick image");
        pickBtn.setOnClickListener(v -> picker.launch("image/*"));
        runBtn = new Button(this);
        runBtn.setText("Run neural upscale");
        runBtn.setEnabled(false);
        runBtn.setOnClickListener(v -> run());
        saveBtn = new Button(this);
        saveBtn.setText("Save result");
        saveBtn.setEnabled(false);
        saveBtn.setOnClickListener(v -> save());
        status = new TextView(this);
        status.setTypeface(android.graphics.Typeface.MONOSPACE);
        status.setText("Pick an image, choose a model and backend, then run.\nTap the result to flip between neural and bilinear.");
        image = new ImageView(this);
        image.setAdjustViewBounds(true);
        image.setScaleType(ImageView.ScaleType.FIT_CENTER);
        image.setOnClickListener(v -> flip());

        for (View v : new View[]{modelSp, backendSp, pickBtn, runBtn, saveBtn, status}) {
            root.addView(v, new LinearLayout.LayoutParams(ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT));
        }
        root.addView(image, new LinearLayout.LayoutParams(ViewGroup.LayoutParams.MATCH_PARENT, 0, 1f));
        setContentView(root);
    }

    private int dp(int v) { return Math.round(v * getResources().getDisplayMetrics().density); }

    private void loadSource() {
        try {
            BitmapFactory.Options bo = new BitmapFactory.Options();
            bo.inJustDecodeBounds = true;
            try (InputStream in = getContentResolver().openInputStream(picked)) { BitmapFactory.decodeStream(in, null, bo); }
            int sample = 1;
            while (Math.max(bo.outWidth, bo.outHeight) / sample > MAX_LONG_SIDE * 2) sample *= 2;
            BitmapFactory.Options o = new BitmapFactory.Options();
            o.inSampleSize = sample;
            Bitmap bmp;
            try (InputStream in = getContentResolver().openInputStream(picked)) { bmp = BitmapFactory.decodeStream(in, null, o); }
            if (bmp == null) throw new Exception("Could not decode image");
            float f = Math.min(1f, (float) MAX_LONG_SIDE / Math.max(bmp.getWidth(), bmp.getHeight()));
            int w = Math.max(SrEngine.T, Math.round(bmp.getWidth() * f));
            int h = Math.max(SrEngine.T, Math.round(bmp.getHeight() * f));
            if (w != bmp.getWidth() || h != bmp.getHeight()) bmp = Bitmap.createScaledBitmap(bmp, w, h, true);
            srcBmp = bmp; neuralBmp = null; bilinearBmp = null;
            image.setImageBitmap(srcBmp);
            runBtn.setEnabled(true); saveBtn.setEnabled(false);
            status.setText("Source: " + w + "x" + h + " -> output " + (w * 4) + "x" + (h * 4));
        } catch (Exception e) {
            status.setText("Load failed: " + e.getMessage());
        }
    }

    private void run() {
        if (srcBmp == null) return;
        final int mi = modelSp.getSelectedItemPosition();
        final boolean nnapi = backendSp.getSelectedItemPosition() == 1;
        runBtn.setEnabled(false);
        status.setText("Loading " + NAMES[mi] + "...");
        exec.execute(() -> {
            try {
                long t0 = System.nanoTime();
                try (SrEngine eng = new SrEngine(this, FILES[mi], nnapi)) {
                    long t1 = System.nanoTime();
                    final long[] first = {0};
                    Bitmap out = eng.upscale(srcBmp, (done, total) -> {
                        if (done == 1) first[0] = System.nanoTime();
                        if (done % 4 == 0 || done == total)
                            ui.post(() -> status.setText("Tile " + done + "/" + total + " on " + eng.backend));
                    });
                    long t2 = System.nanoTime();
                    int tiles = ((srcBmp.getWidth() + SrEngine.CORE - 1) / SrEngine.CORE) * ((srcBmp.getHeight() + SrEngine.CORE - 1) / SrEngine.CORE);
                    String msg = String.format(java.util.Locale.US,
                            "%s | %s\nload %.0f ms, upscale %.0f ms, %d tiles (%.2f ms/tile avg)\noutput %dx%d",
                            NAMES[mi], eng.backend, (t1 - t0) / 1e6, (t2 - t1) / 1e6, tiles, (t2 - t1) / 1e6 / tiles,
                            out.getWidth(), out.getHeight());
                    ui.post(() -> {
                        neuralBmp = out; bilinearBmp = null; showingNeural = true;
                        image.setImageBitmap(out);
                        status.setText(msg);
                        runBtn.setEnabled(true); saveBtn.setEnabled(true);
                    });
                }
            } catch (Throwable t) {
                ui.post(() -> { status.setText("Failed: " + t.getClass().getSimpleName() + ": " + t.getMessage()); runBtn.setEnabled(true); });
            }
        });
    }

    private void flip() {
        if (neuralBmp == null) return;
        showingNeural = !showingNeural;
        if (!showingNeural && bilinearBmp == null)
            bilinearBmp = Bitmap.createScaledBitmap(srcBmp, neuralBmp.getWidth(), neuralBmp.getHeight(), true);
        image.setImageBitmap(showingNeural ? neuralBmp : bilinearBmp);
        Toast.makeText(this, showingNeural ? "Neural" : "Bilinear", Toast.LENGTH_SHORT).show();
    }

    private void save() {
        if (neuralBmp == null) return;
        if (Build.VERSION.SDK_INT < 29) { Toast.makeText(this, "Saving needs Android 10+", Toast.LENGTH_LONG).show(); return; }
        try {
            ContentValues cv = new ContentValues();
            cv.put(MediaStore.Images.Media.DISPLAY_NAME, "neural_" + System.currentTimeMillis() + ".png");
            cv.put(MediaStore.Images.Media.MIME_TYPE, "image/png");
            cv.put(MediaStore.Images.Media.RELATIVE_PATH, "Pictures/NeuralUpscaler");
            Uri u = getContentResolver().insert(MediaStore.Images.Media.EXTERNAL_CONTENT_URI, cv);
            try (OutputStream os = getContentResolver().openOutputStream(u)) { neuralBmp.compress(Bitmap.CompressFormat.PNG, 100, os); }
            Toast.makeText(this, "Saved to Pictures/NeuralUpscaler", Toast.LENGTH_SHORT).show();
        } catch (Exception e) {
            Toast.makeText(this, "Save failed: " + e.getMessage(), Toast.LENGTH_LONG).show();
        }
    }

    @Override protected void onDestroy() { super.onDestroy(); exec.shutdownNow(); }
}
