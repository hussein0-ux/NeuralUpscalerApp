package com.neuralupscaler.app;

import android.content.Context;
import android.graphics.Bitmap;
import android.net.Uri;

import org.tensorflow.lite.DataType;
import org.tensorflow.lite.Interpreter;
import org.tensorflow.lite.Tensor;

import java.io.InputStream;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.util.Arrays;
import java.util.Locale;

/**
 * Tiled super-resolution with AI Hub w8a8 TFLite models (uint8 NHWC).
 * Tile size and scale are read from the model's tensors, so 1x/2x/4x models
 * and full-frame exports (e.g. 1920x1080) all work. When the model input is the
 * same size as the frame, it runs as a single tile with no overlap margin.
 */
final class SrEngine implements AutoCloseable {
    // Defaults of the bundled 128px x4 models (Neural Lab still uses these).
    static final int T = 128, S = 4, MARGIN = 8, CORE = T - 2 * MARGIN;

    interface Progress { void onTile(int done, int total); }

    private final Interpreter itp;   // CPU path and tensor metadata for .tflite models (null for ONNX)
    private ModelRunner npu;          // Hexagon NPU path, or ONNX Runtime (null = CPU Interpreter)
    private final int inZp;
    private final float inScale;
    private final float outQScale;
    private final int outQZp;
    private final int[] outLut = new int[256]; // quantized output -> 0..255 pixel value
    final String backend;
    /** One line about the model for the "Neural ready" dialog: format, element type, layout, shapes. */
    final String modelInfo;
    final int tileW, tileH, scale;
    /** true = model tensors are planar [1,3,H,W] (AI Hub QuickSRNet export); false = interleaved [1,H,W,3]. */
    final boolean nchw;
    /** true = int8 model (raw signed bytes go to/from the NPU; the GPU handles the sign). */
    final boolean signed;
    /** 3 = the model returns RGB; 1 = brightness only (ONNX, NCHW), coloured on the GPU from the model's own input. */
    final int outChannels;

    // Reused across frames: no per-frame allocation.
    private final ByteBuffer inBuf, outBuf;
    private final byte[] inArr, outArr;
    private final int[] rowBuf;
    private int[] pxBuf;
    private float tileMsCache = -1f;

    /** The picked file (Uri) or an asset path (String), read fully. */
    private static byte[] readModelBytes(Context ctx, Object modelSource) throws Exception {
        if (modelSource instanceof byte[]) return (byte[]) modelSource;   // a bundled model resized in memory
        InputStream in = modelSource instanceof Uri
                ? ctx.getContentResolver().openInputStream((Uri) modelSource)
                : ctx.getAssets().open((String) modelSource);
        try (InputStream is = in) {
            java.io.ByteArrayOutputStream bos = new java.io.ByteArrayOutputStream(Math.max(1 << 16, is.available()));
            byte[] chunk = new byte[1 << 16];
            int n;
            while ((n = is.read(chunk)) > 0) bos.write(chunk, 0, n);
            return bos.toByteArray();
        }
    }

    private static boolean isZip(byte[] b) {
        return b.length > 4 && b[0] == 'P' && b[1] == 'K' && b[2] == 3 && b[3] == 4;
    }

    /**
     * Qualcomm AI Hub downloads are .zip files holding the model plus a metadata file, and for ONNX a separate .data file
     * with the weights. Unpacks into the app cache (old unpacked models are removed) and returns the .onnx or .tflite inside.
     */
    private static java.io.File unpackModelZip(Context ctx, byte[] zip) throws Exception {
        final java.io.File root = new java.io.File(ctx.getCacheDir(), "model_unpacked");
        deleteTree(root);
        if (!root.mkdirs()) throw new IllegalStateException("Could not create " + root);
        final String rootPath = root.getCanonicalPath() + java.io.File.separator;
        java.io.File found = null;
        try (java.util.zip.ZipInputStream zin = new java.util.zip.ZipInputStream(new java.io.ByteArrayInputStream(zip))) {
            java.util.zip.ZipEntry e;
            byte[] chunk = new byte[1 << 16];
            while ((e = zin.getNextEntry()) != null) {
                if (e.isDirectory()) continue;
                final java.io.File f = new java.io.File(root, e.getName());
                if (!f.getCanonicalPath().startsWith(rootPath)) continue; // never write outside the cache folder
                if (f.getParentFile() != null) f.getParentFile().mkdirs();
                try (java.io.FileOutputStream os = new java.io.FileOutputStream(f)) {
                    int n;
                    while ((n = zin.read(chunk)) > 0) os.write(chunk, 0, n);
                }
                final String name = f.getName().toLowerCase(Locale.US);
                if (found == null && (name.endsWith(".onnx") || name.endsWith(".tflite"))) found = f;
            }
        }
        if (found == null) throw new IllegalArgumentException("No .onnx or .tflite model found inside the .zip");
        return found;
    }

    private static void deleteTree(java.io.File f) {
        final java.io.File[] kids = f.listFiles();
        if (kids != null) for (java.io.File k : kids) deleteTree(k);
        f.delete();
    }

    private static Interpreter newInterpreter(ByteBuffer model, int threads) {
        Interpreter.Options o = new Interpreter.Options();
        o.setNumThreads(threads);
        return new Interpreter(model, o);
    }

    /**
     * Opens a .tflite or .onnx model. Everything the GPU passes see is 8-bit RGB in the model's own layout:
     * float models are converted by their runner. Supported: TFLite uint8 / int8 / float32, ONNX float32 / float16,
     * NHWC or NCHW, any whole-number scale (1x included). Throws IllegalArgumentException with a readable reason otherwise.
     * [useNpu] asks for the Hexagon NPU (LiteRT for TFLite, ONNX Runtime QNN for ONNX).
     */
    SrEngine(Context ctx, Object modelSource, boolean useNpu) throws Exception {
        byte[] raw = readModelBytes(ctx, modelSource);
        String onnxPath = null; // set when the model came out of a .zip: its weights file sits beside it and is found by path
        if (isZip(raw)) {
            final java.io.File model = unpackModelZip(ctx, raw);
            raw = java.nio.file.Files.readAllBytes(model.toPath());
            if (ModelFormat.isOnnx(raw)) onnxPath = model.getAbsolutePath();
        }
        final byte[] modelBytes = raw;
        final int zpShift;

        if (ModelFormat.isOnnx(modelBytes)) {
            OrtRunner ort = new OrtRunner(ctx, modelBytes, useNpu, onnxPath);
            npu = ort;
            itp = null;
            backend = ort.getBackend();
            modelInfo = ort.getDescription();
            nchw = ort.getNchw();
            signed = false;
            tileW = ort.getTileW(); tileH = ort.getTileH(); scale = ort.getScale();
            outChannels = ort.getOutChannels();
            // The runner converts float <-> 8-bit itself, so to the GPU passes this is a plain 8-bit model, value = byte / 255.
            inScale = 1f / 255f; inZp = 0; outQScale = 1f / 255f; outQZp = 0;
        } else {
            if (!ModelFormat.isTflite(modelBytes))
                throw new IllegalArgumentException("Not a .tflite or .onnx model");
            ByteBuffer model = ByteBuffer.allocateDirect(modelBytes.length).order(ByteOrder.nativeOrder());
            model.put(modelBytes);
            model.rewind();
            Interpreter meta = newInterpreter(model, useNpu ? 1 : 4); // with the NPU the Interpreter is only used for metadata

            Tensor ti = meta.getInputTensor(0), to = meta.getOutputTensor(0);
            int[] is = ti.shape(), os = to.shape();
            boolean nhwcIn = is.length == 4 && is[3] == 3, nhwcOut = os.length == 4 && os[3] == 3;
            boolean nchwIn = is.length == 4 && is[1] == 3, nchwOut = os.length == 4 && os[1] == 3;
            if (nhwcIn && nhwcOut) nchw = false;
            else if (nchwIn && nchwOut) nchw = true;
            else throw new IllegalArgumentException("Expected RGB tensors (NHWC or NCHW), got "
                    + Arrays.toString(is) + " -> " + Arrays.toString(os));
            boolean u8 = ti.dataType() == DataType.UINT8 && to.dataType() == DataType.UINT8;
            boolean s8 = ti.dataType() == DataType.INT8 && to.dataType() == DataType.INT8;
            boolean f32 = ti.dataType() == DataType.FLOAT32 && to.dataType() == DataType.FLOAT32;
            if (!u8 && !s8 && !f32)
                throw new IllegalArgumentException("Model must be uint8, int8 or float32 in/out, got "
                        + ti.dataType() + " -> " + to.dataType());

            // NPU first (LiteRT CompiledModel + Qualcomm HTP). Quantised models fall back to the CPU Interpreter.
            ModelRunner runner = null;
            String used = "CPU (XNNPACK)";
            if (useNpu) {
                try {
                    java.io.File f = new java.io.File(ctx.getCacheDir(), "sr_model.tflite");
                    try (java.io.FileOutputStream os2 = new java.io.FileOutputStream(f)) { os2.write(modelBytes); }
                    runner = new NpuRunner(ctx, f, f32);
                    used = "NPU (LiteRT/QNN)";
                } catch (Throwable t) {
                    runner = null;
                    used = "CPU (NPU failed: " + t.getClass().getSimpleName() + ")";
                }
            }
            if (f32 && runner == null)
                throw new IllegalArgumentException("Float32 TFLite models need the NPU (" + used + "). "
                        + "Use the quantised w8a8 export, or the ONNX file of the same model.");
            npu = runner;
            itp = (useNpu && runner == null) ? newInterpreter(model, 4) : meta; // the NPU failed: give the CPU path its threads
            if (itp != meta) meta.close();
            backend = used;
            modelInfo = "TFLite " + ti.dataType() + " " + (nchw ? "NCHW " : "NHWC ") + Arrays.toString(is) + " -> " + Arrays.toString(os);

            // int8 is handled by shifting everything by +128 so the rest of the pipeline stays "unsigned":
            // zero-points get +128 here, and the GPU flips the sign bit of every byte at the NPU boundary.
            zpShift = s8 ? 128 : 0;
            signed = s8;
            tileH = nchw ? is[2] : is[1];
            tileW = nchw ? is[3] : is[2];
            int oH = nchw ? os[2] : os[1], oW = nchw ? os[3] : os[2];
            if (oH % tileH != 0 || oW % tileW != 0 || oH / tileH != oW / tileW)
                throw new IllegalArgumentException("Unsupported output shape " + Arrays.toString(os));
            scale = oH / tileH;
            outChannels = 3;
            if (f32) {
                inScale = 1f / 255f; inZp = 0; outQScale = 1f / 255f; outQZp = 0; // NpuRunner converts float <-> 8-bit
            } else {
                inScale = ti.quantizationParams().getScale();
                inZp = ti.quantizationParams().getZeroPoint() + zpShift;
                outQScale = to.quantizationParams().getScale();
                outQZp = to.quantizationParams().getZeroPoint() + zpShift;
            }
        }

        if (signed && !(npu != null && tileW >= 480 && tileH >= 270))
            throw new IllegalArgumentException("int8 models are only supported as full-frame NPU models (" + backend + ").");
        if (nchw && !(npu != null && tileW >= 480 && tileH >= 270 && tileW % 4 == 0))
            throw new IllegalArgumentException("Planar (NCHW) models are only supported as full-frame models on the NPU or ONNX Runtime"
                    + " (backend: " + backend + ", input " + tileW + "x" + tileH + ").");

        for (int q = 0; q < 256; q++) {
            int v = Math.round((q - outQZp) * outQScale * 255f);
            outLut[q] = v < 0 ? 0 : Math.min(v, 255);
        }

        inBuf = ByteBuffer.allocateDirect(tileW * tileH * 3).order(ByteOrder.nativeOrder());
        int outBytes = tileW * scale * tileH * scale * 3;
        outBuf = ByteBuffer.allocateDirect(outBytes).order(ByteOrder.nativeOrder());
        inArr = new byte[tileW * tileH * 3];
        outArr = new byte[outBytes];
        rowBuf = new int[tileW * scale];
    }

    private byte quantIn(int v) {
        if (inScale == 0f) return (byte) v;
        int q = Math.round(v / 255f / inScale) + inZp;
        return (byte) (q < 0 ? 0 : Math.min(q, 255));
    }


    // ---- full-frame NPU mode (model input is a whole frame, e.g. 960x540 / 1280x720 / 1920x1080) ----
    // ---- frames larger than the model input are cut into overlapping tiles (native-resolution SR) ----
    static final int TILE_OVERLAP = 16;   // px of overlap between neighbours; the net only needs ~4 px of context

    static int tilesAlong(int total, int tile) {
        return total <= tile ? 1 : (total - TILE_OVERLAP + tile - TILE_OVERLAP - 1) / (tile - TILE_OVERLAP);
    }

    /** True when a w x h frame is processed as 2..4 native-resolution tiles instead of one rescaled frame. */
    boolean isTiled(int w, int h) {
        if (outChannels == 1) return false;   // the colour comes from one whole-frame input
        if (!isFullFrame() || w < tileW || h < tileH || (w == tileW && h == tileH)) return false;
        if (TilePolicy.singleTileEnough(w, h, tileW, tileH, scale)) return false;   // one rescaled frame already gives enough pixels
        int n = tilesAlong(w, tileW) * tilesAlong(h, tileH);
        return n > 1 && n <= 4;
    }

    int tileCount(int w, int h) { return tilesAlong(w, tileW) * tilesAlong(h, tileH); }

    /** Evenly spaced tile origins along one axis (first = 0, last = total - tile). */
    int[] tileOrigins(int total, int tile) {
        int n = tilesAlong(total, tile);
        int[] o = new int[n];
        for (int i = 0; i < n; i++) o[i] = n == 1 ? 0 : Math.round(i * (float) (total - tile) / (n - 1));
        return o;
    }

    /** n+1 boundaries: tile i owns the pixels [b[i], b[i+1]) = split at the middle of each overlap. */
    int[] coreBounds(int[] origins, int tile, int total) {
        int n = origins.length;
        int[] b = new int[n + 1];
        b[0] = 0; b[n] = total;
        for (int i = 1; i < n; i++) b[i] = (origins[i] + origins[i - 1] + tile) / 2;
        return b;
    }

    boolean isFullFrame() { return npu != null && tileW >= 480 && tileH >= 270; }
    ModelRunner npuRunner() { return npu; }

    /** Where the time goes, for a model that is too slow: backend, size, and NPU/CPU time per operator. */
    String whereTimeGoes() {
        if (!(npu instanceof OrtRunner)) return "";
        final String s = "Model " + tileW + "x" + tileH + " on " + backend + "\n" + powerNote() + ((OrtRunner) npu).profile();
        android.util.Log.i("NeuralUpscaler", s);
        return "\n\n" + s;
    }
    /** The NPU power modes measured at load, as a line of its own; empty when not on the NPU. */
    String powerNote() {
        final String n = npu instanceof OrtRunner ? ((OrtRunner) npu).getPowerNote() : "";
        return n.isEmpty() ? "" : n + "\n";
    }
    float inQScale() { return inScale == 0f ? 1f / 255f : inScale; }
    int inQZp() { return inZp; }
    float outQScale() { return outQScale; }
    int outQZp() { return outQZp; }

    private float fullFrameMs = -1f;

    /** Median ms for write + NPU run + read-back of one full frame. Blocking: call off the GL/UI thread. */
    float lastBenchMs() { return fullFrameMs; }

    float benchmarkFullFrameMs() {
        if (fullFrameMs >= 0f) return fullFrameMs;
        byte[] in = new byte[tileW * tileH * 3];
        long[] t = new long[5];
        for (int i = 0; i < 5; i++) {            // run 0 = warm-up
            long s0 = System.nanoTime();
            npu.runReused(in);     // the path the frame loop uses
            t[i] = System.nanoTime() - s0;
        }
        Arrays.sort(t, 1, 5);
        fullFrameMs = t[3] / 1e6f;
        return fullFrameMs;
    }

    private String fullFrameVerdict(int w, int h, int dispW, int dispH, float fps) {
        if (isTiled(w, h)) {
            int n = tileCount(w, h);
            float interval = 1000f / Math.max(1f, fps);
            float per = benchmarkFullFrameMs();
            float est = n * per;
            float budget = interval * 0.85f;   // tiles run back to back; the GL thread waits for the whole frame
            if (est > budget)
                return String.format(Locale.US, "Too slow for real time even tiled: %d tiles x %.1f ms = %.1f ms/frame vs %.0f ms budget at %.0f fps [write %.1f | NPU %.1f | read %.1f ms per tile]. Staying on GSR.",
                        n, per, est, budget, fps, npu.getTWrite(), npu.getTRun(), npu.getTRead());
            return null;
        }
        float va = (float) w / h, ma = (float) tileW / tileH;
        if (Math.abs(va - ma) / ma > 0.03f)
            return String.format(Locale.US, "Video %dx%d doesn't match the model's aspect ratio (%dx%d).", w, h, tileW, tileH);
        if ((tileW * 3) % 4 != 0)
            return "Model input width must be a multiple of 4.";
        float interval = 1000f / Math.max(1f, fps);
        float est = benchmarkFullFrameMs();
        float budget = interval * 0.8f;   // leave room for GPU passes and the output upload
        if (est > budget)
            return String.format(Locale.US, "Too slow for real time: %.1f ms/frame vs %.0f ms budget at %.0f fps [write %.1f | NPU %.1f | read %.1f | sign-flip %.1f ms]. Staying on GSR.",
                    est, budget, fps, npu.getTWrite(), npu.getTRun(), npu.getTRead(), npu.getTFlip());
        return null;
    }

    boolean supports(int w, int h) { return w >= tileW && h >= tileH; }

    private int marginX(int w) { return w == tileW ? 0 : MARGIN; }
    private int marginY(int h) { return h == tileH ? 0 : MARGIN; }

    int tilesFor(int w, int h) {
        int cx = tileW - 2 * marginX(w), cy = tileH - 2 * marginY(h);
        return ((w + cx - 1) / cx) * ((h + cy - 1) / cy);
    }

    /** Median ms for one full tile (inference + CPU conversion). Blocking: call off the GL/UI thread. */
    float benchmarkTileMs() {
        if (tileMsCache >= 0f) return tileMsCache;
        Bitmap b = Bitmap.createBitmap(tileW, tileH, Bitmap.Config.ARGB_8888);
        b.eraseColor(0xFF808080);
        Bitmap out = null;
        long[] t = new long[4];
        for (int i = 0; i < 4; i++) {            // run 0 = warm-up (delegate compile)
            long s = System.nanoTime();
            out = upscale(b, null, out);
            t[i] = System.nanoTime() - s;
        }
        Arrays.sort(t, 1, 4);
        tileMsCache = t[2] / 1e6f;
        b.recycle();
        if (out != null) out.recycle();
        return tileMsCache;
    }

    /**
     * Returns null if this model can plausibly keep up with real-time playback of a
     * w x h video at the given fps on a dispW x dispH screen; otherwise a human-readable reason.
     * Blocking (runs a benchmark): call off the GL/UI thread.
     */
    String realtimeVerdict(int w, int h, int dispW, int dispH, float fps) {
        if (w <= 0 || h <= 0) return "Open a video first, then load the model.";
        if (isFullFrame()) return fullFrameVerdict(w, h, dispW, dispH, fps);
        if (!supports(w, h))
            return String.format(Locale.US, "Video %dx%d is smaller than the model input %dx%d.", w, h, tileW, tileH);
        // A model output larger than the screen is fine: the GPU scales it down, which acts as supersampling.
        // Only speed decides, below.
        float budget = 1000f / Math.max(1f, fps) * 0.7f;
        float est = tilesFor(w, h) * benchmarkTileMs();
        if (est > budget)
            return String.format(Locale.US, "Too slow for real time: ~%.0f ms/frame vs %.0f ms budget (%d tiles, %s). Staying on GSR.",
                    est, budget, tilesFor(w, h), backend);
        return null;
    }

    Bitmap upscale(Bitmap src, Progress cb) { return upscale(src, cb, null); }

    /** Returns the upscaled bitmap; pass the previous result as {@code reuse} to avoid allocating per frame. */
    Bitmap upscale(Bitmap src, Progress cb, Bitmap reuse) {
        final int W = src.getWidth(), H = src.getHeight();
        if (!supports(W, H))
            throw new IllegalArgumentException("Source " + W + "x" + H + " is smaller than model input " + tileW + "x" + tileH);
        if (pxBuf == null || pxBuf.length != W * H) pxBuf = new int[W * H];
        final int[] px = pxBuf;
        src.getPixels(px, 0, W, 0, 0, W, H);

        final int OW = W * scale, OH = H * scale;
        Bitmap out = (reuse != null && reuse.isMutable() && reuse.getWidth() == OW && reuse.getHeight() == OH)
                ? reuse : Bitmap.createBitmap(OW, OH, Bitmap.Config.ARGB_8888);

        final int mx = marginX(W), my = marginY(H);
        final int coreX = tileW - 2 * mx, coreY = tileH - 2 * my;
        final int tilesX = (W + coreX - 1) / coreX, tilesY = (H + coreY - 1) / coreY;
        final int outStride = tileW * scale;
        int done = 0;
        for (int y0 = 0; y0 < H; y0 += coreY) {
            for (int x0 = 0; x0 < W; x0 += coreX) {
                int sx = Math.max(0, Math.min(x0 - mx, W - tileW));
                int sy = Math.max(0, Math.min(y0 - my, H - tileH));
                inBuf.rewind();
                for (int yy = 0; yy < tileH; yy++) {
                    int base = (sy + yy) * W + sx;
                    for (int xx = 0; xx < tileW; xx++) {
                        int p = px[base + xx];
                        inBuf.put(quantIn((p >> 16) & 255));
                        inBuf.put(quantIn((p >> 8) & 255));
                        inBuf.put(quantIn(p & 255));
                    }
                }
                byte[] oa;
                if (npu != null) {
                    inBuf.rewind(); inBuf.get(inArr);
                    oa = npu.run(inArr);
                } else {
                    inBuf.rewind(); outBuf.rewind();
                    itp.run(inBuf, outBuf);
                    outBuf.rewind(); outBuf.get(outArr);
                    oa = outArr;
                }

                int cw = Math.min(coreX, W - x0), ch = Math.min(coreY, H - y0);
                int ox = (x0 - sx) * scale, oy = (y0 - sy) * scale;
                for (int r = 0; r < ch * scale; r++) {
                    int idx = ((oy + r) * outStride + ox) * 3;
                    for (int c = 0; c < cw * scale; c++, idx += 3) {
                        rowBuf[c] = 0xFF000000 | (outLut[oa[idx] & 255] << 16)
                                | (outLut[oa[idx + 1] & 255] << 8) | outLut[oa[idx + 2] & 255];
                    }
                    out.setPixels(rowBuf, 0, cw * scale, x0 * scale, y0 * scale + r, cw * scale, 1);
                }
                if (cb != null) cb.onTile(++done, tilesX * tilesY);
            }
        }
        return out;
    }

    @Override public void close() {
        if (npu != null) npu.close();
        if (itp != null) itp.close();
    }
}
