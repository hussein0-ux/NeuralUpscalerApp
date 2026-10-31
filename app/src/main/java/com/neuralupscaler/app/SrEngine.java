package com.neuralupscaler.app;

import android.content.Context;
import android.graphics.Bitmap;
import android.net.Uri;

import org.tensorflow.lite.Interpreter;
import org.tensorflow.lite.Tensor;

import java.io.InputStream;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;

/** Tiled 4x super-resolution with AI Hub w8a8 TFLite models (fixed 128x128 -> 512x512, uint8 NHWC). */
final class SrEngine implements AutoCloseable {
    static final int T = 128, S = 4, MARGIN = 8, CORE = T - 2 * MARGIN;

    interface Progress { void onTile(int done, int total); }

    private final Interpreter itp;
    private final int inZp;
    private final float inScale;
    private final int[] outLut = new int[256]; // quantized output -> 0..255 pixel value
    final String backend;

    SrEngine(Context ctx, Object modelSource, boolean nnapi) throws Exception {
        ByteBuffer model;
        InputStream in;
        
        // Check if we are loading a custom Uri (from the picker) or a String (from assets)
        if (modelSource instanceof Uri) {
            in = ctx.getContentResolver().openInputStream((Uri) modelSource);
        } else {
            in = ctx.getAssets().open((String) modelSource);
        }
        
        try (InputStream is = in) {
            byte[] b = new byte[is.available()];
            int off = 0, n;
            while (off < b.length && (n = is.read(b, off, b.length - off)) > 0) off += n;
            model = ByteBuffer.allocateDirect(b.length).order(ByteOrder.nativeOrder());
            model.put(b);
            model.rewind();
        }
        
        Interpreter tmp = null;
        String used = "CPU (XNNPACK)";
        if (nnapi) {
            try {
                Interpreter.Options o = new Interpreter.Options();
                o.setUseNNAPI(true);
                tmp = new Interpreter(model, o);
                used = "NNAPI";
            } catch (Throwable t) {
                tmp = null; // fall back to CPU
                used = "CPU (NNAPI failed: " + t.getClass().getSimpleName() + ")";
            }
        }
        if (tmp == null) {
            Interpreter.Options o = new Interpreter.Options();
            o.setNumThreads(4);
            tmp = new Interpreter(model, o);
        }
        itp = tmp;
        backend = used;
        Tensor ti = itp.getInputTensor(0), to = itp.getOutputTensor(0);
        inScale = ti.quantizationParams().getScale();
        inZp = ti.quantizationParams().getZeroPoint();
        float os = to.quantizationParams().getScale();
        int oz = to.quantizationParams().getZeroPoint();
        for (int q = 0; q < 256; q++) {
            int v = Math.round((q - oz) * os * 255f);
            outLut[q] = v < 0 ? 0 : Math.min(v, 255);
        }
    }

    private byte quantIn(int v) {
        if (inScale == 0f) return (byte) v;
        int q = Math.round(v / 255f / inScale) + inZp;
        return (byte) (q < 0 ? 0 : Math.min(q, 255));
    }

    /** Returns the 4x upscaled bitmap. Source must be at least 128x128. */
    Bitmap upscale(Bitmap src, Progress cb) {
        final int W = src.getWidth(), H = src.getHeight();
        int[] px = new int[W * H];
        src.getPixels(px, 0, W, 0, 0, W, H);
        Bitmap out = Bitmap.createBitmap(W * S, H * S, Bitmap.Config.ARGB_8888);

        ByteBuffer in = ByteBuffer.allocateDirect(T * T * 3).order(ByteOrder.nativeOrder());
        ByteBuffer ob = ByteBuffer.allocateDirect(T * S * T * S * 3).order(ByteOrder.nativeOrder());
        byte[] oa = new byte[T * S * T * S * 3];

        int tilesX = (W + CORE - 1) / CORE, tilesY = (H + CORE - 1) / CORE, done = 0;
        for (int y0 = 0; y0 < H; y0 += CORE) {
            for (int x0 = 0; x0 < W; x0 += CORE) {
                int sx = Math.max(0, Math.min(x0 - MARGIN, W - T));
                int sy = Math.max(0, Math.min(y0 - MARGIN, H - T));
                in.rewind();
                for (int yy = 0; yy < T; yy++) {
                    int base = (sy + yy) * W + sx;
                    for (int xx = 0; xx < T; xx++) {
                        int p = px[base + xx];
                        in.put(quantIn((p >> 16) & 255));
                        in.put(quantIn((p >> 8) & 255));
                        in.put(quantIn(p & 255));
                    }
                }
                in.rewind(); ob.rewind();
                itp.run(in, ob);
                ob.rewind(); ob.get(oa);

                int cw = Math.min(CORE, W - x0), ch = Math.min(CORE, H - y0);
                int ox = (x0 - sx) * S, oy = (y0 - sy) * S;
                int[] row = new int[cw * S];
                for (int r = 0; r < ch * S; r++) {
                    int idx = ((oy + r) * T * S + ox) * 3;
                    for (int c = 0; c < cw * S; c++, idx += 3) {
                        row[c] = 0xFF000000 | (outLut[oa[idx] & 255] << 16)
                                | (outLut[oa[idx + 1] & 255] << 8) | outLut[oa[idx + 2] & 255];
                    }
                    out.setPixels(row, 0, cw * S, x0 * S, y0 * S + r, cw * S, 1);
                }
                if (cb != null) cb.onTile(++done, tilesX * tilesY);
            }
        }
        return out;
    }

    @Override public void close() { itp.close(); }
}
