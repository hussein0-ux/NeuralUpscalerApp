package com.neuralupscaler.app;

import java.awt.image.BufferedImage;
import java.io.File;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.file.Files;
import java.util.ArrayList;
import java.util.List;
import javax.imageio.ImageIO;

/**
 * Offline replica of the live face overlay, built from the app's own FaceMath, used to look at real frames and to measure
 * ghosting. Not a unit test: it needs a frame, YuNet detections and the GFPGAN output made by tools/replay/replay.py.
 * stage1 writes each face's 512x512 input crop; stage2 composites the restored faces exactly as the shader does.
 */
public final class PipelineReplay {
    static byte[] rgba(BufferedImage im) {
        int w = im.getWidth(), h = im.getHeight();
        byte[] b = new byte[w * h * 4];
        for (int y = 0; y < h; y++) for (int x = 0; x < w; x++) {
            int p = im.getRGB(x, y), o = (y * w + x) * 4;
            b[o] = (byte) (p >> 16); b[o + 1] = (byte) (p >> 8); b[o + 2] = (byte) p; b[o + 3] = (byte) 255;
        }
        return b;
    }

    /** Detection lines: x y w h  re.x re.y le.x le.y nose.x nose.y mr.x mr.y ml.x ml.y  score (OpenCV YuNet order). */
    static List<float[]> dets(File f) throws Exception {
        List<float[]> r = new ArrayList<>();
        for (String line : Files.readAllLines(f.toPath())) {
            line = line.trim(); if (line.isEmpty()) continue;
            String[] s = line.split("\\s+"); float[] d = new float[s.length];
            for (int i = 0; i < s.length; i++) d[i] = Float.parseFloat(s[i]);
            r.add(d);
        }
        return r;
    }

    static float[] pose(float[] d) {
        float[] lm = new float[10];
        System.arraycopy(d, 4, lm, 0, 10);
        return FaceMath.fitSimilarity(lm, FaceMath.TEMPLATE);
    }

    static void writeF(File f, float[] a) throws Exception {
        ByteBuffer b = ByteBuffer.allocate(a.length * 4).order(ByteOrder.LITTLE_ENDIAN);
        b.asFloatBuffer().put(a);
        Files.write(f.toPath(), b.array());
    }

    static float[] readF(File f) throws Exception {
        ByteBuffer b = ByteBuffer.wrap(Files.readAllBytes(f.toPath())).order(ByteOrder.LITTLE_ENDIAN);
        float[] a = new float[b.remaining() / 4];
        b.asFloatBuffer().get(a);
        return a;
    }

    /** Result of compositing: the picture with the restored faces on it, and how far it moved from the original. */
    static final class Result {
        float[] comp;          // w*h*3, 0..1
        float[] lowDev;        // w*h, low-frequency deviation from the original, 0..1
        float p99, max, mean;  // over pixels that a face overlay touched
        float kept;            // how much of the restoration survives the trust checks (mean over the face core), 0..1
        float match = 1f;
        int touched;
    }

    /** One face to draw: pose (frame px -> face px), the restored texture with its trust alpha, and its freshness weight. */
    static final class Item {
        final float[] pose; final byte[] tex; final float weight; final float match;
        Item(float[] pose, byte[] tex, float weight, float match) { this.pose = pose; this.tex = tex; this.weight = weight; this.match = match; }
    }

    static Result composite(byte[] frame, int w, int h, List<float[]> dets, List<float[]> outs, List<float[]> ins, float amt, float rep) {
        List<Item> items = new ArrayList<>();
        for (int k = 0; k < dets.size(); k++) {
            float[] in = ins.get(k), out = outs.get(k);
            byte[] tex = new byte[FaceMath.FACE * FaceMath.FACE * 4];
            FaceMath.faceOutput(out, tex);
            FaceMath.trustAlpha(in, out, tex);
            float match = FaceMath.agreement(in, out);
            items.add(new Item(pose(dets.get(k)), tex, FaceMath.faceWeight(0f, 0f, 0f, match), match));
        }
        return compositeItems(frame, w, h, items, amt, rep);
    }

    static Result compositeItems(byte[] frame, int w, int h, List<Item> items, float amt, float rep) {
        return compositeItems(frame, w, h, items, amt, rep, frame);
    }

    /** [gate]: the newest frame, which the overlay is checked against at display time (null = no display-time check). */
    static Result compositeItems(byte[] frame, int w, int h, List<Item> items, float amt, float rep, byte[] gate) {
        float[] comp = new float[w * h * 3];
        for (int i = 0; i < w * h; i++) for (int c = 0; c < 3; c++) comp[i * 3 + c] = (frame[i * 4 + c] & 255) / 255f;
        boolean[] touched = new boolean[w * h];
        Result res = new Result();
        double keptSum = 0; int keptN = 0;
        for (Item it : items) {
            float[] m = it.pose; byte[] tex = it.tex;
            res.match = Math.min(res.match, it.match);
            float[] st = FaceMath.passStrengths(amt, rep, it.weight);
            final float tap = FaceMath.tapSpacing(m);
            float[] rad = FaceMath.maskRadii(rep);
            // detail pass needs the texture's coarse version (the shader reads mip level 3)
            final int F = FaceMath.FACE;
            float[][] lo = new float[3][F * F], lt = new float[3][F * F];   // lo = shader mip 3 (detail), lt = mip 5 (trust)
            float[] tmp = new float[F * F];
            for (int c = 0; c < 3; c++) {
                for (int i = 0; i < F * F; i++) lo[c][i] = (tex[i * 4 + c] & 255) / 255f;
                FaceMath.boxBlur(lo[c], tmp, 4);
                for (int i = 0; i < F * F; i++) lt[c][i] = (tex[i * 4 + c] & 255) / 255f;
                FaceMath.boxBlur(lt[c], tmp, 15);
            }
            for (int y = 0; y < h; y++) for (int x = 0; x < w; x++) {
                float px = x + 0.5f, py = y + 0.5f;
                float qx = m[0] * px - m[1] * py + m[2], qy = m[1] * px + m[0] * py + m[3];
                float r = (float) Math.hypot((qx - FaceMath.MASK_CX) / rad[0], (qy - FaceMath.MASK_CY) / rad[1]);
                float mask = 1f - FaceMath.smooth(0.62f, 1f, r);
                if (mask <= 0f) continue;
                float[] t = sample(tex, qx - 0.5f, qy - 0.5f);
                float trust = 1f;
                if (gate != null) {      // as the shader: coarse face vs the 3x3 mean of the frame under it
                    float[] fl = new float[3];
                    for (int j = -1; j <= 1; j++) for (int i = -1; i <= 1; i++) {
                        float[] s = frameAt(gate, w, h, px + i * tap - 0.5f, py + j * tap - 0.5f);
                        for (int c = 0; c < 3; c++) fl[c] += s[c] / 9f;
                    }
                    float dev = 0f;
                    for (int c = 0; c < 3; c++) dev = Math.max(dev, Math.abs(bil(lt[c], qx - 0.5f, qy - 0.5f) - fl[c]));
                    trust = 1f - FaceMath.smooth(LO, HI, dev);
                }
                if (mask > 0.9f) { keptSum += trust * t[3]; keptN++; }
                float a = mask * st[0] * t[3] * trust;
                float da = mask * st[1] * t[3] * trust;
                int o = (y * w + x) * 3;
                for (int c = 0; c < 3; c++) {
                    float v = comp[o + c];
                    v = v + (t[c] - v) * Math.min(1f, a);
                    float l = bil(lo[c], qx - 0.5f, qy - 0.5f);
                    v += (t[c] - l) * da;
                    comp[o + c] = Math.max(0f, Math.min(1f, v));
                }
                touched[y * w + x] = true;
            }
        }
        // how far did the low-frequency picture move? (a second jaw line or ghost ear is a persistent low-frequency change)
        float[][] a = new float[3][w * h], b = new float[3][w * h];
        for (int c = 0; c < 3; c++) for (int i = 0; i < w * h; i++) { a[c][i] = (frame[i * 4 + c] & 255) / 255f; b[c][i] = comp[i * 3 + c]; }
        for (int c = 0; c < 3; c++) { blurImg(a[c], w, h, 6); blurImg(b[c], w, h, 6); }
        res.kept = keptN == 0 ? 1f : (float) (keptSum / keptN);
        res.comp = comp; res.lowDev = new float[w * h];
        List<Float> vals = new ArrayList<>();
        double sum = 0;
        for (int i = 0; i < w * h; i++) {
            float d = 0; for (int c = 0; c < 3; c++) d = Math.max(d, Math.abs(a[c][i] - b[c][i]));
            res.lowDev[i] = d;
            if (touched[i]) { vals.add(d); sum += d; res.max = Math.max(res.max, d); }
        }
        res.touched = vals.size();
        if (!vals.isEmpty()) {
            java.util.Collections.sort(vals);
            res.p99 = vals.get(Math.min(vals.size() - 1, (int) (vals.size() * 0.99)));
            res.mean = (float) (sum / vals.size());
        }
        return res;
    }

    static void blurImg(float[] a, int w, int h, int r) {
        float[] tmp = new float[a.length];
        for (int y = 0; y < h; y++) {
            for (int x = 0; x < w; x++) { float s = 0; int n = 0; for (int k = -r; k <= r; k++) { int xx = x + k; if (xx >= 0 && xx < w) { s += a[y * w + xx]; n++; } } tmp[y * w + x] = s / n; }
        }
        for (int x = 0; x < w; x++) {
            for (int y = 0; y < h; y++) { float s = 0; int n = 0; for (int k = -r; k <= r; k++) { int yy = y + k; if (yy >= 0 && yy < h) { s += tmp[yy * w + x]; n++; } } a[y * w + x] = s / n; }
        }
    }

    /** Trust thresholds; the system properties let tools/replay sweep them, the defaults are the app's. */
    static final float LO = Float.parseFloat(System.getProperty("t0", String.valueOf(FaceMath.TRUST_LO))), HI = Float.parseFloat(System.getProperty("t1", String.valueOf(FaceMath.TRUST_HI)));

    /** Bilinear sample of an RGBA frame at pixel-centre coordinates (x, y), clamped, as RGB 0..1. */
    static float[] frameAt(byte[] f, int w, int h, float x, float y) {
        int x0 = (int) Math.floor(x), y0 = (int) Math.floor(y); float fx = x - x0, fy = y - y0;
        float[] r = new float[3];
        for (int c = 0; c < 3; c++) {
            float v00 = f[(Math.max(0, Math.min(h - 1, y0)) * w + Math.max(0, Math.min(w - 1, x0))) * 4 + c] & 255;
            float v10 = f[(Math.max(0, Math.min(h - 1, y0)) * w + Math.max(0, Math.min(w - 1, x0 + 1))) * 4 + c] & 255;
            float v01 = f[(Math.max(0, Math.min(h - 1, y0 + 1)) * w + Math.max(0, Math.min(w - 1, x0))) * 4 + c] & 255;
            float v11 = f[(Math.max(0, Math.min(h - 1, y0 + 1)) * w + Math.max(0, Math.min(w - 1, x0 + 1))) * 4 + c] & 255;
            r[c] = ((v00 * (1 - fx) + v10 * fx) * (1 - fy) + (v01 * (1 - fx) + v11 * fx) * fy) / 255f;
        }
        return r;
    }

    static float bil(float[] a, float x, float y) {
        final int n = FaceMath.FACE;
        int x0 = (int) Math.floor(x), y0 = (int) Math.floor(y); float fx = x - x0, fy = y - y0;
        float v00 = a[cl(y0) * n + cl(x0)], v10 = a[cl(y0) * n + cl(x0 + 1)], v01 = a[cl(y0 + 1) * n + cl(x0)], v11 = a[cl(y0 + 1) * n + cl(x0 + 1)];
        return (v00 * (1 - fx) + v10 * fx) * (1 - fy) + (v01 * (1 - fx) + v11 * fx) * fy;
    }
    static int cl(int i) { return Math.max(0, Math.min(FaceMath.FACE - 1, i)); }

    static float[] sample(byte[] tex, float x, float y) {
        final int n = FaceMath.FACE;
        int x0 = (int) Math.floor(x), y0 = (int) Math.floor(y); float fx = x - x0, fy = y - y0;
        float[] r = new float[4];
        for (int c = 0; c < 4; c++) {
            float v00 = tex[(cl(y0) * n + cl(x0)) * 4 + c] & 255, v10 = tex[(cl(y0) * n + cl(x0 + 1)) * 4 + c] & 255;
            float v01 = tex[(cl(y0 + 1) * n + cl(x0)) * 4 + c] & 255, v11 = tex[(cl(y0 + 1) * n + cl(x0 + 1)) * 4 + c] & 255;
            r[c] = ((v00 * (1 - fx) + v10 * fx) * (1 - fy) + (v01 * (1 - fx) + v11 * fx) * fy) / 255f;
        }
        return r;
    }

    static void savePng(File f, float[] rgb, int w, int h) throws Exception {
        BufferedImage im = new BufferedImage(w, h, BufferedImage.TYPE_INT_RGB);
        for (int y = 0; y < h; y++) for (int x = 0; x < w; x++) {
            int o = (y * w + x) * 3;
            int r = Math.round(rgb[o] * 255), g = Math.round(rgb[o + 1] * 255), b = Math.round(rgb[o + 2] * 255);
            im.setRGB(x, y, (r << 16) | (g << 8) | b);
        }
        ImageIO.write(im, "png", f);
    }

    public static void main(String[] args) throws Exception {
        String stage = args[0];
        File frameF = new File(args[1]), detF = new File(args[2]), dir = new File(args[3]);
        BufferedImage im = ImageIO.read(frameF);
        int w = im.getWidth(), h = im.getHeight();
        byte[] frame = rgba(im);
        List<float[]> dets = dets(detF);
        if (stage.equals("stage1")) {
            for (int k = 0; k < dets.size(); k++) {
                float[] in = new float[3 * FaceMath.FACE * FaceMath.FACE];
                FaceMath.faceInput(frame, w, h, pose(dets.get(k)), in);
                writeF(new File(dir, "in_" + k + ".f32"), in);
            }
            System.out.println("stage1: " + dets.size() + " face(s)");
        } else {
            float amt = Float.parseFloat(args[5]), rep = Float.parseFloat(args[6]);
            List<float[]> ins = new ArrayList<>(), outs = new ArrayList<>();
            for (int k = 0; k < dets.size(); k++) { ins.add(readF(new File(dir, "in_" + k + ".f32"))); outs.add(readF(new File(dir, "out_" + k + ".f32"))); }
            Result r = composite(frame, w, h, dets, outs, ins, amt, rep);
            // side by side: original | composite | low-frequency deviation x8
            float[] strip = new float[w * 3 * h * 3];
            for (int y = 0; y < h; y++) for (int x = 0; x < w; x++) {
                int i = y * w + x;
                for (int c = 0; c < 3; c++) {
                    strip[(y * 3 * w + x) * 3 + c] = (frame[i * 4 + c] & 255) / 255f;
                    strip[(y * 3 * w + w + x) * 3 + c] = r.comp[i * 3 + c];
                    strip[(y * 3 * w + 2 * w + x) * 3 + c] = Math.min(1f, r.lowDev[i] * 8f);
                }
            }
            savePng(new File(args[4]), strip, 3 * w, h);
            System.out.printf("RESULT match=%.3f touched=%d lowDev mean=%.4f p99=%.4f max=%.4f%n", r.match, r.touched, r.mean, r.p99, r.max);
        }
    }
}
