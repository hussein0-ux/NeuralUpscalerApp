package com.neuralupscaler.app;

import java.util.ArrayList;
import java.util.Collections;
import java.util.List;

/**
 * Pure maths for the face restoration pass: YuNet decoding, FFHQ alignment and the pose extrapolation between model runs.
 * No Android or GPU types, so it is unit tested on the JVM.
 *
 * Frames are RGBA bytes, top row first. A "pose" is the similarity transform {a, b, tx, ty} that maps frame pixels to face
 * pixels:  x' = a*x - b*y + tx,  y' = b*x + a*y + ty.
 */
final class FaceMath {
    private FaceMath() {}

    static final int FACE = 512;   // GFPGAN input / output size
    static final int DET = 640;    // YuNet input size

    /** FFHQ 512 template used by GFPGAN: image-left eye, image-right eye, nose, image-left mouth corner, image-right mouth corner. */
    static final float[] TEMPLATE = {
            192.98138f, 239.94708f, 318.90277f, 240.19360f, 256.63416f, 314.01935f, 201.26117f, 371.41043f, 313.08905f, 371.15118f};

    // ------------------------------------------------------------------------------------------ alignment

    /** Least-squares similarity (rotation + uniform scale + shift) taking the points [src] onto [dst]; both are x,y pairs. */
    static float[] fitSimilarity(float[] src, float[] dst) {
        final int n = src.length / 2;
        double msx = 0, msy = 0, mdx = 0, mdy = 0;
        for (int i = 0; i < n; i++) { msx += src[2 * i]; msy += src[2 * i + 1]; mdx += dst[2 * i]; mdy += dst[2 * i + 1]; }
        msx /= n; msy /= n; mdx /= n; mdy /= n;
        double den = 0, an = 0, bn = 0;
        for (int i = 0; i < n; i++) {
            double sx = src[2 * i] - msx, sy = src[2 * i + 1] - msy, dx = dst[2 * i] - mdx, dy = dst[2 * i + 1] - mdy;
            den += sx * sx + sy * sy;
            an += sx * dx + sy * dy;
            bn += sx * dy - sy * dx;
        }
        if (den < 1e-9) return new float[]{1f, 0f, (float) (mdx - msx), (float) (mdy - msy)};
        double a = an / den, b = bn / den;
        return new float[]{(float) a, (float) b, (float) (mdx - (a * msx - b * msy)), (float) (mdy - (b * msx + a * msy))};
    }

    /** RMS distance (in dst pixels) between the [src] points moved by pose [m] and [dst]. */
    static float residual(float[] m, float[] src, float[] dst) {
        final int n = src.length / 2;
        double s = 0;
        for (int i = 0; i < n; i++) {
            float x = src[2 * i], y = src[2 * i + 1];
            float u = m[0] * x - m[1] * y + m[2], v = m[1] * x + m[0] * y + m[3];
            double du = u - dst[2 * i], dv = v - dst[2 * i + 1];
            s += du * du + dv * dv;
        }
        return (float) Math.sqrt(s / n);
    }

    /** Frame position of face pixel (u, v). */
    static float[] faceToFrame(float[] m, float u, float v) {
        float det = m[0] * m[0] + m[1] * m[1];
        float du = u - m[2], dv = v - m[3];
        return new float[]{(m[0] * du + m[1] * dv) / det, (-m[1] * du + m[0] * dv) / det};
    }

    /** Frame pixels per face pixel (how large the face is in the frame, as a width of the 512 crop). */
    static float framePixelsPerFacePixel(float[] m) { return 1f / (float) Math.sqrt(m[0] * m[0] + m[1] * m[1]); }

    /**
     * Pose at time [t] from the two latest detections: linear motion, limited to [maxAhead] past the newest one
     * (and never backwards). Times are in any one unit.
     */
    static float[] extrapolate(float[] last, float[] prev, long tLast, long tPrev, long t, long maxAhead) {
        if (prev == null || tLast <= tPrev) return last;
        // between the two detections this interpolates (k from -1 to 0), past the newest one it extrapolates (up to maxAhead)
        float k = (float) (Math.min(Math.max(t - tLast, tPrev - tLast), maxAhead)) / (float) (tLast - tPrev);
        float[] r = new float[4];
        for (int i = 0; i < 4; i++) r[i] = last[i] + (last[i] - prev[i]) * k;
        if (r[0] * r[0] + r[1] * r[1] < 1e-8f) return last;
        return r;
    }

    // ------------------------------------------------------------------------------------------ sampling

    /**
     * Warps the face described by pose [m] out of an RGBA frame into a 512x512 crop, written as RGB planes in [-1, 1]
     * (the GFPGAN input). Outside the frame the crop is the grey facexlib uses.
     */
    static void faceInput(byte[] rgba, int w, int h, float[] m, float[] out) {
        final int plane = FACE * FACE;
        final float det = m[0] * m[0] + m[1] * m[1];
        final float ia = m[0] / det, ib = m[1] / det;
        final float gr = 135f / 127.5f - 1f, gg = 133f / 127.5f - 1f, gb = 132f / 127.5f - 1f;
        for (int v = 0; v < FACE; v++) {
            float dv = v + 0.5f - m[3];
            for (int u = 0; u < FACE; u++) {
                float du = u + 0.5f - m[2];
                float x = ia * du + ib * dv - 0.5f;     // pixel-centre coordinates: pixel i is centred at i
                float y = -ib * du + ia * dv - 0.5f;
                int o = v * FACE + u;
                if (x < -0.5f || y < -0.5f || x > w - 0.5f || y > h - 0.5f) {
                    out[o] = gr; out[plane + o] = gg; out[2 * plane + o] = gb;
                    continue;
                }
                int x0 = (int) Math.floor(x), y0 = (int) Math.floor(y);
                float fx = x - x0, fy = y - y0;
                int xa = Math.max(0, Math.min(w - 1, x0)), xb = Math.max(0, Math.min(w - 1, x0 + 1));
                int ya = Math.max(0, Math.min(h - 1, y0)), yb = Math.max(0, Math.min(h - 1, y0 + 1));
                int p00 = (ya * w + xa) * 4, p10 = (ya * w + xb) * 4, p01 = (yb * w + xa) * 4, p11 = (yb * w + xb) * 4;
                for (int c = 0; c < 3; c++) {
                    float top = (rgba[p00 + c] & 255) * (1f - fx) + (rgba[p10 + c] & 255) * fx;
                    float bot = (rgba[p01 + c] & 255) * (1f - fx) + (rgba[p11 + c] & 255) * fx;
                    out[c * plane + o] = (top * (1f - fy) + bot * fy) / 127.5f - 1f;
                }
            }
        }
    }

    /** GFPGAN output (RGB planes in [-1, 1]) to RGBA bytes, top row first. */
    /**
     * Per-pixel trust in the restored face, written into the alpha of [rgba]: full where its low-frequency look agrees with
     * the real crop, falling to nothing where they disagree (a jaw, hairline or cheek the restoration drew somewhere else shows
     * as a second contour over the real face). Fine detail the restoration adds averages out in the blur, so it is not penalised.
     */
    static void trustAlpha(float[] in, float[] out, byte[] rgba) {
        final int plane = FACE * FACE;
        float[] dev = new float[plane];                        // largest low-frequency colour difference over the channels
        float[] d = new float[plane], tmp = new float[plane];
        for (int c = 0; c < 3; c++) {
            for (int i = 0; i < plane; i++) d[i] = out[c * plane + i] - in[c * plane + i];
            boxBlur(d, tmp, 10);                               // signed, so zero-mean invented detail cancels
            for (int i = 0; i < plane; i++) dev[i] = Math.max(dev[i], Math.abs(d[i]) * 0.5f);   // back to 0..1 units
        }
        for (int i = 0; i < plane; i++) dev[i] = 1f - smooth(0.08f, 0.20f, dev[i]);
        boxBlur(dev, tmp, 6);                                  // soft edges, so the trusted area never ends in a seam
        for (int i = 0; i < plane; i++) rgba[i * 4 + 3] = (byte) Math.round(Math.max(0f, Math.min(1f, dev[i])) * 255f);
    }

    /** In-place separable box blur of a FACE x FACE image, window 2r+1, edges clamped. [tmp] is scratch. */
    static void boxBlur(float[] a, float[] tmp, int r) {
        final int n = FACE;
        final float inv = 1f / (2 * r + 1);
        for (int y = 0; y < n; y++) {
            float sum = 0f;
            for (int k = -r; k <= r; k++) sum += a[y * n + Math.min(n - 1, Math.max(0, k))];
            for (int x = 0; x < n; x++) {
                tmp[y * n + x] = sum * inv;
                sum += a[y * n + Math.min(n - 1, x + r + 1)] - a[y * n + Math.max(0, x - r)];
            }
        }
        for (int x = 0; x < n; x++) {
            float sum = 0f;
            for (int k = -r; k <= r; k++) sum += tmp[Math.min(n - 1, Math.max(0, k)) * n + x];
            for (int y = 0; y < n; y++) {
                a[y * n + x] = sum * inv;
                sum += tmp[Math.min(n - 1, y + r + 1) * n + x] - tmp[Math.max(0, y - r) * n + x];
            }
        }
    }

    static void faceOutput(float[] chw, byte[] rgba) {
        final int plane = FACE * FACE;
        for (int i = 0; i < plane; i++) {
            for (int c = 0; c < 3; c++) {
                int v = Math.round((chw[c * plane + i] + 1f) * 127.5f);
                rgba[i * 4 + c] = (byte) (v < 0 ? 0 : Math.min(v, 255));
            }
            rgba[i * 4 + 3] = (byte) 255;
        }
    }

    /**
     * Letterboxes an RGBA frame into the YuNet input: top-left aligned, scaled to fit, zero padded, BGR planes in 0..255.
     * [out] needs 3*DET*DET floats. Returns the scale (input pixels per frame pixel).
     */
    static float yunetInput(byte[] rgba, int w, int h, float[] out) {
        final float scale = Math.min((float) DET / w, (float) DET / h);
        final int dw = Math.max(1, Math.min(DET, Math.round(w * scale))), dh = Math.max(1, Math.min(DET, Math.round(h * scale)));
        final int plane = DET * DET;
        java.util.Arrays.fill(out, 0f);
        for (int y = 0; y < dh; y++) {
            float sy = Math.max(0f, Math.min(h - 1f, (y + 0.5f) / scale - 0.5f));
            int y0 = (int) sy, y1 = Math.min(h - 1, y0 + 1);
            float fy = sy - y0;
            for (int x = 0; x < dw; x++) {
                float sx = Math.max(0f, Math.min(w - 1f, (x + 0.5f) / scale - 0.5f));
                int x0 = (int) sx, x1 = Math.min(w - 1, x0 + 1);
                float fx = sx - x0;
                int p00 = (y0 * w + x0) * 4, p10 = (y0 * w + x1) * 4, p01 = (y1 * w + x0) * 4, p11 = (y1 * w + x1) * 4;
                for (int c = 0; c < 3; c++) {          // c = 0 is R in the frame; the model wants B first
                    float top = (rgba[p00 + c] & 255) * (1f - fx) + (rgba[p10 + c] & 255) * fx;
                    float bot = (rgba[p01 + c] & 255) * (1f - fx) + (rgba[p11 + c] & 255) * fx;
                    out[(2 - c) * plane + y * DET + x] = top * (1f - fy) + bot * fy;
                }
            }
        }
        return scale;
    }

    // ------------------------------------------------------------------------------------------ YuNet decoding

    /**
     * True when the tensor holds logits. Probabilities can stray a little outside 0..1 from half-precision maths
     * (an NPU gives -0.001 or 1.002), so only values clearly outside the range count.
     */
    static boolean needsSigmoid(float[] a) {
        for (float v : a) if (v < -0.05f || v > 1.05f) return true;
        return false;
    }

    static float sigmoid(float x) { return 1f / (1f + (float) Math.exp(-x)); }

    /**
     * Decodes one YuNet stride into detections {x1, y1, x2, y2, score, lm0x, lm0y, ... lm4x, lm4y} in input pixels.
     * All arrays are row-major [anchor][channel]: cls and obj 1 channel, bbox 4, kps 10. The score is sqrt(cls * obj).
     */
    static void decodeStride(float[] cls, float[] obj, float[] bbox, float[] kps, int stride, int inW, float thr, List<float[]> out) {
        final int n = cls.length;
        final int cols = inW / stride;
        final boolean sc = needsSigmoid(cls), so = needsSigmoid(obj);
        for (int i = 0; i < n; i++) {
            float c = sc ? sigmoid(cls[i]) : cls[i], o = so ? sigmoid(obj[i]) : obj[i];
            c = Math.max(0f, Math.min(1f, c)); o = Math.max(0f, Math.min(1f, o));
            float score = (float) Math.sqrt(c * o);
            if (score < thr) continue;
            int r = i / cols, col = i % cols;
            float cx = (col + bbox[i * 4]) * stride, cy = (r + bbox[i * 4 + 1]) * stride;
            float bw = (float) Math.exp(bbox[i * 4 + 2]) * stride, bh = (float) Math.exp(bbox[i * 4 + 3]) * stride;
            float[] d = new float[15];
            d[0] = cx - bw / 2f; d[1] = cy - bh / 2f; d[2] = cx + bw / 2f; d[3] = cy + bh / 2f; d[4] = score;
            for (int k = 0; k < 5; k++) {
                d[5 + 2 * k] = (kps[i * 10 + 2 * k] + col) * stride;
                d[6 + 2 * k] = (kps[i * 10 + 2 * k + 1] + r) * stride;
            }
            out.add(d);
        }
    }

    static float iou(float[] a, float[] b) {
        float ix = Math.max(0f, Math.min(a[2], b[2]) - Math.max(a[0], b[0]));
        float iy = Math.max(0f, Math.min(a[3], b[3]) - Math.max(a[1], b[1]));
        float inter = ix * iy;
        float u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter;
        return u <= 0f ? 0f : inter / u;
    }

    /**
     * Two detections of the same face: heavy overlap, or one box mostly inside the other (a small box nested in a big one
     * has a low IoU), or landmark centres that nearly coincide.
     */
    static boolean sameFace(float[] a, float[] b, float iouThr) {
        float ix = Math.max(0f, Math.min(a[2], b[2]) - Math.max(a[0], b[0]));
        float iy = Math.max(0f, Math.min(a[3], b[3]) - Math.max(a[1], b[1]));
        float inter = ix * iy;
        float areaA = (a[2] - a[0]) * (a[3] - a[1]), areaB = (b[2] - b[0]) * (b[3] - b[1]);
        float union = areaA + areaB - inter;
        if (union > 0f && inter / union > iouThr) return true;
        float smaller = Math.min(areaA, areaB);
        if (smaller > 0f && inter / smaller > 0.6f) return true;
        if (a.length < 15 || b.length < 15) return false;   // no landmarks to compare
        float ax = 0, ay = 0, bx = 0, by = 0;
        for (int i = 0; i < 5; i++) { ax += a[5 + 2 * i]; ay += a[6 + 2 * i]; bx += b[5 + 2 * i]; by += b[6 + 2 * i]; }
        float dist = (float) Math.hypot((ax - bx) / 5f, (ay - by) / 5f);
        return dist < 0.4f * Math.max(a[2] - a[0], b[2] - b[0]);
    }

    /** Greedy non-maximum suppression, best score first. */
    static List<float[]> nms(List<float[]> dets, float iouThr) {
        List<float[]> sorted = new ArrayList<>(dets);
        Collections.sort(sorted, (p, q) -> Float.compare(q[4], p[4]));
        List<float[]> keep = new ArrayList<>();
        for (float[] d : sorted) {
            boolean ok = true;
            for (float[] k : keep) if (sameFace(d, k, iouThr)) { ok = false; break; }
            if (ok) keep.add(d);
        }
        return keep;
    }

    /** Turns a [channels][anchors] tensor into row-major [anchors][channels]. */
    static float[] channelsFirstToRowMajor(float[] a, int anchors, int channels) {
        float[] r = new float[a.length];
        for (int c = 0; c < channels; c++) for (int i = 0; i < anchors; i++) r[i * channels + c] = a[c * anchors + i];
        return r;
    }

    /** Mean of the landmark x and y, used to follow a face from one detection to the next. */
    static float[] centre(float[] lm) {
        float x = 0, y = 0;
        for (int i = 0; i < 5; i++) { x += lm[2 * i]; y += lm[2 * i + 1]; }
        return new float[]{x / 5f, y / 5f};
    }

    // ------------------------------------------------------------------------------------------ mask

    static final float MASK_CX = 256f, MASK_CY = 282f;

    /** Half-width and half-height (in face pixels) of the face mask: grows with the invention amount to take in hair and jaw. */
    static float[] maskRadii(float rep) {
        float r = Math.max(0f, Math.min(1f, rep));
        // kept 2 px inside the texture: past its edge the sampler repeats the last row, which draws streaks
        return new float[]{190f + 50f * r, Math.min(232f + 18f * r, FACE - 2f - MASK_CY)};
    }

    /** Face-space rectangle {u0, v0, u1, v1} that contains the mask, with a small margin. */
    static float[] maskRect(float rep) {
        float[] r = maskRadii(rep);
        return new float[]{MASK_CX - r[0] - 4f, MASK_CY - r[1] - 4f, MASK_CX + r[0] + 4f, MASK_CY + r[1] + 4f};
    }

    /** Strengths for the two passes at overall strength [amt], replace fraction [rep] and freshness weight [w]. */
    static float[] passStrengths(float amt, float rep, float w) {
        float replace = Math.max(0f, Math.min(1f, rep)) * Math.min(1f, amt) * w;
        // the replaced face already carries the restored detail, so the extra detail pass drops to a quarter of its weight
        float detail = amt * w * (1f - 0.75f * Math.max(0f, Math.min(1f, rep)));
        return new float[]{replace, detail};
    }

    // ------------------------------------------------------------------------------------------ blending

    static float smooth(float a, float b, float x) {
        float t = Math.max(0f, Math.min(1f, (x - a) / (b - a)));
        return t * t * (3f - 2f * t);
    }

    /**
     * How much of a face's restoration to show: it fades out as the restored texture ages (full until 200 ms, gone by 600 ms)
     * and drops to about a third while the face's features move inside the face (a talking mouth). A face that has not been
     * detected for [unseenMs] fades out quickly, so a lost track never lingers next to a new one.
     */
    /**
     * How well the restored face [out] lines up with the real crop [in] (both RGB planes in [-1, 1], 512x512): Pearson
     * correlation of 8x8-block luma inside the face ellipse. A restoration that kept the picture's structure scores near 1;
     * one that moved the features (side-on faces pulled toward a front-on layout) scores clearly lower and shows as a second
     * contour over the real face.
     */
    static float agreement(float[] in, float[] out) {
        final int plane = FACE * FACE, B = 8, G = FACE / B;
        final float rx = 176f, ry = 214f;
        double sa = 0, sb = 0, saa = 0, sbb = 0, sab = 0; int n = 0;
        for (int gy = 0; gy < G; gy++) {
            for (int gx = 0; gx < G; gx++) {
                float dx = (gx * B + B / 2f - MASK_CX) / rx, dy = (gy * B + B / 2f - MASK_CY) / ry;
                if (dx * dx + dy * dy > 1f) continue;
                double a = 0, b = 0;
                for (int y = 0; y < B; y++) for (int x = 0; x < B; x++) {
                    int o = (gy * B + y) * FACE + gx * B + x;
                    a += 0.299f * in[o] + 0.587f * in[plane + o] + 0.114f * in[2 * plane + o];
                    b += 0.299f * out[o] + 0.587f * out[plane + o] + 0.114f * out[2 * plane + o];
                }
                a /= B * B; b /= B * B;
                sa += a; sb += b; saa += a * a; sbb += b * b; sab += a * b; n++;
            }
        }
        if (n < 8) return 0f;
        double va = saa - sa * sa / n, vb = sbb - sb * sb / n, cov = sab - sa * sb / n;
        if (va < 1e-6 || vb < 1e-6) return 1f;      // a flat crop has no structure to disagree about
        return (float) (cov / Math.sqrt(va * vb));
    }

    // Display-time trust. The restoration is a picture of the face as it was when it was made; by the time it is drawn the person
    // may have moved, turned or been cut away from. Per pixel, its coarse look is compared with the coarse look of the frame
    // it lands on, and it fades out where they differ. Calibrated on real footage (tools/replay): with these values the overlay
    // never moves the low-frequency picture by more than ~0.15, where without the check whole second faces appeared (0.4 to 0.8).
    static final float TRUST_LO = 0.02f, TRUST_HI = 0.05f;   // colour difference (0..1) where trust starts to fall / is gone
    static final float TAP_FACE_PX = 15f;                    // spacing of the frame samples, in face pixels

    /** 1 when the restored face agrees with the picture under it, 0 when it does not. [dev] is the largest channel difference, 0..1. */
    static float displayTrust(float dev) { return 1f - smooth(TRUST_LO, TRUST_HI, dev); }

    /** Spacing, in frame pixels, of the 3x3 samples that give the frame's coarse look for a face drawn with pose [m]. */
    static float tapSpacing(float[] m) { return Math.max(2f, Math.min(12f, TAP_FACE_PX * framePixelsPerFacePixel(m))); }

    /** 0 when the restoration does not line up with the picture, 1 when it does. */
    static float matchWeight(float match) { return smooth(0.88f, 0.97f, match); }

    static float faceWeight(float ageMs, float motion, float unseenMs, float match) {
        float fresh = 1f - smooth(200f, 600f, Math.max(0f, ageMs));
        float still = 1f - 0.65f * smooth(0.03f, 0.10f, motion);
        float found = 1f - smooth(120f, 350f, Math.max(0f, unseenMs));   // a face the detector lost fades out within a third of a second
        return fresh * still * found * matchWeight(match);
    }
}
