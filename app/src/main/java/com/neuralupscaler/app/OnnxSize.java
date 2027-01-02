package com.neuralupscaler.app;

import java.io.ByteArrayOutputStream;

/**
 * Sets the fixed image size of an ONNX model whose operators are all size-independent: only the input and output
 * shapes in the file are rewritten. The NPU needs fixed shapes, and videos come in many sizes. Pure Java.
 */
public final class OnnxSize {
    private OnnxSize() {}

    private static final int MIN_W = 480, MIN_H = 270;   // SrEngine's smallest full-frame model
    private static final int MAX_PIXELS = 1280 * 720;

    /** Model input {w, h} for a video: the video's own size where possible, so frames are not stretched. */
    public static int[] modelSize(int videoW, int videoH) {
        return modelSize(videoW, videoH, MAX_PIXELS);
    }

    /**
     * Aspect-preserving input size for an adaptive quality tier. Smaller pixel budgets reduce
     * inference cost on slower/thermally constrained devices while retaining the model's minimum.
     */
    public static int[] modelSize(int videoW, int videoH, int maxPixels) {
        if (videoW <= 0 || videoH <= 0) throw new IllegalArgumentException("Video dimensions must be positive");
        if (maxPixels < MIN_W * MIN_H) maxPixels = MIN_W * MIN_H;
        double s = Math.max((double) MIN_W / videoW, (double) MIN_H / videoH);
        if (s <= 1) s = Math.min(1, Math.sqrt((double) maxPixels / ((double) videoW * videoH)));
        int w = (int) Math.round(videoW * s / 4) * 4, h = (int) Math.round(videoH * s / 2) * 2;
        return new int[]{Math.max(MIN_W, w), Math.max(MIN_H, h)};
    }

    public static byte[] withInputSize(byte[] model, int w, int h, int scale) {
        // ModelProto.graph = 7; GraphProto.input = 11, output = 12
        return rewrite(model, 0, model.length, new int[]{7}, w, h, scale);
    }

    /** The first input's (or output's) shape, for checks. */
    public static long[] shape(byte[] model, boolean output) {
        byte[] m = find(model, 7);
        for (int f : new int[]{output ? 12 : 11, 2, 1, 2}) m = find(m, f);   // value_info.type.tensor_type.shape
        java.util.List<Long> dims = new java.util.ArrayList<>();
        int[] p = {0};
        while (p[0] < m.length) {
            long tag = varint(m, p);
            int len = (int) varint(m, p);
            byte[] dim = java.util.Arrays.copyOfRange(m, p[0], p[0] + len);
            p[0] += len;
            int[] q = {0};
            if ((tag >>> 3) == 1) dims.add(dim.length > 0 && varint(dim, q) == 8 ? varint(dim, q) : -1L);
        }
        long[] out = new long[dims.size()];
        for (int i = 0; i < out.length; i++) out[i] = dims.get(i);
        return out;
    }

    // path: field numbers still to descend through: graph -> input/output -> type(2) -> tensor_type(1) -> shape(2)
    private static byte[] rewrite(byte[] b, int from, int to, int[] path, int w, int h, int scale) {
        ByteArrayOutputStream out = new ByteArrayOutputStream(to - from + 16);
        int[] p = {from};
        boolean found = false;
        while (p[0] < to) {
            int start = p[0];
            long tag = varint(b, p);
            int field = (int) (tag >>> 3), wire = (int) (tag & 7);
            int bodyStart = skip(b, p, wire, to);
            if (wire == 2 && field == path[0]) {
                found = true;
                byte[] body = descend(b, bodyStart, p[0], w, h, scale);
                putVarint(out, tag);
                putVarint(out, body.length);
                out.write(body, 0, body.length);
            } else {
                out.write(b, start, p[0] - start);
            }
        }
        if (!found) throw new IllegalArgumentException("Not an ONNX model this app can resize");
        return out.toByteArray();
    }

    /** Rewrites a GraphProto: every input gets w x h, every output scale times that. */
    private static byte[] descend(byte[] b, int from, int to, int w, int h, int scale) {
        ByteArrayOutputStream out = new ByteArrayOutputStream(to - from + 16);
        int[] p = {from};
        while (p[0] < to) {
            int start = p[0];
            long tag = varint(b, p);
            int field = (int) (tag >>> 3), wire = (int) (tag & 7);
            int bodyStart = skip(b, p, wire, to);
            if (wire == 2 && (field == 11 || field == 12)) {
                int k = field == 11 ? 1 : scale;
                byte[] body = valueInfo(java.util.Arrays.copyOfRange(b, bodyStart, p[0]), 0, w * k, h * k);
                putVarint(out, tag);
                putVarint(out, body.length);
                out.write(body, 0, body.length);
            } else {
                out.write(b, start, p[0] - start);
            }
        }
        return out.toByteArray();
    }

    private static final int[] TO_SHAPE = {2, 1, 2};

    private static byte[] valueInfo(byte[] msg, int depth, int w, int h) {
        ByteArrayOutputStream out = new ByteArrayOutputStream(msg.length + 8);
        int[] p = {0};
        int dim = 0;
        while (p[0] < msg.length) {
            int start = p[0];
            long tag = varint(msg, p);
            int field = (int) (tag >>> 3), wire = (int) (tag & 7);
            int bodyStart = skip(msg, p, wire, msg.length);
            byte[] body = null;
            if (depth < TO_SHAPE.length) {
                if (wire == 2 && field == TO_SHAPE[depth])
                    body = valueInfo(java.util.Arrays.copyOfRange(msg, bodyStart, p[0]), depth + 1, w, h);
            } else if (field == 1) {   // a dimension inside the shape: N, C, H, W
                if (dim >= 2) {
                    ByteArrayOutputStream d = new ByteArrayOutputStream();
                    putVarint(d, 8);   // dim_value
                    putVarint(d, dim == 2 ? h : w);
                    body = d.toByteArray();
                }
                dim++;
            }
            if (body == null) out.write(msg, start, p[0] - start);
            else { putVarint(out, tag); putVarint(out, body.length); out.write(body, 0, body.length); }
        }
        return out.toByteArray();
    }

    private static byte[] find(byte[] msg, int want) {
        int[] p = {0};
        while (p[0] < msg.length) {
            long tag = varint(msg, p);
            int wire = (int) (tag & 7);
            int bodyStart = skip(msg, p, wire, msg.length);
            if (wire == 2 && (tag >>> 3) == want) return java.util.Arrays.copyOfRange(msg, bodyStart, p[0]);
        }
        throw new IllegalArgumentException("Missing field " + want);
    }

    /** Moves past one field's value; returns where its payload starts. */
    private static int skip(byte[] b, int[] p, int wire, int end) {
        int body = p[0];
        if (wire == 0) varint(b, p);
        else if (wire == 1) p[0] += 8;
        else if (wire == 5) p[0] += 4;
        else if (wire == 2) {
            long len = varint(b, p);
            body = p[0];
            if (len < 0 || len > end - p[0]) throw new IllegalArgumentException("Corrupt ONNX file");
            p[0] += (int) len;
        } else throw new IllegalArgumentException("Not an ONNX model this app can resize");
        if (p[0] > end) throw new IllegalArgumentException("Corrupt ONNX file");
        return body;
    }

    private static long varint(byte[] b, int[] p) {
        long v = 0;
        for (int shift = 0; shift < 64; shift += 7) {
            if (p[0] >= b.length) break;
            byte c = b[p[0]++];
            v |= (long) (c & 0x7F) << shift;
            if (c >= 0) return v;
        }
        throw new IllegalArgumentException("Corrupt ONNX file");
    }

    private static void putVarint(ByteArrayOutputStream o, long v) {
        while ((v & ~0x7FL) != 0) { o.write((int) (v & 0x7F) | 0x80); v >>>= 7; }
        o.write((int) v);
    }
}
