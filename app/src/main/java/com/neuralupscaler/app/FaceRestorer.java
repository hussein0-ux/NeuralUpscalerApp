package com.neuralupscaler.app;

import android.content.Context;

import org.tensorflow.lite.DataType;
import org.tensorflow.lite.Interpreter;

import java.io.File;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.FloatBuffer;
import java.util.ArrayList;
import java.util.HashMap;
import java.util.List;
import java.util.Map;

/**
 * Live face restoration: YuNet finds faces (CPU), GFPGAN restores one 512x512 crop per cycle (NPU), both on a worker thread.
 * The renderer hands over a small copy of a frame whenever the worker is idle and, every frame, asks for the tracked faces.
 * Between model runs each face is followed by extrapolating its pose from the last two detections, and its strength fades
 * with age and with non-rigid motion, so a stale restoration never lingers on a moving mouth.
 *
 * All times are the video's own timestamps in nanoseconds.
 */
final class FaceRestorer implements AutoCloseable {
    static final int MAX_FACES = 3;
    private static final int MAX_DETECTIONS = 8;
    private static final float MIN_SCORE = 0.5f;
    private static final float MIN_FACE_PX = 28f;           // widest side of the detection box, in capture pixels
    private static final long DROP_AFTER_NS = 700_000_000L;  // a track unseen this long is forgotten
    private static final long MAX_AHEAD_NS = 250_000_000L;   // how far a pose is extrapolated past the newest detection
    private static final int MAX_GAP_MS = 400;

    interface Status { void onStatus(String s); }

    /** What the renderer needs to draw one face. Immutable. */
    static final class Face {
        final int id;
        final float[] pose;        // frame px -> face px at time [t]
        final long tRefresh;       // when the restored texture was made
        final int version;         // changes whenever [rgba] holds a new restoration
        final byte[] rgba;         // 512x512x4, top row first; never written after it is published
        final float motion;        // 0 = rigid, grows with mouth / eye movement
        final float unseenMs;      // time since the detector last found this face
        final float match;         // how well the restoration lines up with the picture (see FaceMath.agreement)
        final int capW, capH;      // frame size the pose refers to
        Face(int id, float[] pose, long tRefresh, int version, byte[] rgba, float motion, float unseenMs, float match, int capW, int capH) {
            this.id = id; this.pose = pose; this.tRefresh = tRefresh; this.version = version; this.rgba = rgba;
            this.motion = motion; this.unseenMs = unseenMs; this.match = match; this.capW = capW; this.capH = capH;
        }
    }

    private static final class Track {
        int id;
        float[] pose, prevPose, lm;
        long tPose, tPrev, tSeen, tRefresh = Long.MIN_VALUE;
        float size, motion, match = 1f;
        final byte[][] tex = new byte[2][FaceMath.FACE * FaceMath.FACE * 4];
        int texIdx = -1, version;
    }

    private static final class Frame {
        byte[] rgba; int w, h; long ts;
    }

    // set once in the constructor (not final: they are assigned inside its try block)
    private FaceNet net;
    private Interpreter det;
    private FloatNet detNpu;       // YuNet on the NPU; null = CPU interpreter
    private boolean detNchw;
    private int[] detStride;      // per output tensor: stride
    private int[] detChannels;    // per output tensor: 1, 4 or 10
    private boolean[] detChanFirst;
    private float[][] detOut;
    private ByteBuffer detIn;
    private final float[] detInFloats = new float[3 * FaceMath.DET * FaceMath.DET];

    private final Object lock = new Object();
    private Frame pending;
    private volatile boolean busy, running = true, failed, restoring;
    private volatile float gapMs = 0f;
    private volatile long lastDoneNs;
    private volatile float lastMatch = 1f;
    private volatile float lastRunMs, lastDetMs;
    private volatile int facesSeen;
    private final List<Track> tracks = new ArrayList<>();
    private int nextId = 1;
    private long lastTs = Long.MIN_VALUE;
    private byte[] capture;
    private int capW, capH;
    private final Status status;
    private Thread worker;

    /** Loads both models. Throws with a readable reason when either one cannot be used. Slow: call off the main thread. */
    FaceRestorer(Context ctx, File gfpgan, File yunet, Status status) throws Exception {
        this.status = status;
        FaceNet n = null;
        Interpreter d = null;
        try {
            Interpreter.Options o = new Interpreter.Options();
            o.setNumThreads(2);
            d = new Interpreter(yunet, o);
            int[] is = d.getInputTensor(0).shape();
            if (d.getInputTensor(0).dataType() != DataType.FLOAT32) throw new IllegalArgumentException("YuNet input must be float32");
            if (is.length != 4 || (is[1] != 3 && is[3] != 3) || Math.max(is[1], is[2]) != FaceMath.DET && Math.max(is[2], is[3]) != FaceMath.DET)
                throw new IllegalArgumentException("Expected a 640x640 RGB YuNet, got " + java.util.Arrays.toString(is));
            detNchw = is[1] == 3;
            int outs = d.getOutputTensorCount();
            detStride = new int[outs]; detChannels = new int[outs]; detChanFirst = new boolean[outs]; detOut = new float[outs][];
            for (int i = 0; i < outs; i++) {
                if (d.getOutputTensor(i).dataType() != DataType.FLOAT32) throw new IllegalArgumentException("YuNet outputs must be float32");
                int[] s = d.getOutputTensor(i).shape();
                int d1 = s[s.length - 2], d2 = s[s.length - 1];
                int anchors, ch; boolean first;
                if ((d2 == 1 || d2 == 4 || d2 == 10) && d1 > 10) { anchors = d1; ch = d2; first = false; }
                else if ((d1 == 1 || d1 == 4 || d1 == 10) && d2 > 10) { anchors = d2; ch = d1; first = true; }
                else throw new IllegalArgumentException("Unexpected YuNet output shape " + java.util.Arrays.toString(s));
                int side = (int) Math.round(Math.sqrt(anchors));
                if (side * side != anchors || FaceMath.DET % side != 0)
                    throw new IllegalArgumentException("Unexpected YuNet output size " + java.util.Arrays.toString(s));
                detStride[i] = FaceMath.DET / side; detChannels[i] = ch; detChanFirst[i] = first;
                detOut[i] = new float[anchors * ch];
            }
            detIn = ByteBuffer.allocateDirect(detInFloats.length * 4).order(ByteOrder.nativeOrder());
            try {
                detNpu = new FloatNet(ctx, yunet);
                float[][] probe = detNpu.run(detInFloats);       // checks the output order and sizes against the interpreter's
                boolean same = probe.length == detOut.length;
                for (int i = 0; same && i < probe.length; i++) same = probe[i].length == detOut[i].length;
                if (!same) { detNpu.close(); detNpu = null; }
            } catch (Throwable t) {
                if (detNpu != null) { try { detNpu.close(); } catch (Throwable ignored) {} }
                detNpu = null;
            }
            if (status != null) status.onStatus("Face models: compiling the restorer on the NPU (about 17 s)...");
            n = new FaceNet(ctx, gfpgan);
        } catch (Throwable t) {
            if (d != null) d.close();
            if (n != null) n.close();
            throw t instanceof Exception ? (Exception) t : new RuntimeException(t);
        }
        this.net = n;
        this.det = d;
        this.capture = new byte[1280 * 720 * 4];
        worker = new Thread(this::loop, "face-restorer");
        worker.setPriority(Thread.NORM_PRIORITY - 1);
        worker.start();
        if (status != null) status.onStatus("Face restoration ready.");
    }

    // ------------------------------------------------------------------------------------------ renderer side

    /** True when the renderer should capture a frame now. */
    boolean wantsFrame() {
        if (failed || !running || busy) return false;
        synchronized (lock) { if (pending != null) return false; }
        return (System.nanoTime() - lastDoneNs) / 1e6f >= gapMs;
    }

    /** The reusable capture buffer; only valid to fill while [wantsFrame] said yes. */
    byte[] captureBuffer() { return capture; }

    void submit(int w, int h, long tsNs) {
        Frame f = new Frame();
        f.rgba = capture; f.w = w; f.h = h; f.ts = tsNs;
        synchronized (lock) { pending = f; busy = true; lock.notifyAll(); }
    }

    /** True only while GFPGAN is running on the NPU (not while detecting or waiting). */
    boolean isRestoring() { return restoring; }

    /** The NPU pipeline missed a frame while a face was running: wait longer between runs. */
    void backOff() { gapMs = Math.min(MAX_GAP_MS, Math.max(40f, gapMs * 1.4f + 15f)); }

    boolean hasFailed() { return failed; }

    String info() {
        return String.format(java.util.Locale.US, "faces %d | restore %.0f ms | detect %.0f ms | gap %.0f ms | match %.2f",
                facesSeen, lastRunMs, lastDetMs, gapMs, lastMatch);
    }

    /** Forget everything (seek, new video). */
    void reset() {
        synchronized (lock) { tracks.clear(); pending = null; lastTs = Long.MIN_VALUE; }
    }

    /** Faces to draw at video time [tNs]. */
    List<Face> snapshot(long tNs) {
        List<Face> r = new ArrayList<>();
        synchronized (lock) {
            for (Track t : tracks) {
                if (t.texIdx < 0 || tNs - t.tSeen > DROP_AFTER_NS) continue;
                float[] p = FaceMath.extrapolate(t.pose, t.prevPose, t.tPose, t.tPrev, tNs, MAX_AHEAD_NS);
                r.add(new Face(t.id, p, t.tRefresh, t.version, t.tex[t.texIdx], t.motion, Math.max(0f, (tNs - t.tSeen) / 1e6f), t.match, capW, capH));
            }
        }
        return r;
    }

    // ------------------------------------------------------------------------------------------ worker

    private void loop() {
        while (running) {
            Frame f;
            synchronized (lock) {
                while (running && pending == null) {
                    try { lock.wait(250); } catch (InterruptedException e) { return; }
                }
                if (!running) return;
                f = pending; pending = null;
            }
            try {
                cycle(f);
                gapMs *= 0.85f;
                if (gapMs < 4f) gapMs = 0f;
                if (facesSeen == 0) gapMs = Math.max(gapMs, 160f);   // nobody on screen: look again in a few frames, not every one
            } catch (Throwable t) {
                failed = true;
                if (status != null) status.onStatus("Face restoration stopped: " + t.getClass().getSimpleName() + ": " + t.getMessage());
                busy = false;
                return;
            }
            lastDoneNs = System.nanoTime();
            busy = false;
        }
    }

    private void cycle(Frame f) {
        long t0 = System.nanoTime();
        List<float[]> dets = detect(f);
        lastDetMs = (System.nanoTime() - t0) / 1e6f;
        facesSeen = dets.size();

        synchronized (lock) {
            if (f.ts < lastTs - 200_000_000L) tracks.clear();   // the video jumped back
            lastTs = f.ts;
            capW = f.w; capH = f.h;
            updateTracks(dets, f.ts);
        }

        Track pick = null;
        synchronized (lock) {
            for (Track t : tracks) {
                if (t.tSeen != f.ts || t.size < MIN_FACE_PX) continue;   // only faces visible in this frame
                if (pick == null || t.tRefresh < pick.tRefresh || (t.tRefresh == pick.tRefresh && t.size > pick.size)) pick = t;
            }
        }
        if (pick == null) return;

        float[] in = new float[3 * FaceMath.FACE * FaceMath.FACE];
        FaceMath.faceInput(f.rgba, f.w, f.h, pick.pose, in);
        float[] out = new float[in.length];
        restoring = true;
        try { lastRunMs = net.run(in, out); } finally { restoring = false; }
        int next;
        synchronized (lock) { next = (pick.texIdx + 1) & 1; }
        float match = FaceMath.agreement(in, out);
        lastMatch = match;
        FaceMath.faceOutput(out, pick.tex[next]);          // the renderer may still read the other buffer
        synchronized (lock) { pick.texIdx = next; pick.version++; pick.tRefresh = f.ts; pick.match = match; }
    }

    private void updateTracks(List<float[]> dets, long ts) {
        boolean[] used = new boolean[tracks.size() + dets.size() + 1];   // tracks added below are never matched in the same frame
        for (float[] d : dets) {
            float w = d[2] - d[0];
            float[] lm = new float[10];
            System.arraycopy(d, 5, lm, 0, 10);
            float[] c = FaceMath.centre(lm);
            int best = -1; float bd = Float.MAX_VALUE;
            for (int i = 0; i < tracks.size(); i++) {
                if (used[i]) continue;
                float[] tc = FaceMath.centre(tracks.get(i).lm);
                float dist = (float) Math.hypot(tc[0] - c[0], tc[1] - c[1]);
                if (dist < bd) { bd = dist; best = i; }
            }
            float[] pose = FaceMath.fitSimilarity(lm, FaceMath.TEMPLATE);
            if (best >= 0 && bd < Math.max(w, tracks.get(best).size) * 0.8f) {
                Track t = tracks.get(best);
                used[best] = true;
                // motion that a rotation + zoom + shift cannot explain: mouth and eyes moving inside the face
                float[] self = FaceMath.fitSimilarity(t.lm, lm);
                t.motion = FaceMath.residual(self, t.lm, lm) / Math.max(1f, w);
                t.prevPose = t.pose; t.tPrev = t.tPose;
                t.pose = pose; t.tPose = ts; t.tSeen = ts; t.lm = lm; t.size = w;
            } else if (tracks.size() < MAX_FACES * 2) {
                Track t = new Track();
                t.id = nextId++;
                t.pose = pose; t.tPose = ts; t.tSeen = ts; t.lm = lm; t.size = w;
                tracks.add(t);
                used[tracks.size() - 1] = true;
            }
        }
        for (int i = tracks.size() - 1; i >= 0; i--) {
            if (ts - tracks.get(i).tSeen > DROP_AFTER_NS) tracks.remove(i);
        }
        mergeDuplicateTracks();
        // keep the largest few
        while (tracks.size() > MAX_FACES) {
            int small = 0;
            for (int i = 1; i < tracks.size(); i++) if (tracks.get(i).size < tracks.get(small).size) small = i;
            tracks.remove(small);
        }
    }

    /** Two tracks on one face (the detector flickered, or a nested box got through): keep the one that has a restoration. */
    private void mergeDuplicateTracks() {
        for (int i = 0; i < tracks.size(); i++) {
            for (int j = tracks.size() - 1; j > i; j--) {
                Track a = tracks.get(i), b = tracks.get(j);
                float[] ca = FaceMath.centre(a.lm), cb = FaceMath.centre(b.lm);
                float dist = (float) Math.hypot(ca[0] - cb[0], ca[1] - cb[1]);
                if (dist >= 0.6f * Math.max(a.size, b.size)) continue;
                boolean keepA = a.tRefresh > b.tRefresh || (a.tRefresh == b.tRefresh && a.size >= b.size);
                if (keepA) { tracks.remove(j); }
                else { tracks.remove(i); i--; break; }
            }
        }
    }

    private List<float[]> detect(Frame f) {
        float scale = FaceMath.yunetInput(f.rgba, f.w, f.h, detInFloats);
        detIn.rewind();
        FloatBuffer fb = detIn.asFloatBuffer();
        if (detNchw) {
            fb.put(detInFloats);
        } else {
            final int plane = FaceMath.DET * FaceMath.DET;
            for (int i = 0; i < plane; i++) for (int c = 0; c < 3; c++) fb.put(detInFloats[c * plane + i]);
        }
        detIn.rewind();
        Map<Integer, Object> outs = new HashMap<>();
        ByteBuffer[] ob = new ByteBuffer[detOut.length];
        for (int i = 0; i < ob.length; i++) {
            ob[i] = ByteBuffer.allocateDirect(detOut[i].length * 4).order(ByteOrder.nativeOrder());
            outs.put(i, ob[i]);
        }
        float[][] npuOut = null;
        if (detNpu != null) {
            try { npuOut = detNpu.run(detInFloats); } catch (Throwable t) { detNpu = null; }   // fall back to the CPU for good
        }
        if (npuOut == null) det.runForMultipleInputsOutputs(new Object[]{detIn}, outs);

        // group the output tensors by stride and channel count (the two 1-channel ones are cls and obj; the score is symmetric)
        Map<Integer, float[][]> byStride = new HashMap<>();
        for (int i = 0; i < ob.length; i++) {
            if (npuOut != null) System.arraycopy(npuOut[i], 0, detOut[i], 0, detOut[i].length);
            else { ob[i].rewind(); ob[i].asFloatBuffer().get(detOut[i]); }
            float[] data = detChanFirst[i] ? FaceMath.channelsFirstToRowMajor(detOut[i], detOut[i].length / detChannels[i], detChannels[i]) : detOut[i];
            float[][] g = byStride.get(detStride[i]);
            if (g == null) { g = new float[4][]; byStride.put(detStride[i], g); }
            if (detChannels[i] == 4) g[2] = data;
            else if (detChannels[i] == 10) g[3] = data;
            else if (g[0] == null) g[0] = data;
            else g[1] = data;
        }
        List<float[]> raw = new ArrayList<>();
        for (Map.Entry<Integer, float[][]> e : byStride.entrySet()) {
            float[][] g = e.getValue();
            if (g[0] == null || g[1] == null || g[2] == null || g[3] == null) continue;
            FaceMath.decodeStride(g[0], g[1], g[2], g[3], e.getKey(), FaceMath.DET, MIN_SCORE, raw);
        }
        List<float[]> keep = FaceMath.nms(raw, 0.3f);
        if (keep.size() > MAX_DETECTIONS) keep = new ArrayList<>(keep.subList(0, MAX_DETECTIONS));   // best scores first
        for (float[] d : keep) for (int i = 0; i < 4; i++) d[i] /= scale;
        for (float[] d : keep) for (int i = 5; i < 15; i++) d[i] /= scale;
        return keep;
    }

    @Override
    public void close() {
        running = false;
        synchronized (lock) { lock.notifyAll(); }
        if (worker != null) {
            try { worker.join(2000); } catch (InterruptedException ignored) {}
        }
        try { net.close(); } catch (Throwable ignored) {}
        try { if (detNpu != null) detNpu.close(); } catch (Throwable ignored) {}
        try { det.close(); } catch (Throwable ignored) {}
    }
}
