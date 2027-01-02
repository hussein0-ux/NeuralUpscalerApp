package com.neuralupscaler.app;

import android.util.Log;

import org.opencv.android.OpenCVLoader;
import org.opencv.core.Core;
import org.opencv.core.CvType;
import org.opencv.core.Mat;
import org.opencv.core.MatOfInt;
import org.opencv.video.DISOpticalFlow;

import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.FloatBuffer;
import java.util.ArrayList;
import java.util.List;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;
import java.util.concurrent.Future;
import java.util.concurrent.atomic.AtomicReference;

/**
 * Background optical flow for frame interpolation. Takes two small gray frames (w x h), computes DIS flow in both
 * directions (the two directions run in parallel) and returns them packed as RGBA floats:
 * rg = flow A->B, ba = flow B->A, in flow-grid pixels. Also detects shot changes. Never touches GL.
 */
final class FlowEngine {
    private static final String TAG = "FlowEngine";

    static final class Result {
        final long seq;
        final boolean cut;
        final FloatBuffer rgba; // w*h*4 floats, null when cut
        final float ms;
        Result(long seq, boolean cut, FloatBuffer rgba, float ms) { this.seq = seq; this.cut = cut; this.rgba = rgba; this.ms = ms; }
    }

    private static final class Job {
        final byte[] a, b; final long seq;
        Job(byte[] a, byte[] b, long seq) { this.a = a; this.b = b; this.seq = seq; }
    }

    final int w, h;
    private final DISOpticalFlow disF, disB;
    private final Mat matA, matB, flowF, flowB;
    private final Mat both = new Mat();
    private final MatOfInt fromTo = new MatOfInt(0, 0, 1, 1, 2, 2, 3, 3);
    private final float[] packed;
    volatile float msDis, msPack;
    private final FloatBuffer[] out = new FloatBuffer[3];
    private int outIdx;
    private final ExecutorService pool = Executors.newFixedThreadPool(2);
    private final Thread worker;
    private final AtomicReference<Job> mailbox = new AtomicReference<>();
    private final AtomicReference<Result> latest = new AtomicReference<>();
    private final Object lock = new Object();
    private volatile boolean closed;
    private volatile float emaMs;

    /** Returns null (and logs why) if OpenCV can't be loaded. */
    static FlowEngine create(int w, int h, boolean fast) {
        try {
            if (!OpenCVLoader.initLocal()) { Log.e(TAG, "OpenCV init failed"); return null; }
            return new FlowEngine(w, h, fast);
        } catch (Throwable t) {
            Log.e(TAG, "FlowEngine unavailable", t);
            return null;
        }
    }

    private FlowEngine(int w, int h, boolean fast) {
        this.w = w; this.h = h;
        Core.setNumThreads(2);
        int preset = fast ? DISOpticalFlow.PRESET_FAST : DISOpticalFlow.PRESET_ULTRAFAST;
        disF = DISOpticalFlow.create(preset);
        disB = DISOpticalFlow.create(preset);
        matA = new Mat(h, w, CvType.CV_8UC1);
        matB = new Mat(h, w, CvType.CV_8UC1);
        flowF = new Mat();
        flowB = new Mat();
        packed = new float[w * h * 4];
        for (int i = 0; i < out.length; i++)
            out[i] = ByteBuffer.allocateDirect(w * h * 16).order(ByteOrder.nativeOrder()).asFloatBuffer();
        worker = new Thread(this::loop, "flow-worker");
        worker.setPriority(Thread.NORM_PRIORITY + 1);
        worker.start();
    }

    float avgMs() { return emaMs; }

    /** Queue a pair (the older queued pair, if still waiting, is dropped). a and b must not be modified afterwards. */
    void submit(byte[] a, byte[] b, long seq) {
        mailbox.set(new Job(a, b, seq));
        synchronized (lock) { lock.notifyAll(); }
    }

    /** The result for exactly this pair, or null if it isn't finished (yet). */
    Result resultFor(long seq) {
        Result r = latest.get();
        return r != null && r.seq == seq ? r : null;
    }

    void close() {
        closed = true;
        synchronized (lock) { lock.notifyAll(); }
        pool.shutdownNow();
    }

    private void loop() {
        while (!closed) {
            Job j = mailbox.getAndSet(null);
            if (j == null) {
                synchronized (lock) {
                    try { if (mailbox.get() == null && !closed) lock.wait(100); } catch (InterruptedException e) { return; }
                }
                continue;
            }
            try {
                long t0 = System.nanoTime();
                Result r = compute(j);
                float ms = (System.nanoTime() - t0) / 1e6f;
                emaMs = emaMs == 0 ? ms : emaMs * 0.9f + ms * 0.1f;
                latest.set(new Result(r.seq, r.cut, r.rgba, ms));
            } catch (Throwable t) {
                Log.e(TAG, "flow failed", t);
                latest.set(new Result(j.seq, true, null, 0f)); // behave like a cut: no interpolation for this pair
            }
        }
    }

    private Result compute(Job j) throws Exception {
        // shot change: mean absolute difference over a sparse sample
        long sum = 0; int n = 0;
        for (int i = 0; i < j.a.length; i += 7) { sum += Math.abs((j.a[i] & 0xff) - (j.b[i] & 0xff)); n++; }
        if (n > 0 && sum / (float) n > 30f) return new Result(j.seq, true, null, 0f);

        long t0 = System.nanoTime();
        matA.put(0, 0, j.a);
        matB.put(0, 0, j.b);
        Future<?> fb = pool.submit(() -> disB.calc(matB, matA, flowB));
        disF.calc(matA, matB, flowF);
        fb.get();
        long t1 = System.nanoTime();
        // interleave both 2-channel flows into one 4-channel float image natively, then one bulk copy
        List<Mat> src = new ArrayList<>(); src.add(flowF); src.add(flowB);
        List<Mat> dst = new ArrayList<>(); both.create(h, w, org.opencv.core.CvType.CV_32FC4); dst.add(both);
        Core.mixChannels(src, dst, fromTo);
        both.get(0, 0, packed);
        FloatBuffer o = out[outIdx]; outIdx = (outIdx + 1) % out.length;
        o.clear();
        o.put(packed);
        o.flip();
        long t2 = System.nanoTime();
        msDis = msDis == 0 ? (t1 - t0) / 1e6f : msDis * 0.9f + (t1 - t0) / 1e5f;
        msPack = msPack == 0 ? (t2 - t1) / 1e6f : msPack * 0.9f + (t2 - t1) / 1e5f;
        return new Result(j.seq, false, o, 0f);
    }
}
