package com.neuralupscaler.app;

import java.nio.ByteBuffer;

/**
 * Runs full-frame NPU inference on its own thread. The GL thread submits one packed RGB frame
 * (uint8, model input size), then waits up to a deadline for the result so the frame is shown in sync.
 * If the NPU is late the GL thread moves on (GSR for that frame) and the result is discarded.
 */
final class NpuFramePipe implements AutoCloseable {
    private final ModelRunner runner;
    private final byte[] inArr;
    private final Object lock = new Object();
    private boolean busy, hasInput, closed;
    private long inSeq, doneSeq;
    private ByteBuffer result;
    private volatile float npuMs;
    private volatile Throwable error;
    private final Thread thread;

    NpuFramePipe(ModelRunner runner, int inputBytes) {
        this.runner = runner;
        this.inArr = new byte[inputBytes];
        thread = new Thread(this::loop, "npu-infer");
        thread.start();
    }

    float npuMs() { return npuMs; }
    Throwable error() { return error; }

    /** GL thread. Copies the packed frame in and wakes the worker. Returns false if the worker is still busy. */
    boolean submit(ByteBuffer packed, long seq) {
        synchronized (lock) {
            if (busy || closed) return false;
            packed.rewind();
            packed.get(inArr, 0, inArr.length);
            inSeq = seq;
            busy = true;
            hasInput = true;
            lock.notifyAll();
            return true;
        }
    }

    /** GL thread. Waits for the result of {@code seq}; returns null on timeout or failure. */
    ByteBuffer await(long seq, long timeoutMs) {
        long end = System.nanoTime() + timeoutMs * 1_000_000L;
        synchronized (lock) {
            while (doneSeq != seq && !closed && error == null) {
                long left = end - System.nanoTime();
                if (left <= 0) return null;
                try { lock.wait(left / 1_000_000L, (int) (left % 1_000_000L)); }
                catch (InterruptedException e) { Thread.currentThread().interrupt(); return null; }
            }
            return doneSeq == seq ? result : null;
        }
    }

    private void loop() {
        while (true) {
            long seq;
            synchronized (lock) {
                while (!hasInput && !closed) {
                    try { lock.wait(); } catch (InterruptedException e) { return; }
                }
                if (closed) return;
                hasInput = false;
                seq = inSeq;
            }
            try {
                long t0 = System.nanoTime();
                ByteBuffer out = runner.runReused(inArr);
                npuMs = (System.nanoTime() - t0) / 1e6f;
                synchronized (lock) { result = out; doneSeq = seq; busy = false; lock.notifyAll(); }
            } catch (Throwable t) {
                synchronized (lock) { error = t; busy = false; lock.notifyAll(); }
                return;
            }
        }
    }

    @Override public void close() {
        synchronized (lock) { closed = true; lock.notifyAll(); }
        try { thread.join(1000); } catch (InterruptedException ignored) { }
    }
}
