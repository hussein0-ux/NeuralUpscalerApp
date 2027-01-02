package com.neuralupscaler.app;

/**
 * A byte delay line: every byte comes out [size] bytes later, the first [size] bytes out are silence (zeros).
 * Plain Java so it is unit tested; AudioDelay feeds it PCM, with [size] a whole number of audio frames.
 */
final class DelayLine {
    private byte[] ring = new byte[0];
    private int pos;

    /** Changing the size starts the line again (silence), which is a short gap in the sound. */
    void setSize(int bytes) {
        if (bytes != ring.length) {
            ring = new byte[Math.max(0, bytes)];
            pos = 0;
        }
    }

    int size() { return ring.length; }

    void process(byte[] src, int srcOff, byte[] dst, int dstOff, int len) {
        if (ring.length == 0) {
            System.arraycopy(src, srcOff, dst, dstOff, len);
            return;
        }
        for (int i = 0; i < len; i++) {
            dst[dstOff + i] = ring[pos];
            ring[pos] = src[srcOff + i];
            if (++pos == ring.length) pos = 0;
        }
    }

    /** What is still inside, oldest first, and an empty line afterwards. Used at the end of a stream so the tail is not lost. */
    byte[] drain() {
        byte[] out = new byte[ring.length];
        System.arraycopy(ring, pos, out, 0, ring.length - pos);
        System.arraycopy(ring, 0, out, ring.length - pos, pos);
        ring = new byte[0];
        pos = 0;
        return out;
    }
}
