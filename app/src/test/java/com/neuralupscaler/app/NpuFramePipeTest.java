package com.neuralupscaler.app;

import static org.junit.Assert.assertEquals;
import static org.junit.Assert.assertSame;
import static org.junit.Assert.assertTrue;

import java.nio.ByteBuffer;
import org.junit.Test;

/** A result must reach the GL thread as the runner's own buffer (no copy) and stay intact while the next frame runs. */
public class NpuFramePipeTest {
    /** Writes into two direct buffers in turn, as the ONNX runner does with its pinned outputs. */
    static final class TwoBufferRunner implements ModelRunner {
        final ByteBuffer[] out = {ByteBuffer.allocateDirect(4), ByteBuffer.allocateDirect(4)};
        private int next;

        public ByteBuffer runReused(byte[] tile) {
            ByteBuffer b = out[next];
            next ^= 1;
            for (int i = 0; i < 4; i++) b.put(i, tile[i]);
            return b;
        }
        public byte[] run(byte[] tile) { return tile.clone(); }
        public void close() {}
        public float getTWrite() { return 0; }
        public float getTRun() { return 0; }
        public float getTRead() { return 0; }
        public float getTFlip() { return 0; }
    }

    private static ByteBuffer frame(int v) {
        ByteBuffer b = ByteBuffer.allocateDirect(4);
        for (int i = 0; i < 4; i++) b.put(i, (byte) v);
        return b;
    }

    @Test(timeout = 5000) public void resultIsTheRunnersBufferAndSurvivesTheNextRun() {
        TwoBufferRunner r = new TwoBufferRunner();
        try (NpuFramePipe pipe = new NpuFramePipe(r, 4)) {
            assertTrue(pipe.submit(frame(1), 1));
            Object first = pipe.await(1, 2000);
            assertSame("the GL thread gets the runner's buffer, not a copy", r.out[0], first);
            assertTrue(pipe.submit(frame(2), 2));
            Object second = pipe.await(2, 2000);
            assertSame(r.out[1], second);
            assertEquals("frame 1 is still intact while frame 2 is produced", 1, r.out[0].get(0));
        }
    }
}
