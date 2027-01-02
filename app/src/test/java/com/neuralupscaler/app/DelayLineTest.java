package com.neuralupscaler.app;

import static org.junit.Assert.assertArrayEquals;
import static org.junit.Assert.assertEquals;

import org.junit.Test;

public class DelayLineTest {
    @Test public void zeroSizePassesThrough() {
        DelayLine d = new DelayLine();
        byte[] in = {1, 2, 3, 4}, out = new byte[4];
        d.process(in, 0, out, 0, 4);
        assertArrayEquals(in, out);
    }

    @Test public void delaysByTheSizeWithSilenceFirst() {
        DelayLine d = new DelayLine();
        d.setSize(4);
        byte[] out = new byte[8];
        d.process(new byte[]{1, 2, 3, 4, 5, 6, 7, 8}, 0, out, 0, 8);
        assertArrayEquals(new byte[]{0, 0, 0, 0, 1, 2, 3, 4}, out);
        assertArrayEquals(new byte[]{5, 6, 7, 8}, d.drain());      // the tail is not lost at the end of the stream
        assertEquals(0, d.size());
    }

    @Test public void chunkingDoesNotChangeTheResult() {
        DelayLine a = new DelayLine(), b = new DelayLine();
        a.setSize(6); b.setSize(6);
        byte[] src = new byte[40];
        for (int i = 0; i < src.length; i++) src[i] = (byte) (i + 1);
        byte[] whole = new byte[40], parts = new byte[40];
        a.process(src, 0, whole, 0, 40);
        int[] cuts = {0, 7, 8, 23, 40};
        for (int i = 0; i + 1 < cuts.length; i++) b.process(src, cuts[i], parts, cuts[i], cuts[i + 1] - cuts[i]);
        assertArrayEquals(whole, parts);
        assertEquals(34, whole[39] & 255);                          // the last byte out is the input from 6 bytes earlier (value 34)
        assertEquals(0, whole[5] & 255);                            // the first 6 bytes out are silence
        assertEquals(1, whole[6] & 255);
    }

    @Test public void changingTheSizeRestartsWithSilence() {
        DelayLine d = new DelayLine();
        d.setSize(2);
        byte[] out = new byte[3];
        d.process(new byte[]{9, 9, 9}, 0, out, 0, 3);
        d.setSize(4);
        byte[] out2 = new byte[4];
        d.process(new byte[]{1, 2, 3, 4}, 0, out2, 0, 4);
        assertArrayEquals(new byte[]{0, 0, 0, 0}, out2);
    }
}
