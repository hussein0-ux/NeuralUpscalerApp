package com.neuralupscaler.app;

import static org.junit.Assert.assertArrayEquals;
import static org.junit.Assert.assertEquals;
import static org.junit.Assert.assertTrue;
import static org.junit.Assume.assumeTrue;

import java.io.File;
import java.nio.file.Files;
import org.junit.Test;

public class OnnxSizeTest {
    @Test public void modelSizeFollowsTheVideo() {
        assertArrayEquals(new int[]{720, 400}, OnnxSize.modelSize(720, 400));
        assertArrayEquals(new int[]{1280, 720}, OnnxSize.modelSize(1280, 720));
        assertArrayEquals(new int[]{856, 480}, OnnxSize.modelSize(854, 480));     // width must divide by 4
        assertArrayEquals(new int[]{1280, 720}, OnnxSize.modelSize(1920, 1080));  // capped
        int[] small = OnnxSize.modelSize(426, 240);
        assertTrue(small[0] >= 480 && small[1] >= 270);                           // the app's full-frame minimum
        for (int[] v : new int[][]{{640, 360}, {640, 480}, {720, 1280}, {1920, 800}, {360, 640}, {177, 144}}) {
            int[] s = OnnxSize.modelSize(v[0], v[1]);
            assertEquals(0, s[0] % 4);
            assertEquals(0, s[1] % 2);
            assertTrue(s[0] >= 480 && s[1] >= 270);
        }
    }

    private static byte[] template() throws Exception {
        File f = new File("app/src/main/assets/models/ArtCNN_C4F16_luma.onnx");
        assumeTrue(f.isFile());
        return Files.readAllBytes(f.toPath());
    }

    @Test public void readsAndRewritesTheShapes() throws Exception {
        byte[] t = template();
        assertArrayEquals(new long[]{1, 3, 400, 720}, OnnxSize.shape(t, false));
        assertArrayEquals(new long[]{1, 1, 800, 1440}, OnnxSize.shape(t, true));     // brightness only
        byte[] r = OnnxSize.withInputSize(t, 1280, 720, 2);
        assertArrayEquals(new long[]{1, 3, 720, 1280}, OnnxSize.shape(r, false));
        assertArrayEquals(new long[]{1, 1, 1440, 2560}, OnnxSize.shape(r, true));
        assertArrayEquals(t, OnnxSize.withInputSize(t, 720, 400, 2));             // same size: byte for byte the same
    }

    @Test(expected = IllegalArgumentException.class) public void junkIsRefused() {
        OnnxSize.withInputSize("<!doctype html>".getBytes(), 720, 400, 2);
    }
}
