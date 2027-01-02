package com.neuralupscaler.app;

import static org.junit.Assert.*;

import java.util.ArrayList;
import java.util.List;
import org.junit.Test;

/**
 * The overlay must never draw a second face. These tests composite a restored face onto a picture the way the shader does
 * (PipelineReplay) and measure how far the low-frequency picture moved. A face that matches the picture may sharpen it; a face
 * that has gone stale (the person moved or the shot changed since it was made) must fade out instead of showing as a ghost.
 */
public class FaceOverlayGhostTest {
    private static final int W = 240, H = 200;

    /** A picture: dark wall, a skin-coloured head (disc) centred at (cx, 100), radius 45, with darker eyes and mouth. */
    private static byte[] picture(float cx) {
        byte[] b = new byte[W * H * 4];
        for (int y = 0; y < H; y++) for (int x = 0; x < W; x++) {
            boolean head = Math.hypot(x - cx, y - 100) < 45;
            boolean eye = Math.hypot(x - (cx - 15), y - 90) < 5 || Math.hypot(x - (cx + 15), y - 90) < 5;
            boolean mouth = Math.abs(x - cx) < 14 && Math.abs(y - 125) < 3;
            int r = head ? 205 : 40, g = head ? 150 : 38, bl = head ? 125 : 45;
            if (eye || mouth) { r = 70; g = 40; bl = 40; }
            int o = (y * W + x) * 4;
            b[o] = (byte) r; b[o + 1] = (byte) g; b[o + 2] = (byte) bl; b[o + 3] = (byte) 255;
        }
        return b;
    }

    /** The restored face texture for a head that was at [cx] in the picture, in face space (the pose below maps frame -> face). */
    private static byte[] texture(float cx) {
        byte[] pic = picture(cx);
        byte[] t = new byte[FaceMath.FACE * FaceMath.FACE * 4];
        for (int v = 0; v < FaceMath.FACE; v++) for (int u = 0; u < FaceMath.FACE; u++) {
            // face px -> frame px: the pose below is scale 2 (frame*2 = face) shifted so the face centre (256,282) sits at frame (120,100) for cx=120
            int x = Math.round((u - 256f) / 2f + 120f), y = Math.round((v - 282f) / 2f + 100f);
            x = Math.max(0, Math.min(W - 1, x)); y = Math.max(0, Math.min(H - 1, y));
            int o = (v * FaceMath.FACE + u) * 4, s = (y * W + x) * 4;
            t[o] = pic[s]; t[o + 1] = pic[s + 1]; t[o + 2] = pic[s + 2]; t[o + 3] = (byte) 255;
        }
        return t;
    }

    private static PipelineReplay.Result draw(byte[] frame, byte[] tex) {
        float[] pose = {2f, 0f, 256f - 240f, 282f - 200f};     // q = 2p + (16, 82): frame (120,100) -> face (256,282)
        List<PipelineReplay.Item> items = new ArrayList<>();
        items.add(new PipelineReplay.Item(pose, tex, 1f, 1f));
        return PipelineReplay.compositeItems(frame, W, H, items, 1f, 1f);
    }

    @Test public void aRestorationOfThisPictureDoesNotMoveIt() {
        PipelineReplay.Result r = draw(picture(120), texture(120));
        assertTrue("p99 " + r.p99, r.p99 < 0.04f);
        assertTrue("it must still be drawn, kept " + r.kept, r.kept > 0.75f);
    }

    @Test public void aFaceThatHasMovedSinceItWasMadeIsNotDrawnAsAGhost() {
        PipelineReplay.Result r = draw(picture(160), texture(120));     // the head moved 40 px; the restoration is of where it was
        assertTrue("a second face is showing: p99 " + r.p99, r.p99 < 0.10f);
    }

    @Test public void aFaceFromAnotherShotIsNotDrawn() {
        byte[] other = picture(120);
        for (int i = 0; i < W * H; i++) { other[i * 4] = (byte) 20; other[i * 4 + 1] = (byte) 90; other[i * 4 + 2] = (byte) 200; }   // a blue room, no head
        PipelineReplay.Result r = draw(other, texture(120));
        assertTrue("the old shot's face is showing: p99 " + r.p99, r.p99 < 0.10f);
    }
}
