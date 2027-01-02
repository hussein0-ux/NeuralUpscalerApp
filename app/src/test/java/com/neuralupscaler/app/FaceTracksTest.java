package com.neuralupscaler.app;

import static org.junit.Assert.*;

import java.util.ArrayList;
import java.util.List;
import org.junit.Test;

public class FaceTracksTest {
    private static final long MS = 1_000_000L;

    /** A detection of a face of width [w] centred at (cx, cy), with a realistic landmark layout. */
    private static List<float[]> face(float cx, float cy, float w) {
        float[] d = new float[15];
        d[0] = cx - w / 2; d[1] = cy - w / 2; d[2] = cx + w / 2; d[3] = cy + w / 2; d[4] = 0.9f;
        float[][] lm = {{-0.3f, -0.2f}, {0.3f, -0.2f}, {0f, 0.05f}, {-0.2f, 0.3f}, {0.2f, 0.3f}};
        for (int i = 0; i < 5; i++) { d[5 + 2 * i] = cx + lm[i][0] * w; d[6 + 2 * i] = cy + lm[i][1] * w; }
        List<float[]> l = new ArrayList<>();
        l.add(d);
        return l;
    }

    /** One detect + restore cycle, as the worker does it. */
    private static FaceTracks.Track cycle(FaceTracks ft, List<float[]> dets, long ts) {
        int e = ft.epoch();
        assertTrue(ft.update(dets, ts, 1280, 720, e));
        FaceTracks.Track t = ft.pick(ts);
        assertNotNull(t);
        assertTrue(ft.publish(t, e, ts, 1f));
        return t;
    }

    @Test public void aFollowedFaceIsDrawnAfterItsRestoration() {
        FaceTracks ft = new FaceTracks();
        cycle(ft, face(300, 200, 100), 0);
        assertEquals(1, ft.snapshot(40 * MS).size());
    }

    @Test public void aHardCutRemovesTheFacesOfThePreviousShot() {
        FaceTracks ft = new FaceTracks();
        cycle(ft, face(300, 200, 100), 0);
        ft.cut();
        assertEquals("the old shot's face must not be drawn over the new shot", 0, ft.snapshot(60 * MS).size());
    }

    @Test public void aFrameCapturedBeforeTheCutIsIgnored() {
        FaceTracks ft = new FaceTracks();
        int before = ft.epoch();
        ft.cut();
        assertFalse(ft.update(face(300, 200, 100), 10 * MS, 1280, 720, before));
        assertEquals(0, ft.size());
    }

    @Test public void aRestorationThatFinishesAfterTheCutIsDropped() {
        FaceTracks ft = new FaceTracks();
        int e = ft.epoch();
        assertTrue(ft.update(face(300, 200, 100), 0, 1280, 720, e));
        FaceTracks.Track t = ft.pick(0);
        ft.cut();
        assertFalse(ft.publish(t, e, 0, 1f));
        assertEquals(0, ft.snapshot(80 * MS).size());
    }

    @Test public void facesInTheNewShotAreFollowed() {
        FaceTracks ft = new FaceTracks();
        cycle(ft, face(300, 200, 100), 0);
        ft.cut();
        cycle(ft, face(900, 400, 120), 100 * MS);
        List<FaceTracks.Face> s = ft.snapshot(120 * MS);
        assertEquals(1, s.size());
        assertEquals(20f, s.get(0).unseenMs, 0.01f);
    }

    @Test public void twoTracksOnOneFaceAreMerged() {
        FaceTracks ft = new FaceTracks();
        List<float[]> two = face(300, 200, 100);
        two.addAll(face(310, 205, 60));        // a second, smaller detection of the same face that NMS did not remove
        ft.update(two, 0, 1280, 720, ft.epoch());
        assertEquals(1, ft.size());
    }

    @Test public void aFaceThatIsNoLongerDetectedReportsHowLongAgoItWasSeen() {
        FaceTracks ft = new FaceTracks();
        cycle(ft, face(300, 200, 100), 0);
        assertEquals(300f, ft.snapshot(300 * MS).get(0).unseenMs, 0.01f);
        assertEquals(0, ft.snapshot(800 * MS).size());
    }
}
