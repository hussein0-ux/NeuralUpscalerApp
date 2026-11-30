package com.neuralupscaler.app;

import java.awt.image.BufferedImage;
import java.io.File;
import java.util.ArrayList;
import java.util.Collections;
import java.util.List;
import javax.imageio.ImageIO;

/**
 * Replays a real clip through the app's real face tracking (FaceTracks, FaceMath) with the worker's timing, and scores every
 * displayed frame for ghosting against the true picture. Needs frames, YuNet detections and GFPGAN outputs from tools/replay.
 * prep: writes each face's input crop. sim: runs the timeline.
 */
public final class MotionReplay {
    static final double DT = 1001.0 / 24.0;     // ms per frame

    static float[] toApp(float[] d) {            // OpenCV YuNet line -> the app's detection layout
        float[] a = new float[15];
        a[0] = d[0]; a[1] = d[1]; a[2] = d[0] + d[2]; a[3] = d[1] + d[3]; a[4] = d[14];
        System.arraycopy(d, 4, a, 5, 10);
        return a;
    }

    static File f(File dir, String name) { return new File(dir, name); }

    public static void main(String[] args) throws Exception {
        File dir = new File(args[1]);
        int n = 0;
        while (f(dir, String.format("f_%04d.png", n)).exists()) n++;
        if (args[0].equals("prep")) {
            for (int i = 0; i < n; i++) {
                List<float[]> dets = PipelineReplay.dets(f(dir, String.format("dets_%04d.txt", i)));
                if (dets.isEmpty()) continue;
                BufferedImage im = ImageIO.read(f(dir, String.format("f_%04d.png", i)));
                byte[] fr = PipelineReplay.rgba(im);
                for (int k = 0; k < dets.size(); k++) {
                    float[] in = new float[3 * FaceMath.FACE * FaceMath.FACE];
                    FaceMath.faceInput(fr, im.getWidth(), im.getHeight(), PipelineReplay.pose(dets.get(k)), in);
                    PipelineReplay.writeF(f(dir, String.format("in_%04d_%d.f32", i, k)), in);
                }
            }
            System.out.println("prep done, frames " + n);
            return;
        }
        // sim: gapMs trueLagMs pictureLagMs detMs restoreMs amt rep [outPng]
        final float gap = Float.parseFloat(args[2]), trueLag = Float.parseFloat(args[3]), picLag = Float.parseFloat(args[4]);
        final float detMs = Float.parseFloat(args[5]), resMs = Float.parseFloat(args[6]);
        final float amt = Float.parseFloat(args[7]), rep = Float.parseFloat(args[8]);
        final boolean oracleCut = args.length > 9 && args[9].equals("cut");   // the app learns of each hard cut the moment the frame arrives
        final String outPng = args.length > 10 ? args[10] : null;

        BufferedImage im0 = ImageIO.read(f(dir, "f_0000.png"));
        final int w = im0.getWidth(), h = im0.getHeight();
        List<List<float[]>> dets = new ArrayList<>();
        for (int i = 0; i < n; i++) dets.add(PipelineReplay.dets(f(dir, String.format("dets_%04d.txt", i))));
        byte[][] frames = new byte[n][];
        for (int i = 0; i < n; i++) frames[i] = PipelineReplay.rgba(ImageIO.read(f(dir, String.format("f_%04d.png", i))));

        boolean[] isCut = new boolean[n];
        for (int i = 1; i < n; i++) isCut[i] = thumbDiff(frames[i - 1], frames[i], w, h) > 12f;
        FaceTracks ft = new FaceTracks();
        double nextStart = 0;
        // worker state: 0 idle, 1 detecting (done at tDet), 2 restoring (done at tPub)
        int state = 0, capFrame = -1; double tDet = 0, tPub = 0;
        FaceTracks.Track picked = null; int pickedDet = -1; byte[] pickedTexSrc = null;
        float[] pickedIn = null, pickedOut = null; int pickedEpoch = 0;

        List<Float> p99s = new ArrayList<>(); float worst = 0; int worstJ = -1; PipelineReplay.Result worstRes = null;
        int bad = 0, cutFrames = 0, cutBad = 0; double keptSum = 0;
        for (int j = 0; j < n; j++) {
            final double W = j * DT;
            if (oracleCut && isCut[j]) ft.cut();
            // advance the worker up to W
            boolean moved = true;
            while (moved) {
                moved = false;
                if (state == 0 && W >= nextStart) {
                    capFrame = (int) Math.min(n - 1, Math.ceil(nextStart / DT));
                    if (capFrame * DT <= W) { state = 1; tDet = capFrame * DT + detMs; pickedEpoch = ft.epoch(); moved = true; }
                } else if (state == 1 && W >= tDet) {
                    List<float[]> dl = dets.get(capFrame), app = new ArrayList<>();
                    for (float[] d : dl) app.add(toApp(d));
                    ft.update(app, (long) (capFrame * DT * 1e6), w, h, pickedEpoch);
                    picked = ft.pick((long) (capFrame * DT * 1e6));
                    if (picked == null) { state = 0; nextStart = tDet + 160; }
                    else {
                        pickedDet = nearest(picked, dl);
                        pickedIn = PipelineReplay.readF(f(dir, String.format("in_%04d_%d.f32", capFrame, pickedDet)));
                        pickedOut = PipelineReplay.readF(f(dir, String.format("out_%04d_%d.f32", capFrame, pickedDet)));
                        state = 2; tPub = tDet + resMs;
                    }
                    moved = true;
                } else if (state == 2 && W >= tPub) {
                    byte[] dst = picked.tex[picked.spare()];
                    FaceMath.faceOutput(pickedOut, dst);
                    FaceMath.trustAlpha(pickedIn, pickedOut, dst);
                    float match = FaceMath.agreement(pickedIn, pickedOut);
                    ft.publish(picked, pickedEpoch, (long) (capFrame * DT * 1e6), match);
                    state = 0; nextStart = tPub + gap; moved = true;
                }
            }
            if (W < 1000) continue;
            final long shown = (long) ((W - picLag) * 1e6);
            List<FaceTracks.Face> faces = ft.snapshot(shown);
            int truth = (int) Math.max(0, Math.min(n - 1, Math.round((W - trueLag) / DT)));
            List<PipelineReplay.Item> items = new ArrayList<>();
            for (FaceTracks.Face fc : faces) {
                float wgt = FaceMath.faceWeight((shown - fc.tRefresh) / 1e6f, fc.motion, fc.unseenMs, fc.match);
                items.add(new PipelineReplay.Item(fc.pose, fc.rgba, wgt, fc.match));
            }
            PipelineReplay.Result r = PipelineReplay.compositeItems(frames[truth], w, h, items, amt, rep, System.getProperty("nogate") != null ? null : frames[Math.min(n - 1, j)]);
            if (r.touched == 0) continue;
            boolean nearCut = false;                       // within 0.5 s after a hard cut
            for (int q = Math.max(0, j - 12); q <= j; q++) if (isCut[q]) nearCut = true;
            if (nearCut) { cutFrames++; cutBad += r.p99 > 0.06f ? 1 : 0; }
            p99s.add(r.p99); keptSum += r.kept;
            if (System.getenv("DIAG") != null) {
                // pose error: where the overlay puts the nose versus where the detector finds it in the picture actually shown
                List<float[]> td = dets.get(truth);
                for (FaceTracks.Face fc : faces) {
                    float[] np = FaceMath.faceToFrame(fc.pose, FaceMath.TEMPLATE[4], FaceMath.TEMPLATE[5]);
                    float best = Float.MAX_VALUE;
                    for (float[] d : td) best = Math.min(best, (float) Math.hypot(np[0] - d[8], np[1] - d[9]));
                    float size = (float) (1.0 / Math.hypot(fc.pose[0], fc.pose[1])) * 256f;   // frame px per half face
                    System.out.printf("DIAG j=%d p99=%.3f poseErrPx=%.1f errOverFace=%.3f ageMs=%.0f unseenMs=%.0f motion=%.3f match=%.3f%n",
                            j, r.p99, best, best / size, (shown - fc.tRefresh) / 1e6f, fc.unseenMs, fc.motion, fc.match);
                }
            }
            if (r.p99 > 0.06f) bad++;
            if (r.p99 > worst) { worst = r.p99; worstJ = j; worstRes = r; }
        }
        Collections.sort(p99s);
        float mean = 0; for (float v : p99s) mean += v; mean /= Math.max(1, p99s.size());
        System.out.printf("SIM gap=%.0f lag(true %.0f, assumed %.0f) det=%.0f rest=%.0f  frames=%d  p99: mean=%.3f p95=%.3f worst=%.3f  frames>0.06: %d (%.0f%%)  kept=%.2f%n",
                gap, trueLag, picLag, detMs, resMs, p99s.size(), mean, p99s.isEmpty() ? 0 : p99s.get((int) (p99s.size() * 0.95)), worst, bad, 100.0 * bad / Math.max(1, p99s.size()), keptSum / Math.max(1, p99s.size()));
        System.out.printf("   of which within 0.5 s after a cut: %d frames, %d bad%n", cutFrames, cutBad);
        if (outPng != null && worstRes != null) {
            int truth = (int) Math.max(0, Math.min(n - 1, Math.round((worstJ * DT - trueLag) / DT)));
            float[] strip = new float[w * 3 * h * 3];
            for (int y = 0; y < h; y++) for (int x = 0; x < w; x++) {
                int i = y * w + x;
                for (int c = 0; c < 3; c++) {
                    strip[(y * 3 * w + x) * 3 + c] = (frames[truth][i * 4 + c] & 255) / 255f;
                    strip[(y * 3 * w + w + x) * 3 + c] = worstRes.comp[i * 3 + c];
                    strip[(y * 3 * w + 2 * w + x) * 3 + c] = Math.min(1f, worstRes.lowDev[i] * 8f);
                }
            }
            PipelineReplay.savePng(new File(outPng), strip, 3 * w, h);
            System.out.println("worst frame " + worstJ + " saved " + outPng);
        }
    }

    /** Mean absolute difference of 64x36 thumbnails, 0..255. */
    static float thumbDiff(byte[] a, byte[] b, int w, int h) {
        double s = 0; int n = 0;
        for (int ty = 0; ty < 36; ty++) for (int tx = 0; tx < 64; tx++) {
            int x = tx * w / 64, y = ty * h / 36, o = (y * w + x) * 4;
            for (int c = 0; c < 3; c++) { s += Math.abs((a[o + c] & 255) - (b[o + c] & 255)); n++; }
        }
        return (float) (s / n);
    }

    static int nearest(FaceTracks.Track t, List<float[]> dl) {
        float[] c = FaceMath.centre(t.lm);
        int best = 0; float bd = Float.MAX_VALUE;
        for (int k = 0; k < dl.size(); k++) {
            float[] lm = new float[10]; System.arraycopy(dl.get(k), 4, lm, 0, 10);
            float[] d = FaceMath.centre(lm);
            float dist = (float) Math.hypot(c[0] - d[0], c[1] - d[1]);
            if (dist < bd) { bd = dist; best = k; }
        }
        return best;
    }
}
