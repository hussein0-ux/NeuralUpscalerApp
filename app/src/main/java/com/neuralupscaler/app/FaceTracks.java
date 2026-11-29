package com.neuralupscaler.app;

import java.util.ArrayList;
import java.util.List;

/**
 * The faces being followed: who is where, when each was last found, and each one's latest restored texture.
 * Pure bookkeeping (no models, no GL), shared by the worker thread (update, pick, publish) and the renderer (snapshot, cut).
 * All times are the video's own timestamps in nanoseconds.
 */
final class FaceTracks {
    static final int MAX_FACES = 3;
    static final float MIN_FACE_PX = 28f;                   // widest side of the detection box, in capture pixels
    static final long DROP_AFTER_NS = 700_000_000L;         // a track unseen this long is forgotten
    static final long MAX_AHEAD_NS = 250_000_000L;          // how far a pose is extrapolated past the newest detection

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

    static final class Track {
        int id;
        float[] pose, prevPose, lm;
        long tPose, tPrev, tSeen, tRefresh = Long.MIN_VALUE;
        float size, motion, match = 1f;
        final byte[][] tex = new byte[2][FaceMath.FACE * FaceMath.FACE * 4];
        int texIdx = -1, version;
        /** The buffer a new restoration is written into (the renderer may still read the other one). */
        int spare() { return (texIdx + 1) & 1; }
    }

    private final Object lock = new Object();
    private final List<Track> tracks = new ArrayList<>();
    private int nextId = 1;
    private long lastTs = Long.MIN_VALUE;
    private int capW, capH;
    private int epoch;          // counts cuts; work started in an earlier epoch belongs to a picture that is gone

    int size() { synchronized (lock) { return tracks.size(); } }

    /** A new shot (hard cut) or a seek: every face followed so far belongs to a picture that is gone. */
    void cut() {
        synchronized (lock) { epoch++; tracks.clear(); lastTs = Long.MIN_VALUE; }
    }

    int epoch() { synchronized (lock) { return epoch; } }

    /** Adds this frame's detections. Returns false (and changes nothing) when the frame is from before the last [cut]. */
    boolean update(List<float[]> dets, long ts, int w, int h, int epoch) {  // (the parameter shadows the field)
        synchronized (lock) {
            if (epoch != this.epoch) return false;
            if (ts < lastTs - 200_000_000L) tracks.clear();   // the video jumped back
            lastTs = ts;
            capW = w; capH = h;
            updateTracks(dets, ts);
            return true;
        }
    }

    /** The face seen in the frame at [ts] whose restoration is oldest (largest on ties), or null. */
    Track pick(long ts) {
        synchronized (lock) {
            Track pick = null;
            for (Track t : tracks) {
                if (t.tSeen != ts || t.size < MIN_FACE_PX) continue;   // only faces visible in this frame
                if (pick == null || t.tRefresh < pick.tRefresh || (t.tRefresh == pick.tRefresh && t.size > pick.size)) pick = t;
            }
            return pick;
        }
    }

    /** Publishes the restoration the worker wrote into [t].tex[t.spare()]. Returns false when it is stale (after a [cut]). */
    boolean publish(Track t, int epoch, long ts, float match) {
        synchronized (lock) {
            if (epoch != this.epoch) return false;
            t.texIdx = t.spare(); t.version++; t.tRefresh = ts; t.match = match;
            return true;
        }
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
}
