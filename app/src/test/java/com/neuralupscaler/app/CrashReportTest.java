package com.neuralupscaler.app;

import static org.junit.Assert.*;

import java.io.File;
import org.junit.Test;

public class CrashReportTest {
    @Test public void javaCrashShowsReasonAndTrace() {
        String m = CrashReport.message(4, 100, "crash", "java.lang.IllegalStateException: boom\n\tat A.b(A.java:1)");
        assertTrue(m.contains("Java crash"));
        assertTrue(m.contains("IllegalStateException: boom"));
        assertTrue(m.contains("A.java:1"));
    }

    @Test public void nativeCrashWithoutTraceStillShows() {
        String m = CrashReport.message(5, 125, "Segmentation fault", null);
        assertTrue(m.contains("Native crash"));
        assertTrue(m.contains("Segmentation fault"));
    }

    @Test public void normalExitsShowNothing() {
        assertNull(CrashReport.message(10, 100, "user request", null));   // swiped away or updated
        assertNull(CrashReport.message(1, 100, null, null));
        assertNull(CrashReport.message(0, 400, null, null));
    }

    @Test public void memoryKillOnlyCountsWhileInUse() {
        assertTrue(CrashReport.message(3, 125, null, null).contains("low memory"));   // overlay service running
        assertNull(CrashReport.message(3, 400, null, null));                          // cached in the background
    }

    @Test public void savedTraceShowsEvenWithoutAnExitRecord() {
        assertTrue(CrashReport.message(0, 0, null, "java.lang.Error: x").contains("java.lang.Error: x"));
    }

    @Test public void savedTraceRoundTripsOnceAndKeepsTheCause() throws Exception {
        File f = File.createTempFile("crash", ".txt");
        CrashReport.save(f, "GLThread 7", new RuntimeException("outer", new IllegalArgumentException("inner cause")));
        String s = CrashReport.take(f);
        assertTrue(s.contains("GLThread 7"));
        assertTrue(s.contains("outer"));
        assertTrue(s.contains("inner cause"));
        assertNull(CrashReport.take(f));
    }
}
