package com.neuralupscaler.app;

import static org.junit.Assert.assertEquals;
import static org.junit.Assume.assumeTrue;

import java.io.File;
import java.io.FileInputStream;
import java.util.Arrays;
import org.junit.Test;

/**
 * Sniffs real files made by ffmpeg. Needs URL_FIXTURES=<dir> (flat files plus hls/index.m3u8 and dash/manifest.mpd);
 * skipped when it is not set. Names ignore their extension on purpose: every file is also sniffed as "video".
 */
public class UrlRealFilesTest {
    private static byte[] head(File f) throws Exception {
        byte[] b = new byte[UrlProbe.HEAD_BYTES];
        try (FileInputStream in = new FileInputStream(f)) {
            int n = 0, k;
            while (n < b.length && (k = in.read(b, n, b.length - n)) > 0) n += k;
            return Arrays.copyOf(b, n);
        }
    }

    private static File dir() {
        String d = System.getenv("URL_FIXTURES");
        assumeTrue("URL_FIXTURES not set", d != null);
        return new File(d);
    }

    @Test public void everyRealContainerIsRecognisedWithoutItsExtension() throws Exception {
        File[] files = dir().listFiles(File::isFile);
        assumeTrue(files != null && files.length > 0);
        for (File f : files) {
            UrlSniffer.Kind k = UrlSniffer.classify("https://x.example/stream?id=1", null, head(f));
            assertEquals(f.getName(), UrlSniffer.Kind.PROGRESSIVE, k);
            k = UrlSniffer.classify("https://x.example/fake.m3u8", "application/octet-stream", head(f));
            assertEquals(f.getName() + " behind a wrong .m3u8 name", UrlSniffer.Kind.PROGRESSIVE, k);
        }
    }

    @Test public void realHlsPlaylist() throws Exception {
        File f = new File(dir(), "hls/index.m3u8");
        assertEquals(UrlSniffer.Kind.HLS, UrlSniffer.classify("https://x.example/p", "text/plain", head(f)));
    }

    @Test public void realHlsSegmentIsMedia() throws Exception {
        File[] segs = new File(dir(), "hls").listFiles((d, n) -> n.endsWith(".ts"));
        assumeTrue(segs != null && segs.length > 0);
        assertEquals(UrlSniffer.Kind.PROGRESSIVE, UrlSniffer.byContent(null, head(segs[0])));
    }

    @Test public void realDashManifest() throws Exception {
        File f = new File(dir(), "dash/manifest.mpd");
        assertEquals(UrlSniffer.Kind.DASH, UrlSniffer.classify("https://x.example/p.mp4", "text/xml", head(f)));
    }

    @Test public void realDashInitSegmentIsMedia() throws Exception {
        File[] segs = new File(dir(), "dash").listFiles((d, n) -> n.startsWith("init"));
        assumeTrue(segs != null && segs.length > 0);
        assertEquals(UrlSniffer.Kind.PROGRESSIVE, UrlSniffer.byContent(null, head(segs[0])));
    }
}
