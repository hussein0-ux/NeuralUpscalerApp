package com.neuralupscaler.app;

import static org.junit.Assert.assertEquals;
import static org.junit.Assert.assertNull;
import static org.junit.Assert.assertTrue;

import java.nio.charset.StandardCharsets;
import org.junit.Test;

public class UrlSnifferTest {
    private static byte[] ascii(String s) { return s.getBytes(StandardCharsets.ISO_8859_1); }

    private static byte[] at(int off, byte[] data, int total) {
        byte[] b = new byte[total];
        System.arraycopy(data, 0, b, off, data.length);
        return b;
    }

    // ---- by URL -------------------------------------------------------------------------------
    @Test public void urlHls() {
        assertEquals(UrlSniffer.Kind.HLS, UrlSniffer.byUrl("https://a.com/x/master.m3u8"));
        assertEquals(UrlSniffer.Kind.HLS, UrlSniffer.byUrl("https://a.com/x/master.M3U8?token=abc"));
        assertEquals(UrlSniffer.Kind.HLS, UrlSniffer.byUrl("https://a.com/play?format=m3u8&id=3"));
        assertEquals(UrlSniffer.Kind.HLS, UrlSniffer.byUrl("https://a.com/live.m3u"));
    }

    @Test public void urlDash() {
        assertEquals(UrlSniffer.Kind.DASH, UrlSniffer.byUrl("https://a.com/manifest.mpd"));
        assertEquals(UrlSniffer.Kind.DASH, UrlSniffer.byUrl("https://a.com/manifest.mpd?x=1#t=3"));
    }

    @Test public void urlSmoothStreaming() {
        assertEquals(UrlSniffer.Kind.SMOOTH, UrlSniffer.byUrl("https://a.com/v.ism/Manifest"));
        assertEquals(UrlSniffer.Kind.SMOOTH, UrlSniffer.byUrl("https://a.com/v.isml/manifest"));
        assertEquals(UrlSniffer.Kind.SMOOTH, UrlSniffer.byUrl("https://a.com/v.ism"));
    }

    @Test public void urlRtsp() {
        assertEquals(UrlSniffer.Kind.RTSP, UrlSniffer.byUrl("rtsp://cam.local:554/stream1"));
        assertEquals(UrlSniffer.Kind.RTSP, UrlSniffer.byUrl("RTSPS://cam.local/s"));
    }

    @Test public void urlProgressiveExtensions() {
        assertEquals(UrlSniffer.Kind.PROGRESSIVE, UrlSniffer.byUrl("https://a.com/v.mp4"));
        assertEquals(UrlSniffer.Kind.PROGRESSIVE, UrlSniffer.byUrl("https://a.com/v.mkv?dl=1"));
        assertEquals(UrlSniffer.Kind.PROGRESSIVE, UrlSniffer.byUrl("http://a.com/v.webm"));
        assertEquals(UrlSniffer.Kind.PROGRESSIVE, UrlSniffer.byUrl("http://a.com/v.ts"));
        assertEquals(UrlSniffer.Kind.PROGRESSIVE, UrlSniffer.byUrl("http://a.com/v.flv"));
        assertEquals(UrlSniffer.Kind.PROGRESSIVE, UrlSniffer.byUrl("http://a.com/v.mov"));
        assertEquals(UrlSniffer.Kind.PROGRESSIVE, UrlSniffer.byUrl("http://a.com/a.mp3"));
    }

    @Test public void urlUnknown() {
        assertEquals(UrlSniffer.Kind.UNKNOWN, UrlSniffer.byUrl("https://a.com/watch?v=abc"));
        assertEquals(UrlSniffer.Kind.UNKNOWN, UrlSniffer.byUrl("https://a.com/"));
        assertEquals(UrlSniffer.Kind.UNKNOWN, UrlSniffer.byUrl(""));
        assertEquals(UrlSniffer.Kind.UNKNOWN, UrlSniffer.byUrl(null));
    }

    @Test public void urlLocalSchemesAreLeftAlone() {
        assertEquals(UrlSniffer.Kind.UNKNOWN, UrlSniffer.byUrl("content://media/external/video/media/5"));
        assertTrue(UrlSniffer.isNetwork("https://a.com/x"));
        assertTrue(UrlSniffer.isNetwork("HTTP://a.com/x"));
        assertTrue(!UrlSniffer.isNetwork("content://media/1"));
        assertTrue(!UrlSniffer.isNetwork("file:///sdcard/v.mp4"));
        assertTrue(!UrlSniffer.isNetwork("rtsp://x/y"));
    }

    // ---- by content ---------------------------------------------------------------------------
    @Test public void contentHls() {
        assertEquals(UrlSniffer.Kind.HLS, UrlSniffer.byContent(null, ascii("#EXTM3U\n#EXT-X-VERSION:3\n")));
        assertEquals(UrlSniffer.Kind.HLS, UrlSniffer.byContent("text/plain", ascii("\uFEFF#EXTM3U\n").length > 0
                ? new byte[]{(byte) 0xEF, (byte) 0xBB, (byte) 0xBF, '#', 'E', 'X', 'T', 'M', '3', 'U', '\n'} : null));
        assertEquals(UrlSniffer.Kind.HLS, UrlSniffer.byContent("application/vnd.apple.mpegurl", ascii("")));
        assertEquals(UrlSniffer.Kind.HLS, UrlSniffer.byContent("application/x-mpegURL; charset=utf-8", ascii("")));
        assertEquals(UrlSniffer.Kind.HLS, UrlSniffer.byContent("audio/mpegurl", ascii("")));
        assertEquals(UrlSniffer.Kind.HLS, UrlSniffer.byContent("text/plain", ascii("\r\n  #EXTM3U\r\n")));
    }

    @Test public void contentDash() {
        assertEquals(UrlSniffer.Kind.DASH, UrlSniffer.byContent("application/dash+xml", ascii("")));
        assertEquals(UrlSniffer.Kind.DASH, UrlSniffer.byContent("text/xml",
                ascii("<?xml version=\"1.0\"?>\n<MPD xmlns=\"urn:mpeg:dash:schema:mpd:2011\" type=\"static\">")));
        assertEquals(UrlSniffer.Kind.DASH, UrlSniffer.byContent("application/octet-stream",
                ascii("<!-- c -->\n<mpd type=\"dynamic\">")));
    }

    @Test public void contentSmoothStreaming() {
        assertEquals(UrlSniffer.Kind.SMOOTH, UrlSniffer.byContent("text/xml",
                ascii("<?xml version=\"1.0\"?><SmoothStreamingMedia MajorVersion=\"2\">")));
    }

    @Test public void contentMp4Family() {
        byte[] mp4 = at(4, ascii("ftypisom"), 64);
        assertEquals(UrlSniffer.Kind.PROGRESSIVE, UrlSniffer.byContent("application/octet-stream", mp4));
        assertEquals(UrlSniffer.Kind.PROGRESSIVE, UrlSniffer.byContent(null, at(4, ascii("moov"), 64)));
        assertEquals(UrlSniffer.Kind.PROGRESSIVE, UrlSniffer.byContent(null, at(4, ascii("mdat"), 64)));
        assertEquals(UrlSniffer.Kind.PROGRESSIVE, UrlSniffer.byContent(null, at(4, ascii("ftypqt  "), 64)));
    }

    @Test public void contentMatroskaWebm() {
        assertEquals(UrlSniffer.Kind.PROGRESSIVE, UrlSniffer.byContent(null,
                new byte[]{0x1A, 0x45, (byte) 0xDF, (byte) 0xA3, 0, 0}));
    }

    @Test public void contentOggFlvAviMp3Wav() {
        assertEquals(UrlSniffer.Kind.PROGRESSIVE, UrlSniffer.byContent(null, ascii("OggS\0\2")));
        assertEquals(UrlSniffer.Kind.PROGRESSIVE, UrlSniffer.byContent(null, new byte[]{'F', 'L', 'V', 1, 5}));
        assertEquals(UrlSniffer.Kind.PROGRESSIVE, UrlSniffer.byContent(null, at(0, ascii("RIFF"), 16)));
        assertEquals(UrlSniffer.Kind.PROGRESSIVE, UrlSniffer.byContent(null, ascii("ID3\3\0")));
        assertEquals(UrlSniffer.Kind.PROGRESSIVE, UrlSniffer.byContent(null, new byte[]{(byte) 0xFF, (byte) 0xFB, (byte) 0x90, 0}));
    }

    @Test public void contentMpegTs() {
        byte[] ts = new byte[188 * 3];
        ts[0] = 0x47; ts[188] = 0x47; ts[376] = 0x47;
        assertEquals(UrlSniffer.Kind.PROGRESSIVE, UrlSniffer.byContent("video/mp2t", ts));
        byte[] notTs = new byte[188 * 3];
        notTs[0] = 0x47;   // a lone 0x47 is not enough
        assertEquals(UrlSniffer.Kind.UNKNOWN, UrlSniffer.byContent(null, notTs));
    }

    @Test public void contentHtmlIsNotMedia() {
        assertEquals(UrlSniffer.Kind.HTML, UrlSniffer.byContent("text/html; charset=utf-8", ascii("<!doctype html><html>")));
        assertEquals(UrlSniffer.Kind.HTML, UrlSniffer.byContent(null, ascii("  \n<!DOCTYPE HTML>")));
        assertEquals(UrlSniffer.Kind.HTML, UrlSniffer.byContent(null, ascii("<html lang=en>")));
        assertEquals(UrlSniffer.Kind.HTML, UrlSniffer.byContent("application/json", ascii("{\"error\":1}")));
    }

    @Test public void contentTypeOnlyFallback() {
        assertEquals(UrlSniffer.Kind.PROGRESSIVE, UrlSniffer.byContent("video/mp4", ascii("")));
        assertEquals(UrlSniffer.Kind.PROGRESSIVE, UrlSniffer.byContent("video/x-matroska", new byte[0]));
        assertEquals(UrlSniffer.Kind.PROGRESSIVE, UrlSniffer.byContent("audio/mpeg", null));
        assertEquals(UrlSniffer.Kind.UNKNOWN, UrlSniffer.byContent("application/octet-stream", new byte[]{1, 2, 3, 4}));
        assertEquals(UrlSniffer.Kind.UNKNOWN, UrlSniffer.byContent(null, null));
    }

    // ---- combined decision --------------------------------------------------------------------
    @Test public void contentBeatsWrongExtension() {
        // The reported case: a ".mp4" that is really a DASH manifest, or an ".m3u8" that is really an HTML page.
        assertEquals(UrlSniffer.Kind.DASH, UrlSniffer.classify("https://a.com/v.mp4", "text/xml", ascii("<MPD>")));
        assertEquals(UrlSniffer.Kind.HTML, UrlSniffer.classify("https://a.com/v.m3u8", "text/html", ascii("<html>")));
        assertEquals(UrlSniffer.Kind.HLS, UrlSniffer.classify("https://a.com/stream", "text/plain", ascii("#EXTM3U\n")));
    }

    @Test public void urlHintUsedWhenContentIsInconclusive() {
        assertEquals(UrlSniffer.Kind.PROGRESSIVE, UrlSniffer.classify("https://a.com/v.mp4", null, new byte[0]));
        assertEquals(UrlSniffer.Kind.HLS, UrlSniffer.classify("https://a.com/v.m3u8", "application/octet-stream", new byte[]{1, 2}));
    }

    @Test public void unknownEverywhereStaysUnknown() {
        assertEquals(UrlSniffer.Kind.UNKNOWN, UrlSniffer.classify("https://a.com/watch?v=1", null, new byte[]{9, 9, 9}));
    }

    // ---- mime types for the MediaItem ---------------------------------------------------------
    @Test public void mimeForKinds() {
        assertEquals("application/x-mpegURL", UrlSniffer.mimeFor(UrlSniffer.Kind.HLS));
        assertEquals("application/dash+xml", UrlSniffer.mimeFor(UrlSniffer.Kind.DASH));
        assertEquals("application/vnd.ms-sstr+xml", UrlSniffer.mimeFor(UrlSniffer.Kind.SMOOTH));
        assertEquals("application/x-rtsp", UrlSniffer.mimeFor(UrlSniffer.Kind.RTSP));
        assertNull(UrlSniffer.mimeFor(UrlSniffer.Kind.PROGRESSIVE));   // let the extractors sniff the bytes
        assertNull(UrlSniffer.mimeFor(UrlSniffer.Kind.UNKNOWN));
    }

    // ---- messages -----------------------------------------------------------------------------
    @Test public void htmlMessageSaysItIsAWebPage() {
        String m = UrlSniffer.explain(UrlSniffer.Kind.HTML, 200);
        assertTrue(m, m.toLowerCase().contains("web page"));
    }

    @Test public void httpStatusMessages() {
        assertTrue(UrlSniffer.explainStatus(403).contains("403"));
        assertTrue(UrlSniffer.explainStatus(403).toLowerCase().contains("header"));
        assertTrue(UrlSniffer.explainStatus(404).toLowerCase().contains("not found"));
        assertTrue(UrlSniffer.explainStatus(401).toLowerCase().contains("sign"));
        assertNull(UrlSniffer.explainStatus(200));
        assertNull(UrlSniffer.explainStatus(206));
    }

    // ---- header text from the dialog ----------------------------------------------------------
    @Test public void parseHeaders() {
        java.util.Map<String, String> h = UrlSniffer.parseHeaders(
                "Referer: https://site.com/\nUser-Agent:  Foo/1.0 \r\n\nbad line\nCookie: a=b; c=d\n: nokey\n");
        assertEquals(3, h.size());
        assertEquals("https://site.com/", h.get("Referer"));
        assertEquals("Foo/1.0", h.get("User-Agent"));
        assertEquals("a=b; c=d", h.get("Cookie"));
        assertEquals(0, UrlSniffer.parseHeaders(null).size());
        assertEquals(0, UrlSniffer.parseHeaders("  ").size());
    }

    @Test public void normaliseUserText() {
        assertEquals("https://a.com/v.mp4", UrlSniffer.normalise("  https://a.com/v.mp4\n"));
        assertEquals("https://a.com/v.mp4", UrlSniffer.normalise("a.com/v.mp4"));
        assertEquals("https://a.com/v.mp4", UrlSniffer.normalise("//a.com/v.mp4"));
        assertEquals("rtsp://cam/s", UrlSniffer.normalise("rtsp://cam/s"));
        assertEquals("content://x/1", UrlSniffer.normalise("content://x/1"));
        assertEquals("https://a.com/my video.mp4".replace(" ", "%20"), UrlSniffer.normalise("https://a.com/my video.mp4"));
    }

    // ---- links hidden in a web page -----------------------------------------------------------
    @Test public void findsVideoTagAndSourceTag() {
        String html = "<html><body><video src=\"/a/clip.mp4\"><source src='v2.webm' type='video/webm'></video></body></html>";
        java.util.List<String> l = UrlSniffer.findMediaLinks(html, "https://s.com/dir/page.html");
        assertEquals("https://s.com/a/clip.mp4", l.get(0));
        assertTrue(l.contains("https://s.com/dir/v2.webm"));
    }

    @Test public void findsOgVideoFirst() {
        String html = "<meta property=\"og:video:url\" content=\"https://cdn.s.com/o.mp4?x=1&amp;y=2\">"
                + "<a href=\"https://s.com/other.mp4\">x</a>";
        java.util.List<String> l = UrlSniffer.findMediaLinks(html, "https://s.com/p");
        assertEquals("https://cdn.s.com/o.mp4?x=1&y=2", l.get(0));
    }

    @Test public void findsEscapedJsonUrls() {
        String html = "<script>var cfg={\"file\":\"https:\\/\\/cdn.s.com\\/hls\\/master.m3u8?t=9\",\"x\":1}</script>";
        java.util.List<String> l = UrlSniffer.findMediaLinks(html, "https://s.com/p");
        assertEquals("https://cdn.s.com/hls/master.m3u8?t=9", l.get(0));
    }

    @Test public void findsManifestsAndDedupes() {
        String html = "x https://a.com/m.mpd y https://a.com/m.mpd z \"//b.com/s.m3u8\"";
        java.util.List<String> l = UrlSniffer.findMediaLinks(html, "https://s.com/p");
        assertEquals(2, l.size());
        assertTrue(l.contains("https://a.com/m.mpd"));
        assertTrue(l.contains("https://b.com/s.m3u8"));
    }

    @Test public void ignoresImagesAndScripts() {
        String html = "<img src=\"a.jpg\"><script src=\"/x.js\"></script><a href=\"/page2\">n</a>";
        assertTrue(UrlSniffer.findMediaLinks(html, "https://s.com/p").isEmpty());
        assertTrue(UrlSniffer.findMediaLinks(null, "https://s.com/p").isEmpty());
    }
}
