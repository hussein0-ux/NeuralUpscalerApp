package com.neuralupscaler.app;

import static org.junit.Assert.assertEquals;
import static org.junit.Assert.assertNotNull;
import static org.junit.Assert.assertTrue;

import com.sun.net.httpserver.HttpServer;
import java.io.OutputStream;
import java.net.InetSocketAddress;
import java.nio.charset.StandardCharsets;
import java.util.Collections;
import java.util.HashMap;
import java.util.Map;
import java.util.concurrent.atomic.AtomicReference;
import org.junit.After;
import org.junit.Before;
import org.junit.Test;

/** Real HTTP server on localhost: redirects, header forwarding, Range, errors, mislabelled content. */
public class UrlProbeTest {
    private HttpServer server;
    private String base;
    private final AtomicReference<Map<String, String>> seen = new AtomicReference<>();
    private final AtomicReference<String> lastRange = new AtomicReference<>();

    private static byte[] mp4() {
        byte[] b = new byte[4096];
        System.arraycopy("ftypisom".getBytes(StandardCharsets.ISO_8859_1), 0, b, 4, 8);
        return b;
    }

    private void body(com.sun.net.httpserver.HttpExchange ex, int code, String type, byte[] data) throws java.io.IOException {
        if (type != null) ex.getResponseHeaders().add("Content-Type", type);
        ex.sendResponseHeaders(code, data.length == 0 ? -1 : data.length);
        if (data.length > 0) try (OutputStream o = ex.getResponseBody()) { o.write(data); }
        ex.close();
    }

    @Before public void up() throws Exception {
        server = HttpServer.create(new InetSocketAddress("127.0.0.1", 0), 0);
        base = "http://127.0.0.1:" + server.getAddress().getPort();
        server.createContext("/v.mp4", ex -> body(ex, 200, "video/mp4", mp4()));
        server.createContext("/disguised.mp4", ex -> body(ex, 200, "text/xml",
                "<?xml version=\"1.0\"?><MPD type=\"static\"></MPD>".getBytes(StandardCharsets.ISO_8859_1)));
        server.createContext("/hls", ex -> body(ex, 200, "text/plain",
                "#EXTM3U\n#EXT-X-VERSION:3\n#EXTINF:4,\nseg0.ts\n".getBytes(StandardCharsets.ISO_8859_1)));
        server.createContext("/page", ex -> body(ex, 200, "text/html", "<!doctype html><html></html>".getBytes()));
        server.createContext("/r1", ex -> { ex.getResponseHeaders().add("Location", "/r2"); ex.sendResponseHeaders(302, -1); ex.close(); });
        server.createContext("/r2", ex -> { ex.getResponseHeaders().add("Location", base + "/v.mp4"); ex.sendResponseHeaders(301, -1); ex.close(); });
        server.createContext("/loop", ex -> { ex.getResponseHeaders().add("Location", "/loop"); ex.sendResponseHeaders(302, -1); ex.close(); });
        server.createContext("/gate", ex -> {
            Map<String, String> h = new HashMap<>();
            for (String k : new String[]{"Referer", "User-Agent", "Cookie"}) h.put(k, ex.getRequestHeaders().getFirst(k));
            seen.set(h);
            if (!"https://site.example/".equals(h.get("Referer"))) body(ex, 403, "text/html", "no".getBytes());
            else body(ex, 200, "video/mp4", mp4());
        });
        server.createContext("/range", ex -> { lastRange.set(ex.getRequestHeaders().getFirst("Range")); body(ex, 206, "video/mp4", mp4()); });
        server.createContext("/missing", ex -> body(ex, 404, "text/html", "x".getBytes()));
        server.createContext("/norange", ex -> body(ex, 200, null, mp4()));   // ignores Range, sends everything
        server.createContext("/real.mp4", ex -> body(ex, 200, "video/mp4", mp4()));
        server.createContext("/watch", ex -> body(ex, 200, "text/html",
                ("<html><head><title>t</title></head><body><video><source src=\"/real.mp4\"></video></body></html>").getBytes()));
        server.createContext("/watch2", ex -> body(ex, 200, "text/html",
                ("<html><script>var p={\"file\":\"" + base.replace("/", "\\/") + "\\/real.mp4\"}</script></html>").getBytes()));
        server.createContext("/dead", ex -> body(ex, 200, "text/html",
                "<html><video src=\"/missing\"></video></html>".getBytes()));
        server.start();
    }

    @After public void down() { server.stop(0); }

    private UrlProbe.Result probe(String path) { return UrlProbe.probe(base + path, Collections.<String, String>emptyMap(), 3000); }

    @Test public void plainMp4() {
        UrlProbe.Result r = probe("/v.mp4");
        assertEquals(200, r.status);
        assertEquals(UrlSniffer.Kind.PROGRESSIVE, r.kind);
        assertEquals(base + "/v.mp4", r.finalUrl);
    }

    @Test public void dashManifestBehindMp4Name() {
        assertEquals(UrlSniffer.Kind.DASH, probe("/disguised.mp4").kind);
    }

    @Test public void hlsServedAsTextPlainWithNoExtension() {
        assertEquals(UrlSniffer.Kind.HLS, probe("/hls").kind);
    }

    @Test public void htmlPageIsReportedAsHtml() {
        UrlProbe.Result r = probe("/page");
        assertEquals(UrlSniffer.Kind.HTML, r.kind);
        assertNotNull(r.problem);
    }

    @Test public void followsRedirectsToFinalUrl() {
        UrlProbe.Result r = probe("/r1");
        assertEquals(base + "/v.mp4", r.finalUrl);
        assertEquals(UrlSniffer.Kind.PROGRESSIVE, r.kind);
    }

    @Test public void redirectLoopGivesUp() {
        UrlProbe.Result r = probe("/loop");
        assertEquals(UrlSniffer.Kind.UNKNOWN, r.kind);
        assertNotNull(r.problem);
        assertTrue(r.problem, r.problem.toLowerCase().contains("redirect"));
    }

    @Test public void forwardsCustomHeaders() {
        Map<String, String> h = new HashMap<>();
        h.put("Referer", "https://site.example/");
        h.put("User-Agent", "TestAgent/9");
        h.put("Cookie", "a=b");
        UrlProbe.Result r = UrlProbe.probe(base + "/gate", h, 3000);
        assertEquals(200, r.status);
        assertEquals("TestAgent/9", seen.get().get("User-Agent"));
        assertEquals("a=b", seen.get().get("Cookie"));
    }

    @Test public void forbiddenWithoutHeadersExplainsWhy() {
        UrlProbe.Result r = probe("/gate");
        assertEquals(403, r.status);
        assertNotNull(r.problem);
        assertTrue(r.problem.contains("403"));
    }

    @Test public void notFound() {
        UrlProbe.Result r = probe("/missing");
        assertEquals(404, r.status);
        assertTrue(r.problem.toLowerCase().contains("not found"));
    }

    @Test public void asksForOnlyTheFirstBytes() {
        probe("/range");
        assertNotNull(lastRange.get());
        assertTrue(lastRange.get(), lastRange.get().startsWith("bytes=0-"));
    }

    @Test public void serverThatIgnoresRangeIsStillReadSafely() {
        UrlProbe.Result r = probe("/norange");
        assertEquals(UrlSniffer.Kind.PROGRESSIVE, r.kind);
        assertTrue(r.head.length <= UrlProbe.HEAD_BYTES);
    }

    @Test public void unreachableHostFailsCleanly() {
        UrlProbe.Result r = UrlProbe.probe("http://127.0.0.1:1/x.mp4", Collections.<String, String>emptyMap(), 1500);
        assertEquals(0, r.status);
        assertNotNull(r.problem);
        // A dead probe must not block playback: the URL hint still applies.
        assertEquals(UrlSniffer.Kind.PROGRESSIVE, r.kind);
    }

    @Test public void nonHttpSchemesAreNotProbed() {
        UrlProbe.Result r = UrlProbe.probe("rtsp://cam/s", Collections.<String, String>emptyMap(), 1000);
        assertEquals(UrlSniffer.Kind.RTSP, r.kind);
        assertEquals(null, r.problem);
    }

    @Test public void webPageWithVideoTagResolvesToTheVideo() {
        UrlProbe.Result r = probe("/watch");
        assertEquals(UrlSniffer.Kind.PROGRESSIVE, r.kind);
        assertEquals(base + "/real.mp4", r.finalUrl);
        assertEquals(base + "/watch", r.pageUrl);
        assertTrue(!r.blocksPlayback());
    }

    @Test public void webPageWithEscapedJsonLink() {
        UrlProbe.Result r = probe("/watch2");
        assertEquals(base + "/real.mp4", r.finalUrl);
    }

    @Test public void webPageWhoseLinkIsDeadStaysBlocked() {
        UrlProbe.Result r = probe("/dead");
        assertEquals(UrlSniffer.Kind.HTML, r.kind);
        assertTrue(r.blocksPlayback());
    }
}
