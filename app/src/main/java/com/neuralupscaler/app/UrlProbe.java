package com.neuralupscaler.app;

import java.io.IOException;
import java.io.InputStream;
import java.net.HttpURLConnection;
import java.net.URL;
import java.util.Arrays;
import java.util.Map;

/** Fetches the first bytes of a URL (following redirects, including http to https) and classifies them. Blocking: call off the UI thread. */
public final class UrlProbe {
    private UrlProbe() {}

    public static final int HEAD_BYTES = 4096;
    public static final int MAX_REDIRECTS = 10;
    public static final String DEFAULT_UA = "Mozilla/5.0 (Linux; Android 14; SM-S928B) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0 Mobile Safari/537.36";

    public static final class Result {
        public int status;            // 0 when no HTTP answer was received
        public UrlSniffer.Kind kind = UrlSniffer.Kind.UNKNOWN;
        public String finalUrl;
        public String contentType;
        public byte[] head = new byte[0];
        public String problem;        // human-readable, or null

        /** True when starting playback would certainly fail, so the problem should be shown instead. */
        public boolean blocksPlayback() {
            if (kind == UrlSniffer.Kind.HTML) return true;
            return status == 401 || status == 403 || status == 404 || status == 410;
        }
    }

    public static Result probe(String url, Map<String, String> headers, int timeoutMs) {
        Result r = new Result();
        r.finalUrl = url;
        if (!UrlSniffer.isNetwork(url)) {
            r.kind = UrlSniffer.byUrl(url);
            return r;
        }
        String cur = url;
        try {
            for (int hop = 0; hop <= MAX_REDIRECTS; hop++) {
                HttpURLConnection c = (HttpURLConnection) new URL(cur).openConnection();
                try {
                    c.setInstanceFollowRedirects(false);   // done by hand so http -> https works too
                    c.setConnectTimeout(timeoutMs);
                    c.setReadTimeout(timeoutMs);
                    c.setRequestProperty("User-Agent", DEFAULT_UA);
                    c.setRequestProperty("Range", "bytes=0-" + (HEAD_BYTES - 1));
                    c.setRequestProperty("Accept", "*/*");
                    if (headers != null) for (Map.Entry<String, String> e : headers.entrySet()) c.setRequestProperty(e.getKey(), e.getValue());
                    int code = c.getResponseCode();
                    r.status = code;
                    r.finalUrl = cur;
                    if (code == 301 || code == 302 || code == 303 || code == 307 || code == 308) {
                        String loc = c.getHeaderField("Location");
                        if (loc == null || loc.isEmpty()) { r.problem = "The server sent a redirect with no destination."; return r; }
                        cur = new URL(new URL(cur), loc).toString();
                        continue;
                    }
                    if (code >= 400) {
                        r.problem = UrlSniffer.explainStatus(code);
                        return r;
                    }
                    r.contentType = c.getContentType();
                    r.head = readHead(c);
                    r.kind = UrlSniffer.classify(cur, r.contentType, r.head);
                    if (r.kind == UrlSniffer.Kind.HTML) r.problem = UrlSniffer.explain(r.kind, code);
                    return r;
                } finally {
                    c.disconnect();
                }
            }
            r.status = 0;
            r.problem = "Too many redirects. The link loops.";
        } catch (IOException | RuntimeException e) {
            r.status = 0;
            r.problem = "Could not reach the server: " + (e.getMessage() != null ? e.getMessage() : e.getClass().getSimpleName());
            r.kind = UrlSniffer.byUrl(url);   // the probe failing must not stop an attempt to play
        }
        return r;
    }

    private static byte[] readHead(HttpURLConnection c) throws IOException {
        byte[] buf = new byte[HEAD_BYTES];
        int n = 0;
        try (InputStream in = c.getInputStream()) {
            while (n < HEAD_BYTES) {
                int k = in.read(buf, n, HEAD_BYTES - n);
                if (k < 0) break;
                n += k;
            }
        }
        return n == HEAD_BYTES ? buf : Arrays.copyOf(buf, n);
    }
}
