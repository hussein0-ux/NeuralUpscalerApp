package com.neuralupscaler.app;

import java.nio.charset.StandardCharsets;
import java.util.LinkedHashMap;
import java.util.Locale;
import java.util.Map;
import java.util.regex.Pattern;

/**
 * Works out what a URL really is, from its text and from the first bytes the server sends, so a wrong or missing
 * file extension does not matter. Pure Java: no Android classes, unit-tested on the JVM.
 */
public final class UrlSniffer {
    private UrlSniffer() {}

    public enum Kind { HLS, DASH, SMOOTH, RTSP, PROGRESSIVE, HTML, UNKNOWN }

    private static final Pattern HAS_SCHEME = Pattern.compile("^[a-zA-Z][a-zA-Z0-9+.\\-]*://.*", Pattern.DOTALL);
    private static final String[] PROGRESSIVE_EXT = {
            "mp4", "m4v", "m4a", "mov", "mkv", "mka", "webm", "ts", "m2ts", "mts", "flv", "f4v", "avi", "ogv", "ogg",
            "oga", "opus", "mp3", "aac", "flac", "wav", "wmv", "asf", "3gp", "3g2", "mpg", "mpeg", "vob", "amr", "ac3"};

    // ---- text of the address ------------------------------------------------------------------

    /** Cleans what the user typed: trims, adds https:// when there is no scheme, escapes spaces. */
    public static String normalise(String raw) {
        if (raw == null) return "";
        String s = raw.trim();
        if (s.isEmpty()) return s;
        if (s.startsWith("//")) s = "https:" + s;
        else if (!HAS_SCHEME.matcher(s).matches()) s = "https://" + s;
        return s.replace(" ", "%20");
    }

    public static boolean isNetwork(String url) {
        if (url == null) return false;
        String u = url.trim().toLowerCase(Locale.ROOT);
        return u.startsWith("http://") || u.startsWith("https://");
    }

    public static Kind byUrl(String url) {
        if (url == null) return Kind.UNKNOWN;
        String u = url.trim();
        String lower = u.toLowerCase(Locale.ROOT);
        if (lower.startsWith("rtsp://") || lower.startsWith("rtspt://") || lower.startsWith("rtsps://")) return Kind.RTSP;
        if (!(lower.startsWith("http://") || lower.startsWith("https://") || lower.startsWith("file://"))) return Kind.UNKNOWN;
        int hash = lower.indexOf('#');
        if (hash >= 0) lower = lower.substring(0, hash);
        String query = "";
        int q = lower.indexOf('?');
        if (q >= 0) { query = lower.substring(q + 1); lower = lower.substring(0, q); }
        int slash = lower.indexOf('/', lower.indexOf("://") + 3);
        String path = slash < 0 ? "" : lower.substring(slash);
        if (path.endsWith(".m3u8") || path.endsWith(".m3u") || query.contains("m3u8")) return Kind.HLS;
        if (path.endsWith(".mpd")) return Kind.DASH;
        if (path.endsWith(".ism") || path.endsWith(".isml") || path.contains(".ism/") || path.contains(".isml/")) return Kind.SMOOTH;
        int dot = path.lastIndexOf('.');
        if (dot >= 0 && dot > path.lastIndexOf('/')) {
            String ext = path.substring(dot + 1);
            for (String e : PROGRESSIVE_EXT) if (e.equals(ext)) return Kind.PROGRESSIVE;
        }
        return Kind.UNKNOWN;
    }

    // ---- bytes and Content-Type ---------------------------------------------------------------

    public static Kind byContent(String contentType, byte[] head) {
        if (head == null) head = new byte[0];
        Kind fromBytes = fromBytes(head);
        if (fromBytes != Kind.UNKNOWN) return fromBytes;
        if (contentType == null) return Kind.UNKNOWN;
        String ct = contentType.toLowerCase(Locale.ROOT);
        int semi = ct.indexOf(';');
        if (semi >= 0) ct = ct.substring(0, semi);
        ct = ct.trim();
        if (ct.equals("application/vnd.apple.mpegurl") || ct.equals("application/x-mpegurl")
                || ct.equals("audio/mpegurl") || ct.equals("audio/x-mpegurl")) return Kind.HLS;
        if (ct.equals("application/dash+xml")) return Kind.DASH;
        if (ct.equals("application/vnd.ms-sstr+xml")) return Kind.SMOOTH;
        if (ct.equals("text/html") || ct.equals("application/xhtml+xml") || ct.equals("application/json")) return Kind.HTML;
        if (ct.startsWith("video/") || ct.startsWith("audio/") || ct.equals("application/ogg")
                || ct.equals("application/mp4") || ct.equals("application/x-matroska")) return Kind.PROGRESSIVE;
        return Kind.UNKNOWN;
    }

    private static Kind fromBytes(byte[] b) {
        int n = b.length;
        if (n == 0) return Kind.UNKNOWN;
        // Text first: skip a UTF-8 byte order mark and leading whitespace.
        int i = 0;
        if (n >= 3 && (b[0] & 0xFF) == 0xEF && (b[1] & 0xFF) == 0xBB && (b[2] & 0xFF) == 0xBF) i = 3;
        while (i < n && (b[i] == ' ' || b[i] == '\t' || b[i] == '\r' || b[i] == '\n')) i++;
        if (i < n && (b[i] == '#' || b[i] == '<' || b[i] == '{')) {
            String text = new String(b, i, Math.min(n - i, 2048), StandardCharsets.ISO_8859_1);
            String t = text.toLowerCase(Locale.ROOT);
            if (t.startsWith("#extm3u")) return Kind.HLS;
            if (b[i] == '<') {
                if (t.contains("<mpd")) return Kind.DASH;
                if (t.contains("<smoothstreamingmedia")) return Kind.SMOOTH;
                if (t.startsWith("<!doctype html") || t.startsWith("<html") || t.contains("<html") || t.contains("<head")
                        || t.contains("<body")) return Kind.HTML;
            }
            if (b[i] == '{') return Kind.HTML;   // a JSON error body, not media
        }
        // Binary containers.
        if (n >= 12 && (b[4] == 'f' && b[5] == 't' && b[6] == 'y' && b[7] == 'p'
                || b[4] == 'm' && b[5] == 'o' && b[6] == 'o' && b[7] == 'v'
                || b[4] == 'm' && b[5] == 'd' && b[6] == 'a' && b[7] == 't'
                || b[4] == 'f' && b[5] == 'r' && b[6] == 'e' && b[7] == 'e'
                || b[4] == 'w' && b[5] == 'i' && b[6] == 'd' && b[7] == 'e'
                || b[4] == 's' && b[5] == 'k' && b[6] == 'i' && b[7] == 'p')) return Kind.PROGRESSIVE;
        if (n >= 4 && (b[0] & 0xFF) == 0x1A && b[1] == 0x45 && (b[2] & 0xFF) == 0xDF && (b[3] & 0xFF) == 0xA3) return Kind.PROGRESSIVE;
        if (n >= 4 && b[0] == 'O' && b[1] == 'g' && b[2] == 'g' && b[3] == 'S') return Kind.PROGRESSIVE;
        if (n >= 3 && b[0] == 'F' && b[1] == 'L' && b[2] == 'V') return Kind.PROGRESSIVE;
        if (n >= 4 && b[0] == 'R' && b[1] == 'I' && b[2] == 'F' && b[3] == 'F') return Kind.PROGRESSIVE;
        if (n >= 3 && b[0] == 'I' && b[1] == 'D' && b[2] == '3') return Kind.PROGRESSIVE;
        if (n >= 4 && b[0] == 'f' && b[1] == 'L' && b[2] == 'a' && b[3] == 'C') return Kind.PROGRESSIVE;
        if (n >= 4 && b[0] == 0 && b[1] == 0 && b[2] == 1 && (b[3] & 0xFF) == 0xBA) return Kind.PROGRESSIVE;   // MPEG-PS
        if (n >= 4 && (b[0] & 0xFF) == 0x30 && (b[1] & 0xFF) == 0x26 && (b[2] & 0xFF) == 0xB2 && (b[3] & 0xFF) == 0x75) return Kind.PROGRESSIVE; // ASF
        if (n >= 2 && (b[0] & 0xFF) == 0xFF && (b[1] & 0xE0) == 0xE0) return Kind.PROGRESSIVE;   // MP3 / ADTS frame sync
        if (n > 376 && b[0] == 0x47 && b[188] == 0x47 && b[376] == 0x47) return Kind.PROGRESSIVE;   // MPEG-TS
        if (n > 388 && b[4] == 0x47 && b[196] == 0x47 && b[388] == 0x47) return Kind.PROGRESSIVE;   // M2TS (4-byte prefix)
        return Kind.UNKNOWN;
    }

    /** What the bytes say wins; the address only decides when the bytes say nothing. */
    public static Kind classify(String url, String contentType, byte[] head) {
        Kind c = byContent(contentType, head);
        return c != Kind.UNKNOWN ? c : byUrl(url);
    }

    /** MIME type to put on the MediaItem so Media3 picks the right MediaSource; null lets the extractors sniff. */
    public static String mimeFor(Kind k) {
        switch (k) {
            case HLS: return "application/x-mpegURL";
            case DASH: return "application/dash+xml";
            case SMOOTH: return "application/vnd.ms-sstr+xml";
            case RTSP: return "application/x-rtsp";
            default: return null;
        }
    }

    // ---- messages -----------------------------------------------------------------------------

    public static String explain(Kind k, int status) {
        if (k == Kind.HTML)
            return "That address is a web page, not a video file. Open the direct link to the video (.mp4, .mkv, .m3u8, .mpd).";
        return null;
    }

    public static String explainStatus(int status) {
        if (status >= 200 && status < 300) return null;
        if (status == 401) return "Sign-in required (HTTP 401). The server wants a login or an Authorization header.";
        if (status == 403) return "The server refused the request (HTTP 403). It probably needs a Referer, User-Agent or Cookie header from the site that hosts the video.";
        if (status == 404 || status == 410) return "Not found (HTTP " + status + "). The link is wrong or has expired.";
        if (status == 429) return "Too many requests (HTTP 429). Wait a bit and try again.";
        if (status >= 500) return "The video server has an error (HTTP " + status + ").";
        if (status >= 400) return "The server answered HTTP " + status + ".";
        return null;
    }

    // ---- request headers typed in the dialog --------------------------------------------------

    /** "Name: value" per line. Lines without a name or a colon are ignored. */
    public static Map<String, String> parseHeaders(String text) {
        Map<String, String> out = new LinkedHashMap<>();
        if (text == null) return out;
        for (String line : text.split("\\r?\\n")) {
            int c = line.indexOf(':');
            if (c <= 0) continue;
            String k = line.substring(0, c).trim();
            String v = line.substring(c + 1).trim();
            if (!k.isEmpty()) out.put(k, v);
        }
        return out;
    }

    // ---- video links hidden inside a web page -------------------------------------------------

    private static final Pattern OG_VIDEO = Pattern.compile(
            "<meta[^>]+(?:og:video(?::url|:secure_url)?|twitter:player:stream)[\"'][^>]*content=[\"']([^\"']+)", Pattern.CASE_INSENSITIVE);
    private static final Pattern VIDEO_TAG = Pattern.compile(
            "<(?:video|source)\\b[^>]*\\bsrc=[\"']([^\"']+)[\"']", Pattern.CASE_INSENSITIVE);
    private static final Pattern ANY_MEDIA = Pattern.compile(
            "[\"'(\\s=]((?:https?:)?//[^\"'\\s<>\\\\)]+?\\.(?:m3u8|mpd|mp4|webm|mkv|mov|m4v|flv|ts)(?:\\?[^\"'\\s<>\\\\)]*)?)",
            Pattern.CASE_INSENSITIVE);
    private static final Pattern RELATIVE_MEDIA = Pattern.compile(
            "[\"']([^\"'\\s<>]+?\\.(?:m3u8|mpd|mp4|webm|mkv|mov|m4v|flv)(?:\\?[^\"'\\s<>]*)?)[\"']", Pattern.CASE_INSENSITIVE);

    /** Absolute media addresses found in page source: og:video first, then video tags, then any .mp4/.m3u8/.mpd-looking string. */
    public static java.util.List<String> findMediaLinks(String html, String pageUrl) {
        java.util.LinkedHashSet<String> out = new java.util.LinkedHashSet<>();
        if (html == null || html.isEmpty()) return new java.util.ArrayList<>();
        String h = html.replace("\\/", "/").replace("\\u002F", "/").replace("\\u002f", "/")
                .replace("\\u0026", "&").replace("&amp;", "&");
        java.net.URL base;
        try { base = new java.net.URL(pageUrl); } catch (Exception e) { base = null; }
        for (Pattern p : new Pattern[]{OG_VIDEO, VIDEO_TAG, ANY_MEDIA, RELATIVE_MEDIA}) {
            java.util.regex.Matcher m = p.matcher(h);
            while (m.find()) {
                String raw = m.group(1).trim();
                String low = raw.toLowerCase(Locale.ROOT);
                if (raw.isEmpty() || low.startsWith("data:") || low.startsWith("javascript:") || low.startsWith("blob:")) continue;
                try {
                    String abs = base != null ? new java.net.URL(base, raw).toString() : raw;
                    if (isNetwork(abs) || byUrl(abs) == Kind.RTSP) out.add(abs);
                } catch (Exception ignored) { }
            }
        }
        return new java.util.ArrayList<>(out);
    }
}
