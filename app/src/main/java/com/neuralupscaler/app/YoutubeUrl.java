package com.neuralupscaler.app;

import java.net.URI;
import java.util.Locale;

/** Recognises YouTube links and extracts the video id. Plain Java so it can be unit tested. */
final class YoutubeUrl {
    private YoutubeUrl() { }

    /** The 11-character video id, or null if [url] is not a link to a single YouTube video, Short or live stream. */
    static String videoId(String url) {
        if (url == null) return null;
        final URI uri;
        try { uri = new URI(url.trim()); } catch (Exception e) { return null; }
        String host = uri.getHost();
        if (host == null) return null;
        host = host.toLowerCase(Locale.ROOT);
        final String path = uri.getPath() == null ? "" : uri.getPath();
        String id = null;
        if (host.equals("youtu.be")) {
            id = firstSegment(path, "");
        } else if (host.equals("youtube.com") || host.endsWith(".youtube.com") || host.equals("youtube-nocookie.com")) {
            if (path.equals("/watch")) id = queryParam(uri.getRawQuery(), "v");
            else if (path.startsWith("/shorts/")) id = firstSegment(path, "/shorts/");
            else if (path.startsWith("/live/")) id = firstSegment(path, "/live/");
            else if (path.startsWith("/embed/")) id = firstSegment(path, "/embed/");
        }
        return id != null && id.matches("[A-Za-z0-9_-]{11}") ? id : null;
    }

    static boolean isYoutube(String url) { return videoId(url) != null; }

    /** A clean watch link for the extractor: playlist, radio and tracking parameters are dropped. */
    static String canonical(String url) {
        final String id = videoId(url);
        return id == null ? null : "https://www.youtube.com/watch?v=" + id;
    }

    private static String firstSegment(String path, String prefix) {
        String rest = path.startsWith(prefix) ? path.substring(prefix.length()) : path;
        if (rest.startsWith("/")) rest = rest.substring(1);
        final int slash = rest.indexOf('/');
        return slash < 0 ? rest : rest.substring(0, slash);
    }

    private static String queryParam(String query, String key) {
        if (query == null) return null;
        for (String pair : query.split("&")) {
            final int eq = pair.indexOf('=');
            if (eq > 0 && pair.substring(0, eq).equals(key)) return pair.substring(eq + 1);
        }
        return null;
    }
}
