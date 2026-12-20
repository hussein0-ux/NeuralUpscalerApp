package com.neuralupscaler.app;

import java.util.ArrayList;
import java.util.List;
import java.util.Locale;
import java.util.regex.Pattern;

/**
 * Picks the video to play from the requests a web page made. Free of Android so it can be unit tested.
 * Manifests win over files; a master playlist wins over a single-quality one; later requests win, so an ad before the video is skipped.
 */
public final class MediaPick {
    private MediaPick() {}

    private static final Pattern MANIFEST = Pattern.compile("(?i)\\.(m3u8|mpd)(\\?|#|$)");
    private static final Pattern FILE = Pattern.compile("(?i)\\.(mp4|webm|mkv|mov|m4v)(\\?|#|$)");
    // File names that point at one quality level or one chunk list: 720p, 1920x1080, 1.m3u8, index_1, chunklist, media_, variant, _2500k
    private static final Pattern RENDITION = Pattern.compile(
            "(^|[^a-z0-9])(\\d{3,4}p|\\d{3,4}x\\d{3,4})([^a-z0-9]|$)|^\\d+\\.|^index_\\d|chunklist|media_|variant|_\\d{3,4}k");

    public static boolean isManifest(String url) { return url != null && MANIFEST.matcher(url).find(); }

    public static boolean isFile(String url) { return url != null && !isManifest(url) && FILE.matcher(url).find(); }

    /** [requests] are in the order the page made them. Returns null when none of them is a video. */
    public static String best(List<String> requests) {
        List<String> manifests = new ArrayList<>(), masters = new ArrayList<>(), files = new ArrayList<>();
        for (String url : requests) {
            if (isManifest(url)) {
                manifests.add(url);
                if (!isRendition(url)) masters.add(url);
            } else if (isFile(url)) {
                files.add(url);
            }
        }
        List<String> pool = !masters.isEmpty() ? masters : !manifests.isEmpty() ? manifests : files;
        return pool.isEmpty() ? null : pool.get(pool.size() - 1);
    }

    private static boolean isRendition(String url) {
        String name = url.toLowerCase(Locale.ROOT);
        int cut = name.indexOf('?');
        if (cut >= 0) name = name.substring(0, cut);
        name = name.substring(name.lastIndexOf('/') + 1);
        return RENDITION.matcher(name).find();
    }
}
