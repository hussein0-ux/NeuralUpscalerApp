package com.neuralupscaler.app;

import android.content.Context;
import android.net.Uri;
import android.webkit.WebResourceResponse;

import java.io.BufferedReader;
import java.io.ByteArrayInputStream;
import java.io.File;
import java.io.FileOutputStream;
import java.io.IOException;
import java.io.InputStream;
import java.io.InputStreamReader;
import java.net.HttpURLConnection;
import java.net.URL;
import java.nio.charset.StandardCharsets;
import java.util.ArrayList;
import java.util.HashMap;
import java.util.List;

/**
 * Android side of the ad blocker: keeps the filter lists on disk (refreshed weekly), builds the [FilterEngine] on a
 * background thread, and answers WebView requests. The built-in fallback list is used until the full lists are ready.
 */
final class AdBlocker {
    private static final String BASE = "https://raw.githubusercontent.com/uBlockOrigin/uAssets/master/";
    private static final String[] LISTS = {"filters/filters.txt", "filters/badware.txt", "filters/unbreak.txt",
            "thirdparties/easylist/easylist.txt", "thirdparties/easylist/easyprivacy.txt"};
    private static final long MAX_AGE_MS = 7L * 24 * 60 * 60 * 1000;
    private static final long MAX_LIST_BYTES = 20L * 1024 * 1024;

    /** Element-hiding CSS is served to the page from this made-up host, which never reaches the network. */
    private static final String COSMETIC_HOST = "abp-cosmetic.invalid";
    static final String COSMETIC_JS = "(function(){if(document.getElementById('__abp_css'))return;var p=document.head||document.documentElement;"
            + "if(!p)return;var l=document.createElement('link');l.id='__abp_css';l.rel='stylesheet';"
            + "l.href='https://" + COSMETIC_HOST + "/c.css?h='+encodeURIComponent(location.hostname);p.appendChild(l);})()";

    private static AdBlocker instance;

    private volatile FilterEngine engine = new FilterEngine();
    private volatile byte[] genericCss = new byte[0];
    private volatile Runnable onReady;

    static synchronized AdBlocker get(Context context) {
        if (instance == null) {
            instance = new AdBlocker();
            final Context app = context.getApplicationContext();
            new Thread(() -> instance.load(app), "adblock-load").start();
        }
        return instance;
    }

    /** Called on the loader thread whenever a better engine is in place. */
    void setOnReady(Runnable listener) { onReady = listener; }

    int ruleCount() { return engine.networkRules() + engine.cosmeticRules(); }

    static boolean isCosmeticUrl(String url) { return url.startsWith("https://" + COSMETIC_HOST + "/"); }

    boolean shouldBlock(String url, String pageHost, String acceptHeader) {
        return engine.shouldBlock(url, pageHost, FilterEngine.guessType(url, false, acceptHeader));
    }

    static WebResourceResponse blockedResponse() {
        return new WebResourceResponse("text/plain", "UTF-8", 403, "Blocked", new HashMap<String, String>(), new ByteArrayInputStream(new byte[0]));
    }

    WebResourceResponse cosmeticResponse(String url) {
        byte[] host = engine.cssFor(Uri.parse(url).getQueryParameter("h")).getBytes(StandardCharsets.UTF_8);
        byte[] all = new byte[genericCss.length + host.length];
        System.arraycopy(genericCss, 0, all, 0, genericCss.length);
        System.arraycopy(host, 0, all, genericCss.length, host.length);
        return css(all);
    }

    static WebResourceResponse emptyCss() { return css(new byte[0]); }

    private static WebResourceResponse css(byte[] bytes) {
        return new WebResourceResponse("text/css", "UTF-8", new ByteArrayInputStream(bytes));
    }

    // ---- loading ----------------------------------------------------------------------------

    private void load(Context context) {
        try {
            publish(readLines(context.getAssets().open("adblock-fallback.txt")), null);
        } catch (IOException ignored) { }
        File dir = new File(context.getFilesDir(), "adblock");
        dir.mkdirs();
        for (String list : LISTS) {
            File file = new File(dir, list.substring(list.lastIndexOf('/') + 1));
            boolean stale = !file.exists() || System.currentTimeMillis() - file.lastModified() > MAX_AGE_MS;
            if (stale) download(BASE + list, file);
        }
        File[] files = dir.listFiles((d, name) -> name.endsWith(".txt"));
        if (files == null || files.length == 0) return;   // offline and never downloaded: the fallback list stays
        try {
            publish(null, files);
        } catch (IOException ignored) { }
    }

    private void publish(List<String> fallback, File[] files) throws IOException {
        FilterEngine built = new FilterEngine();
        if (fallback != null) for (String line : fallback) built.add(line);
        if (files != null) {
            for (File f : files) for (String line : readLines(new java.io.FileInputStream(f))) built.add(line);
        }
        genericCss = built.genericCss().getBytes(StandardCharsets.UTF_8);
        engine = built;
        Runnable listener = onReady;
        if (listener != null) listener.run();
    }

    private static boolean download(String address, File target) {
        File temporary = new File(target.getPath() + ".tmp");
        try {
            HttpURLConnection c = (HttpURLConnection) new URL(address).openConnection();
            c.setConnectTimeout(15000);
            c.setReadTimeout(30000);
            if (c.getResponseCode() != 200) return false;
            long total = 0;
            try (InputStream in = c.getInputStream(); FileOutputStream out = new FileOutputStream(temporary)) {
                byte[] buffer = new byte[16384];
                for (int n; (n = in.read(buffer)) > 0; ) {
                    total += n;
                    if (total > MAX_LIST_BYTES) { temporary.delete(); return false; }
                    out.write(buffer, 0, n);
                }
            }
            return temporary.renameTo(target) || (target.delete() && temporary.renameTo(target));
        } catch (IOException e) {
            temporary.delete();
            return false;
        }
    }

    private static List<String> readLines(InputStream stream) throws IOException {
        List<String> lines = new ArrayList<>();
        try (BufferedReader reader = new BufferedReader(new InputStreamReader(stream, StandardCharsets.UTF_8))) {
            for (String line; (line = reader.readLine()) != null; ) lines.add(line);
        }
        return lines;
    }
}
