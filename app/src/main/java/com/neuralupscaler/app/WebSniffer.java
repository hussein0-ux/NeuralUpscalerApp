package com.neuralupscaler.app;

import android.annotation.SuppressLint;
import android.app.Activity;
import android.os.Handler;
import android.os.Looper;
import android.webkit.CookieManager;
import android.webkit.WebResourceRequest;
import android.webkit.WebResourceResponse;
import android.webkit.WebSettings;
import android.webkit.WebView;
import android.webkit.WebViewClient;

import java.util.ArrayList;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.regex.Pattern;

/**
 * Opens a page in a hidden browser, lets its scripts run, and reports the video address the page ends up requesting.
 * Cannot play DRM-protected video, and streams that only exist inside the page (blob: addresses) are only found
 * if the page also fetches a manifest or file the browser can see. UI thread only.
 */
final class WebSniffer {
    interface Callback { void done(String mediaUrl, Map<String, String> headers); }   // mediaUrl is null when nothing was found

    private static final Pattern MANIFEST = Pattern.compile("(?i)\\.(m3u8|mpd)(\\?|#|$)");
    private static final Pattern FILE = Pattern.compile("(?i)\\.(mp4|webm|mkv|mov|m4v)(\\?|#|$)");
    private static final String UA = "Mozilla/5.0 (Linux; Android 14; Pixel 8) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/126.0.0.0 Mobile Safari/537.36";
    private static final String PROBE = "(function(){var r=[];document.querySelectorAll('video,audio,source').forEach(function(e){"
            + "var s=e.currentSrc||e.src;if(s&&s.indexOf('http')===0)r.push(s);"
            + "if(e.tagName==='VIDEO'){e.muted=true;e.volume=0;if(e.play){try{e.play().catch(function(){});}catch(x){}}}});"
            + "if(window.__clicks===undefined)window.__clicks=0;"
            + "if(window.__clicks++<2){document.querySelectorAll('[class*=play i],[aria-label*=play i],[id*=play i]').forEach(function(b,i){if(i<2){try{b.click();}catch(x){}}});}"
            + "return r.join('\\n');})()";

    private final Handler ui = new Handler(Looper.getMainLooper());
    private final List<String> manifests = new ArrayList<>(), files = new ArrayList<>();
    private WebView web;
    private Callback cb;
    private String page;
    private long firstSeen;

    @SuppressLint("SetJavaScriptEnabled")
    static void sniff(Activity activity, String pageUrl, long timeoutMs, Callback callback) {
        final WebSniffer s = new WebSniffer();
        s.cb = callback;
        s.page = pageUrl;
        try {
            s.web = new WebView(activity);
        } catch (RuntimeException e) { callback.done(null, null); return; }
        final WebSettings ws = s.web.getSettings();
        ws.setJavaScriptEnabled(true);
        ws.setDomStorageEnabled(true);
        ws.setMediaPlaybackRequiresUserGesture(false);
        ws.setUserAgentString(UA);
        s.web.layout(0, 0, 1080, 1920);   // not shown, but pages measure themselves
        s.web.setWebViewClient(new WebViewClient() {
            @Override public WebResourceResponse shouldInterceptRequest(WebView v, WebResourceRequest r) {
                s.seen(r.getUrl().toString());
                return null;
            }
            @Override public boolean shouldOverrideUrlLoading(WebView v, WebResourceRequest r) {
                return r.hasGesture() || r.isRedirect() ? false : true;   // pages may redirect, but no pop-ups or ad navigations
            }
        });
        s.web.loadUrl(pageUrl);
        final long end = System.currentTimeMillis() + timeoutMs;
        s.ui.postDelayed(new Runnable() {
            @Override public void run() {
                if (s.web == null) return;
                s.web.evaluateJavascript(PROBE, value -> s.fromScript(value));
                if (s.ready() || System.currentTimeMillis() > end) s.finish();
                else s.ui.postDelayed(this, 700);
            }
        }, 1500);
    }

    private void seen(String url) {
        ui.post(() -> {
            if (url == null || web == null) return;
            if (MANIFEST.matcher(url).find()) { if (!manifests.contains(url)) manifests.add(url); }
            else if (FILE.matcher(url).find()) { if (!files.contains(url)) files.add(url); }
            else return;
            if (firstSeen == 0) firstSeen = System.currentTimeMillis();
        });
    }

    private void fromScript(String json) {
        try {
            final Object o = new org.json.JSONTokener(json).nextValue();
            if (o instanceof String) for (String u : ((String) o).split("\n")) if (!u.isEmpty()) seen(u);
        } catch (Exception ignored) { }
    }

    // Wait a moment after the first hit, so a manifest that follows a preview clip is still picked up.
    private boolean ready() { return firstSeen != 0 && System.currentTimeMillis() - firstSeen > 2000; }

    private void finish() {
        final Callback c = cb;
        if (c == null) return;
        cb = null;
        final String best = !manifests.isEmpty() ? manifests.get(0) : !files.isEmpty() ? files.get(files.size() - 1) : null;
        final Map<String, String> h = new LinkedHashMap<>();
        if (best != null) {
            h.put("Referer", page);
            final String cookie = CookieManager.getInstance().getCookie(best);
            if (cookie != null) h.put("Cookie", cookie);
        }
        web.stopLoading();
        web.destroy();
        web = null;
        c.done(best, best == null ? null : h);
    }
}
