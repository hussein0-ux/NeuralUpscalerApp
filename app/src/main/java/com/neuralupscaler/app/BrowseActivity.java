package com.neuralupscaler.app;

import android.annotation.SuppressLint;
import android.app.Activity;
import android.content.Intent;
import android.graphics.Bitmap;
import android.os.Bundle;
import android.view.ViewGroup;
import android.webkit.CookieManager;
import android.webkit.WebResourceRequest;
import android.webkit.WebResourceResponse;
import android.webkit.WebSettings;
import android.webkit.WebView;
import android.webkit.WebViewClient;
import android.widget.Button;
import android.widget.LinearLayout;

import java.util.ArrayList;
import java.util.List;

/**
 * A visible browser for pages the hidden one could not read (a tap, a sign-in or an embedded player is needed).
 * Watches the requests the page makes; once a video shows up, "Play detected video" hands it back to the player
 * together with the page address and cookies, which many servers insist on.
 */
public final class BrowseActivity extends Activity {
    public static final String EXTRA_START = "start", EXTRA_MEDIA = "media", EXTRA_PAGE = "page", EXTRA_COOKIE = "cookie";

    private final List<String> requests = new ArrayList<>();   // video-like requests only, UI thread
    private WebView web;
    private Button play;

    @SuppressLint("SetJavaScriptEnabled")
    @Override protected void onCreate(Bundle state) {
        super.onCreate(state);
        LinearLayout root = new LinearLayout(this);
        root.setOrientation(LinearLayout.VERTICAL);
        root.setFitsSystemWindows(true);

        web = new WebView(this);
        root.addView(web, new LinearLayout.LayoutParams(ViewGroup.LayoutParams.MATCH_PARENT, 0, 1f));

        LinearLayout bar = new LinearLayout(this);
        bar.setOrientation(LinearLayout.HORIZONTAL);
        play = new Button(this);
        play.setText("Waiting for a video...");
        play.setEnabled(false);
        play.setOnClickListener(v -> finishWithVideo());
        Button close = new Button(this);
        close.setText("Close");
        close.setOnClickListener(v -> finish());
        bar.addView(play, new LinearLayout.LayoutParams(0, ViewGroup.LayoutParams.WRAP_CONTENT, 1f));
        bar.addView(close);
        root.addView(bar);
        setContentView(root);

        WebSettings ws = web.getSettings();
        ws.setJavaScriptEnabled(true);
        ws.setDomStorageEnabled(true);
        ws.setMediaPlaybackRequiresUserGesture(false);
        ws.setMixedContentMode(WebSettings.MIXED_CONTENT_COMPATIBILITY_MODE);
        CookieManager.getInstance().setAcceptCookie(true);
        CookieManager.getInstance().setAcceptThirdPartyCookies(web, true);
        web.setWebViewClient(new WebViewClient() {
            @Override public WebResourceResponse shouldInterceptRequest(WebView view, WebResourceRequest request) {
                seen(request.getUrl().toString());
                return null;
            }
            @Override public boolean shouldOverrideUrlLoading(WebView view, WebResourceRequest request) {
                String scheme = request.getUrl().getScheme();
                return !("http".equals(scheme) || "https".equals(scheme));   // no market:// or intent:// jumps to other apps
            }
            @Override public void onPageStarted(WebView view, String url, Bitmap favicon) {
                requests.clear();   // a new page means a new video
                play.setEnabled(false);
                play.setText("Waiting for a video...");
            }
        });
        String start = getIntent().getStringExtra(EXTRA_START);
        web.loadUrl(start != null ? start : "https://www.google.com");
    }

    private void seen(final String url) {   // called on a WebView thread
        if (!MediaPick.isManifest(url) && !MediaPick.isFile(url)) return;
        runOnUiThread(() -> {
            if (web == null) return;
            requests.add(url);
            play.setEnabled(true);
            play.setText("Play detected video");
        });
    }

    private void finishWithVideo() {
        String media = MediaPick.best(requests);
        if (media == null) return;
        Intent result = new Intent()
                .putExtra(EXTRA_MEDIA, media)
                .putExtra(EXTRA_PAGE, web.getUrl())
                .putExtra(EXTRA_COOKIE, CookieManager.getInstance().getCookie(media));
        setResult(RESULT_OK, result);
        finish();
    }

    @Override public void onBackPressed() {
        if (web != null && web.canGoBack()) web.goBack();
        else super.onBackPressed();
    }

    @Override protected void onPause() {
        super.onPause();
        if (web != null) web.onPause();
    }

    @Override protected void onResume() {
        super.onResume();
        if (web != null) web.onResume();
    }

    @Override protected void onDestroy() {
        if (web != null) {
            web.stopLoading();
            web.destroy();
            web = null;
        }
        super.onDestroy();
    }
}
