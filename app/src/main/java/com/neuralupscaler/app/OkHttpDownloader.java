package com.neuralupscaler.app;

import okhttp3.OkHttpClient;
import okhttp3.RequestBody;
import okhttp3.ResponseBody;

import org.schabi.newpipe.extractor.downloader.Downloader;
import org.schabi.newpipe.extractor.downloader.Request;
import org.schabi.newpipe.extractor.downloader.Response;
import org.schabi.newpipe.extractor.exceptions.ReCaptchaException;

import java.io.IOException;
import java.util.List;
import java.util.Map;
import java.util.concurrent.TimeUnit;

/** The HTTP layer NewPipeExtractor needs. */
final class OkHttpDownloader extends Downloader {
    private static final String USER_AGENT = "Mozilla/5.0 (Windows NT 10.0; Win64; x64; rv:128.0) Gecko/20100101 Firefox/128.0";
    private final OkHttpClient client = new OkHttpClient.Builder().readTimeout(30, TimeUnit.SECONDS).build();

    @Override
    public Response execute(Request request) throws IOException, ReCaptchaException {
        final byte[] data = request.dataToSend();
        final RequestBody body = data != null ? RequestBody.create(data) : null;
        final okhttp3.Request.Builder b = new okhttp3.Request.Builder()
                .method(request.httpMethod(), body == null && "POST".equals(request.httpMethod()) ? RequestBody.create(new byte[0]) : body)
                .url(request.url())
                .addHeader("User-Agent", USER_AGENT);
        for (Map.Entry<String, List<String>> e : request.headers().entrySet()) {
            b.removeHeader(e.getKey());
            for (String v : e.getValue()) b.addHeader(e.getKey(), v);
        }
        try (okhttp3.Response r = client.newCall(b.build()).execute()) {
            if (r.code() == 429) throw new ReCaptchaException("YouTube asked for a captcha (429)", request.url());
            final ResponseBody rb = r.body();
            return new Response(r.code(), r.message(), r.headers().toMultimap(), rb == null ? "" : rb.string(), r.request().url().toString());
        }
    }
}
