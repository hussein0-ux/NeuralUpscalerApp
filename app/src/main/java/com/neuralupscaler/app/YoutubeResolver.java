package com.neuralupscaler.app;

import org.schabi.newpipe.extractor.NewPipe;
import org.schabi.newpipe.extractor.ServiceList;
import org.schabi.newpipe.extractor.MediaFormat;
import org.schabi.newpipe.extractor.stream.AudioStream;
import org.schabi.newpipe.extractor.stream.StreamInfo;
import org.schabi.newpipe.extractor.stream.VideoStream;

import java.util.List;

/** Turns a YouTube link into stream addresses. Network access: call from a background thread. */
final class YoutubeResolver {
    private YoutubeResolver() { }

    static final class Streams {
        String title;
        String video;   // video only, highest resolution
        String audio;   // best audio, to merge with video
        String muxed;   // video and audio together, lower resolution but plays on its own
    }

    private static boolean ready;

    static synchronized Streams resolve(String url) throws Exception {
        if (!ready) { NewPipe.init(new OkHttpDownloader()); ready = true; }
        final StreamInfo info = StreamInfo.getInfo(ServiceList.YouTube, YoutubeUrl.canonical(url));
        final Streams s = new Streams();
        s.title = info.getName();
        s.video = bestVideo(info.getVideoOnlyStreams());
        s.muxed = bestVideo(info.getVideoStreams());
        final AudioStream a = bestAudio(info.getAudioStreams());
        s.audio = a == null ? null : a.getContent();
        if (s.video == null && s.muxed == null) throw new IllegalStateException("No playable stream (age-restricted, private or live?)");
        return s;
    }

    private static String bestVideo(List<VideoStream> list) {
        VideoStream best = null;
        for (VideoStream v : list) {
            if (best == null || rank(v) > rank(best)) best = v;
        }
        return best == null ? null : best.getContent();
    }

    // Height first; at equal height prefer MP4 (H.264), which every phone decodes in hardware.
    private static long rank(VideoStream v) { return v.getHeight() * 10L + (v.getFormat() == MediaFormat.MPEG_4 ? 1 : 0); }

    private static AudioStream bestAudio(List<AudioStream> list) {
        AudioStream best = null;
        for (AudioStream a : list) {
            final boolean m4a = a.getFormat() == MediaFormat.M4A;
            if (best == null || (m4a && best.getFormat() != MediaFormat.M4A)
                    || (m4a == (best.getFormat() == MediaFormat.M4A) && a.getAverageBitrate() > best.getAverageBitrate())) best = a;
        }
        return best;
    }
}
