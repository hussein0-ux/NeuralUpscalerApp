package com.neuralupscaler.app;

import static org.junit.Assert.*;

import org.junit.Test;

public class YoutubeUrlTest {
    private static final String ID = "dQw4w9WgXcQ";

    @Test public void watchLink() { assertEquals(ID, YoutubeUrl.videoId("https://www.youtube.com/watch?v=" + ID)); }
    @Test public void mobileLink() { assertEquals(ID, YoutubeUrl.videoId("https://m.youtube.com/watch?v=" + ID)); }
    @Test public void shortLink() { assertEquals(ID, YoutubeUrl.videoId("https://youtu.be/" + ID + "?si=abc")); }
    @Test public void shorts() { assertEquals(ID, YoutubeUrl.videoId("https://www.youtube.com/shorts/" + ID)); }
    @Test public void live() { assertEquals(ID, YoutubeUrl.videoId("https://www.youtube.com/live/" + ID + "?feature=share")); }
    @Test public void playlistParametersAreIgnored() {
        assertEquals(ID, YoutubeUrl.videoId("https://www.youtube.com/watch?list=PL123&v=" + ID + "&index=2"));
        assertEquals("https://www.youtube.com/watch?v=" + ID, YoutubeUrl.canonical("https://youtu.be/" + ID + "?list=PL123"));
    }
    @Test public void uppercaseHost() { assertEquals(ID, YoutubeUrl.videoId("HTTPS://WWW.YOUTUBE.COM/watch?v=" + ID)); }
    @Test public void notVideos() {
        assertNull(YoutubeUrl.videoId("https://www.youtube.com/"));
        assertNull(YoutubeUrl.videoId("https://www.youtube.com/playlist?list=PL123"));
        assertNull(YoutubeUrl.videoId("https://www.youtube.com/watch?v=short"));
        assertNull(YoutubeUrl.videoId("https://notyoutube.com/watch?v=" + ID));
        assertNull(YoutubeUrl.videoId("https://example.com/youtube.com/watch?v=" + ID));
        assertNull(YoutubeUrl.videoId("content://media/external/video/1"));
        assertNull(YoutubeUrl.videoId(null));
        assertNull(YoutubeUrl.videoId("not a url"));
    }
}
