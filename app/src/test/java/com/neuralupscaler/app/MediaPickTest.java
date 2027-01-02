package com.neuralupscaler.app;

import static org.junit.Assert.*;

import java.util.Arrays;
import java.util.Collections;
import org.junit.Test;

public class MediaPickTest {
    private static String best(String... requests) { return MediaPick.best(Arrays.asList(requests)); }

    @Test public void recognisesManifestsAndFilesIgnoringCaseAndQuery() {
        assertTrue(MediaPick.isManifest("https://h/hls/069287.m3u8"));
        assertTrue(MediaPick.isManifest("https://h/a/B.M3U8?token=x&y=1"));
        assertTrue(MediaPick.isManifest("https://h/live/manifest.mpd#t=3"));
        assertTrue(MediaPick.isFile("https://h/v/clip.MP4?dl=1"));
        assertTrue(MediaPick.isFile("https://h/v/clip.webm"));
    }

    @Test public void pageResourcesAndSegmentsAreNotCandidates() {
        assertFalse(MediaPick.isManifest("https://h/app.js"));
        assertFalse(MediaPick.isFile("https://h/seg-1.ts"));
        assertFalse(MediaPick.isFile("https://h/seg-1.m4s"));
        assertFalse(MediaPick.isFile("https://h/thumb.jpg"));
        assertFalse(MediaPick.isManifest("https://h/video.mp4"));
    }

    @Test public void nothingSeenGivesNothing() {
        assertNull(MediaPick.best(Collections.<String>emptyList()));
        assertNull(best("https://h/app.js", "https://h/seg-1.ts"));
    }

    @Test public void aManifestBeatsAFileEvenWhenTheFileCameLater() {
        assertEquals("https://h/v/master.m3u8", best("https://h/v/master.m3u8", "https://h/ad/preview.mp4"));
    }

    @Test public void withoutAManifestTheLatestFileWins() {
        assertEquals("https://h/b.mp4", best("https://h/a.mp4", "https://h/b.mp4"));
    }

    @Test public void aMasterPlaylistBeatsTheRenditionRequestedAfterIt() {
        assertEquals("https://h/v/master.m3u8", best("https://h/v/master.m3u8", "https://h/v/720p.m3u8"));
        assertEquals("https://h/v/index.m3u8", best("https://h/v/index.m3u8", "https://h/v/video_1080p.m3u8", "https://h/v/1.m3u8"));
        assertEquals("https://h/v/playlist.m3u8", best("https://h/v/playlist.m3u8", "https://h/v/chunklist_w123.m3u8"));
    }

    @Test public void theLatestMasterWinsSoAnAdBeforeTheVideoIsSkipped() {
        assertEquals("https://h/main/index.m3u8", best("https://ads/x/master.m3u8", "https://h/main/index.m3u8"));
    }

    @Test public void ifOnlyRenditionsWereSeenTheLatestOneIsUsed() {
        assertEquals("https://h/v/1080p.m3u8", best("https://h/v/720p.m3u8", "https://h/v/1080p.m3u8"));
    }

    @Test public void dashManifestsCountAsMasters() {
        assertEquals("https://h/v/manifest.mpd", best("https://h/v/manifest.mpd"));
    }
}
