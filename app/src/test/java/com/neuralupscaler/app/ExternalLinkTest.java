package com.neuralupscaler.app;

import static org.junit.Assert.*;

import java.util.Map;
import org.junit.Test;

public class ExternalLinkTest {
    // ---- links inside shared text ----

    @Test public void aBareLinkIsReturnedAsIs() {
        assertEquals("https://h.com/hls/069287.m3u8", ExternalLink.firstUrl("https://h.com/hls/069287.m3u8"));
    }

    @Test public void aLinkAmongOtherTextIsFound() {
        assertEquals("https://h.com/v?id=7&t=3", ExternalLink.firstUrl("Look at this\nhttps://h.com/v?id=7&t=3\nthanks"));
    }

    @Test public void punctuationAroundALinkIsNotPartOfIt() {
        assertEquals("https://h.com/a.mp4", ExternalLink.firstUrl("see https://h.com/a.mp4."));
        assertEquals("https://h.com/a.mp4", ExternalLink.firstUrl("(https://h.com/a.mp4)"));
        assertEquals("https://h.com/a.mp4", ExternalLink.firstUrl("<https://h.com/a.mp4>"));
        assertEquals("https://h.com/a.mp4", ExternalLink.firstUrl("\"https://h.com/a.mp4\", ok"));
    }

    @Test public void parenthesesThatBelongToTheLinkAreKept() {
        assertEquals("https://h.com/wiki/Foo_(bar)", ExternalLink.firstUrl("https://h.com/wiki/Foo_(bar)"));
    }

    @Test public void aVideoLinkIsPreferredOverAnEarlierPageLink() {
        assertEquals("https://cdn.h.com/live/index.m3u8?t=1",
                ExternalLink.firstUrl("Source https://h.com/watch/12 stream https://cdn.h.com/live/index.m3u8?t=1"));
    }

    @Test public void withoutAVideoLinkTheFirstLinkWins() {
        assertEquals("https://a.com/x", ExternalLink.firstUrl("https://a.com/x and https://b.com/y"));
    }

    @Test public void onlyWebLinksCount() {
        assertNull(ExternalLink.firstUrl("ftp://h.com/a.mp4 or file:///sdcard/a.mp4"));
        assertNull(ExternalLink.firstUrl("no link here"));
        assertNull(ExternalLink.firstUrl(""));
        assertNull(ExternalLink.firstUrl(null));
        assertEquals("HTTP://H.COM/A.M3U8", ExternalLink.firstUrl("HTTP://H.COM/A.M3U8"));
    }

    // ---- the "headers" extra used by external players (name, value, name, value, ...) ----

    @Test public void headerPairsBecomeAMapInOrder() {
        Map<String, String> h = ExternalLink.headers(new String[]{"Referer", "https://h.com/p", "User-Agent", "X"});
        assertEquals(2, h.size());
        assertEquals("https://h.com/p", h.get("Referer"));
        assertEquals("[Referer, User-Agent]", h.keySet().toString());
    }

    @Test public void noExtraGivesNoHeaders() {
        assertTrue(ExternalLink.headers(null).isEmpty());
        assertTrue(ExternalLink.headers(new String[0]).isEmpty());
    }

    @Test public void aTrailingNameWithoutAValueAndBlankNamesAreIgnored() {
        Map<String, String> h = ExternalLink.headers(new String[]{"Referer", "r", "", "x", "Orphan"});
        assertEquals(1, h.size());
        assertEquals("r", h.get("Referer"));
    }

    @Test public void namesAndValuesAreTrimmedAndTheLastDuplicateWins() {
        Map<String, String> h = ExternalLink.headers(new String[]{" Cookie ", " a=1 ", "Cookie", "b=2"});
        assertEquals("b=2", h.get("Cookie"));
    }

    @Test public void lineBreaksCannotSmuggleInExtraHeaders() {
        Map<String, String> h = ExternalLink.headers(new String[]{"Referer", "x\r\nX-Evil: 1", "Bad\nName", "v", "Ok", "fine"});
        assertEquals(1, h.size());
        assertEquals("fine", h.get("Ok"));
    }
}
