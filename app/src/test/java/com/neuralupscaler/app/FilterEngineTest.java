package com.neuralupscaler.app;

import static org.junit.Assert.*;

import com.neuralupscaler.app.FilterEngine.Type;
import java.util.Arrays;
import org.junit.Test;

public class FilterEngineTest {
    private static FilterEngine engine(String... lines) { return FilterEngine.parse(Arrays.asList(lines)); }

    private static boolean blocked(FilterEngine e, String url) { return e.shouldBlock(url, "page.org", Type.OTHER); }

    // ---- network rules ----

    @Test public void hostRuleBlocksTheHostAndItsSubdomainsOnly() {
        FilterEngine e = engine("||ads.example.com^");
        assertTrue(blocked(e, "https://ads.example.com/x.js"));
        assertTrue(blocked(e, "https://sub.ads.example.com/a"));
        assertFalse(blocked(e, "https://example.com/"));
        assertFalse(blocked(e, "https://notads.example.com/"));
        assertFalse(blocked(e, "https://example.com/?u=ads.example.com"));
    }

    @Test public void aSeparatorDoesNotMatchADotSoLookalikeHostsAreSafe() {
        FilterEngine e = engine("||example.com^");
        assertTrue(blocked(e, "https://example.com/"));
        assertTrue(blocked(e, "https://example.com"));
        assertFalse(blocked(e, "https://example.com.evil.org/"));
    }

    @Test public void plainPatternsMatchAnywhereAndIgnoreCase() {
        FilterEngine e = engine("/banner/ads.");
        assertTrue(blocked(e, "https://h.com/Banner/Ads.gif"));
        assertFalse(blocked(e, "https://h.com/banner/other.gif"));
    }

    @Test public void startAndEndAnchors() {
        FilterEngine e = engine("|https://ads.", ".swf|");
        assertTrue(blocked(e, "https://ads.h.com/x"));
        assertFalse(blocked(e, "http://ads.h.com/x"));
        assertTrue(blocked(e, "https://h.com/x.swf"));
        assertFalse(blocked(e, "https://h.com/x.swf?y=1"));
    }

    @Test public void wildcardsAndSeparators() {
        FilterEngine e = engine("||host.com/*/ad.js", "/ad^");
        assertTrue(blocked(e, "https://host.com/a/b/ad.js"));
        assertFalse(blocked(e, "https://host.com/ad.js"));
        assertTrue(blocked(e, "https://x.com/ad?id=1"));
        assertTrue(blocked(e, "https://x.com/ad"));
        assertFalse(blocked(e, "https://x.com/adserver"));
    }

    @Test public void aShortPatternInsideAWordStillMatches() {
        // "banner" has no safe token (it could be part of a longer word), so it must still be found by the slow path
        assertTrue(blocked(engine("banner"), "https://x.com/abanner1.png"));
    }

    @Test public void exceptionsOverrideBlocksButImportantOverridesExceptions() {
        FilterEngine e = engine("||ads.example.com^", "@@||ads.example.com/ok^");
        assertTrue(blocked(e, "https://ads.example.com/bad/1"));
        assertFalse(blocked(e, "https://ads.example.com/ok/1"));
        FilterEngine strict = engine("||x.com^$important", "@@||x.com^");
        assertTrue(blocked(strict, "https://x.com/a"));
    }

    @Test public void thirdPartyOptions() {
        FilterEngine third = engine("||tracker.com^$third-party");
        assertTrue(third.shouldBlock("https://tracker.com/p.gif", "other.org", Type.IMAGE));
        assertFalse(third.shouldBlock("https://tracker.com/p.gif", "tracker.com", Type.IMAGE));
        assertFalse(third.shouldBlock("https://tracker.com/p.gif", "www.tracker.com", Type.IMAGE));
        FilterEngine first = engine("||cdn.com^$~third-party");
        assertTrue(first.shouldBlock("https://cdn.com/a", "cdn.com", Type.OTHER));
        assertFalse(first.shouldBlock("https://cdn.com/a", "other.org", Type.OTHER));
    }

    @Test public void typeOptions() {
        FilterEngine script = engine("||cdn.com/a.js$script");
        assertTrue(script.shouldBlock("https://cdn.com/a.js", "p.org", Type.SCRIPT));
        assertFalse(script.shouldBlock("https://cdn.com/a.js", "p.org", Type.IMAGE));
        FilterEngine notScript = engine("||cdn.com^$~script");
        assertTrue(notScript.shouldBlock("https://cdn.com/a", "p.org", Type.IMAGE));
        assertFalse(notScript.shouldBlock("https://cdn.com/a", "p.org", Type.SCRIPT));
    }

    @Test public void ruleWithoutTypesSkipsPageNavigationsAndDocumentRulesTargetThem() {
        assertFalse(engine("||ads.com^").shouldBlock("https://ads.com/", null, Type.DOCUMENT));
        assertTrue(engine("||bad.com^$document").shouldBlock("https://bad.com/", null, Type.DOCUMENT));
    }

    @Test public void domainOption() {
        FilterEngine e = engine("||ads.net^$domain=site.com|~sub.site.com");
        assertTrue(e.shouldBlock("https://ads.net/a", "site.com", Type.OTHER));
        assertTrue(e.shouldBlock("https://ads.net/a", "other.site.com", Type.OTHER));
        assertFalse(e.shouldBlock("https://ads.net/a", "sub.site.com", Type.OTHER));
        assertFalse(e.shouldBlock("https://ads.net/a", "elsewhere.org", Type.OTHER));
    }

    @Test public void rulesNeedingFeaturesWeLackAreSkippedNotMisapplied() {
        FilterEngine e = engine("||a.com^$redirect=noopmp4-1s", "||b.com^$removeparam=x", "||c.com^$csp=script-src 'none'",
                "/ads\\d+/", "||d.com^$badfilter", "||e.com^$popup");
        assertEquals(0, e.networkRules());
        assertFalse(blocked(e, "https://a.com/"));
    }

    @Test public void commentsHeadersAndBlankLinesAreIgnored() {
        FilterEngine e = engine("[Adblock Plus 2.0]", "! Title: x", "", "   ", "||ok.com^");
        assertEquals(1, e.networkRules());
    }

    // ---- cosmetic rules ----

    @Test public void genericAndDomainElementHiding() {
        FilterEngine e = engine("##.ad-banner", "site.com##.popup", "a.com,~b.com##.x");
        assertTrue(e.genericCss().contains(".ad-banner{display:none!important}"));
        assertFalse(e.genericCss().contains(".popup"));
        assertTrue(e.cssFor("site.com").contains(".popup{display:none!important}"));
        assertTrue(e.cssFor("www.site.com").contains(".popup"));
        assertFalse(e.cssFor("other.com").contains(".popup"));
        assertTrue(e.cssFor("a.com").contains(".x{"));
        assertFalse(e.cssFor("b.com").contains(".x{"));
        assertEquals(3, e.cosmeticRules());
    }

    @Test public void proceduralSelectorsAndScriptletsAreSkipped() {
        FilterEngine e = engine("##div:has-text(Advertisement)", "##+js(aopr, popunder)", "site.com##+js(nowoif)",
                "site.com##.x:xpath(//div)", "##^script:has-text(ads)", "site.com#@#.ok", "site.com#?#.a:-abp-has(.b)");
        assertEquals(0, e.cosmeticRules());
        assertEquals("", e.genericCss());
    }

    // ---- helpers ----

    @Test public void siteIsTheRegistrableDomain() {
        assertEquals("example.com", FilterEngine.site("www.example.com"));
        assertEquals("example.co.uk", FilterEngine.site("a.b.example.co.uk"));
        assertEquals("10.0.0.1", FilterEngine.site("10.0.0.1"));
        assertEquals("localhost", FilterEngine.site("localhost"));
    }

    @Test public void requestTypeIsGuessedFromTheMainFrameFlagAcceptHeaderAndExtension() {
        assertEquals(Type.DOCUMENT, FilterEngine.guessType("https://h.com/x.js", true, null));
        assertEquals(Type.SCRIPT, FilterEngine.guessType("https://h.com/x.js?v=2", false, "*/*"));
        assertEquals(Type.STYLESHEET, FilterEngine.guessType("https://h.com/x", false, "text/css,*/*;q=0.1"));
        assertEquals(Type.IMAGE, FilterEngine.guessType("https://h.com/x", false, "image/avif,image/webp,*/*"));
        assertEquals(Type.IMAGE, FilterEngine.guessType("https://h.com/x.PNG", false, null));
        assertEquals(Type.FONT, FilterEngine.guessType("https://h.com/f.woff2", false, null));
        assertEquals(Type.MEDIA, FilterEngine.guessType("https://h.com/v/seg.ts", false, null));
        assertEquals(Type.OTHER, FilterEngine.guessType("https://h.com/api", false, "*/*"));
    }
}
