package com.neuralupscaler.app;

import java.util.ArrayList;
import java.util.Arrays;
import java.util.HashMap;
import java.util.HashSet;
import java.util.List;
import java.util.Locale;
import java.util.Map;
import java.util.Set;

/**
 * Ad blocking from EasyList / uBlock Origin style filter lists. Free of Android so it can be unit tested.
 *
 * Supported: network rules (||host^, |anchors, *, ^, @@ exceptions, $third-party, $type, $domain=, $important) and
 * plain element hiding (##selector, domain##selector). Everything else is skipped, never guessed: regex rules, procedural
 * selectors, scriptlets, and options such as redirect=, removeparam= and csp=.
 */
public final class FilterEngine {
    public enum Type { DOCUMENT, SUBDOCUMENT, SCRIPT, IMAGE, STYLESHEET, XHR, MEDIA, FONT, PING, OTHER }

    private static final int ALL_TYPES = (1 << Type.values().length) - 1;
    private static final int DEFAULT_TYPES = ALL_TYPES & ~(1 << Type.DOCUMENT.ordinal());   // no type option: everything but page loads

    private final Index blocks = new Index(), exceptions = new Index();
    private final StringBuilder generic = new StringBuilder();
    private final Map<String, List<CosmeticRule>> byDomain = new HashMap<>();
    private int networkCount, cosmeticCount;

    // ---- building ---------------------------------------------------------------------------

    public static FilterEngine parse(Iterable<String> lines) {
        FilterEngine engine = new FilterEngine();
        for (String line : lines) engine.add(line);
        return engine;
    }

    public int networkRules() { return networkCount; }

    public int cosmeticRules() { return cosmeticCount; }

    /** Adds one line of a filter list. Lines this engine cannot use are ignored. */
    public void add(String raw) {
        String line = raw.trim();
        if (line.isEmpty() || line.startsWith("!") || line.startsWith("[")) return;
        if (line.contains("#@#") || line.contains("#?#") || line.contains("#$#") || line.contains("#%#")) return;
        int hide = line.indexOf("##");
        if (hide >= 0) { addCosmetic(line.substring(0, hide), line.substring(hide + 2)); return; }
        addNetwork(line);
    }

    private static final String[] PROCEDURAL = {"+js(", ":has-text(", ":xpath(", ":matches-css", ":matches-path", ":min-text-length",
            ":-abp-", ":contains(", ":upward(", ":remove(", ":style(", ":watch-attr", ":others(", ":nth-ancestor", ":matches-media", ":not(:"};

    private void addCosmetic(String domains, String selector) {
        selector = selector.trim();
        if (selector.isEmpty() || selector.startsWith("^") || selector.contains("{") || selector.contains("}")) return;
        for (String marker : PROCEDURAL) if (selector.contains(marker)) return;
        String css = selector + "{display:none!important}\n";
        List<String> include = new ArrayList<>(), exclude = new ArrayList<>();
        for (String d : domains.split(",")) {
            d = d.trim().toLowerCase(Locale.ROOT);
            if (d.isEmpty()) continue;
            if (d.startsWith("~")) exclude.add(d.substring(1)); else include.add(d);
        }
        cosmeticCount++;
        if (include.isEmpty()) { generic.append(css); return; }   // exclusions on generic rules are not applied
        CosmeticRule rule = new CosmeticRule(css, exclude);
        for (String d : include) {
            List<CosmeticRule> list = byDomain.get(d);
            if (list == null) byDomain.put(d, list = new ArrayList<>());
            list.add(rule);
        }
    }

    private void addNetwork(String line) {
        boolean exception = line.startsWith("@@");
        if (exception) line = line.substring(2);
        String options = "";
        int dollar = line.lastIndexOf('$');
        if (dollar >= 0) { options = line.substring(dollar + 1); line = line.substring(0, dollar); }
        if (line.isEmpty() || (line.startsWith("/") && line.endsWith("/") && line.length() > 1)) return;   // regex rules are skipped
        Rule rule = Rule.build(line.toLowerCase(Locale.ROOT), options, exception);
        if (rule == null) return;
        networkCount++;
        (exception ? exceptions : blocks).add(rule);
    }

    // ---- asking -----------------------------------------------------------------------------

    /** [pageHost] is null for a page load itself. */
    public boolean shouldBlock(String url, String pageHost, Type type) {
        Request request = new Request(url, pageHost, type);
        if (blocks.find(request, true)) return true;
        if (exceptions.find(request, false)) return false;
        return blocks.find(request, false);
    }

    /** Element hiding that applies to every site. */
    public String genericCss() { return generic.toString(); }

    /** Element hiding written for this site (and its parent domains). */
    public String cssFor(String host) {
        StringBuilder css = new StringBuilder();
        for (String h = host == null ? null : host.toLowerCase(Locale.ROOT); h != null; h = parent(h)) {
            List<CosmeticRule> list = byDomain.get(h);
            if (list == null) continue;
            for (CosmeticRule rule : list) if (!rule.excludedOn(host)) css.append(rule.css);
        }
        return css.toString();
    }

    // ---- helpers ----------------------------------------------------------------------------

    private static final Set<String> SECOND_LEVEL = new HashSet<>(Arrays.asList("co", "com", "org", "net", "gov", "edu", "ac", "or", "ne", "go"));

    /** Approximate registrable domain (a short built-in rule for two-part suffixes such as co.uk, not the full public suffix list). */
    public static String site(String host) {
        if (host == null) return null;
        String[] labels = host.toLowerCase(Locale.ROOT).split("\\.");
        if (labels.length <= 2 || host.matches("[0-9.]+") || host.contains(":")) return host.toLowerCase(Locale.ROOT);
        int take = (labels[labels.length - 1].length() == 2 && SECOND_LEVEL.contains(labels[labels.length - 2])) ? 3 : 2;
        StringBuilder out = new StringBuilder();
        for (int i = labels.length - take; i < labels.length; i++) out.append(out.length() > 0 ? "." : "").append(labels[i]);
        return out.toString();
    }

    /** WebView does not say what a request is for, so this is a guess from the page-load flag, the Accept header and the file name. */
    public static Type guessType(String url, boolean mainFrame, String accept) {
        if (mainFrame) return Type.DOCUMENT;
        String path = url.toLowerCase(Locale.ROOT);
        int cut = path.indexOf('?');
        if (cut >= 0) path = path.substring(0, cut);
        String a = accept == null ? "" : accept.toLowerCase(Locale.ROOT);
        if (a.startsWith("text/css")) return Type.STYLESHEET;
        if (a.startsWith("image/")) return Type.IMAGE;
        if (path.endsWith(".js") || path.endsWith(".mjs")) return Type.SCRIPT;
        if (path.endsWith(".css")) return Type.STYLESHEET;
        for (String e : new String[]{".png", ".jpg", ".jpeg", ".gif", ".webp", ".svg", ".ico", ".avif", ".bmp"}) if (path.endsWith(e)) return Type.IMAGE;
        for (String e : new String[]{".woff", ".woff2", ".ttf", ".otf", ".eot"}) if (path.endsWith(e)) return Type.FONT;
        for (String e : new String[]{".mp4", ".webm", ".m3u8", ".mpd", ".ts", ".m4s", ".mp3", ".aac", ".m4a"}) if (path.endsWith(e)) return Type.MEDIA;
        return Type.OTHER;
    }

    private static String parent(String host) {
        int dot = host.indexOf('.');
        return dot < 0 || dot == host.length() - 1 ? null : host.substring(dot + 1);
    }

    private static boolean domainMatches(String host, String domain) {
        return host.equals(domain) || host.endsWith("." + domain);
    }

    private static boolean isAlnum(char c) { return (c >= 'a' && c <= 'z') || (c >= '0' && c <= '9'); }

    // ---- internals --------------------------------------------------------------------------

    private static final class CosmeticRule {
        final String css;
        final List<String> excluded;
        CosmeticRule(String css, List<String> excluded) { this.css = css; this.excluded = excluded; }
        boolean excludedOn(String host) {
            for (String d : excluded) if (domainMatches(host.toLowerCase(Locale.ROOT), d)) return true;
            return false;
        }
    }

    /** One request being checked, with the URL pieces worked out once. */
    private static final class Request {
        final String url;
        final String host;
        final int hostStart, hostEnd;
        final String page;
        final boolean thirdParty;
        final Type type;

        Request(String url, String pageHost, Type type) {
            this.url = url.toLowerCase(Locale.ROOT);
            int scheme = this.url.indexOf("://");
            int start = scheme < 0 ? 0 : scheme + 3, end = this.url.length();
            for (int i = start; i < this.url.length(); i++) {
                char c = this.url.charAt(i);
                if (c == '/' || c == '?' || c == '#' || c == ':') { end = i; break; }
            }
            hostStart = start;
            hostEnd = end;
            host = this.url.substring(start, end);
            page = pageHost == null ? null : pageHost.toLowerCase(Locale.ROOT);
            thirdParty = page != null && !site(page).equals(site(host));
            this.type = type;
        }
    }

    private static final class Index {
        final Map<String, List<Rule>> byHost = new HashMap<>(), byToken = new HashMap<>();
        final List<Rule> other = new ArrayList<>();

        void add(Rule rule) {
            if (rule.hostKey != null) put(byHost, rule.hostKey, rule);
            else if (rule.token != null) put(byToken, rule.token, rule);
            else other.add(rule);
        }

        private static void put(Map<String, List<Rule>> map, String key, Rule rule) {
            List<Rule> list = map.get(key);
            if (list == null) map.put(key, list = new ArrayList<>());
            list.add(rule);
        }

        boolean find(Request r, boolean importantOnly) {
            for (String h = r.host; h != null; h = parent(h)) if (any(byHost.get(h), r, importantOnly)) return true;
            int i = 0, n = r.url.length(), tokens = 0;
            while (i < n && tokens < 80) {
                while (i < n && !isAlnum(r.url.charAt(i))) i++;
                int s = i;
                while (i < n && isAlnum(r.url.charAt(i))) i++;
                if (i - s >= 3) { tokens++; if (any(byToken.get(r.url.substring(s, i)), r, importantOnly)) return true; }
            }
            return any(other, r, importantOnly);
        }

        private static boolean any(List<Rule> rules, Request r, boolean importantOnly) {
            if (rules == null) return false;
            for (Rule rule : rules) if ((!importantOnly || rule.important) && rule.matches(r)) return true;
            return false;
        }
    }

    private static final class Rule {
        String[] parts;
        boolean hostAnchor, startAnchor, endAnchor, important;
        Boolean thirdParty;
        int typeMask = DEFAULT_TYPES;
        String[] includeDomains = new String[0], excludeDomains = new String[0];
        String hostKey, token;

        static Rule build(String pattern, String options, boolean exception) {
            Rule rule = new Rule();
            if (!rule.readOptions(options)) return null;
            if (pattern.startsWith("||")) { rule.hostAnchor = true; pattern = pattern.substring(2); }
            else if (pattern.startsWith("|")) { rule.startAnchor = true; pattern = pattern.substring(1); }
            if (pattern.endsWith("|")) { rule.endAnchor = true; pattern = pattern.substring(0, pattern.length() - 1); }
            if (pattern.isEmpty() && !rule.hasConstraint()) return null;   // a rule that would match every request is never wanted
            rule.parts = pattern.split("\\*", -1);
            if (rule.hostAnchor) rule.hostKey = hostKey(pattern);
            if (rule.hostKey == null) rule.token = token(pattern, rule.hostAnchor || rule.startAnchor, rule.endAnchor);
            return rule;
        }

        private boolean hasConstraint() { return thirdParty != null || typeMask != DEFAULT_TYPES || includeDomains.length > 0; }

        private boolean readOptions(String options) {
            if (options.isEmpty()) return true;
            int positive = 0, negative = 0;
            List<String> include = new ArrayList<>(), exclude = new ArrayList<>();
            for (String option : options.split(",")) {
                String name = option.trim();
                if (name.isEmpty()) continue;
                boolean not = name.startsWith("~");
                if (not) name = name.substring(1);
                String value = null;
                int eq = name.indexOf('=');
                if (eq >= 0) { value = name.substring(eq + 1); name = name.substring(0, eq); }
                switch (name) {
                    case "third-party": case "3p": thirdParty = !not; break;
                    case "first-party": case "1p": thirdParty = not; break;
                    case "important": important = true; break;
                    case "match-case": break;
                    case "domain":
                        if (value == null) return false;
                        for (String d : value.split("\\|")) {
                            if (d.isEmpty()) continue;
                            if (d.startsWith("~")) exclude.add(d.substring(1)); else include.add(d);
                        }
                        break;
                    default: {
                        int mask = typeMask(name);
                        if (mask == 0) return false;   // an option we cannot honour: skip the whole rule
                        if (not) negative |= mask; else positive |= mask;
                    }
                }
            }
            if (positive != 0 || negative != 0) typeMask = ((positive != 0 ? positive : DEFAULT_TYPES) & ~negative);
            if (typeMask == 0) return false;
            includeDomains = include.toArray(new String[0]);
            excludeDomains = exclude.toArray(new String[0]);
            return true;
        }

        private static int typeMask(String name) {
            switch (name) {
                case "document": case "doc": return 1 << Type.DOCUMENT.ordinal();
                case "subdocument": case "frame": return 1 << Type.SUBDOCUMENT.ordinal();
                case "script": return 1 << Type.SCRIPT.ordinal();
                case "image": return 1 << Type.IMAGE.ordinal();
                case "stylesheet": case "css": return 1 << Type.STYLESHEET.ordinal();
                case "xmlhttprequest": case "xhr": return 1 << Type.XHR.ordinal();
                case "media": return 1 << Type.MEDIA.ordinal();
                case "font": return 1 << Type.FONT.ordinal();
                case "ping": return 1 << Type.PING.ordinal();
                case "other": case "object": return 1 << Type.OTHER.ordinal();
                case "all": return ALL_TYPES;
                default: return 0;   // popup, websocket, redirect=, removeparam=, csp=, badfilter and the rest
            }
        }

        /** "||ads.example.com^/x" gives "ads.example.com"; null when the host part is not a plain host. */
        private static String hostKey(String pattern) {
            int end = 0;
            while (end < pattern.length() && (isAlnum(pattern.charAt(end)) || pattern.charAt(end) == '.' || pattern.charAt(end) == '-')) end++;
            if (end == 0) return null;
            if (end == pattern.length()) return pattern.substring(0, end);
            char next = pattern.charAt(end);
            return next == '^' || next == '/' || next == ':' || next == '?' ? pattern.substring(0, end) : null;
        }

        /** Longest run of letters and digits that must appear as a whole word in any URL this rule matches; null if none is certain. */
        private static String token(String pattern, boolean startBound, boolean endBound) {
            String best = null;
            int i = 0, n = pattern.length();
            while (i < n) {
                if (!isAlnum(pattern.charAt(i))) { i++; continue; }
                int s = i;
                while (i < n && isAlnum(pattern.charAt(i))) i++;
                boolean left = s > 0 ? pattern.charAt(s - 1) != '*' : startBound;
                boolean right = i < n ? pattern.charAt(i) != '*' : endBound;
                if (left && right && i - s >= 3 && (best == null || i - s > best.length())) best = pattern.substring(s, i);
            }
            return best;
        }

        boolean matches(Request r) {
            if ((typeMask & (1 << r.type.ordinal())) == 0) return false;
            if (thirdParty != null && r.page != null && thirdParty != r.thirdParty) return false;
            if (thirdParty != null && r.page == null) return false;
            if (includeDomains.length > 0 || excludeDomains.length > 0) {
                String page = r.page != null ? r.page : r.host;
                for (String d : excludeDomains) if (domainMatches(page, d)) return false;
                if (includeDomains.length > 0) {
                    boolean in = false;
                    for (String d : includeDomains) if (domainMatches(page, d)) in = true;
                    if (!in) return false;
                }
            }
            return matchesUrl(r);
        }

        private boolean matchesUrl(Request r) {
            String url = r.url;
            if (hostAnchor) {
                if (tryFrom(url, r.hostStart)) return true;
                for (int i = r.hostStart; i < r.hostEnd; i++) if (url.charAt(i) == '.' && tryFrom(url, i + 1)) return true;
                return false;
            }
            if (startAnchor) return tryFrom(url, 0);
            if (parts[0].isEmpty()) return tryFrom(url, 0);   // begins with *, so the start is free
            for (int i = 0; i <= url.length(); i++) if (tryFrom(url, i)) return true;
            return false;
        }

        /** Does the pattern match with its first part placed exactly at [start]? */
        private boolean tryFrom(String url, int start) {
            int pos = matchAt(url, parts[0], start);
            if (pos < 0) return false;
            if (parts.length == 1) return !endAnchor || pos == url.length();
            for (int p = 1; p < parts.length; p++) {
                boolean last = p == parts.length - 1;
                pos = find(url, parts[p], pos, last && endAnchor);
                if (pos < 0) return false;
            }
            return true;
        }

        private static int find(String url, String part, int from, boolean mustEndAtEnd) {
            if (part.isEmpty()) return mustEndAtEnd ? url.length() : from;
            for (int i = from; i <= url.length(); i++) {
                int end = matchAt(url, part, i);
                if (end >= 0 && (!mustEndAtEnd || end == url.length())) return end;
            }
            return -1;
        }

        /** Matches [part] at [at]; "^" is any separator character, or the end of the address. Returns where the match ended, or -1. */
        private static int matchAt(String url, String part, int at) {
            for (int i = 0; i < part.length(); i++) {
                char c = part.charAt(i);
                if (c == '^') {
                    if (at == url.length()) continue;
                    char u = url.charAt(at);
                    if (isAlnum(u) || u == '_' || u == '-' || u == '.' || u == '%') return -1;
                    at++;
                } else {
                    if (at >= url.length() || url.charAt(at) != c) return -1;
                    at++;
                }
            }
            return at;
        }
    }
}
