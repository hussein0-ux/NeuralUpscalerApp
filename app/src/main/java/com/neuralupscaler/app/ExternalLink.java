package com.neuralupscaler.app;

import java.util.ArrayList;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Locale;
import java.util.Map;

/** Reads what other apps send us: a link inside shared text, and the "headers" extra external players understand. Free of Android. */
public final class ExternalLink {
    private ExternalLink() {}

    /** The video link if the text holds one, otherwise the first web link, otherwise null. */
    public static String firstUrl(String text) {
        if (text == null) return null;
        List<String> links = new ArrayList<>();
        for (String word : text.split("\\s+")) {
            String link = linkIn(word);
            if (link != null) links.add(link);
        }
        for (String link : links) if (MediaPick.isManifest(link) || MediaPick.isFile(link)) return link;
        return links.isEmpty() ? null : links.get(0);
    }

    private static String linkIn(String word) {
        String lower = word.toLowerCase(Locale.ROOT);
        int start = lower.indexOf("http://");
        int secure = lower.indexOf("https://");
        if (start < 0 || (secure >= 0 && secure < start)) start = secure;
        if (start < 0) return null;
        String link = word.substring(start);
        while (!link.isEmpty() && trailingNotPartOfLink(link)) link = link.substring(0, link.length() - 1);
        return link.length() > "https://".length() ? link : null;
    }

    private static boolean trailingNotPartOfLink(String link) {
        char last = link.charAt(link.length() - 1);
        if (".,;:!?'\">]}".indexOf(last) >= 0) return true;
        return last == ')' && count(link, ')') > count(link, '(');   // keep the bracket in .../Foo_(bar)
    }

    private static int count(String text, char c) {
        int n = 0;
        for (int i = 0; i < text.length(); i++) if (text.charAt(i) == c) n++;
        return n;
    }

    /** [pairs] is name, value, name, value ... as MX Player and VLC send it. Entries with line breaks are dropped. */
    public static Map<String, String> headers(String[] pairs) {
        Map<String, String> map = new LinkedHashMap<>();
        if (pairs == null) return map;
        for (int i = 0; i + 1 < pairs.length; i += 2) {
            String name = pairs[i] == null ? "" : pairs[i].trim();
            String value = pairs[i + 1] == null ? "" : pairs[i + 1].trim();
            if (name.isEmpty() || hasLineBreak(name) || hasLineBreak(value)) continue;
            map.put(name, value);
        }
        return map;
    }

    private static boolean hasLineBreak(String s) { return s.indexOf('\r') >= 0 || s.indexOf('\n') >= 0; }
}
