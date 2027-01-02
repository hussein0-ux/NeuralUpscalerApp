package com.neuralupscaler.app;

import java.util.ArrayList;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Locale;
import java.util.Map;
import java.util.regex.Matcher;
import java.util.regex.Pattern;

/**
 * Reads an ONNX Runtime profile (one JSON event per line) and says how long ran on the NPU and on the CPU, and which
 * operators were slowest. ONNX Runtime moves unsupported operators to the CPU silently; this makes it visible.
 */
public final class ProfileSummary {
    private ProfileSummary() {}

    private static final Pattern DUR = Pattern.compile("\"dur\"\\s*:\\s*(\\d+)");
    private static final Pattern OP = Pattern.compile("\"op_name\"\\s*:\\s*\"([^\"]+)\"");
    private static final Pattern PROVIDER = Pattern.compile("\"provider\"\\s*:\\s*\"([^\"]+)\"");

    public static String of(String profile, int runs) {
        Map<String, Double> byOp = new LinkedHashMap<>();
        double npu = 0, cpu = 0;
        for (String line : profile.split("\n")) {
            if (!line.contains("_kernel_time")) continue;
            Matcher d = DUR.matcher(line), o = OP.matcher(line), p = PROVIDER.matcher(line);
            if (!d.find() || !o.find()) continue;
            final double ms = Long.parseLong(d.group(1)) / 1000.0 / Math.max(1, runs);
            final boolean onNpu = p.find() && p.group(1).startsWith("QNN");
            if (onNpu) npu += ms; else cpu += ms;
            final String op = o.group(1).startsWith("QNN") ? "QNN graph" : o.group(1);
            byOp.merge(op + (onNpu ? " (NPU)" : " (CPU)"), ms, Double::sum);
        }
        if (byOp.isEmpty()) return "No per-operator timings in the profile";
        List<Map.Entry<String, Double>> top = new ArrayList<>(byOp.entrySet());
        top.sort((a, b) -> Double.compare(b.getValue(), a.getValue()));
        StringBuilder s = new StringBuilder(String.format(Locale.US, "Per frame: NPU %.1f ms, CPU %.1f ms", npu, cpu));
        for (Map.Entry<String, Double> e : top.subList(0, Math.min(5, top.size())))
            s.append(String.format(Locale.US, "\n  %s %.1f ms", e.getKey(), e.getValue()));
        return s.toString();
    }
}
