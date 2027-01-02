package com.neuralupscaler.app;

import static org.junit.Assert.assertEquals;
import static org.junit.Assert.assertTrue;

import org.junit.Test;

public class ProfileSummaryTest {
    // Shape copied from a real ONNX Runtime profile: one event per line, sizes nested inside args.
    private static String node(String name, long dur, String op, String provider) {
        return "{\"cat\" : \"Node\",\"pid\" :1,\"tid\" :1,\"dur\" :" + dur + ",\"ts\" :5,\"ph\" : \"X\",\"name\" :\"" + name
                + "_kernel_time\",\"args\" : {\"input_type_shape\" : [{\"float\":[1,3,4,4]}],\"provider\" : \"" + provider
                + "\",\"op_name\" : \"" + op + "\",\"output_size\" : \"12\"}},\n";
    }

    private static final String PROFILE = "[\n"
            + "{\"cat\" : \"Session\",\"pid\" :1,\"tid\" :1,\"dur\" :900000,\"ts\" :1,\"ph\" : \"X\",\"name\" :\"model_loading_uri\",\"args\" : {}},\n"
            + node("qnn", 9000, "QNNExecutionProvider_QNN_0", "QNNExecutionProvider")
            + node("qnn", 11000, "QNNExecutionProvider_QNN_0", "QNNExecutionProvider")
            + node("Resize_17", 40000, "Resize", "CPUExecutionProvider")
            + node("Resize_17", 42000, "Resize", "CPUExecutionProvider")
            + node("Cast_0", 2000, "Cast", "CPUExecutionProvider")
            + node("Cast_0", 2000, "Cast", "CPUExecutionProvider")
            + "]\n";

    @Test public void totalsPerProviderAndSlowestOpsPerRun() {
        String s = ProfileSummary.of(PROFILE, 2);
        assertTrue(s, s.contains("NPU 10.0 ms, CPU 43.0 ms"));
        assertTrue(s, s.indexOf("Resize (CPU) 41.0") >= 0);
        assertTrue(s, s.indexOf("Resize (CPU)") < s.indexOf("QNN graph (NPU) 10.0"));
        assertTrue(s, s.indexOf("QNN graph (NPU)") < s.indexOf("Cast (CPU) 2.0"));
        assertTrue("session events are not nodes", !s.contains("900"));
    }

    @Test public void onlyTheSlowestFiveAreListed() {
        StringBuilder p = new StringBuilder();
        for (int i = 1; i <= 8; i++) p.append(node("n" + i, i * 1000, "Op" + i, "CPUExecutionProvider"));
        String s = ProfileSummary.of(p.toString(), 1);
        assertTrue(s.contains("Op8") && s.contains("Op4"));
        assertTrue(!s.contains("Op3 "));
    }

    @Test public void emptyProfileSaysSo() {
        assertEquals("No per-operator timings in the profile", ProfileSummary.of("[]", 1));
    }
}
