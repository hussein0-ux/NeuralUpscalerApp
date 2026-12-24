package com.neuralupscaler.app;

import java.util.ArrayList;
import java.util.HashMap;
import java.util.List;
import java.util.Map;

/**
 * Reads mpv "user shader" files (//!HOOK, //!BIND, //!SAVE, //!WIDTH, //!WHEN, //!COMPUTE ...) and turns each pass
 * into OpenGL ES 3.1 source. Pure Java, so it is unit-tested on the JVM. Only the features the bundled
 * ArtCNN and Anime4K files use are supported; anything else is refused by name rather than rendered wrongly.
 */
public final class MpvShader {
    private MpvShader() {}

    public static final class Pass {
        public String desc = "", hook, save, width, height, when, body = "";
        public final List<String> binds = new ArrayList<>();
        public int[] compute;   // block w, block h, thread w, thread h; null for a fragment pass
    }

    /** A pass that will run, with its output size and textures resolved for one video and screen size. */
    public static final class Step {
        public Pass pass;
        public String save;
        public String[] binds;       // plane name to read, per pass.binds
        public int w, h;
    }

    public static List<Pass> parse(String text) {
        List<Pass> out = new ArrayList<>();
        Pass p = null;
        StringBuilder body = new StringBuilder();
        boolean inBody = true;
        for (String line : text.split("\\r?\\n")) {
            if (!line.startsWith("//!")) {
                if (p != null) { body.append(line).append('\n'); inBody = true; }
                continue;
            }
            if (p == null || inBody) {
                if (p != null) { p.body = body.toString(); body.setLength(0); }
                p = new Pass();
                out.add(p);
                inBody = false;
            }
            String s = line.substring(3).trim();
            int sp = s.indexOf(' ');
            String key = sp < 0 ? s : s.substring(0, sp), val = sp < 0 ? "" : s.substring(sp + 1).trim();
            switch (key) {
                case "DESC": p.desc = val; break;
                case "HOOK": p.hook = val; break;
                case "BIND": p.binds.add(val); break;
                case "SAVE": p.save = val; break;
                case "WIDTH": p.width = val; break;
                case "HEIGHT": p.height = val; break;
                case "WHEN": p.when = val; break;
                case "COMPONENTS": break;   // every plane is stored as RGBA16F
                case "COMPUTE": {
                    String[] n = val.split("\\s+");
                    int bw = Integer.parseInt(n[0]), bh = Integer.parseInt(n[1]);
                    p.compute = new int[]{bw, bh, n.length > 3 ? Integer.parseInt(n[2]) : bw, n.length > 3 ? Integer.parseInt(n[3]) : bh};
                    break;
                }
                default: throw new IllegalArgumentException("Unsupported shader directive: " + key);
            }
        }
        if (p != null) p.body = body.toString();
        if (out.isEmpty()) throw new IllegalArgumentException("Not an mpv shader file");
        for (Pass q : out) {
            if (q.hook == null) throw new IllegalArgumentException("Shader pass without //!HOOK: " + q.desc);
            if (q.save == null || q.save.equals("HOOKED")) q.save = q.hook;
        }
        return out;
    }

    /** mpv size and condition expressions, reverse Polish: "OUTPUT.w LUMA.w / 1.3 >". */
    public static float eval(String expr, Map<String, int[]> sizes) {
        float[] st = new float[32];
        int n = 0;
        for (String t : expr.trim().split("\\s+")) {
            if (t.length() == 1 && "+-*/<>=".indexOf(t.charAt(0)) >= 0) {
                float b = st[--n], a = st[--n];
                switch (t.charAt(0)) {
                    case '+': st[n++] = a + b; break;
                    case '-': st[n++] = a - b; break;
                    case '*': st[n++] = a * b; break;
                    case '/': st[n++] = a / b; break;
                    case '<': st[n++] = a < b ? 1 : 0; break;
                    case '>': st[n++] = a > b ? 1 : 0; break;
                    default: st[n++] = a == b ? 1 : 0;
                }
            } else if (t.equals("!")) {
                st[n - 1] = st[n - 1] == 0 ? 1 : 0;
            } else if (t.endsWith(".w") || t.endsWith(".h")) {
                int[] s = sizes.get(t.substring(0, t.length() - 2));
                if (s == null) throw new IllegalArgumentException("Unknown size: " + t);
                st[n++] = t.endsWith(".w") ? s[0] : s[1];
            } else {
                st[n++] = Float.parseFloat(t);
            }
        }
        if (n != 1) throw new IllegalArgumentException("Bad expression: " + expr);
        return st[0];
    }

    /** The passes hooked on {@code plane} that actually run for a srcW x srcH plane shown at outW x outH. */
    public static List<Step> plan(List<Pass> passes, String plane, int srcW, int srcH, int outW, int outH) {
        Map<String, int[]> sizes = new HashMap<>();
        sizes.put(plane, new int[]{srcW, srcH});
        sizes.put("OUTPUT", new int[]{outW, outH});
        List<Step> out = new ArrayList<>();
        for (Pass p : passes) {
            if (!p.hook.equals(plane)) continue;
            sizes.put("HOOKED", sizes.get(plane));
            boolean ready = true;
            String[] binds = new String[p.binds.size()];
            for (int i = 0; i < binds.length; i++) {
                binds[i] = p.binds.get(i).equals("HOOKED") ? plane : p.binds.get(i);
                ready &= sizes.containsKey(binds[i]);
            }
            if (!ready || (p.when != null && eval(p.when, sizes) == 0)) continue;
            Step s = new Step();
            s.pass = p;
            s.save = p.save;
            s.binds = binds;
            int[] hooked = sizes.get(plane);
            s.w = p.width != null ? Math.round(eval(p.width, sizes)) : hooked[0];
            s.h = p.height != null ? Math.round(eval(p.height, sizes)) : hooked[1];
            sizes.put(s.save, new int[]{s.w, s.h});
            out.add(s);
        }
        return out;
    }

    /** Full GLSL ES 3.10 source for one step: a compute shader, or a fragment shader reading "in vec2 vPos". */
    public static String glsl(Step s) {
        Pass p = s.pass;
        boolean cs = p.compute != null;
        StringBuilder g = new StringBuilder("#version 310 es\n");
        g.append("precision highp float;\nprecision highp int;\nprecision highp sampler2D;\n");
        if (cs) {
            g.append("precision highp image2D;\n");
            g.append("layout(local_size_x = ").append(p.compute[2]).append(", local_size_y = ").append(p.compute[3]).append(") in;\n");
            g.append("layout(rgba16f, binding = 0) writeonly uniform highp image2D out_image;\n");
            g.append("uniform vec2 out_size;\n");
        } else {
            g.append("in vec2 vPos;\nlayout(location = 0) out vec4 fragColor;\n");
        }
        for (int i = 0; i < p.binds.size(); i++) {
            String n = p.binds.get(i);
            g.append("uniform highp sampler2D ").append(n).append("_raw;\n");
            g.append("uniform vec2 ").append(n).append("_size;\n");
            g.append("uniform vec2 ").append(n).append("_pt;\n");
            g.append("#define ").append(n).append("_mul 1.0\n");
            g.append("#define ").append(n).append("_pos ")
                    .append(cs ? "((vec2(gl_GlobalInvocationID.xy) + 0.5) / out_size)" : "vPos").append('\n');
            g.append("#define ").append(n).append("_tex(p) (textureLod(").append(n).append("_raw, (p), 0.0))\n");
            g.append("#define ").append(n).append("_texOff(o) (").append(n).append("_tex(")
                    .append(n).append("_pos + ").append(n).append("_pt * vec2(o)))\n");
        }
        for (String line : p.body.split("\n")) {
            if (line.startsWith("#extension")) continue;   // 16-bit float extension: the files fall back to vec4
            // desktop GLSL allows "const float x = <runtime value>", GLSL ES does not
            line = line.replaceFirst("^(\\s+)const ", "$1")
                    .replace("uvec2 local_xy = gl_LocalInvocationID.xy;", "ivec2 local_xy = ivec2(gl_LocalInvocationID.xy);")
                    .replace("for (uint ", "for (int ");   // GLES has no implicit int/uint conversion
            g.append(line).append('\n');
        }
        g.append(cs ? "void main() { hook(); }\n" : "void main() { fragColor = hook(); }\n");
        return g.toString();
    }

    /** Full-screen triangle; vPos (0,0) is the first texel row in memory, so planes are never flipped. */
    public static final String VERT = "#version 310 es\n"
            + "out vec2 vPos;\n"
            + "void main() { vec2 p = vec2((gl_VertexID << 1) & 2, gl_VertexID & 2); vPos = p; gl_Position = vec4(p * 2.0 - 1.0, 0.0, 1.0); }\n";

    /** RGB to the BT.709 luma plane that LUMA-hooked shaders read. */
    public static final String LUMA_FRAG = "#version 310 es\nprecision highp float;\nin vec2 vPos;\nlayout(location = 0) out vec4 fragColor;\n"
            + "uniform highp sampler2D uRgb;\n"
            + "void main() { fragColor = vec4(dot(textureLod(uRgb, vPos, 0.0).rgb, vec3(0.2126, 0.7152, 0.0722)), 0.0, 0.0, 1.0); }\n";

    /** New luma plus the original colour, upsampled bilinearly. */
    public static final String MERGE_FRAG = "#version 310 es\nprecision highp float;\nin vec2 vPos;\nlayout(location = 0) out vec4 fragColor;\n"
            + "uniform highp sampler2D uRgb;\nuniform highp sampler2D uLuma;\n"
            + "void main() {\n    vec3 c = textureLod(uRgb, vPos, 0.0).rgb;\n"
            + "    float d = textureLod(uLuma, vPos, 0.0).r - dot(c, vec3(0.2126, 0.7152, 0.0722));\n"
            + "    fragColor = vec4(clamp(c + d, 0.0, 1.0), 1.0);\n}\n";
}
