package com.neuralupscaler.app;

import static org.junit.Assert.assertEquals;
import static org.junit.Assert.assertNull;
import static org.junit.Assert.assertTrue;
import static org.junit.Assume.assumeTrue;

import java.io.File;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.util.List;
import org.junit.Test;

public class MpvShaderTest {
    private static final String TWO =
            "// licence line\n\n"
            + "//!DESC first\n//!HOOK LUMA\n//!BIND HOOKED\n//!SAVE feat\n//!WIDTH LUMA.w\n//!HEIGHT LUMA.h\n"
            + "//!COMPONENTS 4\n//!WHEN OUTPUT.w LUMA.w / 1.3 > OUTPUT.h LUMA.h / 1.3 > *\n"
            + "vec4 hook() { return HOOKED_tex(HOOKED_pos); }\n\n"
            + "//!DESC second\n//!COMPUTE 24 32 12 16\n//!HOOK LUMA\n//!BIND feat\n//!WIDTH feat.w 2 *\n//!HEIGHT feat.h 2 *\n"
            + "#extension GL_EXT_shader_explicit_arithmetic_types_float16 : enable\n"
            + "void hook() {\n    const float x = feat_tex(feat_pos).x;\n}\n";

    @Test public void splitsPassesAndReadsDirectives() {
        List<MpvShader.Pass> p = MpvShader.parse(TWO);
        assertEquals(2, p.size());
        assertEquals("LUMA", p.get(0).hook);
        assertEquals("feat", p.get(0).save);
        assertNull(p.get(0).compute);
        assertEquals("LUMA", p.get(1).save);                  // no SAVE means overwrite the hooked plane
        assertEquals(24, p.get(1).compute[0]);
        assertEquals(16, p.get(1).compute[3]);
        assertTrue(p.get(0).body.contains("vec4 hook()"));
        assertTrue(!p.get(0).body.contains("//!"));
    }

    @Test(expected = IllegalArgumentException.class) public void unsupportedDirectiveIsRefused() {
        MpvShader.parse("//!HOOK MAIN\n//!TEXTURE lut\nvec4 hook(){return vec4(0);}");
    }

    @Test(expected = IllegalArgumentException.class) public void fileWithoutPassesIsRefused() {
        MpvShader.parse("<!doctype html><html></html>");
    }

    @Test public void reversePolishSizesAndConditions() {
        java.util.Map<String, int[]> s = new java.util.HashMap<>();
        s.put("LUMA", new int[]{720, 400});
        s.put("OUTPUT", new int[]{2592, 1440});
        assertEquals(1440f, MpvShader.eval("LUMA.w 2.0 *", s), 0f);
        assertEquals(1f, MpvShader.eval("OUTPUT.w LUMA.w / 1.3 > OUTPUT.h LUMA.h / 1.3 > *", s), 0f);
        s.put("OUTPUT", new int[]{800, 444});
        assertEquals(0f, MpvShader.eval("OUTPUT.w LUMA.w / 1.3 > OUTPUT.h LUMA.h / 1.3 > *", s), 0f);
    }

    @Test public void planSizesEachPassAndSkipsWhenFalse() {
        List<MpvShader.Pass> p = MpvShader.parse(TWO);
        List<MpvShader.Step> plan = MpvShader.plan(p, "LUMA", 720, 400, 2592, 1440);
        assertEquals(2, plan.size());
        assertEquals(720, plan.get(0).w);
        assertEquals(1440, plan.get(1).w);
        assertEquals(800, plan.get(1).h);
        assertEquals("LUMA", plan.get(0).binds[0]);            // HOOKED resolves to the hooked plane
        // Output barely bigger than the input: the guarded pass is skipped, and so is the pass that needs its texture.
        assertTrue(MpvShader.plan(p, "LUMA", 720, 400, 800, 444).isEmpty());
    }

    @Test public void glslIsValidEsShape() {
        List<MpvShader.Step> plan = MpvShader.plan(MpvShader.parse(TWO), "LUMA", 720, 400, 2592, 1440);
        String f = MpvShader.glsl(plan.get(0));
        assertTrue(f.startsWith("#version 310 es\n"));
        assertTrue(f.contains("uniform highp sampler2D HOOKED_raw;"));
        String c = MpvShader.glsl(plan.get(1));
        assertTrue(c.contains("layout(local_size_x = 12, local_size_y = 16) in;"));
        assertTrue(c.contains("out_image"));
        assertTrue(!c.contains("float16 : enable"));
        assertTrue(c.contains("\n    float x = feat_tex"));      // non-constant initialisers lose "const"
    }

    /** Found by compiling ArtCNN on a real GLES driver: const locals of any type with runtime values. */
    @Test public void runtimeConstLocalsOfAnyTypeAreRelaxedButGlobalsStay() {
        String src = "//!HOOK MAIN\nconst ivec2 ksize = ivec2(3, 3);\nvoid hook() {\n    const uvec2 other_xy = gl_LocalInvocationID.xy;\n"
                + "        const ivec2 input_base = ivec2(local_xy);\n}\n";
        String g = MpvShader.glsl(MpvShader.plan(MpvShader.parse(src), "MAIN", 4, 4, 8, 8).get(0));
        assertTrue(g.contains("\n    uvec2 other_xy ="));
        assertTrue(g.contains("\n        ivec2 input_base ="));
        assertTrue(g.contains("\nconst ivec2 ksize"));
    }

    /** Plain GLES has no int/uint implicit conversions: ArtCNN's uint loops become int loops, no extension needed. */
    @Test public void unsignedLoopCountersBecomeIntWithoutAnyExtension() {
        String src = "//!HOOK MAIN\n//!COMPUTE 8 8\nvoid hook() {\n    const uvec2 local_xy = gl_LocalInvocationID.xy;\n"
                + "    for (uint y = local_xy.y; y < 4; y += 2) {}\n}\n";
        String g = MpvShader.glsl(MpvShader.plan(MpvShader.parse(src), "MAIN", 4, 4, 8, 8).get(0));
        assertTrue(g.contains("ivec2 local_xy = ivec2(gl_LocalInvocationID.xy);"));
        assertTrue(g.contains("for (int y = local_xy.y;"));
        assertTrue(!g.contains("#extension"));
    }

    @Test public void budgetDemotesOnlyWhenConsistentlyTooSlow() {
        ShaderBudget b = new ShaderBudget(36f, 8, 24);
        for (int i = 0; i < 8; i++) assertTrue(!b.add(500f));          // warm-up: compiling and first use are ignored
        for (int i = 0; i < 100; i++) assertTrue(!b.add(i % 24 == 0 ? 90f : 20f));   // one hiccup per window is fine
        boolean tripped = false;
        for (int i = 0; i < 48; i++) tripped |= b.add(45f);
        assertTrue(tripped);
        assertTrue(b.averageMs() > 36f);
        b.reset();
        assertTrue(!b.add(500f));
    }

    /** The bundled shaders must parse and produce a full plan for the user's 720x400 video on a 2592x1440 screen. */
    @Test public void bundledShadersPlanForTheRealCase() throws Exception {
        File dir = new File("app/src/main/assets/shaders");
        assumeTrue(dir.isDirectory());
        for (String[] c : new String[][]{{"ArtCNN_C4F16.glsl", "LUMA"}, {"Anime4K_Restore_CNN_M.glsl", "MAIN"},
                {"Anime4K_Upscale_CNN_x2_M.glsl", "MAIN"}}) {
            String src = new String(Files.readAllBytes(new File(dir, c[0]).toPath()), StandardCharsets.UTF_8);
            List<MpvShader.Step> plan = MpvShader.plan(MpvShader.parse(src), c[1], 720, 400, 2592, 1440);
            assertTrue(c[0], plan.size() >= 8);
            MpvShader.Step last = plan.get(plan.size() - 1);
            assertEquals(c[0], c[1], last.save);
            assertEquals(c[0], c[0].contains("Restore") ? 720 : 1440, last.w);
        }
    }
}
