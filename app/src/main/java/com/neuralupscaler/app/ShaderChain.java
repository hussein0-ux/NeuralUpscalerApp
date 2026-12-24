package com.neuralupscaler.app;

import android.content.Context;
import android.opengl.GLES20;
import android.opengl.GLES30;
import android.opengl.GLES31;
import java.io.ByteArrayOutputStream;
import java.io.InputStream;
import java.nio.charset.StandardCharsets;
import java.util.ArrayList;
import java.util.HashMap;
import java.util.List;
import java.util.Map;

/**
 * Runs the bundled mpv shaders (ArtCNN, Anime4K) on the GL thread. All planes are RGBA16F textures stored top row
 * first, like the renderer's source frame. Parsing, sizing and GLSL translation live in {@link MpvShader}.
 * Throws IllegalStateException with a readable reason when a shader cannot run; the renderer then falls back to GSR.
 */
final class ShaderChain {
    static final int ARTCNN = 1, ANIME4K = 2;

    /** Where the result is: a texture and its size. */
    static final class Out {
        final int tex, w, h;
        Out(int tex, int w, int h) { this.tex = tex; this.w = w; this.h = h; }
    }

    private final int preset;
    private final String plane;                                   // LUMA or MAIN
    private final List<List<MpvShader.Pass>> files = new ArrayList<>();
    private final List<List<MpvShader.Step>> plans = new ArrayList<>();
    private final Map<String, Integer> programs = new HashMap<>();
    private final Map<String, int[]> textures = new HashMap<>();  // key -> {tex, w, h}
    private int planW, planH, planOutW, planOutH;
    private int fbo, lumaProg, mergeProg;

    ShaderChain(Context ctx, int preset) {
        this.preset = preset;
        final String[] names = preset == ARTCNN ? new String[]{"ArtCNN_C4F16.glsl"}
                : new String[]{"Anime4K_Restore_CNN_M.glsl", "Anime4K_Upscale_CNN_x2_M.glsl"};
        plane = preset == ARTCNN ? "LUMA" : "MAIN";
        try {
            for (String n : names) files.add(MpvShader.parse(asset(ctx, "shaders/" + n)));
        } catch (Exception e) {
            throw new IllegalStateException("Could not load shader: " + e.getMessage());
        }
    }

    int preset() { return preset; }

    int passCount() { int n = 0; for (List<MpvShader.Step> p : plans) n += p.size(); return n; }

    /**
     * @param src the source frame (w x h) and outW x outH the size on screen
     * @return the upscaled texture, or the source itself when the screen is too small for the shader to apply
     */
    Out run(int src, int w, int h, int outW, int outH) {
        if (w != planW || h != planH || outW != planOutW || outH != planOutH) replan(w, h, outW, outH);
        if (passCount() == 0) return new Out(src, w, h);
        while (GLES20.glGetError() != GLES20.GL_NO_ERROR) { /* start clean */ }
        if (fbo == 0) { int[] f = new int[1]; GLES20.glGenFramebuffers(1, f, 0); fbo = f[0]; }

        Out current = new Out(src, w, h);
        if (plane.equals("LUMA")) {
            if (lumaProg == 0) lumaProg = fragmentProgram(MpvShader.LUMA_FRAG);
            current = texture("luma", w, h);
            draw(lumaProg, current, new String[]{"uRgb"}, new int[]{src});
        }
        for (int f = 0; f < plans.size(); f++) {
            Map<String, Out> planes = new HashMap<>();
            planes.put(plane, current);
            for (int i = 0; i < plans.get(f).size(); i++) {
                MpvShader.Step s = plans.get(f).get(i);
                current = step(f + "." + i, s, planes);
                planes.put(s.save, current);
            }
            current = planes.get(plane);
        }
        if (plane.equals("LUMA")) {
            if (mergeProg == 0) mergeProg = fragmentProgram(MpvShader.MERGE_FRAG);
            Out merged = texture("merged", current.w, current.h);
            draw(mergeProg, merged, new String[]{"uRgb", "uLuma"}, new int[]{src, current.tex});
            current = merged;
        }
        GLES20.glBindFramebuffer(GLES20.GL_FRAMEBUFFER, 0);
        GLES20.glActiveTexture(GLES20.GL_TEXTURE0);
        final int err = GLES20.glGetError();
        if (err != GLES20.GL_NO_ERROR) throw new IllegalStateException("GPU error 0x" + Integer.toHexString(err));
        return current;
    }

    private void replan(int w, int h, int outW, int outH) {
        deleteTextures();
        deletePrograms();   // step numbering can change with the sizes
        plans.clear();
        int pw = w, ph = h;
        for (List<MpvShader.Pass> passes : files) {
            List<MpvShader.Step> plan = MpvShader.plan(passes, plane, pw, ph, outW, outH);
            plans.add(plan);
            for (MpvShader.Step s : plan) if (s.save.equals(plane)) { pw = s.w; ph = s.h; }
        }
        planW = w; planH = h; planOutW = outW; planOutH = outH;
    }

    private Out step(String key, MpvShader.Step s, Map<String, Out> planes) {
        Integer prog = programs.get(key);
        if (prog == null) {
            prog = s.pass.compute != null ? link(compile(GLES31.GL_COMPUTE_SHADER, MpvShader.glsl(s)))
                    : fragmentProgram(MpvShader.glsl(s));
            programs.put(key, prog);
        }
        GLES20.glUseProgram(prog);
        for (int u = 0; u < s.binds.length; u++) {
            final String n = s.pass.binds.get(u);
            final Out in = planes.get(s.binds[u]);
            GLES20.glActiveTexture(GLES20.GL_TEXTURE0 + u);
            GLES20.glBindTexture(GLES20.GL_TEXTURE_2D, in.tex);
            GLES20.glUniform1i(GLES20.glGetUniformLocation(prog, n + "_raw"), u);
            GLES20.glUniform2f(GLES20.glGetUniformLocation(prog, n + "_size"), in.w, in.h);
            GLES20.glUniform2f(GLES20.glGetUniformLocation(prog, n + "_pt"), 1f / in.w, 1f / in.h);
        }
        final Out out = texture(key, s.w, s.h);
        if (s.pass.compute != null) {
            GLES20.glUniform2f(GLES20.glGetUniformLocation(prog, "out_size"), s.w, s.h);
            GLES31.glBindImageTexture(0, out.tex, 0, false, 0, GLES31.GL_WRITE_ONLY, GLES30.GL_RGBA16F);
            GLES31.glDispatchCompute((s.w + s.pass.compute[0] - 1) / s.pass.compute[0], (s.h + s.pass.compute[1] - 1) / s.pass.compute[1], 1);
            GLES31.glMemoryBarrier(GLES31.GL_SHADER_IMAGE_ACCESS_BARRIER_BIT | GLES31.GL_TEXTURE_FETCH_BARRIER_BIT | GLES31.GL_FRAMEBUFFER_BARRIER_BIT);
        } else {
            target(out);
            GLES20.glDrawArrays(GLES20.GL_TRIANGLES, 0, 3);
        }
        return out;
    }

    private void draw(int prog, Out out, String[] names, int[] texs) {
        GLES20.glUseProgram(prog);
        for (int u = 0; u < names.length; u++) {
            GLES20.glActiveTexture(GLES20.GL_TEXTURE0 + u);
            GLES20.glBindTexture(GLES20.GL_TEXTURE_2D, texs[u]);
            GLES20.glUniform1i(GLES20.glGetUniformLocation(prog, names[u]), u);
        }
        target(out);
        GLES20.glDrawArrays(GLES20.GL_TRIANGLES, 0, 3);
    }

    private void target(Out out) {
        GLES20.glBindFramebuffer(GLES20.GL_FRAMEBUFFER, fbo);
        GLES20.glFramebufferTexture2D(GLES20.GL_FRAMEBUFFER, GLES20.GL_COLOR_ATTACHMENT0, GLES20.GL_TEXTURE_2D, out.tex, 0);
        if (GLES20.glCheckFramebufferStatus(GLES20.GL_FRAMEBUFFER) != GLES20.GL_FRAMEBUFFER_COMPLETE)
            throw new IllegalStateException("This GPU cannot draw to 16-bit float textures");
        GLES20.glViewport(0, 0, out.w, out.h);
    }

    private Out texture(String key, int w, int h) {
        int[] t = textures.get(key);
        if (t == null) {
            int[] id = new int[1];
            GLES20.glActiveTexture(GLES20.GL_TEXTURE8);   // don't disturb the units a pass has just bound
            GLES20.glGenTextures(1, id, 0);
            GLES20.glBindTexture(GLES20.GL_TEXTURE_2D, id[0]);
            GLES30.glTexStorage2D(GLES20.GL_TEXTURE_2D, 1, GLES30.GL_RGBA16F, w, h);   // immutable, as image writes require
            GLES20.glTexParameteri(GLES20.GL_TEXTURE_2D, GLES20.GL_TEXTURE_MIN_FILTER, GLES20.GL_LINEAR);
            GLES20.glTexParameteri(GLES20.GL_TEXTURE_2D, GLES20.GL_TEXTURE_MAG_FILTER, GLES20.GL_LINEAR);
            GLES20.glTexParameteri(GLES20.GL_TEXTURE_2D, GLES20.GL_TEXTURE_WRAP_S, GLES20.GL_CLAMP_TO_EDGE);
            GLES20.glTexParameteri(GLES20.GL_TEXTURE_2D, GLES20.GL_TEXTURE_WRAP_T, GLES20.GL_CLAMP_TO_EDGE);
            t = new int[]{id[0], w, h};
            textures.put(key, t);
        }
        return new Out(t[0], t[1], t[2]);
    }

    private static int compile(int type, String src) {
        final int s = GLES20.glCreateShader(type);
        GLES20.glShaderSource(s, src);
        GLES20.glCompileShader(s);
        final int[] ok = new int[1];
        GLES20.glGetShaderiv(s, GLES20.GL_COMPILE_STATUS, ok, 0);
        if (ok[0] == 0) {
            final String log = GLES20.glGetShaderInfoLog(s);
            GLES20.glDeleteShader(s);
            android.util.Log.e("ShaderChain", log);
            throw new IllegalStateException("Shader did not compile on this GPU: " + log.split("\n")[0]);
        }
        return s;
    }

    private static int link(int... shaders) {
        final int p = GLES20.glCreateProgram();
        for (int s : shaders) GLES20.glAttachShader(p, s);
        GLES20.glLinkProgram(p);
        for (int s : shaders) GLES20.glDeleteShader(s);
        final int[] ok = new int[1];
        GLES20.glGetProgramiv(p, GLES20.GL_LINK_STATUS, ok, 0);
        if (ok[0] == 0) {
            final String log = GLES20.glGetProgramInfoLog(p);
            GLES20.glDeleteProgram(p);
            throw new IllegalStateException("Shader did not link on this GPU: " + log.split("\n")[0]);
        }
        return p;
    }

    private static int fragmentProgram(String frag) {
        return link(compile(GLES20.GL_VERTEX_SHADER, MpvShader.VERT), compile(GLES20.GL_FRAGMENT_SHADER, frag));
    }

    private void deleteTextures() {
        for (int[] t : textures.values()) GLES20.glDeleteTextures(1, new int[]{t[0]}, 0);
        textures.clear();
    }

    private void deletePrograms() {
        for (int p : programs.values()) GLES20.glDeleteProgram(p);
        programs.clear();
    }

    /** Frees every GL object. GL thread only; not needed after a lost context. */
    void release() {
        deleteTextures();
        deletePrograms();
        if (lumaProg != 0) GLES20.glDeleteProgram(lumaProg);
        if (mergeProg != 0) GLES20.glDeleteProgram(mergeProg);
        if (fbo != 0) GLES20.glDeleteFramebuffers(1, new int[]{fbo}, 0);
        lumaProg = 0; mergeProg = 0; fbo = 0; planW = 0;
    }

    private static String asset(Context ctx, String name) throws Exception {
        try (InputStream in = ctx.getAssets().open(name)) {
            ByteArrayOutputStream bos = new ByteArrayOutputStream();
            byte[] buf = new byte[8192];
            int n;
            while ((n = in.read(buf)) > 0) bos.write(buf, 0, n);
            return new String(bos.toByteArray(), StandardCharsets.UTF_8);
        }
    }
}
