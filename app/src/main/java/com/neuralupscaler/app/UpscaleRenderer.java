package com.neuralupscaler.app;

import android.content.Context;
import android.graphics.Bitmap;
import android.graphics.SurfaceTexture;
import android.opengl.GLES11Ext;
import android.opengl.GLES20;
import android.opengl.GLES30;
import android.opengl.GLSurfaceView;
import android.opengl.GLUtils;
import android.opengl.Matrix;
import android.util.Log;
import android.view.Surface;

import java.io.ByteArrayOutputStream;
import java.io.InputStream;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.FloatBuffer;
import java.nio.charset.StandardCharsets;
import java.util.concurrent.atomic.AtomicBoolean;
import java.util.regex.Matcher;
import java.util.regex.Pattern;

import javax.microedition.khronos.egl.EGLConfig;
import javax.microedition.khronos.opengles.GL10;

public class UpscaleRenderer implements GLSurfaceView.Renderer, SurfaceTexture.OnFrameAvailableListener {

    public interface Callback {
        void onSurfaceReady(Surface surface);
        void onGlInfo(boolean gsrSupported, String renderer, String gsrError);
    }

    public static final int MODE_BILINEAR = 0, MODE_BICUBIC = 1, MODE_GSR = 2, MODE_NEURAL = 3;
    private static final String TAG = "UpscaleRenderer";

    private static final String OES_VERT = "attribute vec2 aPos;\nattribute vec2 aUv;\nuniform mat4 uTexMat;\nvarying vec2 vUv;\nvoid main() {\n  gl_Position = vec4(aPos, 0.0, 1.0);\n  vUv = (uTexMat * vec4(aUv, 0.0, 1.0)).xy;\n}";
    private static final String OES_FRAG = "#extension GL_OES_EGL_image_external : require\nprecision mediump float;\nvarying vec2 vUv;\nuniform samplerExternalOES uTex;\nvoid main() { gl_FragColor = texture2D(uTex, vUv); }";
    private static final String UP_VERT_BODY = "layout(location = 0) in vec2 aPos;\nlayout(location = 1) in vec2 aUv;\nout highp vec4 in_TEXCOORD0;\nvoid main() {\n  gl_Position = vec4(aPos, 0.0, 1.0);\n  in_TEXCOORD0 = vec4(aUv, 0.0, 0.0);\n}";
    private static final String CUBIC_FRAG = "#version 300 es\nprecision highp float;\nin highp vec4 in_TEXCOORD0;\nuniform highp sampler2D ps0;\nuniform vec4 ViewportInfo;\nuniform vec2 uOutStep;\nuniform int uMode;\nuniform float uSharp;\nuniform float uLook;\nuniform vec2 uAff;\nuniform int uPlanar;\nuniform int uSigned;\nuniform int uFlipY;\nout vec4 outColor;\nvec3 fetch(vec2 p) { vec3 v; if (uPlanar != 0) { float ih = ViewportInfo.y; float y = clamp(p.y, 0.5 * ih, 1.0 - 0.5 * ih); v = vec3(textureLod(ps0, vec2(p.x, y / 3.0), 0.0).r, textureLod(ps0, vec2(p.x, (y + 1.0) / 3.0), 0.0).r, textureLod(ps0, vec2(p.x, (y + 2.0) / 3.0), 0.0).r); } else { v = textureLod(ps0, p, 0.0).rgb; } if (uSigned != 0) v = (v * 127.0 + 128.0) / 255.0; if (uAff.x != 0.0) v = v * uAff.x + uAff.y; return v; }\nvec3 bicubic(vec2 uv) {\n  vec2 texSize = ViewportInfo.zw;\n  vec2 pos = uv * texSize;\n  vec2 center = floor(pos - 0.5) + 0.5;\n  vec2 f = pos - center;\n  vec2 w0 = f * (-0.5 + f * (1.0 - 0.5 * f));\n  vec2 w1 = 1.0 + f * f * (-2.5 + 1.5 * f);\n  vec2 w2 = f * (0.5 + f * (2.0 - 1.5 * f));\n  vec2 w3 = f * f * (-0.5 + 0.5 * f);\n  vec2 w12 = w1 + w2;\n  vec2 off = w2 / w12;\n  vec2 t0 = (center - 1.0) / texSize;\n  vec2 t3 = (center + 2.0) / texSize;\n  vec2 t12 = (center + off) / texSize;\n  vec3 r = vec3(0.0);\n  r += fetch(vec2(t0.x, t0.y)) * (w0.x * w0.y);\n  r += fetch(vec2(t12.x, t0.y)) * (w12.x * w0.y);\n  r += fetch(vec2(t3.x, t0.y)) * (w3.x * w0.y);\n  r += fetch(vec2(t0.x, t12.y)) * (w0.x * w12.y);\n  r += fetch(vec2(t12.x, t12.y)) * (w12.x * w12.y);\n  r += fetch(vec2(t3.x, t12.y)) * (w3.x * w12.y);\n  r += fetch(vec2(t0.x, t3.y)) * (w0.x * w3.y);\n  r += fetch(vec2(t12.x, t3.y)) * (w12.x * w3.y);\n  r += fetch(vec2(t3.x, t3.y)) * (w3.x * w3.y);\n  return clamp(r, 0.0, 1.0);\n}\nvec3 gradeLook(vec3 c, vec3 blur, float k) {\n  c = c + clamp((c - blur) * (0.55 * k), -0.12, 0.12);\n  float l = dot(c, vec3(0.2126, 0.7152, 0.0722));\n  float lt = mix(l, l * l * (3.0 - 2.0 * l), 0.45 * k);\n  lt = pow(max(lt, 0.0), 1.0 + 0.12 * k);\n  c *= min(lt / max(l, 0.02), 1.6);\n  float l2 = dot(c, vec3(0.2126, 0.7152, 0.0722));\n  c = mix(vec3(l2), c, 1.0 + 0.18 * k);\n  return clamp(c, 0.0, 1.0);\n}\nvec3 applyLook(vec2 uv, vec3 c) {\n  if (uLook < 0.001) return c;\n  vec2 o = uOutStep * 3.0;\n  vec3 blur = (fetch(uv + vec2(o.x, 0.0)) + fetch(uv - vec2(o.x, 0.0)) + fetch(uv + vec2(0.0, o.y)) + fetch(uv - vec2(0.0, o.y))) * 0.25;\n  return gradeLook(c, blur, uLook);\n}\nvoid main() {\n  vec2 uv = in_TEXCOORD0.xy;\n  if (uFlipY != 0) uv.y = 1.0 - uv.y;\n  if (uMode == 0) { outColor = vec4(applyLook(uv, fetch(uv)), 1.0); return; }\n  vec3 c = bicubic(uv);\n  if (uSharp > 0.001) {\n    vec3 a = fetch(uv - vec2(uOutStep.x, 0.0));\n    vec3 b = fetch(uv + vec2(uOutStep.x, 0.0));\n    vec3 d = fetch(uv - vec2(0.0, uOutStep.y));\n    vec3 e = fetch(uv + vec2(0.0, uOutStep.y));\n    vec3 avg = (a + b + d + e) * 0.25;\n    vec3 mn = min(min(a, b), min(d, e));\n    vec3 mx = max(max(a, b), max(d, e));\n    vec3 s = c + uSharp * (c - avg);\n    s = clamp(s, min(mn, c) - 0.06, max(mx, c) + 0.06);\n    c = clamp(s, 0.0, 1.0);\n  }\n  outColor = vec4(applyLook(uv, c), 1.0);\n}";

    // Packs an RGB frame into RGBA texels that hold consecutive RGB bytes (width = 3/4 of the frame width),
    // quantised for the model input. glReadPixels of this target is exactly the model's uint8 input tensor.
    // Planar (NCHW) pack: output texel (x, y) holds bytes x*4..x*4+3 of row (y % H) of channel (y / H).
    private static final String PACK_FRAG_NCHW = "#version 300 es\nprecision highp float;\nin highp vec4 in_TEXCOORD0;\nuniform highp sampler2D src;\nuniform vec2 uQ;\nuniform float uFlip;\nuniform ivec2 uOrg;\nuniform int uTH;\nout vec4 outColor;\nvoid main() {\n  ivec2 p = ivec2(gl_FragCoord.xy);\n  int H = uTH;\n  int ch = p.y / H;\n  int row = p.y - ch * H;\n  vec4 o = vec4(0.0);\n  for (int k = 0; k < 4; k++) {\n    vec3 c = texelFetch(src, ivec2(p.x * 4 + k, row) + uOrg, 0).rgb;\n    float v = ch == 0 ? c.r : (ch == 1 ? c.g : c.b);\n    float q = floor(clamp(v / uQ.x + uQ.y, 0.0, 255.0) + 0.5);\n    if (uFlip > 0.5) q = q >= 128.0 ? q - 128.0 : q + 128.0;\n    o[k] = q / 255.0;\n  }\n  outColor = o;\n}";
    private static final String PACK_FRAG = "#version 300 es\nprecision highp float;\nin highp vec4 in_TEXCOORD0;\nuniform highp sampler2D src;\nuniform vec2 uQ;\nuniform float uFlip;\nuniform ivec2 uOrg;\nuniform int uTH;\nout vec4 outColor;\nvoid main() {\n  ivec2 p = ivec2(gl_FragCoord.xy);\n  vec4 o = vec4(0.0);\n  for (int k = 0; k < 4; k++) {\n    int bi = p.x * 4 + k;\n    int px = bi / 3;\n    int ch = bi - px * 3;\n    vec3 c = texelFetch(src, ivec2(px, p.y) + uOrg, 0).rgb;\n    float v = ch == 0 ? c.r : (ch == 1 ? c.g : c.b);\n    float q = floor(clamp(v / uQ.x + uQ.y, 0.0, 255.0) + 0.5);\n    if (uFlip > 0.5) q = q >= 128.0 ? q - 128.0 : q + 128.0;\n    o[k] = q / 255.0;\n  }\n  outColor = o;\n}";

    private static final float[] QUAD = {
            -1f, -1f, 0f, 1f,
             1f, -1f, 1f, 1f,
            -1f,  1f, 0f, 0f,
             1f,  1f, 1f, 0f
    };

    private final Context ctx;
    private final GLSurfaceView view;
    private final Callback callback;
    private final FloatBuffer quad;
    private final float[] texMat = new float[16];
    private final AtomicBoolean frameAvailable = new AtomicBoolean(false);

    private int oesTex;
    private int progOes, progCubic, progGsr;
    private int fbo, fboTex, fboW, fboH;
    private boolean fboDirty = true;
    private SurfaceTexture surfaceTexture;
    private Surface surface;
    private boolean hasFrame;
    private int surfW, surfH;

    private volatile int mode = MODE_GSR;
    private volatile float sharp = 0.8f;
    private volatile float look = 0f;   // 0 = off; 0..1 strength of the final-frame tone/contrast/colour grade
    private volatile int srcW, srcH;
    private volatile int outW, outH;
    private volatile float fps;
    private long fpsStart;
    private int fpsCount;
    
    private SrEngine neuralEngine;
    private int neuralTex, neuralTexW, neuralTexH;
    private ByteBuffer readBuf;
    private Bitmap readBmp, upBmp;
    // full-frame NPU path
    private NpuFramePipe pipe;
    private int progPack, mdlFbo, mdlTex, packFbo, packTex, mdlW, mdlH, rgbTex, rgbTexW, rgbTexH;
    private ByteBuffer packBuf, rgbUpload;
    private boolean rgbValid;
    private long frameSeq;
    private int missStreak;
    private volatile boolean neuralReady;
    private volatile float neuralBudgetMs;
    private volatile float neuralMs;
    private volatile String neuralDemotion;
    private float neuralEma;
    private int neuralSlowCount;

    public UpscaleRenderer(Context ctx, GLSurfaceView view, Callback callback) {
        this.ctx = ctx.getApplicationContext();
        this.view = view;
        this.callback = callback;
        quad = ByteBuffer.allocateDirect(QUAD.length * 4).order(ByteOrder.nativeOrder()).asFloatBuffer();
        quad.put(QUAD).position(0);
        Matrix.setIdentityM(texMat, 0);
    }

    public void setMode(int m) { mode = m; view.requestRender(); }
    public void setSharpness(float s) { sharp = Math.max(0f, Math.min(1f, s)); view.requestRender(); }
    public void setLook(float v) { look = Math.max(0f, Math.min(1f, v)); view.requestRender(); }
    public void setSourceSize(int w, int h) { srcW = w; srcH = h; view.requestRender(); }
    public int getOutW() { return outW; }
    public int getOutH() { return outH; }
    public float getFps() { return fps; }
    
    /** Call on the GL thread (glView.queueEvent). Pass null to disable. */
    public void setNeuralEngine(SrEngine eng, float budgetMs) {
        if (pipe != null) { pipe.close(); pipe = null; }
        this.neuralEngine = eng;
        if (eng != null && eng.isFullFrame()) pipe = new NpuFramePipe(eng.npuRunner(), eng.tileW * eng.tileH * 3);
        int[] dead = {rgbTex, mdlTex, packTex};
        for (int t : dead) if (t != 0) GLES20.glDeleteTextures(1, new int[]{t}, 0);
        int[] deadFbo = {mdlFbo, packFbo};
        for (int f : deadFbo) if (f != 0) GLES20.glDeleteFramebuffers(1, new int[]{f}, 0);
        rgbValid = false; missStreak = 0; mdlW = 0; mdlH = 0; mdlFbo = 0; mdlTex = 0; packFbo = 0; packTex = 0; rgbTex = 0; rgbTexW = 0; rgbTexH = 0;
        this.neuralBudgetMs = budgetMs;
        this.neuralReady = eng != null;
        this.neuralEma = 0f; this.neuralSlowCount = 0; this.neuralDemotion = null;
        if (upBmp != null) { upBmp.recycle(); upBmp = null; }
    }
    public SrEngine getNeuralEngine() { return neuralEngine; }
    public float getNeuralMs() { return neuralMs; }
    /** Returns (once) why neural was switched off automatically, or null. */
    public String takeNeuralDemotion() { String d = neuralDemotion; neuralDemotion = null; return d; }

    @Override
    public void onSurfaceCreated(GL10 gl, EGLConfig config) {
        if (surfaceTexture != null) surfaceTexture.release();
        if (surface != null) surface.release();
        surfaceTexture = null; surface = null; hasFrame = false;
        fbo = 0; fboTex = 0; fboW = 0; fboH = 0; fboDirty = true; neuralTex = 0; neuralTexW = 0; neuralTexH = 0;
        progPack = 0; mdlFbo = 0; mdlTex = 0; packFbo = 0; packTex = 0; mdlW = 0; mdlH = 0; rgbTex = 0; rgbTexW = 0; rgbTexH = 0; rgbValid = false;
        frameAvailable.set(false);

        int[] t = new int[1];
        GLES20.glGenTextures(1, t, 0);
        oesTex = t[0];
        GLES20.glBindTexture(GLES11Ext.GL_TEXTURE_EXTERNAL_OES, oesTex);
        GLES20.glTexParameteri(GLES11Ext.GL_TEXTURE_EXTERNAL_OES, GLES20.GL_TEXTURE_MIN_FILTER, GLES20.GL_LINEAR);
        GLES20.glTexParameteri(GLES11Ext.GL_TEXTURE_EXTERNAL_OES, GLES20.GL_TEXTURE_MAG_FILTER, GLES20.GL_LINEAR);
        GLES20.glTexParameteri(GLES11Ext.GL_TEXTURE_EXTERNAL_OES, GLES20.GL_TEXTURE_WRAP_S, GLES20.GL_CLAMP_TO_EDGE);
        GLES20.glTexParameteri(GLES11Ext.GL_TEXTURE_EXTERNAL_OES, GLES20.GL_TEXTURE_WRAP_T, GLES20.GL_CLAMP_TO_EDGE);

        progOes = build(OES_VERT, OES_FRAG);
        progCubic = build("#version 300 es\n" + UP_VERT_BODY, CUBIC_FRAG);

        String gsrError = null;
        progGsr = 0;
        String glVersion = GLES20.glGetString(GLES20.GL_VERSION);
        boolean es31 = false;
        if (glVersion != null) {
            Matcher m = Pattern.compile("OpenGL ES (\\d+)\\.(\\d+)").matcher(glVersion);
            if (m.find()) {
                int major = Integer.parseInt(m.group(1)), minor = Integer.parseInt(m.group(2));
                es31 = major > 3 || (major == 3 && minor >= 1);
            }
        }
        if (!es31) {
            gsrError = "Needs OpenGL ES 3.1 (found " + glVersion + ")";
        } else {
            try {
                String frag = readAsset("sgsr1_mobile.frag");
                progGsr = build("#version 310 es\n" + UP_VERT_BODY, frag);
                if (progGsr == 0) gsrError = "Shader failed to compile on this GPU";
            } catch (Exception e) {
                gsrError = "Could not load shader: " + e.getMessage();
            }
        }
        callback.onGlInfo(progGsr != 0, GLES20.glGetString(GLES20.GL_RENDERER), gsrError);

        surfaceTexture = new SurfaceTexture(oesTex);
        surfaceTexture.setOnFrameAvailableListener(this);
        surface = new Surface(surfaceTexture);
        callback.onSurfaceReady(surface);
    }

    @Override
    public void onSurfaceChanged(GL10 gl, int width, int height) {
        surfW = width; surfH = height;
        outW = width; outH = height;
    }

    @Override
    public void onFrameAvailable(SurfaceTexture st) {
        frameAvailable.set(true);
        view.requestRender();
    }

    @Override
    public void onDrawFrame(GL10 gl) {
        boolean newFrame = false;
        if (surfaceTexture != null && frameAvailable.getAndSet(false)) {
            try {
                surfaceTexture.updateTexImage();
                surfaceTexture.getTransformMatrix(texMat);
                hasFrame = true;
                newFrame = true;
            } catch (RuntimeException e) {
                Log.w(TAG, "updateTexImage failed", e);
            }
        }

        GLES20.glBindFramebuffer(GLES20.GL_FRAMEBUFFER, 0);
        GLES20.glViewport(0, 0, surfW, surfH);
        GLES20.glClearColor(0f, 0f, 0f, 1f);
        GLES20.glClear(GLES20.GL_COLOR_BUFFER_BIT);

        int sw = srcW, sh = srcH;
        if (!hasFrame || sw <= 0 || sh <= 0 || surfW <= 0 || surfH <= 0 || progOes == 0) return;
        if (!ensureFbo(sw, sh)) return;

        if (newFrame || fboDirty) {
            GLES20.glBindFramebuffer(GLES20.GL_FRAMEBUFFER, fbo);
            GLES20.glViewport(0, 0, fboW, fboH);
            GLES20.glUseProgram(progOes);
            GLES20.glActiveTexture(GLES20.GL_TEXTURE0);
            GLES20.glBindTexture(GLES11Ext.GL_TEXTURE_EXTERNAL_OES, oesTex);
            GLES20.glUniform1i(GLES20.glGetUniformLocation(progOes, "uTex"), 0);
            GLES20.glUniformMatrix4fv(GLES20.glGetUniformLocation(progOes, "uTexMat"), 1, false, texMat, 0);
            drawQuad();
            fboDirty = false;

            fpsCount++;
            long now = System.nanoTime();
            if (fpsStart == 0) fpsStart = now;
            if (now - fpsStart >= 1_000_000_000L) {
                fps = fpsCount * 1e9f / (now - fpsStart);
                fpsCount = 0; fpsStart = now;
            }
        }

        GLES20.glBindFramebuffer(GLES20.GL_FRAMEBUFFER, 0);
        GLES20.glViewport(0, 0, surfW, surfH);
        int m = mode;
        
        if (m == MODE_NEURAL) {
            if (neuralEngine != null && neuralReady && (neuralEngine.isFullFrame() ? (neuralEngine.isTiled(fboW, fboH) ? drawNeuralTiled(newFrame) : drawNeuralFull(newFrame)) : drawNeural())) return;
            m = progGsr != 0 ? MODE_GSR : MODE_BICUBIC; // never stall: fall back to GSR
        }

        int prog = (m == MODE_GSR && progGsr != 0) ? progGsr : progCubic;
        if (prog == 0) return;
        GLES20.glUseProgram(prog);
        GLES20.glActiveTexture(GLES20.GL_TEXTURE0);
        GLES20.glBindTexture(GLES20.GL_TEXTURE_2D, fboTex);
        GLES20.glUniform1i(GLES20.glGetUniformLocation(prog, "ps0"), 0);
        float[] vi = {1f / fboW, 1f / fboH, fboW, fboH};
        GLES20.glUniform4fv(GLES20.glGetUniformLocation(prog, "ViewportInfo"), 1, vi, 0);
        if (prog == progGsr) {
            GLES20.glUniform1f(GLES20.glGetUniformLocation(prog, "uEdgeSharpness"), 1.0f + sharp);
        } else {
            GLES20.glUniform2f(GLES20.glGetUniformLocation(prog, "uOutStep"), 1f / surfW, 1f / surfH);
            GLES20.glUniform2f(GLES20.glGetUniformLocation(prog, "uAff"), 0f, 0f);
            GLES20.glUniform1i(GLES20.glGetUniformLocation(prog, "uMode"), m == MODE_BILINEAR ? 0 : 1);
            GLES20.glUniform1f(GLES20.glGetUniformLocation(prog, "uSharp"), m == MODE_BILINEAR ? 0f : sharp * 0.8f);
        }
        drawFinal(prog);
    }


    /** Draws the final on-screen quad with the "Look" grade enabled, then switches it off again so that intermediate
     *  passes through the same program (rescaling into the model input) are never graded. */
    private void drawFinal(int prog) {
        int loc = GLES20.glGetUniformLocation(prog, "uLook");
        if (loc >= 0) GLES20.glUniform1f(loc, look);
        drawQuad();
        if (loc >= 0) GLES20.glUniform1f(loc, 0f);
    }

    /** Neural draw. Returns false (and demotes) if it fails or can't hold real-time. */
    private boolean drawNeural() {
        try {
            long t0 = System.nanoTime();
            GLES20.glBindFramebuffer(GLES20.GL_FRAMEBUFFER, fbo);
            if (readBuf == null || readBuf.capacity() != fboW * fboH * 4) {
                readBuf = ByteBuffer.allocateDirect(fboW * fboH * 4);
                if (readBmp != null) readBmp.recycle();
                readBmp = Bitmap.createBitmap(fboW, fboH, Bitmap.Config.ARGB_8888);
            }
            readBuf.rewind();
            GLES20.glReadPixels(0, 0, fboW, fboH, GLES20.GL_RGBA, GLES20.GL_UNSIGNED_BYTE, readBuf);
            readBuf.rewind();
            readBmp.copyPixelsFromBuffer(readBuf);

            upBmp = neuralEngine.upscale(readBmp, null, upBmp);

            if (neuralTex == 0) {
                int[] tex = new int[1];
                GLES20.glGenTextures(1, tex, 0);
                neuralTex = tex[0];
                neuralTexW = 0; neuralTexH = 0;
            }
            GLES20.glBindTexture(GLES20.GL_TEXTURE_2D, neuralTex);
            if (neuralTexW != upBmp.getWidth() || neuralTexH != upBmp.getHeight()) {
                GLES20.glTexParameteri(GLES20.GL_TEXTURE_2D, GLES20.GL_TEXTURE_MIN_FILTER, GLES20.GL_LINEAR);
                GLES20.glTexParameteri(GLES20.GL_TEXTURE_2D, GLES20.GL_TEXTURE_MAG_FILTER, GLES20.GL_LINEAR);
                GLES20.glTexParameteri(GLES20.GL_TEXTURE_2D, GLES20.GL_TEXTURE_WRAP_S, GLES20.GL_CLAMP_TO_EDGE);
                GLES20.glTexParameteri(GLES20.GL_TEXTURE_2D, GLES20.GL_TEXTURE_WRAP_T, GLES20.GL_CLAMP_TO_EDGE);
                GLUtils.texImage2D(GLES20.GL_TEXTURE_2D, 0, upBmp, 0);
                neuralTexW = upBmp.getWidth(); neuralTexH = upBmp.getHeight();
            } else {
                GLUtils.texSubImage2D(GLES20.GL_TEXTURE_2D, 0, 0, 0, upBmp);
            }

            GLES20.glBindFramebuffer(GLES20.GL_FRAMEBUFFER, 0);
            GLES20.glViewport(0, 0, surfW, surfH);
            GLES20.glClearColor(0f, 0f, 0f, 1f);
            GLES20.glClear(GLES20.GL_COLOR_BUFFER_BIT);

            GLES20.glUseProgram(progCubic);
            GLES20.glActiveTexture(GLES20.GL_TEXTURE0);
            GLES20.glBindTexture(GLES20.GL_TEXTURE_2D, neuralTex);
            GLES20.glUniform1i(GLES20.glGetUniformLocation(progCubic, "ps0"), 0);
            float[] vi = {1f / upBmp.getWidth(), 1f / upBmp.getHeight(), (float) upBmp.getWidth(), (float) upBmp.getHeight()};
            GLES20.glUniform4fv(GLES20.glGetUniformLocation(progCubic, "ViewportInfo"), 1, vi, 0);
            GLES20.glUniform2f(GLES20.glGetUniformLocation(progCubic, "uOutStep"), 1f / surfW, 1f / surfH);
            GLES20.glUniform1i(GLES20.glGetUniformLocation(progCubic, "uMode"), 0);
            GLES20.glUniform1f(GLES20.glGetUniformLocation(progCubic, "uSharp"), 0f);
            drawFinal(progCubic);

            // Governor-lite: if neural can't hold the frame budget, drop to GSR automatically.
            float ms = (System.nanoTime() - t0) / 1e6f;
            neuralEma = neuralEma == 0f ? ms : neuralEma * 0.9f + ms * 0.1f;
            neuralMs = neuralEma;
            float budget = neuralBudgetMs;
            neuralSlowCount = (budget > 0 && neuralEma > budget * 1.5f) ? neuralSlowCount + 1 : 0;
            if (neuralSlowCount >= 30) {
                demote(String.format(java.util.Locale.US, "Neural took ~%.0f ms/frame (budget %.0f). Switched to GSR.", neuralEma, budget));
            }
            return true;
        } catch (Throwable t) {
            Log.e(TAG, "Neural draw failed", t);
            demote("Neural failed: " + t.getClass().getSimpleName() + ". Switched to GSR.");
            GLES20.glBindFramebuffer(GLES20.GL_FRAMEBUFFER, 0);
            return false;
        }
    }


    private int[] makeFbo(int w, int h) {
        int[] ids = new int[1];
        GLES20.glGenTextures(1, ids, 0);
        int tex = ids[0];
        GLES20.glBindTexture(GLES20.GL_TEXTURE_2D, tex);
        GLES20.glTexImage2D(GLES20.GL_TEXTURE_2D, 0, GLES20.GL_RGBA, w, h, 0, GLES20.GL_RGBA, GLES20.GL_UNSIGNED_BYTE, null);
        GLES20.glTexParameteri(GLES20.GL_TEXTURE_2D, GLES20.GL_TEXTURE_MIN_FILTER, GLES20.GL_LINEAR);
        GLES20.glTexParameteri(GLES20.GL_TEXTURE_2D, GLES20.GL_TEXTURE_MAG_FILTER, GLES20.GL_LINEAR);
        GLES20.glTexParameteri(GLES20.GL_TEXTURE_2D, GLES20.GL_TEXTURE_WRAP_S, GLES20.GL_CLAMP_TO_EDGE);
        GLES20.glTexParameteri(GLES20.GL_TEXTURE_2D, GLES20.GL_TEXTURE_WRAP_T, GLES20.GL_CLAMP_TO_EDGE);
        GLES20.glGenFramebuffers(1, ids, 0);
        GLES20.glBindFramebuffer(GLES20.GL_FRAMEBUFFER, ids[0]);
        GLES20.glFramebufferTexture2D(GLES20.GL_FRAMEBUFFER, GLES20.GL_COLOR_ATTACHMENT0, GLES20.GL_TEXTURE_2D, tex, 0);
        if (GLES20.glCheckFramebufferStatus(GLES20.GL_FRAMEBUFFER) != GLES20.GL_FRAMEBUFFER_COMPLETE)
            throw new IllegalStateException("FBO incomplete " + w + "x" + h);
        return new int[]{ids[0], tex};
    }

    /**
     * Full-frame NPU path: GPU scales the frame to the model input and packs it as raw RGB bytes, one bulk read
     * feeds the NPU thread, the uint8 RGB result is uploaded as a texture. No per-pixel CPU loops.
     * Returns false to fall back to GSR for this frame.
     */
    private boolean drawNeuralFull(boolean newFrame) {
        try {
            final SrEngine eng = neuralEngine;
            final int mw = eng.tileW, mh = eng.tileH, sc = eng.scale;
            if (pipe == null) return false;
            if (pipe.error() != null) { demote("NPU failed: " + pipe.error().getClass().getSimpleName() + ". Switched to GSR."); return false; }
            final long t0 = System.nanoTime();
            final int ow = mw * sc, oh = mh * sc;
            final int packW = eng.nchw ? mw / 4 : mw * 3 / 4, packH = eng.nchw ? mh * 3 : mh;
            final int texH = eng.nchw ? oh * 3 : oh; // planar output is uploaded as one 3-plane luminance texture

            if (newFrame) {
                if (progPack == 0) progPack = build("#version 300 es\n" + UP_VERT_BODY, eng.nchw ? PACK_FRAG_NCHW : PACK_FRAG);
                if (mdlFbo == 0 || mdlW != mw || mdlH != mh) {
                    int[] a = makeFbo(mw, mh); mdlFbo = a[0]; mdlTex = a[1];
                    int[] b = makeFbo(packW, packH); packFbo = b[0]; packTex = b[1];
                    mdlW = mw; mdlH = mh;
                    packBuf = ByteBuffer.allocateDirect(mw * 3 * mh);
                }
                // 1) frame -> model-size texture (bilinear), unless it already matches
                int srcTex = fboTex;
                if (fboW != mw || fboH != mh) {
                    GLES20.glBindFramebuffer(GLES20.GL_FRAMEBUFFER, mdlFbo);
                    GLES20.glViewport(0, 0, mw, mh);
                    GLES20.glUseProgram(progCubic);
                    GLES20.glActiveTexture(GLES20.GL_TEXTURE0);
                    GLES20.glBindTexture(GLES20.GL_TEXTURE_2D, fboTex);
                    GLES20.glUniform1i(GLES20.glGetUniformLocation(progCubic, "ps0"), 0);
                    GLES20.glUniform4f(GLES20.glGetUniformLocation(progCubic, "ViewportInfo"), 1f / fboW, 1f / fboH, fboW, fboH);
                    GLES20.glUniform2f(GLES20.glGetUniformLocation(progCubic, "uAff"), 0f, 0f);
                    GLES20.glUniform1i(GLES20.glGetUniformLocation(progCubic, "uMode"), 0);
                    GLES20.glUniform1i(GLES20.glGetUniformLocation(progCubic, "uPlanar"), 0);
                    GLES20.glUniform1i(GLES20.glGetUniformLocation(progCubic, "uSigned"), 0);
                    drawQuad();
                    srcTex = mdlTex;
                }
                // 2) pack RGB bytes (quantised for the model input)
                GLES20.glBindFramebuffer(GLES20.GL_FRAMEBUFFER, packFbo);
                GLES20.glViewport(0, 0, packW, packH);
                GLES20.glUseProgram(progPack);
                GLES20.glActiveTexture(GLES20.GL_TEXTURE0);
                GLES20.glBindTexture(GLES20.GL_TEXTURE_2D, srcTex);
                GLES20.glUniform1i(GLES20.glGetUniformLocation(progPack, "src"), 0);
                GLES20.glUniform2f(GLES20.glGetUniformLocation(progPack, "uQ"), eng.inQScale(), (float) eng.inQZp());
                GLES20.glUniform1f(GLES20.glGetUniformLocation(progPack, "uFlip"), eng.signed ? 1f : 0f);
                GLES20.glUniform2i(GLES20.glGetUniformLocation(progPack, "uOrg"), 0, 0);
                GLES20.glUniform1i(GLES20.glGetUniformLocation(progPack, "uTH"), mh);
                drawQuad();
                // 3) one bulk read = the model's input tensor
                packBuf.clear();
                GLES20.glReadPixels(0, 0, packW, packH, GLES20.GL_RGBA, GLES20.GL_UNSIGNED_BYTE, packBuf);
                GLES20.glBindFramebuffer(GLES20.GL_FRAMEBUFFER, 0);
                GLES20.glViewport(0, 0, surfW, surfH);

                // 4) hand to the NPU thread and wait (bounded) so this frame is shown in sync
                final long seq = ++frameSeq;
                boolean ok = pipe.submit(packBuf, seq);
                byte[] res = null;
                if (ok) {
                    float elapsed = (System.nanoTime() - t0) / 1e6f;
                    long wait = (long) Math.max(2f, neuralBudgetMs - elapsed);
                    res = pipe.await(seq, wait);
                }
                if (res == null) {
                    rgbValid = false;
                    if (++missStreak >= 12)
                        demote(String.format(java.util.Locale.US, "NPU missed %d frames in a row (%.1f ms last run). Switched to GSR.", missStreak, pipe.npuMs()));
                    return false;
                }
                missStreak = 0;
                if (res.length != ow * oh * 3)
                    throw new IllegalStateException("Unexpected output size " + res.length + " vs " + (ow * oh * 3));

                // 5) upload uint8 RGB straight to a texture
                if (rgbTex == 0 || rgbTexW != ow || rgbTexH != texH) {
                    int[] id = new int[1];
                    if (rgbTex != 0) GLES20.glDeleteTextures(1, new int[]{rgbTex}, 0);
                    GLES20.glGenTextures(1, id, 0);
                    rgbTex = id[0];
                    GLES20.glBindTexture(GLES20.GL_TEXTURE_2D, rgbTex);
                    // int8 models: raw signed bytes go into an SNORM texture (filterable, no CPU sign flip).
                    int ifmt = eng.signed ? (eng.nchw ? GLES30.GL_R8_SNORM : GLES30.GL_RGB8_SNORM) : (eng.nchw ? GLES20.GL_LUMINANCE : GLES20.GL_RGB);
                    GLES20.glPixelStorei(GLES20.GL_UNPACK_ALIGNMENT, 1);
                    GLES30.glTexImage2D(GLES20.GL_TEXTURE_2D, 0, ifmt, ow, texH, 0, upFmt(eng), upType(eng), null);
                    GLES20.glPixelStorei(GLES20.GL_UNPACK_ALIGNMENT, 4);
                    GLES20.glTexParameteri(GLES20.GL_TEXTURE_2D, GLES20.GL_TEXTURE_MIN_FILTER, GLES20.GL_LINEAR);
                    GLES20.glTexParameteri(GLES20.GL_TEXTURE_2D, GLES20.GL_TEXTURE_MAG_FILTER, GLES20.GL_LINEAR);
                    GLES20.glTexParameteri(GLES20.GL_TEXTURE_2D, GLES20.GL_TEXTURE_WRAP_S, GLES20.GL_CLAMP_TO_EDGE);
                    GLES20.glTexParameteri(GLES20.GL_TEXTURE_2D, GLES20.GL_TEXTURE_WRAP_T, GLES20.GL_CLAMP_TO_EDGE);
                    rgbTexW = ow; rgbTexH = texH;
                    rgbUpload = ByteBuffer.allocateDirect(ow * oh * 3);
                }
                rgbUpload.clear();
                rgbUpload.put(res);
                rgbUpload.flip();
                GLES20.glBindTexture(GLES20.GL_TEXTURE_2D, rgbTex);
                GLES20.glPixelStorei(GLES20.GL_UNPACK_ALIGNMENT, 1);
                GLES20.glTexSubImage2D(GLES20.GL_TEXTURE_2D, 0, 0, 0, ow, texH, upFmt(eng), upType(eng), rgbUpload);
                GLES20.glPixelStorei(GLES20.GL_UNPACK_ALIGNMENT, 4);
                rgbValid = true;
            }
            if (!rgbValid || rgbTex == 0) return false;

            // 6) draw the NPU frame to the screen (bicubic, with the model's output dequantisation)
            GLES20.glBindFramebuffer(GLES20.GL_FRAMEBUFFER, 0);
            GLES20.glViewport(0, 0, surfW, surfH);
            GLES20.glUseProgram(progCubic);
            GLES20.glActiveTexture(GLES20.GL_TEXTURE0);
            GLES20.glBindTexture(GLES20.GL_TEXTURE_2D, rgbTex);
            GLES20.glUniform1i(GLES20.glGetUniformLocation(progCubic, "ps0"), 0);
            GLES20.glUniform4f(GLES20.glGetUniformLocation(progCubic, "ViewportInfo"), 1f / ow, 1f / oh, ow, oh);
            GLES20.glUniform2f(GLES20.glGetUniformLocation(progCubic, "uOutStep"), 1f / surfW, 1f / surfH);
            GLES20.glUniform2f(GLES20.glGetUniformLocation(progCubic, "uAff"), 255f * eng.outQScale(), -eng.outQZp() * eng.outQScale());
            GLES20.glUniform1i(GLES20.glGetUniformLocation(progCubic, "uMode"), 1);
            GLES20.glUniform1i(GLES20.glGetUniformLocation(progCubic, "uPlanar"), eng.nchw ? 1 : 0);
            GLES20.glUniform1i(GLES20.glGetUniformLocation(progCubic, "uSigned"), eng.signed ? 1 : 0);
            GLES20.glUniform1i(GLES20.glGetUniformLocation(progCubic, "uFlipY"), (fboW != mw || fboH != mh) ? 1 : 0); // rescaling goes through the quad, which flips v; an exact-size frame does not
            GLES20.glUniform1f(GLES20.glGetUniformLocation(progCubic, "uSharp"), 0f);
            drawFinal(progCubic);
            GLES20.glUniform2f(GLES20.glGetUniformLocation(progCubic, "uAff"), 0f, 0f);
            GLES20.glUniform1i(GLES20.glGetUniformLocation(progCubic, "uPlanar"), 0);
            GLES20.glUniform1i(GLES20.glGetUniformLocation(progCubic, "uSigned"), 0);
            GLES20.glUniform1i(GLES20.glGetUniformLocation(progCubic, "uFlipY"), 0);

            float ms = (System.nanoTime() - t0) / 1e6f;
            neuralEma = neuralEma == 0f ? ms : neuralEma * 0.9f + ms * 0.1f;
            neuralMs = neuralEma;
            return true;
        } catch (Throwable t) {
            Log.e(TAG, "Full-frame NPU draw failed", t);
            demote("NPU path failed: " + t.getClass().getSimpleName() + ". Switched to GSR.");
            GLES20.glBindFramebuffer(GLES20.GL_FRAMEBUFFER, 0);
            return false;
        }
    }


    // ---------------------------------------------------------------------------------------------------
    // Tiled full-frame NPU path: the frame is larger than the model input, so it is cut into 2..4 overlapping
    // native-resolution tiles. Each tile is packed on the GPU straight from the decoded frame (no rescale), run on
    // the NPU, and its core region is written into one big output texture. Packing tile k+1 overlaps NPU work on
    // tile k. Returns false to fall back to GSR for this frame.
    // ---------------------------------------------------------------------------------------------------
    private void packTile(SrEngine eng, int x0, int y0, int packW, int packH) {
        GLES20.glBindFramebuffer(GLES20.GL_FRAMEBUFFER, packFbo);
        GLES20.glViewport(0, 0, packW, packH);
        GLES20.glUseProgram(progPack);
        GLES20.glActiveTexture(GLES20.GL_TEXTURE0);
        GLES20.glBindTexture(GLES20.GL_TEXTURE_2D, fboTex);
        GLES20.glUniform1i(GLES20.glGetUniformLocation(progPack, "src"), 0);
        GLES20.glUniform2f(GLES20.glGetUniformLocation(progPack, "uQ"), eng.inQScale(), (float) eng.inQZp());
        GLES20.glUniform1f(GLES20.glGetUniformLocation(progPack, "uFlip"), eng.signed ? 1f : 0f);
        GLES20.glUniform2i(GLES20.glGetUniformLocation(progPack, "uOrg"), x0, y0);
        GLES20.glUniform1i(GLES20.glGetUniformLocation(progPack, "uTH"), eng.tileH);
        drawQuad();
        packBuf.clear();
        GLES20.glReadPixels(0, 0, packW, packH, GLES20.GL_RGBA, GLES20.GL_UNSIGNED_BYTE, packBuf);
        GLES20.glBindFramebuffer(GLES20.GL_FRAMEBUFFER, 0);
        GLES20.glViewport(0, 0, surfW, surfH);
    }

    /** Writes the core of one tile's NPU output into the big output texture. */
    private void uploadTile(SrEngine eng, byte[] res, int tx, int ty, int[] xs, int[] ys, int[] bx, int[] by, int oh) {
        final int sc = eng.scale, tileOW = eng.tileW * sc, tileOH = eng.tileH * sc;
        final int skipX = (bx[tx] - xs[tx]) * sc, skipY = (by[ty] - ys[ty]) * sc;
        final int cw = (bx[tx + 1] - bx[tx]) * sc, ch = (by[ty + 1] - by[ty]) * sc;
        final int dstX = bx[tx] * sc, dstY = by[ty] * sc;
        rgbUpload.clear();
        rgbUpload.put(res);
        GLES20.glBindTexture(GLES20.GL_TEXTURE_2D, rgbTex);
        GLES20.glPixelStorei(GLES20.GL_UNPACK_ALIGNMENT, 1);
        GLES30.glPixelStorei(GLES30.GL_UNPACK_ROW_LENGTH, tileOW);
        GLES30.glPixelStorei(GLES30.GL_UNPACK_SKIP_PIXELS, skipX);
        GLES30.glPixelStorei(GLES30.GL_UNPACK_SKIP_ROWS, skipY);
        if (eng.nchw) {
            final int plane = tileOW * tileOH;
            for (int c = 0; c < 3; c++) {
                rgbUpload.position(c * plane);
                GLES20.glTexSubImage2D(GLES20.GL_TEXTURE_2D, 0, dstX, c * oh + dstY, cw, ch, upFmt(eng), upType(eng), rgbUpload);
            }
        } else {
            rgbUpload.position(0);
            GLES20.glTexSubImage2D(GLES20.GL_TEXTURE_2D, 0, dstX, dstY, cw, ch, upFmt(eng), upType(eng), rgbUpload);
        }
        GLES30.glPixelStorei(GLES30.GL_UNPACK_ROW_LENGTH, 0);
        GLES30.glPixelStorei(GLES30.GL_UNPACK_SKIP_PIXELS, 0);
        GLES30.glPixelStorei(GLES30.GL_UNPACK_SKIP_ROWS, 0);
        GLES20.glPixelStorei(GLES20.GL_UNPACK_ALIGNMENT, 4);
    }

    private boolean drawNeuralTiled(boolean newFrame) {
        try {
            final SrEngine eng = neuralEngine;
            final int tw = eng.tileW, th = eng.tileH, sc = eng.scale;
            final int W = fboW, H = fboH, ow = W * sc, oh = H * sc;
            if (pipe == null) return false;
            if (pipe.error() != null) { demote("NPU failed: " + pipe.error().getClass().getSimpleName() + ". Switched to GSR."); return false; }
            final long t0 = System.nanoTime();
            final int[] xs = eng.tileOrigins(W, tw), ys = eng.tileOrigins(H, th);
            final int[] bx = eng.coreBounds(xs, tw, W), by = eng.coreBounds(ys, th, H);
            final int nx = xs.length, ny = ys.length, n = nx * ny;
            final int packW = eng.nchw ? tw / 4 : tw * 3 / 4, packH = eng.nchw ? th * 3 : th;
            final int texH = eng.nchw ? oh * 3 : oh;
            final int tileOutBytes = tw * sc * th * sc * 3;

            if (newFrame) {
                if (progPack == 0) progPack = build("#version 300 es\n" + UP_VERT_BODY, eng.nchw ? PACK_FRAG_NCHW : PACK_FRAG);
                if (packFbo == 0 || mdlW != tw || mdlH != th) {
                    int[] b = makeFbo(packW, packH); packFbo = b[0]; packTex = b[1];
                    mdlW = tw; mdlH = th;
                    packBuf = ByteBuffer.allocateDirect(tw * 3 * th);
                }
                if (rgbTex == 0 || rgbTexW != ow || rgbTexH != texH) {
                    int[] id = new int[1];
                    if (rgbTex != 0) GLES20.glDeleteTextures(1, new int[]{rgbTex}, 0);
                    GLES20.glGenTextures(1, id, 0);
                    rgbTex = id[0];
                    GLES20.glBindTexture(GLES20.GL_TEXTURE_2D, rgbTex);
                    int ifmt = eng.signed ? (eng.nchw ? GLES30.GL_R8_SNORM : GLES30.GL_RGB8_SNORM) : (eng.nchw ? GLES20.GL_LUMINANCE : GLES20.GL_RGB);
                    GLES20.glPixelStorei(GLES20.GL_UNPACK_ALIGNMENT, 1);
                    GLES30.glTexImage2D(GLES20.GL_TEXTURE_2D, 0, ifmt, ow, texH, 0, upFmt(eng), upType(eng), null);
                    GLES20.glPixelStorei(GLES20.GL_UNPACK_ALIGNMENT, 4);
                    GLES20.glTexParameteri(GLES20.GL_TEXTURE_2D, GLES20.GL_TEXTURE_MIN_FILTER, GLES20.GL_LINEAR);
                    GLES20.glTexParameteri(GLES20.GL_TEXTURE_2D, GLES20.GL_TEXTURE_MAG_FILTER, GLES20.GL_LINEAR);
                    GLES20.glTexParameteri(GLES20.GL_TEXTURE_2D, GLES20.GL_TEXTURE_WRAP_S, GLES20.GL_CLAMP_TO_EDGE);
                    GLES20.glTexParameteri(GLES20.GL_TEXTURE_2D, GLES20.GL_TEXTURE_WRAP_T, GLES20.GL_CLAMP_TO_EDGE);
                    rgbTexW = ow; rgbTexH = texH;
                }
                if (rgbUpload == null || rgbUpload.capacity() != tileOutBytes) rgbUpload = ByteBuffer.allocateDirect(tileOutBytes);

                // tiles run back to back; allow up to ~95% of the frame interval (neuralBudgetMs is 70% of it)
                final long deadline = t0 + (long) (neuralBudgetMs * 1.35f * 1e6f);
                final long seq0 = frameSeq + 1;
                frameSeq += n;
                boolean fail = false;
                packTile(eng, xs[0], ys[0], packW, packH);
                if (!pipe.submit(packBuf, seq0)) fail = true;
                for (int k = 0; k < n && !fail; k++) {
                    final int tx = k % nx, ty = k / nx;
                    if (k + 1 < n) packTile(eng, xs[(k + 1) % nx], ys[(k + 1) / nx], packW, packH); // overlaps NPU work on tile k
                    long left = (deadline - System.nanoTime()) / 1_000_000L;
                    byte[] res = pipe.await(seq0 + k, Math.max(2L, left));
                    if (res == null) { fail = true; break; }
                    if (res.length != tileOutBytes)
                        throw new IllegalStateException("Unexpected tile output size " + res.length + " vs " + tileOutBytes);
                    uploadTile(eng, res, tx, ty, xs, ys, bx, by, oh);
                    if (k + 1 < n && !pipe.submit(packBuf, seq0 + k + 1)) fail = true;
                }
                if (fail) {
                    rgbValid = false;
                    if (++missStreak >= 12)
                        demote(String.format(java.util.Locale.US, "NPU missed %d frames in a row (%.1f ms last tile, %d tiles). Switched to GSR.", missStreak, pipe.npuMs(), n));
                    return false;
                }
                missStreak = 0;
                rgbValid = true;
            }
            if (!rgbValid || rgbTex == 0) return false;

            // draw the assembled NPU frame (bicubic + the model's output dequantisation). Native-size tiles never went
            // through the v-flipping quad, so no flip here.
            GLES20.glBindFramebuffer(GLES20.GL_FRAMEBUFFER, 0);
            GLES20.glViewport(0, 0, surfW, surfH);
            GLES20.glUseProgram(progCubic);
            GLES20.glActiveTexture(GLES20.GL_TEXTURE0);
            GLES20.glBindTexture(GLES20.GL_TEXTURE_2D, rgbTex);
            GLES20.glUniform1i(GLES20.glGetUniformLocation(progCubic, "ps0"), 0);
            GLES20.glUniform4f(GLES20.glGetUniformLocation(progCubic, "ViewportInfo"), 1f / ow, 1f / oh, ow, oh);
            GLES20.glUniform2f(GLES20.glGetUniformLocation(progCubic, "uOutStep"), 1f / surfW, 1f / surfH);
            GLES20.glUniform2f(GLES20.glGetUniformLocation(progCubic, "uAff"), 255f * eng.outQScale(), -eng.outQZp() * eng.outQScale());
            GLES20.glUniform1i(GLES20.glGetUniformLocation(progCubic, "uMode"), 1);
            GLES20.glUniform1i(GLES20.glGetUniformLocation(progCubic, "uPlanar"), eng.nchw ? 1 : 0);
            GLES20.glUniform1i(GLES20.glGetUniformLocation(progCubic, "uSigned"), eng.signed ? 1 : 0);
            GLES20.glUniform1i(GLES20.glGetUniformLocation(progCubic, "uFlipY"), 0);
            GLES20.glUniform1f(GLES20.glGetUniformLocation(progCubic, "uSharp"), 0f);
            drawFinal(progCubic);
            GLES20.glUniform2f(GLES20.glGetUniformLocation(progCubic, "uAff"), 0f, 0f);
            GLES20.glUniform1i(GLES20.glGetUniformLocation(progCubic, "uPlanar"), 0);
            GLES20.glUniform1i(GLES20.glGetUniformLocation(progCubic, "uSigned"), 0);

            float ms = (System.nanoTime() - t0) / 1e6f;
            neuralEma = neuralEma == 0f ? ms : neuralEma * 0.9f + ms * 0.1f;
            neuralMs = neuralEma;
            return true;
        } catch (Throwable t) {
            Log.e(TAG, "Tiled NPU draw failed", t);
            demote("NPU tiled path failed: " + t.getClass().getSimpleName() + ". Switched to GSR.");
            GLES20.glBindFramebuffer(GLES20.GL_FRAMEBUFFER, 0);
            return false;
        }
    }

    private static int upFmt(SrEngine e) { return e.nchw ? (e.signed ? GLES30.GL_RED : GLES20.GL_LUMINANCE) : GLES20.GL_RGB; }
    private static int upType(SrEngine e) { return e.signed ? GLES20.GL_BYTE : GLES20.GL_UNSIGNED_BYTE; }

    private void demote(String why) {
        neuralReady = false;
        neuralDemotion = why;
    }

    private boolean ensureFbo(int w, int h) {
        if (fbo != 0 && fboW == w && fboH == h) return true;
        if (fbo != 0) {
            GLES20.glDeleteFramebuffers(1, new int[]{fbo}, 0);
            GLES20.glDeleteTextures(1, new int[]{fboTex}, 0);
            fbo = 0; fboTex = 0;
        }
        int[] ids = new int[1];
        GLES20.glGenTextures(1, ids, 0);
        fboTex = ids[0];
        GLES20.glBindTexture(GLES20.GL_TEXTURE_2D, fboTex);
        GLES20.glTexImage2D(GLES20.GL_TEXTURE_2D, 0, GLES20.GL_RGBA, w, h, 0, GLES20.GL_RGBA, GLES20.GL_UNSIGNED_BYTE, null);
        GLES20.glTexParameteri(GLES20.GL_TEXTURE_2D, GLES20.GL_TEXTURE_MIN_FILTER, GLES20.GL_LINEAR);
        GLES20.glTexParameteri(GLES20.GL_TEXTURE_2D, GLES20.GL_TEXTURE_MAG_FILTER, GLES20.GL_LINEAR);
        GLES20.glTexParameteri(GLES20.GL_TEXTURE_2D, GLES20.GL_TEXTURE_WRAP_S, GLES20.GL_CLAMP_TO_EDGE);
        GLES20.glTexParameteri(GLES20.GL_TEXTURE_2D, GLES20.GL_TEXTURE_WRAP_T, GLES20.GL_CLAMP_TO_EDGE);
        GLES20.glGenFramebuffers(1, ids, 0);
        fbo = ids[0];
        GLES20.glBindFramebuffer(GLES20.GL_FRAMEBUFFER, fbo);
        GLES20.glFramebufferTexture2D(GLES20.GL_FRAMEBUFFER, GLES20.GL_COLOR_ATTACHMENT0, GLES20.GL_TEXTURE_2D, fboTex, 0);
        int status = GLES20.glCheckFramebufferStatus(GLES20.GL_FRAMEBUFFER);
        GLES20.glBindFramebuffer(GLES20.GL_FRAMEBUFFER, 0);
        if (status != GLES20.GL_FRAMEBUFFER_COMPLETE) {
            Log.e(TAG, "Framebuffer incomplete for " + w + "x" + h + ": 0x" + Integer.toHexString(status));
            GLES20.glDeleteFramebuffers(1, new int[]{fbo}, 0);
            GLES20.glDeleteTextures(1, new int[]{fboTex}, 0);
            fbo = 0; fboTex = 0;
            return false;
        }
        fboW = w; fboH = h; fboDirty = true;
        return true;
    }

    private void drawQuad() {
        quad.position(0);
        GLES20.glVertexAttribPointer(0, 2, GLES20.GL_FLOAT, false, 16, quad);
        GLES20.glEnableVertexAttribArray(0);
        quad.position(2);
        GLES20.glVertexAttribPointer(1, 2, GLES20.GL_FLOAT, false, 16, quad);
        GLES20.glEnableVertexAttribArray(1);
        GLES20.glDrawArrays(GLES20.GL_TRIANGLE_STRIP, 0, 4);
        GLES20.glDisableVertexAttribArray(0);
        GLES20.glDisableVertexAttribArray(1);
    }

    private String readAsset(String name) throws Exception {
        try (InputStream in = ctx.getAssets().open(name)) {
            ByteArrayOutputStream bos = new ByteArrayOutputStream();
            byte[] buf = new byte[4096];
            int n;
            while ((n = in.read(buf)) > 0) bos.write(buf, 0, n);
            return new String(bos.toByteArray(), StandardCharsets.UTF_8);
        }
    }

    private static int compile(int type, String src) {
        int s = GLES20.glCreateShader(type);
        GLES20.glShaderSource(s, src);
        GLES20.glCompileShader(s);
        int[] ok = new int[1];
        GLES20.glGetShaderiv(s, GLES20.GL_COMPILE_STATUS, ok, 0);
        if (ok[0] == 0) {
            Log.e(TAG, "Shader compile error: " + GLES20.glGetShaderInfoLog(s));
            GLES20.glDeleteShader(s);
            return 0;
        }
        return s;
    }

    private static int build(String vs, String fs) {
        int v = compile(GLES20.GL_VERTEX_SHADER, vs);
        int f = compile(GLES20.GL_FRAGMENT_SHADER, fs);
        if (v == 0 || f == 0) return 0;
        int p = GLES20.glCreateProgram();
        GLES20.glAttachShader(p, v);
        GLES20.glAttachShader(p, f);
        GLES20.glBindAttribLocation(p, 0, "aPos");
        GLES20.glBindAttribLocation(p, 1, "aUv");
        GLES20.glLinkProgram(p);
        int[] ok = new int[1];
        GLES20.glGetProgramiv(p, GLES20.GL_LINK_STATUS, ok, 0);
        if (ok[0] == 0) {
            Log.e(TAG, "Program link error: " + GLES20.glGetProgramInfoLog(p));
            GLES20.glDeleteProgram(p);
            return 0;
        }
        return p;
    }
}
