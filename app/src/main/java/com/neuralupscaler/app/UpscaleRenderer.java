package com.neuralupscaler.app;

import android.content.Context;
import android.graphics.Bitmap;
import android.graphics.SurfaceTexture;
import android.opengl.GLES11Ext;
import android.opengl.GLES20;
import android.opengl.EGL14;
import android.opengl.GLES30;
import android.opengl.GLSurfaceView;
import android.opengl.GLUtils;
import android.opengl.Matrix;
import android.os.Handler;
import android.os.Looper;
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

    public static final int MODE_BILINEAR = 0, MODE_BICUBIC = 1, MODE_GSR = 2, MODE_NEURAL = 3, MODE_ARTCNN = 4, MODE_ANIME4K = 5;
    private static final String TAG = "UpscaleRenderer";

    private static final String OES_VERT = "attribute vec2 aPos;\nattribute vec2 aUv;\nuniform mat4 uTexMat;\nvarying vec2 vUv;\nvoid main() {\n  gl_Position = vec4(aPos, 0.0, 1.0);\n  vUv = (uTexMat * vec4(aUv, 0.0, 1.0)).xy;\n}";
    private static final String OES_FRAG = "#extension GL_OES_EGL_image_external : require\nprecision mediump float;\nvarying vec2 vUv;\nuniform samplerExternalOES uTex;\nvoid main() { gl_FragColor = texture2D(uTex, vUv); }";
    /**
     * OES copy with an edge-preserving denoise (12-tap bilateral on luma) for compression noise and mottling in the decoded frame.
     * Runs before every upscaler, so GSR, neural and the optical flow all see the cleaned frame. Same maths as DenoiseMathTest.
     */
    private static final String OES_DENOISE_FRAG = "#extension GL_OES_EGL_image_external : require\n"
            + "precision highp float;\nvarying vec2 vUv;\nuniform samplerExternalOES uTex;\nuniform sampler2D uHist;\nuniform vec2 uTexel;\nuniform float uStrength;\nuniform float uTemporal;\nuniform vec2 uStep;\nuniform float uDeblock;\nuniform float uDbV;\n"
            + "float luma(vec3 c) { return dot(c, vec3(0.299, 0.587, 0.114)); }\n"
            // Deblocking: H.264/MPEG-2 leave a small step across 8x8 block borders. Where the step is small and each side is flat,
            // move the two pixels either side of the border towards each other (the in-loop deblock rule, with limits scaled by
            // the slider); real edges (big step or textured sides) are left alone. Same maths as CleanMathTest.
            + "vec3 T(vec2 o) { return texture2D(uTex, vUv + o * uStep).rgb; }\n"
            + "vec3 edgeD(vec3 p1, vec3 p0, vec3 q0, vec3 q1, float s) {\n"
            + "  float alpha = (3.0 + 22.0 * s) / 255.0; float beta = (2.0 + 6.0 * s) / 255.0; float tc = (2.0 + 10.0 * s) / 255.0;\n"
            + "  if (abs(luma(q0 - p0)) >= alpha || abs(luma(p1 - p0)) >= beta || abs(luma(q1 - q0)) >= beta) return vec3(0.0);\n"
            + "  return clamp((4.0 * (q0 - p0) + (p1 - q1)) / 8.0, -tc, tc);\n}\n"
            + "vec3 axisD(vec2 ax, float m, vec3 c, float s) {\n"
            + "  if (m < 0.5) return -edgeD(T(-2.0 * ax), T(-1.0 * ax), c, T(ax), s);\n"
            + "  if (m > 6.5) return edgeD(T(-1.0 * ax), c, T(ax), T(2.0 * ax), s);\n"
            + "  if (m < 1.5) return -0.5 * edgeD(T(-3.0 * ax), T(-2.0 * ax), T(-1.0 * ax), c, s);\n"
            + "  if (m > 5.5) return 0.5 * edgeD(c, T(ax), T(2.0 * ax), T(3.0 * ax), s);\n"
            + "  return vec3(0.0);\n}\n"
            + "vec3 mn; vec3 mx;\n"   // colour range of this pixel and the eight touching it, for the temporal blend
            + "void tap(vec2 o, float ws, float lc, float k, inout vec3 acc, inout float wsum) {\n"
            + "  vec3 t = texture2D(uTex, vUv + o * uTexel).rgb;\n"
            + "  float d = luma(t) - lc;\n"
            + "  if (ws > 0.6) { mn = min(mn, t); mx = max(mx, t); }\n"
            + "  float w = ws * exp(d * d * k);\n"
            + "  acc += t * w; wsum += w;\n}\n"
            // Temporal motion search helpers: luma of the history, and the summed absolute luma difference between this frame's
            // 5-tap cross (centre, +x, -x, +y, -y in framebuffer directions) and the history's cross at q.
            + "float hLuma(vec2 q) { return luma(texture2D(uHist, q).rgb); }\n"
            + "float patchSad(vec2 q, vec4 c, float c4) {\n"
            + "  return abs(hLuma(q) - c.x) + abs(hLuma(q + vec2(uTexel.x, 0.0)) - c.y) + abs(hLuma(q - vec2(uTexel.x, 0.0)) - c.z)\n"
            + "       + abs(hLuma(q + vec2(0.0, uTexel.y)) - c.w) + abs(hLuma(q - vec2(0.0, uTexel.y)) - c4);\n}\n"
            + "void main() {\n"
            + "  vec3 c = texture2D(uTex, vUv).rgb;\n"
            + "  float lc = luma(c);\n"
            + "  mn = c; mx = c;\n"
            + "  float sigma = 0.02 + 0.10 * uStrength;\n"
            + "  float k = -1.0 / (2.0 * sigma * sigma);\n"
            + "  vec3 acc = c; float wsum = 1.0;\n"
            + "  tap(vec2(-1.0,-1.0), 0.7, lc, k, acc, wsum); tap(vec2(0.0,-1.0), 1.0, lc, k, acc, wsum); tap(vec2(1.0,-1.0), 0.7, lc, k, acc, wsum);\n"
            + "  tap(vec2(-1.0, 0.0), 1.0, lc, k, acc, wsum); tap(vec2(1.0, 0.0), 1.0, lc, k, acc, wsum);\n"
            + "  tap(vec2(-1.0, 1.0), 0.7, lc, k, acc, wsum); tap(vec2(0.0, 1.0), 1.0, lc, k, acc, wsum); tap(vec2(1.0, 1.0), 0.7, lc, k, acc, wsum);\n"
            + "  tap(vec2(-2.0, 0.0), 0.5, lc, k, acc, wsum); tap(vec2(2.0, 0.0), 0.5, lc, k, acc, wsum);\n"
            + "  tap(vec2(0.0,-2.0), 0.5, lc, k, acc, wsum); tap(vec2(0.0, 2.0), 0.5, lc, k, acc, wsum);\n"
            + "  vec3 s = mix(c, acc / wsum, min(1.0, uStrength * 1.5));\n"
            + "  if (uDeblock > 0.0) {\n"
            + "    vec2 p = floor(gl_FragCoord.xy);\n"
            + "    vec3 d = axisD(vec2(1.0, 0.0), mod(p.x, 8.0), c, uDeblock);\n"
            + "    if (uDbV > 0.5) d += axisD(vec2(0.0, 1.0), mod(p.y, 8.0), c, uDeblock);\n"
            + "    s = clamp(s + d, 0.0, 1.0);\n"
            + "  }\n"
            // Temporal: blend with the previous output. The history is tried at 9 offsets (0 and +-2 px, 3x3) and the one whose
            // 5-tap luma cross matches this frame best is used; offset 0 wins unless another is clearly better (0.04), so flat noise
            // is not matched to noise. Slow motion is averaged along its path instead of skipped. The weight falls with the mean
            // difference (scene cuts) and with the absolute difference (a misaligned edge would blur). Same maths as TemporalMotionTest.
            // Faster motion than the search reaches is never matched, so the history is also held inside the colour range of the
            // neighbouring pixels: what does not belong there cannot smear into the picture.
            + "  if (uTemporal > 0.0) {\n"
            + "    vec2 hp = gl_FragCoord.xy * uTexel;\n"
            + "    vec4 cur = vec4(lc, luma(T(vec2(1.0, 0.0))), luma(T(vec2(-1.0, 0.0))), luma(T(vec2(0.0, 1.0))));\n"
            + "    float cur4 = luma(T(vec2(0.0, -1.0)));\n"
            + "    float cm = cur.x + cur.y + cur.z + cur.w + cur4;\n"
            + "    vec2 hq = hp; float sad = patchSad(hp, cur, cur4); float bestCost = sad;\n"
            + "    for (int j = -1; j <= 1; j++) for (int i = -1; i <= 1; i++) {\n"
            + "      if (i == 0 && j == 0) continue;\n"
            + "      vec2 q = hp + vec2(float(i), float(j)) * 2.0 * uTexel;\n"
            + "      float a = patchSad(q, cur, cur4);\n"
            + "      if (a + 0.04 < bestCost) { bestCost = a + 0.04; sad = a; hq = q; }\n"
            + "    }\n"
            + "    vec3 h = clamp(texture2D(uHist, hq).rgb, mn, mx);\n"
            + "    float hm = luma(h) + hLuma(hq + vec2(uTexel.x, 0.0)) + hLuma(hq - vec2(uTexel.x, 0.0)) + hLuma(hq + vec2(0.0, uTexel.y)) + hLuma(hq - vec2(0.0, uTexel.y));\n"
            + "    float d = (cm - hm) * 0.2;\n"
            + "    s = mix(s, h, uTemporal * 0.85 * exp(-d * d * 1111.1111) * (1.0 - smoothstep(0.10, 0.25, sad)));\n"
            + "  }\n"
            + "  gl_FragColor = vec4(s, 1.0);\n}\n";
    private static final String UP_VERT_BODY = "layout(location = 0) in vec2 aPos;\nlayout(location = 1) in vec2 aUv;\nout highp vec4 in_TEXCOORD0;\nvoid main() {\n  gl_Position = vec4(aPos, 0.0, 1.0);\n  in_TEXCOORD0 = vec4(aUv, 0.0, 0.0);\n}";
    private static final String CUBIC_FRAG = "#version 300 es\nprecision highp float;\nin highp vec4 in_TEXCOORD0;\nuniform highp sampler2D ps0;\nuniform vec4 ViewportInfo;\nuniform vec2 uOutStep;\nuniform int uMode;\nuniform float uSharp;\nuniform vec2 uAff;\nuniform int uPlanar;\nuniform int uSigned;\nuniform int uFlipY;\nuniform highp sampler2D ps1;\nuniform float uBase;\nuniform int uLuma;\nout vec4 outColor;\nvec3 fetch(vec2 p) { vec3 v; if (uPlanar != 0) { float ih = ViewportInfo.y; float y = clamp(p.y, 0.5 * ih, 1.0 - 0.5 * ih); v = vec3(textureLod(ps0, vec2(p.x, y / 3.0), 0.0).r, textureLod(ps0, vec2(p.x, (y + 1.0) / 3.0), 0.0).r, textureLod(ps0, vec2(p.x, (y + 2.0) / 3.0), 0.0).r); } else { v = textureLod(ps0, p, 0.0).rgb; } if (uSigned != 0) v = (v * 127.0 + 128.0) / 255.0; if (uAff.x != 0.0) v = v * uAff.x + uAff.y; if (uLuma != 0) { vec3 up = textureLod(ps1, p, 0.0).rgb; v = clamp(up + (v.r - dot(up, vec3(0.2126, 0.7152, 0.0722))), 0.0, 1.0); } return v; }\nvec3 bicubic(vec2 uv) {\n  vec2 texSize = ViewportInfo.zw;\n  vec2 pos = uv * texSize;\n  vec2 center = floor(pos - 0.5) + 0.5;\n  vec2 f = pos - center;\n  vec2 w0 = f * (-0.5 + f * (1.0 - 0.5 * f));\n  vec2 w1 = 1.0 + f * f * (-2.5 + 1.5 * f);\n  vec2 w2 = f * (0.5 + f * (2.0 - 1.5 * f));\n  vec2 w3 = f * f * (-0.5 + 0.5 * f);\n  vec2 w12 = w1 + w2;\n  vec2 off = w2 / w12;\n  vec2 t0 = (center - 1.0) / texSize;\n  vec2 t3 = (center + 2.0) / texSize;\n  vec2 t12 = (center + off) / texSize;\n  vec3 r = vec3(0.0);\n  r += fetch(vec2(t0.x, t0.y)) * (w0.x * w0.y);\n  r += fetch(vec2(t12.x, t0.y)) * (w12.x * w0.y);\n  r += fetch(vec2(t3.x, t0.y)) * (w3.x * w0.y);\n  r += fetch(vec2(t0.x, t12.y)) * (w0.x * w12.y);\n  r += fetch(vec2(t12.x, t12.y)) * (w12.x * w12.y);\n  r += fetch(vec2(t3.x, t12.y)) * (w3.x * w12.y);\n  r += fetch(vec2(t0.x, t3.y)) * (w0.x * w3.y);\n  r += fetch(vec2(t12.x, t3.y)) * (w12.x * w3.y);\n  r += fetch(vec2(t3.x, t3.y)) * (w3.x * w3.y);\n  return clamp(r, 0.0, 1.0);\n}\nvoid main() {\n  vec2 uv = in_TEXCOORD0.xy;\n  if (uFlipY != 0) uv.y = 1.0 - uv.y;\n  if (uMode == 0) { vec3 m = fetch(uv); if (uBase > 0.0) m = mix(m, textureLod(ps1, uv, 0.0).rgb, uBase); outColor = vec4(m, 1.0); return; }\n  vec3 c = bicubic(uv);\n  if (uBase > 0.0) c = mix(c, textureLod(ps1, uv, 0.0).rgb, uBase);\n  if (uSharp > 0.001) {\n    vec3 a = fetch(uv - vec2(uOutStep.x, 0.0));\n    vec3 b = fetch(uv + vec2(uOutStep.x, 0.0));\n    vec3 d = fetch(uv - vec2(0.0, uOutStep.y));\n    vec3 e = fetch(uv + vec2(0.0, uOutStep.y));\n    vec3 avg = (a + b + d + e) * 0.25;\n    vec3 mn = min(min(a, b), min(d, e));\n    vec3 mx = max(max(a, b), max(d, e));\n    vec3 s = c + uSharp * (c - avg);\n    s = clamp(s, min(mn, c) - 0.06, max(mx, c) + 0.06);\n    c = clamp(s, 0.0, 1.0);\n  }\n  outColor = vec4(c, 1.0);\n}";

    // Packs an RGB frame into RGBA texels that hold consecutive RGB bytes (width = 3/4 of the frame width),
    // quantised for the model input. glReadPixels of this target is exactly the model's uint8 input tensor.
    // Planar (NCHW) pack: output texel (x, y) holds bytes x*4..x*4+3 of row (y % H) of channel (y / H).
    private static final String PACK_FRAG_NCHW = "#version 300 es\nprecision highp float;\nin highp vec4 in_TEXCOORD0;\nuniform highp sampler2D src;\nuniform vec2 uQ;\nuniform float uFlip;\nuniform ivec2 uOrg;\nuniform int uTH;\nout vec4 outColor;\nvoid main() {\n  ivec2 p = ivec2(gl_FragCoord.xy);\n  int H = uTH;\n  int ch = p.y / H;\n  int row = p.y - ch * H;\n  vec4 o = vec4(0.0);\n  for (int k = 0; k < 4; k++) {\n    vec3 c = texelFetch(src, ivec2(p.x * 4 + k, row) + uOrg, 0).rgb;\n    float v = ch == 0 ? c.r : (ch == 1 ? c.g : c.b);\n    float q = floor(clamp(v / uQ.x + uQ.y, 0.0, 255.0) + 0.5);\n    if (uFlip > 0.5) q = q >= 128.0 ? q - 128.0 : q + 128.0;\n    o[k] = q / 255.0;\n  }\n  outColor = o;\n}";
    private static final String PACK_FRAG = "#version 300 es\nprecision highp float;\nin highp vec4 in_TEXCOORD0;\nuniform highp sampler2D src;\nuniform vec2 uQ;\nuniform float uFlip;\nuniform ivec2 uOrg;\nuniform int uTH;\nout vec4 outColor;\nvoid main() {\n  ivec2 p = ivec2(gl_FragCoord.xy);\n  vec4 o = vec4(0.0);\n  for (int k = 0; k < 4; k++) {\n    int bi = p.x * 4 + k;\n    int px = bi / 3;\n    int ch = bi - px * 3;\n    vec3 c = texelFetch(src, ivec2(px, p.y) + uOrg, 0).rgb;\n    float v = ch == 0 ? c.r : (ch == 1 ? c.g : c.b);\n    float q = floor(clamp(v / uQ.x + uQ.y, 0.0, 255.0) + 0.5);\n    if (uFlip > 0.5) q = q >= 128.0 ? q - 128.0 : q + 128.0;\n    o[k] = q / 255.0;\n  }\n  outColor = o;\n}";

    // Frame interpolation. GRAY_FRAG: area-averaged luma at flow resolution, 4 pixels per RGBA texel (row 0 = top).
    private static final String GRAY_FRAG = "#version 300 es\nprecision highp float;\nuniform highp sampler2D src;\nuniform vec2 uSize;\nout vec4 outColor;\nvoid main() {\n  ivec2 p = ivec2(gl_FragCoord.xy);\n  vec4 o = vec4(0.0);\n  for (int k = 0; k < 4; k++) {\n    vec2 uv = (vec2(float(p.x * 4 + k) + 0.5, float(p.y) + 0.5)) / uSize;\n    o[k] = dot(texture(src, uv).rgb, vec3(0.299, 0.587, 0.114));\n  }\n  outColor = o;\n}";
    // WARP_FRAG: mid-point frame from A and B. flow.rg = A->B, flow.ba = B->A (flow-grid pixels). Pull-back by fixed-point
    // iteration, forward/backward consistency weights, cross-fade where the two warps disagree. Output is stored top row first.
    private static final String WARP_FRAG = "#version 300 es\nprecision highp float;\nin highp vec4 in_TEXCOORD0;\nuniform highp sampler2D texA;\nuniform highp sampler2D texB;\nuniform highp sampler2D flow;\nuniform vec2 uFlowSize;\nuniform float uT;\nuniform float uEScale;\nout vec4 outColor;\nvec2 F0(vec2 q) { return textureLod(flow, q, 0.0).rg; }\nvec2 F1(vec2 q) { return textureLod(flow, q, 0.0).ba; }\nvec3 A(vec2 q) { return textureLod(texA, q, 0.0).rgb; }\nvec3 B(vec2 q) { return textureLod(texB, q, 0.0).rgb; }\nvoid main() {\n  vec2 uv = vec2(in_TEXCOORD0.x, 1.0 - in_TEXCOORD0.y);\n  vec2 inv = 1.0 / uFlowSize;\n  vec2 q0 = uv, q1 = uv, f0 = vec2(0.0), f1 = vec2(0.0);\n  for (int i = 0; i < 3; i++) { f0 = F0(q0); q0 = uv - uT * f0 * inv; }\n  for (int i = 0; i < 3; i++) { f1 = F1(q1); q1 = uv - (1.0 - uT) * f1 * inv; }\n  float e0 = length(f0 + F1(q0 + f0 * inv)) * uEScale;\n  float e1 = length(f1 + F0(q1 + f1 * inv)) * uEScale;\n  float w0 = 1.0 - smoothstep(0.4, 2.0, e0);\n  float w1 = 1.0 - smoothstep(0.4, 2.0, e1);\n  vec3 i0 = A(q0), i1 = B(q1);\n  vec3 col = (w0 * i0 + w1 * i1 + 0.025 * (i0 + i1)) / (w0 + w1 + 0.05);\n  vec2 o = vec2(4.0 / 1920.0, 4.0 / 1080.0);\n  float d = dot(abs(i0 - i1), vec3(0.3333));\n  d += dot(abs(A(q0 + vec2(o.x, 0.0)) - B(q1 + vec2(o.x, 0.0))), vec3(0.3333));\n  d += dot(abs(A(q0 - vec2(o.x, 0.0)) - B(q1 - vec2(o.x, 0.0))), vec3(0.3333));\n  d += dot(abs(A(q0 + vec2(0.0, o.y)) - B(q1 + vec2(0.0, o.y))), vec3(0.3333));\n  d += dot(abs(A(q0 - vec2(0.0, o.y)) - B(q1 - vec2(0.0, o.y))), vec3(0.3333));\n  float fb = smoothstep(0.05, 0.16, d * 0.2);\n  vec3 cf = uT < 0.5 ? A(uv) : B(uv);\n  outColor = vec4(mix(col, cf, fb), 1.0);\n}";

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
    private final Handler handler = new Handler(Looper.getMainLooper());

    /** Colour LUTs offered in the settings panel (33^3 .cube files in assets). The look setting is an index into this array, -1 = none. */
    public static final String[] LUT_ASSETS = {
            "hyperreal_rec709_33.cube", "hyperreal_punchy_rec709_33.cube",
            "hyperreal_applelog_33.cube", "hyperreal_punchy_applelog_33.cube"};

    // Look pass (LUT, clarity, vibrance on the finished frame) and GSR source cleanup (AA, dither, detail). All off by default.
    /** A colour LUT: key "asset:name.cube" (bundled) or "file:/absolute/path.cube" (imported), null = none. */
    private static final class LutSlot { String key; int tex; int size; }
    private final LutSlot lutA = new LutSlot(), lutB = new LutSlot();
    private volatile String lutKeyA, lutKeyB;
    private volatile float lutBlend;       // 0 = only LUT A, 1 = only LUT B
    private volatile boolean lutTetra;     // tetrahedral instead of trilinear interpolation
    private volatile float saturation = 1f, luminance = 0f; // 1 = unchanged; luminance in stops, 0 = unchanged
    private volatile float splitPos = -1f; // A/B split: x fraction of the screen where the graded side ends, <0 = off
    private volatile float deblockAmt;
    private volatile float lutAmt = 1f, clarity, vibrance, aaAmt, ditherAmt, detailAmt;
    private volatile float denoiseAmt, grainAmt, debandAmt, temporalAmt;
    private volatile float skinAmt;   // synthetic skin texture, 0 = off

    // ---- face restoration overlay (FaceRestorer): detail from the restored face is added to the picture inside the face mask ----
    private volatile FaceRestorer faces;
    private volatile float faceAmt;                 // 0 = off
    private int progFace;
    private boolean faceProgFailed;
    private int capFbo, capTex, capW, capH;
    private ByteBuffer capBuf;
    private ByteBuffer faceBuf;
    private final int[] faceTex = new int[FaceRestorer.MAX_FACES];
    private final int[] faceSlotId = new int[FaceRestorer.MAX_FACES];
    private final int[] faceSlotVer = new int[FaceRestorer.MAX_FACES];
    private long faceClock;                         // video time of the newest frame, ns

    public void setFaces(FaceRestorer f) { this.faces = f; }
    public void setFaceAmount(float amount) { this.faceAmt = clamp01(amount); }
    /** 0 = only add the restored face's fine detail, 1 = replace the face with the restored one (invention). */
    public void setFaceReplace(float rep) { this.faceRep = clamp01(rep); }
    private volatile float faceRep;
    /** How far the shown picture trails the newest decoded frame (generated frames and the neural pipeline hold it back). */
    public void setPictureLagMs(float ms) { this.pictureLagMs = Math.max(0f, ms); }
    private volatile float pictureLagMs = 80f;
    private volatile boolean compare; // true = show the video without denoise, cleanup or look (hold-to-compare)
    private int histFbo, histTex, histW, histH; // previous OES-copy output, for the temporal denoise
    private boolean histValid, histGap;
    private int lookFrame;
    private int progLook, progClean, progOesDn;
    private int lookFbo, lookTex, lookW, lookH, cleanFbo, cleanTex, cleanW, cleanH;
    private boolean lookActive;

    // Parallax ("window") pass: strength, eye offset and the depth map arrive from other threads, the pass itself runs on the GL thread.
    private int progPar, parFbo, parTex, parW, parH, depthTex, depthW, depthH;
    private int refFbo, refTex, refW, refH;
    private float shownK, shownX, shownY;   // the warp applied to the picture, 0 if none
    private volatile float structure, tone;
    private volatile boolean deinterlace;
    private int progComb, combFbo, combTex, combW, combH;
    // A pixel is combed when the rows above and below both differ from it the same way but it matches the rows two away.
    private static final String COMB_FRAG = "#version 300 es\n"
            + "precision highp float;\n"
            + "uniform highp sampler2D s;\n"
            + "out vec4 o;\n"
            + "vec3 P(ivec2 p) { return texelFetch(s, clamp(p, ivec2(0), textureSize(s, 0) - 1), 0).rgb; }\n"
            + "float Y(ivec2 p) { return dot(P(p), vec3(0.299, 0.587, 0.114)); }\n"
            + "void main() {\n"
            + "  ivec2 p = ivec2(gl_FragCoord.xy);\n"
            + "  float comb = 0.0;\n"
            + "  for (int x = -2; x <= 2; x++) {\n"
            + "    ivec2 q = p + ivec2(x, 0);\n"
            + "    float c = Y(q), u = Y(q - ivec2(0, 1)), d = Y(q + ivec2(0, 1));\n"
            + "    float same = 0.5 * (abs(c - Y(q - ivec2(0, 2))) + abs(c - Y(q + ivec2(0, 2))));\n"
            + "    if ((c - u) * (c - d) > 0.002 && same < 0.6 * min(abs(c - u), abs(c - d))) comb += 0.2;\n"
            + "  }\n"
            + "  vec3 soft = 0.5 * P(p) + 0.25 * (P(p - ivec2(0, 1)) + P(p + ivec2(0, 1)));\n"
            + "  o = vec4(mix(P(p), soft, smoothstep(0.2, 0.6, comb)), 1.0);\n"
            + "}\n";

    public void setDeinterlace(boolean on) { deinterlace = on; fboDirty = true; }

    private void removeCombing() {
        if (progComb == 0) progComb = build("#version 300 es\n" + UP_VERT_BODY, COMB_FRAG);
        if (progComb == 0) return;
        if (combFbo == 0 || combW != fboW || combH != fboH) {
            if (combFbo != 0) { GLES20.glDeleteFramebuffers(1, new int[]{combFbo}, 0); GLES20.glDeleteTextures(1, new int[]{combTex}, 0); }
            int[] a = makeFbo(fboW, fboH);
            combFbo = a[0]; combTex = a[1]; combW = fboW; combH = fboH;
        }
        GLES20.glBindFramebuffer(GLES20.GL_FRAMEBUFFER, combFbo);
        GLES20.glViewport(0, 0, fboW, fboH);
        GLES20.glUseProgram(progComb);
        GLES20.glActiveTexture(GLES20.GL_TEXTURE0);
        GLES20.glBindTexture(GLES20.GL_TEXTURE_2D, fboTex);
        drawQuad();
        GLES30.glBindFramebuffer(GLES30.GL_READ_FRAMEBUFFER, combFbo);
        GLES30.glBindFramebuffer(GLES30.GL_DRAW_FRAMEBUFFER, fbo);
        GLES30.glBlitFramebuffer(0, 0, fboW, fboH, 0, 0, fboW, fboH, GLES30.GL_COLOR_BUFFER_BIT, GLES30.GL_NEAREST);
        GLES20.glBindFramebuffer(GLES20.GL_FRAMEBUFFER, fbo);
    }
    private int progRelight;
    private boolean relightFailed;
    private final int[] lightFbo = new int[5], lightTex = new int[5], lightW = new int[5], lightH = new int[5];
    private int lightOut, flowSteps;
    private boolean histOk;
    private long lightKey;

    public void setRelight(float structureAmt, float toneAmt) { structure = structureAmt; tone = toneAmt; }
    private volatile float parStrength, parEyeX, parEyeY, parMaxShift = 0.03f;
    private volatile float[] pendingDepth;
    private int pendingDepthW, pendingDepthH;
    private volatile boolean depthClear;

    // Depth capture: a model-sized copy of each presented frame feeds the motion gate and the depth runner.
    private volatile DepthRunner depthRunner;
    private DepthRunner gatedRunner; // GL thread: the runner the gate belongs to
    private ParallaxMath.MotionGate motionGate;
    private float[] lastThumb;
    private int progCapture, depthCapFbo, depthCapTex;
    private final ByteBuffer capBuffer = ByteBuffer.allocateDirect(DepthInput.WIDTH * DepthInput.HEIGHT * 4);
    // The quad flips v into a framebuffer; undoing it makes glReadPixels return the top row first.
    private static final String CAPTURE_FRAG = "#version 300 es\nprecision highp float;\nin highp vec4 in_TEXCOORD0;\nuniform highp sampler2D ps0;\nout vec4 outColor;\nvoid main() {\n  outColor = textureLod(ps0, vec2(in_TEXCOORD0.x, 1.0 - in_TEXCOORD0.y), 0.0);\n}";

    /** Time from the screen being captured to this frame being drawn. Only meaningful for screen-capture input (the game overlay). */
    public volatile float captureLagMs;
    private int oesTex;
    private int progOes, progCubic, progGsr;
    private int fbo, fboTex, fboW, fboH;
    private final int[] ringFbo = new int[2], ringTex = new int[2];
    private int cur, prevIdx;
    private volatile boolean fboDirty = true; // set from any thread: redo the OES copy even without a new video frame
    private SurfaceTexture surfaceTexture;
    private Surface surface;
    private boolean hasFrame;
    private int surfW, surfH;

    private volatile int mode = MODE_GSR;
    private volatile int heat;   // HeatGuard level: first the effects stop, then AI upscaling
    private volatile float sharp = 0.8f;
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
    private long npuPending;   // seq of the frame the NPU thread is working on, 0 = none
    // Neural strength: the model input is kept for the frame being computed (baseInFlight) and the one on screen (baseShown),
    // and the plain upscale of it is blended back over the model output. Orientation matches rgbTex because both come from the same texture rows.
    private final int[] baseFbo = new int[2], baseTex = new int[2];
    private int baseW, baseH, baseInFlight = -1, baseShown = -1;
    private volatile float baseMix;   // 0 = model only, 1 = plain upscale only

    /** mix: 0 = model output only (default), 1 = plain upscale only. Single-frame NPU path only. */
    public void setNeuralBlend(float mix) { this.baseMix = Math.max(0f, Math.min(1f, mix)); }
    private int missStreak;
    private volatile boolean neuralReady;
    private volatile float neuralBudgetMs;
    private volatile float neuralMs;
    private volatile String neuralDemotion;
    private float neuralEma;
    private int neuralSlowCount;

    // ---- frame interpolation (2x frame rate; one frame of display delay) ----
    private static final int FLOW_W = 480; // flow grid width (flow cost scales with pixels; 960 measured 140 ms on device)
    private static final boolean FLOW_FAST_PRESET = false; // ULTRAFAST: ~0.2 dB behind FAST in tests, half the time
    private volatile boolean interpWanted;
    private volatile String interpProblem;
    private volatile String interpInfo = "";
    private FlowEngine flow;
    private int flowFailedKey;
    private int progWarp, progGray, grayFbo, grayTex, grayW, grayH;
    private int flowTex, flowTexW, flowTexH;
    private int midFbo, midTex, midW, midH;
    private final int[] srFbo = new int[2], srTexRing = new int[2];
    private final boolean[] srValid = new boolean[2];
    private int srW, srH;
    private int captureSlot = -1;
    private boolean interpWasOn, havePrev, midNeural, midShown;
    private int lastShown = -1; // ring slot, or -1 = the generated frame
    private long iSeq, lastTsNs;
    private float dtMs;
    private byte[] prevGray;
    private ByteBuffer grayBuf;
    private volatile boolean flushDue;
    private volatile int timerGen;
    private int stMid, stSkip;
    private float stWait, stIngest;
    private long stStart;

    public UpscaleRenderer(Context ctx, GLSurfaceView view, Callback callback) {
        this.ctx = ctx.getApplicationContext();
        this.view = view;
        this.callback = callback;
        quad = ByteBuffer.allocateDirect(QUAD.length * 4).order(ByteOrder.nativeOrder()).asFloatBuffer();
        quad.put(QUAD).position(0);
        Matrix.setIdentityM(texMat, 0);
    }

    /** What the phone's temperature allows (a HeatGuard level), any thread. The user's settings are left as they are. */
    public void setHeat(int level) { heat = level; view.requestRender(); }

    public void setMode(int m) { mode = m; shaderFailed = false; shaderProblem = null; view.requestRender(); }
    /** Returns (once) why a neural shader preset was switched off, or null. */
    public String takeShaderProblem() { String p = shaderNotice; shaderNotice = null; return p; }
    private static boolean isShader(int m) { return m == MODE_ARTCNN || m == MODE_ANIME4K; }
    public void setSharpness(float s) { sharp = Math.max(0f, Math.min(1f, s)); view.requestRender(); }
    /**
     * Look settings, any thread, all 0..1. [lutStrength] scales whichever LUT is chosen (see setLut).
     * [aa], [dither] and [detail] only apply to GSR output; [lutStrength], [clarity] and [vibrance] apply to every mode;
     * [denoise] cleans the decoded frame before any upscaler; [grain] adds fine animated film grain after everything else.
     */
    public void setLook(float lutStrength, float clarity, float vibrance, float aa, float dither, float detail, float denoise, float grain) {
        this.lutAmt = clamp01(lutStrength);
        this.clarity = clamp01(clarity);
        this.vibrance = clamp01(vibrance);
        this.aaAmt = clamp01(aa);
        this.ditherAmt = clamp01(dither);
        this.detailAmt = clamp01(detail);
        final float dn = clamp01(denoise);
        if (dn != this.denoiseAmt) fboDirty = true; // the denoise runs in the OES copy, so a paused frame must be copied again
        this.denoiseAmt = dn;
        this.grainAmt = clamp01(grain);
        view.requestRender();
    }
    /**
     * [deband] smooths gradient steps and dithers the output (look pass, all modes); [temporal] blends static areas with the
     * previous frame to remove compression noise, and [deblock] softens 8x8 block borders (both in the OES copy, all modes).
     * Any thread, 0..1, 0 = off.
     */
    public void setClean(float deband, float temporal, float deblock) {
        final float db = clamp01(deblock);
        if (db != this.deblockAmt) fboDirty = true; // the deblock runs in the OES copy
        this.deblockAmt = db;
        this.debandAmt = clamp01(deband);
        final float tn = clamp01(temporal);
        if (tn != this.temporalAmt) fboDirty = true;
        this.temporalAmt = tn;
        view.requestRender();
    }

    /**
     * Colour LUTs, any thread. Keys: "asset:name.cube" or "file:/path.cube", null = none. With two LUTs, [blend] 0 shows
     * only A and 1 only B. [tetrahedral] picks the interpolation (sharper hue lines, a little more GPU work than trilinear).
     */
    public void setLut(String keyA, String keyB, float blend, boolean tetrahedral) {
        if (keyA == null && keyB != null) { keyA = keyB; keyB = null; } // B alone is just A
        this.lutKeyA = keyA;
        this.lutKeyB = keyB;
        this.lutBlend = clamp01(blend);
        this.lutTetra = tetrahedral;
        view.requestRender();
    }

    /** Grade controls that work with or without a LUT: [saturation] 1 = unchanged (0 = grey, 2 = double); [luminanceStops] 0 = unchanged. */
    public void setGrade(float saturation, float luminanceStops) {
        this.saturation = Math.max(0f, Math.min(2f, saturation));
        this.luminance = Math.max(-1f, Math.min(1f, luminanceStops));
        view.requestRender();
    }

    /** Real-time A/B: the left [pos] of the screen shows the frame before the look pass, the right the graded frame. <0 = off. */
    public void setSplit(float pos) {
        this.splitPos = pos < 0f ? -1f : clamp01(pos);
        view.requestRender();
    }

    /** Hold-to-compare: true shows the decoded video with only the upscaler, false restores the look. Any thread. */
    public void setCompare(boolean on) {
        if (on != compare) fboDirty = true; // denoise lives in the OES copy, so a paused frame must be copied again
        compare = on;
        view.requestRender();
    }

    private static float clamp01(float v) { return Math.max(0f, Math.min(1f, v)); }
    public void setSourceSize(int w, int h) { srcW = w; srcH = h; view.requestRender(); }
    private volatile int bufferW, bufferH;
    public volatile int framesIn, framesDrawn;
    /** For screen capture: unlike a video decoder, a virtual display does not size the buffers it writes into. */
    public void setCaptureSize(int w, int h) {
        bufferW = w; bufferH = h;
        final SurfaceTexture st = surfaceTexture;
        if (st != null) st.setDefaultBufferSize(w, h);
        setSourceSize(w, h);
    }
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
        rgbValid = false; missStreak = 0; npuPending = 0; baseInFlight = -1; baseShown = -1; mdlW = 0; mdlH = 0; mdlFbo = 0; mdlTex = 0; packFbo = 0; packTex = 0; rgbTex = 0; rgbTexW = 0; rgbTexH = 0;
        this.neuralBudgetMs = budgetMs;
        this.neuralReady = eng != null;
        this.neuralEma = 0f; this.neuralSlowCount = 0; this.neuralDemotion = null;
        if (upBmp != null) { upBmp.recycle(); upBmp = null; }
        srValid[0] = false; srValid[1] = false; srW = 0; srH = 0;
    }
    /** Turns 2x frame interpolation on or off (any thread). */
    public void setInterpolation(boolean on) {
        if (on) { interpProblem = null; flowFailedKey = 0; }
        interpWanted = on;
        view.requestRender();
    }
    public String getInterpProblem() { return interpProblem; }
    public String getInterpInfo() { return interpInfo; }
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
        ringFbo[0] = 0; ringFbo[1] = 0; ringTex[0] = 0; ringTex[1] = 0; cur = 0;
        progWarp = 0; progGray = 0; grayFbo = 0; grayTex = 0; grayW = 0; grayH = 0; flowTex = 0; flowTexW = 0; flowTexH = 0; midFbo = 0; midTex = 0; midW = 0; midH = 0;
        srFbo[0] = 0; srFbo[1] = 0; srTexRing[0] = 0; srTexRing[1] = 0; srValid[0] = false; srValid[1] = false; srW = 0; srH = 0;
        interpWasOn = false; havePrev = false; lastShown = -1; prevGray = null; timerGen++;
        progPack = 0; mdlFbo = 0; mdlTex = 0; packFbo = 0; packTex = 0; mdlW = 0; mdlH = 0; rgbTex = 0; rgbTexW = 0; rgbTexH = 0; rgbValid = false; npuPending = 0; baseInFlight = -1; baseShown = -1; baseFbo[0] = 0; baseFbo[1] = 0; baseTex[0] = 0; baseTex[1] = 0; baseW = 0; baseH = 0;
        progFace = 0; faceProgFailed = false; capFbo = 0; capTex = 0; capW = 0; capH = 0; java.util.Arrays.fill(faceTex, 0); java.util.Arrays.fill(faceSlotId, 0); java.util.Arrays.fill(faceSlotVer, 0);
        progLook = 0; progClean = 0; progOesDn = 0; lookFbo = 0; lookTex = 0; lookW = 0; lookH = 0; cleanFbo = 0; cleanTex = 0; cleanW = 0; cleanH = 0;
        progPar = 0; parFbo = 0; parTex = 0; parW = 0; parH = 0; depthTex = 0; depthW = 0; depthH = 0;
        progComb = 0; combFbo = 0; combTex = 0;
        progRelight = 0; relightFailed = false; java.util.Arrays.fill(lightFbo, 0); java.util.Arrays.fill(lightTex, 0); lightOut = 0; histOk = false; flowSteps = 0;
        refFbo = 0; refTex = 0; refW = 0; refH = 0;
        progCapture = 0; depthCapFbo = 0; depthCapTex = 0;
        lutA.key = null; lutA.tex = 0; lutA.size = 0; lutB.key = null; lutB.tex = 0; lutB.size = 0; lookActive = false;
        histFbo = 0; histTex = 0; histW = 0; histH = 0; histValid = false; histGap = false;
        frameAvailable.set(false);

        int[] t = new int[1];
        GLES20.glGenTextures(1, t, 0);
        oesTex = t[0];
        GLES20.glBindTexture(GLES11Ext.GL_TEXTURE_EXTERNAL_OES, oesTex);
        GLES20.glTexParameteri(GLES11Ext.GL_TEXTURE_EXTERNAL_OES, GLES20.GL_TEXTURE_MIN_FILTER, GLES20.GL_LINEAR);
        GLES20.glTexParameteri(GLES11Ext.GL_TEXTURE_EXTERNAL_OES, GLES20.GL_TEXTURE_MAG_FILTER, GLES20.GL_LINEAR);
        GLES20.glTexParameteri(GLES11Ext.GL_TEXTURE_EXTERNAL_OES, GLES20.GL_TEXTURE_WRAP_S, GLES20.GL_CLAMP_TO_EDGE);
        GLES20.glTexParameteri(GLES11Ext.GL_TEXTURE_EXTERNAL_OES, GLES20.GL_TEXTURE_WRAP_T, GLES20.GL_CLAMP_TO_EDGE);

        shaderChain = null; shaderOut = null; shaderFailed = false;   // the old context took its GL objects with it
        progOes = build(OES_VERT, OES_FRAG);
        try { progOesDn = build(OES_VERT, OES_DENOISE_FRAG); } catch (Exception e) { Log.w(TAG, "Denoise shader not available: " + e.getMessage()); }
        progCubic = build("#version 300 es\n" + UP_VERT_BODY, CUBIC_FRAG);
        try {
            progLook = build("#version 300 es\n" + UP_VERT_BODY, readAsset("look.frag"));
            progClean = build("#version 300 es\n" + UP_VERT_BODY, readAsset("cleanup.frag"));
        } catch (Exception e) {
            Log.w(TAG, "Look shaders not available: " + e.getMessage());
        }
        try {
            progPar = build("#version 300 es\n" + UP_VERT_BODY, readAsset("parallax.frag"));
        } catch (Exception e) {
            Log.w(TAG, "Parallax shader not available: " + e.getMessage());
        }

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
        if (bufferW > 0) surfaceTexture.setDefaultBufferSize(bufferW, bufferH);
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
        framesIn++;
        frameAvailable.set(true);
        view.requestRender();
    }

    /** Per-stage numbers for the diagnostics report. */
    public String diagReport(String depthStatus) {
        final FaceRestorer f = faces;
        final SrEngine sr = neuralEngine;
        return diag.pacing()
                + "\nmode " + mode + " | interpolation " + (interpWasOn ? "on" : "off") + String.format(java.util.Locale.US, " | flow %.1f ms", flowMs)
                + "\nsurface " + surfW + "x" + surfH + " | source " + fboW + "x" + fboH + (neuralEngine != null ? " | SR out " + srW + "x" + srH : "")
                + "\nSR: " + (sr == null ? "none" : sr.backend + String.format(java.util.Locale.US, " | full-frame benchmark %.1f ms", sr.lastBenchMs()))
                + (isShader(mode) ? "\nshader: " + (shaderProblem != null ? shaderProblem
                        : interpWasOn ? "off while interpolation is on"
                        : String.format(java.util.Locale.US, "%d passes, %.1f ms a frame", shaderChain == null ? 0 : shaderChain.passCount(), shaderMs)) : "")
                + "\nfaces: " + (f == null ? "off" : f.info())
                + "\ndepth: " + depthStatus
                + "\nrelight structure " + structure + " tone " + tone + " | deinterlace " + deinterlace + "\n";
    }

    private final Diagnostics diag = new Diagnostics();
    private volatile float flowMs;
    private boolean diagNew;
    private volatile java.util.function.Consumer<int[][]> captureTo;

    public void resetDiagnostics() { diag.reset(); }

    /** Asks for the next presented frame, before and after processing. The callback gets {before, beforeSize, after, afterSize} on the GL thread. */
    public void captureNextFrame(java.util.function.Consumer<int[][]> done) { captureTo = done; }

    private int[] readRows(int w, int h, boolean flip) {
        final java.nio.ByteBuffer bb = java.nio.ByteBuffer.allocateDirect(w * h * 4).order(java.nio.ByteOrder.nativeOrder());
        GLES20.glReadPixels(0, 0, w, h, GLES20.GL_RGBA, GLES20.GL_UNSIGNED_BYTE, bb);
        final java.nio.IntBuffer ib = bb.asIntBuffer();
        final int[] px = new int[w * h];
        for (int y = 0; y < h; y++) {
            final int row = flip ? h - 1 - y : y;
            for (int x = 0; x < w; x++) {
                final int p = ib.get(row * w + x);   // bytes R G B A in memory order
                final int r = p & 0xFF, g = (p >> 8) & 0xFF, b = (p >> 16) & 0xFF;
                px[y * w + x] = 0xFF000000 | (r << 16) | (g << 8) | b;
            }
        }
        return px;
    }

    @Override
    public void onDrawFrame(GL10 gl) {
        diagNew = false;
        drawFrameInner(gl);
        if (diagNew) diag.onNewFrame(System.nanoTime());
        final java.util.function.Consumer<int[][]> done = captureTo;
        if (done == null) return;
        captureTo = null;
        try {
            final int[][] out = new int[4][];
            final int[] id = new int[1];
            GLES20.glGenFramebuffers(1, id, 0);
            GLES20.glBindFramebuffer(GLES20.GL_FRAMEBUFFER, id[0]);
            GLES20.glFramebufferTexture2D(GLES20.GL_FRAMEBUFFER, GLES20.GL_COLOR_ATTACHMENT0, GLES20.GL_TEXTURE_2D, fboTex, 0);
            out[0] = readRows(fboW, fboH, false);   // the texture is stored top row first
            out[1] = new int[]{fboW, fboH};
            GLES20.glBindFramebuffer(GLES20.GL_FRAMEBUFFER, 0);
            GLES20.glDeleteFramebuffers(1, id, 0);
            out[2] = readRows(surfW, surfH, true);
            out[3] = new int[]{surfW, surfH};
            done.accept(out);
        } catch (RuntimeException e) {
            Log.w(TAG, "Diagnostic capture failed: " + e.getMessage());
            done.accept(null);
        }
    }

    private void drawFrameInner(GL10 gl) {
        boolean newFrame = false;
        long tsNs = 0;
        if (surfaceTexture != null && frameAvailable.getAndSet(false)) {
            try {
                surfaceTexture.updateTexImage();
                surfaceTexture.getTransformMatrix(texMat);
                tsNs = surfaceTexture.getTimestamp();
                captureLagMs = tsNs > 0 ? (System.nanoTime() - tsNs) / 1e6f : 0f;
                hasFrame = true;
                newFrame = true;
                diagNew = true;
                framesDrawn++;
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

        // frame interval and whether this frame directly follows the previous one
        boolean pairOk = false;
        if (newFrame) {
            if (tsNs > 0 && lastTsNs > 0) {
                float d = (tsNs - lastTsNs) / 1e6f;
                histGap = d < 0f || d > 250f; // seek or stall: the previous frame is not a neighbour
                if (d >= 4f && d <= 250f) dtMs = dtMs == 0f ? d : dtMs * 0.8f + d * 0.2f;
                pairOk = d >= 4f && d <= 120f;
            } else {
                pairOk = tsNs <= 0 && havePrev;
            }
            lastTsNs = tsNs;
            if (tsNs > 0) faceClock = tsNs; else faceClock += (long) ((dtMs > 0f ? dtMs : 41.7f) * 1e6f);
            if (histGap && faces != null) faces.reset();
        }

        final boolean interp = interpActive(sw, sh);
        if (interp != interpWasOn) {
            interpWasOn = interp; havePrev = false; prevGray = null; lastShown = -1; midShown = false;
            srValid[0] = false; srValid[1] = false; timerGen++; stStart = 0;
        }
        if (interp && newFrame) { prevIdx = cur; cur ^= 1; selectSlot(); }

        if (newFrame || fboDirty) {
            GLES20.glBindFramebuffer(GLES20.GL_FRAMEBUFFER, fbo);
            GLES20.glViewport(0, 0, fboW, fboH);
            final boolean cmp = compare;
            final float dn = cmp ? 0f : denoiseAmt;
            final float db = cmp ? 0f : deblockAmt;
            final boolean temporal = !cmp && temporalAmt > 0f && progOesDn != 0 && ensureHist();
            if (!temporal || histGap) histValid = false; // start again from this frame
            final int po = ((dn > 0f || temporal || db > 0f) && progOesDn != 0) ? progOesDn : progOes;
            GLES20.glUseProgram(po);
            GLES20.glActiveTexture(GLES20.GL_TEXTURE0);
            GLES20.glBindTexture(GLES11Ext.GL_TEXTURE_EXTERNAL_OES, oesTex);
            GLES20.glUniform1i(GLES20.glGetUniformLocation(po, "uTex"), 0);
            GLES20.glUniformMatrix4fv(GLES20.glGetUniformLocation(po, "uTexMat"), 1, false, texMat, 0);
            if (po == progOesDn) {
                GLES20.glUniform2f(GLES20.glGetUniformLocation(po, "uTexel"), 1f / fboW, 1f / fboH);
                GLES20.glUniform1f(GLES20.glGetUniformLocation(po, "uStrength"), dn);
                // A step of +1 in vUv.y moves one row up in the frame buffer only if the transform below says so (the quad flips v;
                // the decoder's transform usually flips it again), so the deblock gets a signed step to tell "above" from "below".
                GLES20.glUniform2f(GLES20.glGetUniformLocation(po, "uStep"), (texMat[0] >= 0f ? 1f : -1f) / fboW, (texMat[5] < 0f ? 1f : -1f) / fboH);
                GLES20.glUniform1f(GLES20.glGetUniformLocation(po, "uDeblock"), db);
                GLES20.glUniform1f(GLES20.glGetUniformLocation(po, "uDbV"), fboH % 8 == 0 ? 1f : 0f); // the vertical grid is only known to line up when the height is a multiple of 8
                // A paused re-copy (no new frame) must not blend with its own earlier output, or a slider change would barely show.
                GLES20.glUniform1f(GLES20.glGetUniformLocation(po, "uTemporal"), temporal && histValid && newFrame ? temporalAmt : 0f);
                GLES20.glActiveTexture(GLES20.GL_TEXTURE1);
                GLES20.glBindTexture(GLES20.GL_TEXTURE_2D, temporal ? histTex : 0);
                GLES20.glUniform1i(GLES20.glGetUniformLocation(po, "uHist"), 1);
                GLES20.glActiveTexture(GLES20.GL_TEXTURE0);
            }
            drawQuad();
            sourceSeq++;
            if (deinterlace && !cmp) removeCombing();
            if (temporal && newFrame) {
                // keep this frame's output as the next frame's history
                GLES30.glBindFramebuffer(GLES30.GL_READ_FRAMEBUFFER, fbo);
                GLES30.glBindFramebuffer(GLES30.GL_DRAW_FRAMEBUFFER, histFbo);
                GLES30.glBlitFramebuffer(0, 0, fboW, fboH, 0, 0, fboW, fboH, GLES30.GL_COLOR_BUFFER_BIT, GLES30.GL_NEAREST);
                histValid = true;
            }
            if (newFrame) captureFaces();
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
        if (heat >= HeatGuard.NO_AI && (m == MODE_NEURAL || isShader(m))) {
            npuPending = 0; rgbValid = false;   // a result left over from before would flash up when AI comes back
            missStreak = 0; neuralSlowCount = 0; neuralEma = 0f;   // and hot-phone timings would count against it
            m = progGsr != 0 ? MODE_GSR : MODE_BICUBIC;
        }

        if (interp) { drawInterp(newFrame, pairOk, m); return; }

        if (m == MODE_NEURAL) {
            if (neuralEngine != null && neuralReady && (neuralEngine.isFullFrame() ? drawNeuralWhole(newFrame) : drawNeural())) return;
            m = progGsr != 0 ? MODE_GSR : MODE_BICUBIC; // never stall: fall back to GSR
        }
        if (!isShader(m) && shaderChain != null) { shaderChain.release(); shaderChain = null; shaderOut = null; }   // free its textures
        if (isShader(m)) {
            if (drawShader(m)) return;
            m = progGsr != 0 ? MODE_GSR : MODE_BICUBIC;
        }
        presentSource(fboTex, fboW, fboH, m);
    }

    /** Full-frame or tiled neural draw. With parallax on, the result goes to a texture first so it can be warped. */
    private boolean drawNeuralWhole(boolean newFrame) {
        final boolean warp = depthRunner != null && !compare && heat < HeatGuard.NO_EFFECTS;
        if (warp) { captureSlot = 0; srValid[0] = false; }
        final boolean drawn;
        try {
            drawn = neuralEngine.isTiled(fboW, fboH) ? drawNeuralTiled(newFrame) : drawNeuralFull(newFrame);
        } finally { captureSlot = -1; }
        if (drawn && warp && srValid[0]) presentNeuralTex(srTexRing[0], srW, srH);
        return drawn;
    }

    /** ArtCNN / Anime4K. False when the preset cannot run or cannot keep up; the caller then draws with GSR. */
    private boolean drawShader(int m) {
        if (shaderFailed || compare) return false;
        final int preset = m == MODE_ARTCNN ? ShaderChain.ARTCNN : ShaderChain.ANIME4K;
        try {
            if (shaderChain == null || shaderChain.preset() != preset) {
                if (shaderChain != null) shaderChain.release();
                shaderChain = null; shaderOut = null;
                shaderChain = new ShaderChain(ctx, preset);
                shaderBudget.reset();
            }
            // A redraw of the same picture (slider, parallax, pause) reuses the last result.
            if (shaderOut == null || shaderSeq != sourceSeq || shaderSurfW != surfW || shaderSurfH != surfH) {
                GLES20.glFinish();
                final long t0 = System.nanoTime();
                shaderOut = shaderChain.run(fboTex, fboW, fboH, surfW, surfH);
                GLES20.glFinish();
                shaderMs = (System.nanoTime() - t0) / 1e6f;
                shaderSeq = sourceSeq; shaderSurfW = surfW; shaderSurfH = surfH;
                if (shaderBudget.add(shaderMs))
                    return shaderOff(String.format(java.util.Locale.US, "Too slow on this video (%.0f ms a frame), using GSR", shaderBudget.averageMs()));
            }
        } catch (RuntimeException e) {
            Log.e(TAG, "Neural shader failed", e);
            return shaderOff(e.getMessage() != null ? e.getMessage() : "Neural shader failed");
        }
        presentNeuralTex(shaderOut.tex, shaderOut.w, shaderOut.h);
        return true;
    }

    private boolean shaderOff(String why) {
        shaderFailed = true; shaderProblem = why; shaderNotice = why; shaderOut = null;
        if (shaderChain != null) { shaderChain.release(); shaderChain = null; }   // a retry starts fresh
        GLES20.glBindFramebuffer(GLES20.GL_FRAMEBUFFER, 0);
        GLES20.glActiveTexture(GLES20.GL_TEXTURE0);
        return false;
    }

    private ShaderChain shaderChain;
    private ShaderChain.Out shaderOut;
    private final ShaderBudget shaderBudget = new ShaderBudget(36f, 12, 48);   // 24 fps leaves 41.7 ms a frame
    private int sourceSeq, shaderSeq, shaderSurfW, shaderSurfH;
    private volatile float shaderMs;
    private volatile boolean shaderFailed;
    private volatile String shaderProblem, shaderNotice;

    /** Draws a plain RGBA frame texture (top row first) to the screen with the GSR / bicubic / bilinear shaders. */
    private void presentSource(int tex, int w, int h, int m) {
        int prog = (m == MODE_GSR && progGsr != 0) ? progGsr : progCubic;
        if (prog == 0) return;
        final int src = parallaxSource(prog == progGsr ? cleanSource(tex, w, h) : tex, w, h); // AA / dither / detail feed GSR only; parallax warps whatever is read
        beginScreen();
        GLES20.glUseProgram(prog);
        GLES20.glActiveTexture(GLES20.GL_TEXTURE0);
        GLES20.glBindTexture(GLES20.GL_TEXTURE_2D, src);
        GLES20.glUniform1i(GLES20.glGetUniformLocation(prog, "ps0"), 0);
        float[] vi = {1f / w, 1f / h, w, h};
        GLES20.glUniform4fv(GLES20.glGetUniformLocation(prog, "ViewportInfo"), 1, vi, 0);
        if (prog == progGsr) {
            GLES20.glUniform1f(GLES20.glGetUniformLocation(prog, "uEdgeSharpness"), 1.0f + sharp);
        } else {
            GLES20.glUniform2f(GLES20.glGetUniformLocation(prog, "uOutStep"), 1f / surfW, 1f / surfH);
            GLES20.glUniform2f(GLES20.glGetUniformLocation(prog, "uAff"), 0f, 0f);
            GLES20.glUniform1i(GLES20.glGetUniformLocation(prog, "uMode"), m == MODE_BILINEAR ? 0 : 1);
            GLES20.glUniform1i(GLES20.glGetUniformLocation(prog, "uPlanar"), 0);
            GLES20.glUniform1i(GLES20.glGetUniformLocation(prog, "uSigned"), 0);
            GLES20.glUniform1i(GLES20.glGetUniformLocation(prog, "uFlipY"), 0);
            GLES20.glUniform1f(GLES20.glGetUniformLocation(prog, "uSharp"), m == MODE_BILINEAR ? 0f : sharp * 0.8f);
        }
        drawQuad();
        endScreen();
    }

    /** Draws an already-upscaled neural frame (plain RGBA, top row first) to the screen. */
    private void presentNeuralTex(int tex, int w, int h) {
        final int src = parallaxSource(tex, w, h);
        beginScreen();
        GLES20.glUseProgram(progCubic);
        GLES20.glActiveTexture(GLES20.GL_TEXTURE0);
        GLES20.glBindTexture(GLES20.GL_TEXTURE_2D, src);
        GLES20.glUniform1i(GLES20.glGetUniformLocation(progCubic, "ps0"), 0);
        GLES20.glUniform4f(GLES20.glGetUniformLocation(progCubic, "ViewportInfo"), 1f / w, 1f / h, w, h);
        GLES20.glUniform2f(GLES20.glGetUniformLocation(progCubic, "uOutStep"), 1f / surfW, 1f / surfH);
        GLES20.glUniform2f(GLES20.glGetUniformLocation(progCubic, "uAff"), 0f, 0f);
        GLES20.glUniform1i(GLES20.glGetUniformLocation(progCubic, "uMode"), 1);
        GLES20.glUniform1i(GLES20.glGetUniformLocation(progCubic, "uPlanar"), 0);
        GLES20.glUniform1i(GLES20.glGetUniformLocation(progCubic, "uSigned"), 0);
        GLES20.glUniform1i(GLES20.glGetUniformLocation(progCubic, "uFlipY"), 0);
        GLES20.glUniform1f(GLES20.glGetUniformLocation(progCubic, "uSharp"), 0f);
        drawQuad();
        endScreen();
    }

    // ---------------------------------------------------------------------------------------------------
    // Look pass. Every draw that ends on the screen goes beginScreen() ... endScreen(). With a look setting on, the frame
    // is drawn into an output-sized texture first and endScreen() runs look.frag from it to the screen; otherwise
    // beginScreen() just binds the screen and endScreen() does nothing.
    // ---------------------------------------------------------------------------------------------------
    /** Strength of the synthetic skin texture (look.frag), 0..1. */
    public void setSkin(float amount) { this.skinAmt = clamp01(amount); }

    private volatile float casAmt;
    private volatile float[] fx = new float[LookSettings.FX_KEYS.length];
    private static final String[] FX_UNIFORMS = {"uBloom", "uRain", "uFog", "uRelief", "uGloss", "uReflect"};
    private static final int FX_BLOOM = 0;
    /** Screen-space effects (look.frag), 0..1 each, in the order of LookSettings.FX_KEYS. */
    public void setFx(float[] amounts) { this.fx = amounts.clone(); view.requestRender(); }
    private boolean fxOn() {
        if (heat >= HeatGuard.NO_EFFECTS) return false;
        for (float v : fx) if (v > 0f) return true;
        return false;
    }
    /** Contrast adaptive sharpening (look.frag), 0..1, any upscaler. */
    public void setCas(float amount) { this.casAmt = clamp01(amount); view.requestRender(); }

    private boolean lookWanted() {
        return progLook != 0 && !compare && ((lutKeyA != null && lutAmt > 0f) || clarity > 0f || vibrance > 0f || grainAmt > 0f || skinAmt > 0f || debandAmt > 0f || casAmt > 0f || fxOn()
                || saturation != 1f || luminance != 0f || splitPos >= 0f);
    }

    private void beginScreen() {
        lookActive = lookWanted() && ensureTarget(true);
        GLES20.glBindFramebuffer(GLES20.GL_FRAMEBUFFER, lookActive ? lookFbo : 0);
        GLES20.glViewport(0, 0, surfW, surfH);
    }

    private void endScreen() {
        drawFaces();
        if (!lookActive) return;
        lookActive = false;
        syncLut(lutA, lutKeyA, GLES20.GL_TEXTURE3);
        syncLut(lutB, lutKeyB, GLES20.GL_TEXTURE4);
        final boolean useLut = lutA.tex != 0 && lutAmt > 0f;
        final boolean useB = useLut && lutB.tex != 0 && lutBlend > 0f;
        GLES20.glBindFramebuffer(GLES20.GL_FRAMEBUFFER, 0);
        GLES20.glViewport(0, 0, surfW, surfH);
        GLES20.glUseProgram(progLook);
        GLES20.glActiveTexture(GLES20.GL_TEXTURE3);
        GLES30.glBindTexture(GLES30.GL_TEXTURE_3D, useLut ? lutA.tex : 0);
        GLES20.glActiveTexture(GLES20.GL_TEXTURE4);
        GLES30.glBindTexture(GLES30.GL_TEXTURE_3D, useB ? lutB.tex : 0);
        GLES20.glActiveTexture(GLES20.GL_TEXTURE0);
        GLES20.glBindTexture(GLES20.GL_TEXTURE_2D, lookTex);
        final float[] effects = heat >= HeatGuard.NO_EFFECTS ? new float[FX_UNIFORMS.length] : fx;
        final boolean bloom = effects[FX_BLOOM] > 0f;
        if (bloom) GLES20.glGenerateMipmap(GLES20.GL_TEXTURE_2D);
        GLES20.glTexParameteri(GLES20.GL_TEXTURE_2D, GLES20.GL_TEXTURE_MIN_FILTER, bloom ? GLES20.GL_LINEAR_MIPMAP_LINEAR : GLES20.GL_LINEAR);
        for (int i = 0; i < FX_UNIFORMS.length; i++) GLES20.glUniform1f(GLES20.glGetUniformLocation(progLook, FX_UNIFORMS[i]), effects[i]);
        GLES20.glUniform1f(GLES20.glGetUniformLocation(progLook, "uTime"), (System.nanoTime() % 1_000_000_000_000L) / 1e9f);
        GLES20.glUniform1i(GLES20.glGetUniformLocation(progLook, "ps0"), 0);
        GLES20.glUniform1i(GLES20.glGetUniformLocation(progLook, "uLut"), 3);
        GLES20.glUniform1i(GLES20.glGetUniformLocation(progLook, "uLutB"), 4);
        GLES20.glUniform2f(GLES20.glGetUniformLocation(progLook, "uRes"), surfW, surfH);
        GLES20.glUniform1f(GLES20.glGetUniformLocation(progLook, "uClarity"), clarity);
        GLES20.glUniform1f(GLES20.glGetUniformLocation(progLook, "uVibrance"), vibrance);
        GLES20.glUniform1f(GLES20.glGetUniformLocation(progLook, "uLutAmt"), useLut ? lutAmt : 0f);
        GLES20.glUniform1f(GLES20.glGetUniformLocation(progLook, "uGrain"), grainAmt);
        GLES20.glUniform1f(GLES20.glGetUniformLocation(progLook, "uSkin"), skinAmt);
        GLES20.glUniform1f(GLES20.glGetUniformLocation(progLook, "uCas"), casAmt);
        GLES20.glUniform1f(GLES20.glGetUniformLocation(progLook, "uDeband"), debandAmt);
        // the source's gradient steps are stretched by the upscale, so search about 6 source pixels out
        GLES20.glUniform1f(GLES20.glGetUniformLocation(progLook, "uRange"), Math.max(8f, Math.min(48f, 6f * surfH / Math.max(1, srcH))));
        lookFrame = (lookFrame + 1) & 63;
        GLES20.glUniform1f(GLES20.glGetUniformLocation(progLook, "uFrame"), lookFrame);
        // LUT texel centres: col * (N-1)/N + 0.5/N
        GLES20.glUniform2f(GLES20.glGetUniformLocation(progLook, "uLutMap"), lutA.size > 0 ? (lutA.size - 1f) / lutA.size : 1f, lutA.size > 0 ? 0.5f / lutA.size : 0f);
        GLES20.glUniform2f(GLES20.glGetUniformLocation(progLook, "uLutMapB"), lutB.size > 0 ? (lutB.size - 1f) / lutB.size : 1f, lutB.size > 0 ? 0.5f / lutB.size : 0f);
        GLES20.glUniform1f(GLES20.glGetUniformLocation(progLook, "uLutSizeA"), lutA.size);
        GLES20.glUniform1f(GLES20.glGetUniformLocation(progLook, "uLutSizeB"), lutB.size);
        GLES20.glUniform1f(GLES20.glGetUniformLocation(progLook, "uHasB"), useB ? 1f : 0f);
        GLES20.glUniform1f(GLES20.glGetUniformLocation(progLook, "uBlend"), lutBlend);
        GLES20.glUniform1f(GLES20.glGetUniformLocation(progLook, "uTetra"), lutTetra ? 1f : 0f);
        GLES20.glUniform1f(GLES20.glGetUniformLocation(progLook, "uSat"), saturation);
        GLES20.glUniform1f(GLES20.glGetUniformLocation(progLook, "uLum"), luminance);
        GLES20.glUniform1f(GLES20.glGetUniformLocation(progLook, "uSplit"), splitPos);
        drawQuad();
    }

    /** GSR source cleanup: returns the texture GSR should read (a cleaned copy of [tex], or [tex] itself when all three are off). */
    private int cleanSource(int tex, int w, int h) {
        if (progClean == 0 || compare || (aaAmt <= 0f && ditherAmt <= 0f && detailAmt <= 0f)) return tex;
        if (!ensureTarget(false, w, h)) return tex;
        GLES20.glBindFramebuffer(GLES20.GL_FRAMEBUFFER, cleanFbo);
        GLES20.glViewport(0, 0, w, h);
        GLES20.glUseProgram(progClean);
        GLES20.glActiveTexture(GLES20.GL_TEXTURE0);
        GLES20.glBindTexture(GLES20.GL_TEXTURE_2D, tex);
        GLES20.glUniform1i(GLES20.glGetUniformLocation(progClean, "ps0"), 0);
        GLES20.glUniform2f(GLES20.glGetUniformLocation(progClean, "uTexel"), 1f / w, 1f / h);
        GLES20.glUniform1f(GLES20.glGetUniformLocation(progClean, "uAa"), aaAmt);
        GLES20.glUniform1f(GLES20.glGetUniformLocation(progClean, "uDither"), ditherAmt);
        GLES20.glUniform1f(GLES20.glGetUniformLocation(progClean, "uDetail"), detailAmt);
        drawQuad();
        return cleanTex;
    }

    /**
     * Strength 0..1 (already multiplied by the motion gate), eye offset -1..1 per axis, and the displacement scale in uv units
     * (see ParallaxMath.displace). Any thread. Strength 0 switches the pass off.
     */
    public void setParallax(float strength, float eyeX, float eyeY, float maxShiftUv) {
        parEyeX = eyeX; parEyeY = eyeY; parMaxShift = maxShiftUv; parStrength = strength;
    }

    /** A new depth map: [w]*[h] bytes, 0..255 for depth 0..1 (255 = near), top row first. Any thread; the latest one wins. */
    public void setParallaxDepth(float[] depth, int w, int h) {
        pendingDepthW = w; pendingDepthH = h;
        pendingDepth = depth;          // volatile write last, so the size is visible with it
        depthClear = false;
    }

    /** Forget the depth map (after a cut, or when the effect is switched off); the pass is skipped until a new one arrives. */
    public void clearParallaxDepth() { pendingDepth = null; depthClear = true; }

    /** Starts (or with null stops) feeding frames to depth inference. Any thread. */
    public void setDepthRunner(DepthRunner runner) { depthRunner = runner; }

    private void captureForDepth(int tex) {
        final DepthRunner runner = depthRunner;
        if (runner != gatedRunner) {
            gatedRunner = runner;
            motionGate = runner == null ? null : new ParallaxMath.MotionGate();
            lastThumb = null;
        }
        if (runner == null || compare || heat >= HeatGuard.NO_EFFECTS) return;
        if (progCapture == 0) progCapture = build("#version 300 es\n" + UP_VERT_BODY, CAPTURE_FRAG);
        if (progCapture == 0) return;
        if (depthCapFbo == 0) {
            try {
                int[] a = makeFbo(DepthInput.WIDTH, DepthInput.HEIGHT);
                depthCapFbo = a[0]; depthCapTex = a[1];
            } catch (IllegalStateException e) {
                Log.e(TAG, "Depth capture target failed: " + e.getMessage());
                return;
            }
        }
        GLES20.glBindFramebuffer(GLES20.GL_FRAMEBUFFER, depthCapFbo);
        GLES20.glViewport(0, 0, DepthInput.WIDTH, DepthInput.HEIGHT);
        GLES20.glUseProgram(progCapture);
        GLES20.glActiveTexture(GLES20.GL_TEXTURE0);
        GLES20.glBindTexture(GLES20.GL_TEXTURE_2D, tex);
        GLES20.glUniform1i(GLES20.glGetUniformLocation(progCapture, "ps0"), 0);
        drawQuad();
        capBuffer.clear();
        GLES20.glReadPixels(0, 0, DepthInput.WIDTH, DepthInput.HEIGHT, GLES20.GL_RGBA, GLES20.GL_UNSIGNED_BYTE, capBuffer);
        byte[] rgba = new byte[capBuffer.capacity()];
        capBuffer.get(rgba);
        long now = System.nanoTime();
        float[] thumb = DepthInput.thumbnail(rgba);
        if (!java.util.Arrays.equals(thumb, lastThumb)) { // a repeated frame is not "no motion"
            lastThumb = thumb;
            motionGate.update(thumb, now);
            if (motionGate.cut()) { runner.onCut(); clearParallaxDepth(); }
        }
        runner.submit(rgba, now);
    }

    private void syncDepth() {
        if (depthClear) { depthClear = false; histOk = false; if (depthTex != 0) { GLES20.glDeleteTextures(1, new int[]{depthTex}, 0); depthTex = 0; } }
        final float[] d = pendingDepth;
        if (d == null) return;
        pendingDepth = null;
        final int w = pendingDepthW, h = pendingDepthH;
        if (w <= 0 || h <= 0 || d.length < w * h) return;
        if (depthTex == 0) {
            int[] id = new int[1];
            GLES20.glGenTextures(1, id, 0);
            depthTex = id[0];
            GLES20.glBindTexture(GLES20.GL_TEXTURE_2D, depthTex);
            GLES20.glTexParameteri(GLES20.GL_TEXTURE_2D, GLES20.GL_TEXTURE_MIN_FILTER, GLES20.GL_LINEAR);
            GLES20.glTexParameteri(GLES20.GL_TEXTURE_2D, GLES20.GL_TEXTURE_MAG_FILTER, GLES20.GL_LINEAR);
            GLES20.glTexParameteri(GLES20.GL_TEXTURE_2D, GLES20.GL_TEXTURE_WRAP_S, GLES20.GL_CLAMP_TO_EDGE);
            GLES20.glTexParameteri(GLES20.GL_TEXTURE_2D, GLES20.GL_TEXTURE_WRAP_T, GLES20.GL_CLAMP_TO_EDGE);
        }
        java.nio.FloatBuffer bb = java.nio.ByteBuffer.allocateDirect(w * h * 4).order(java.nio.ByteOrder.nativeOrder()).asFloatBuffer();
        bb.put(d, 0, w * h).position(0);
        GLES20.glBindTexture(GLES20.GL_TEXTURE_2D, depthTex);
        GLES20.glPixelStorei(GLES20.GL_UNPACK_ALIGNMENT, 1);
        GLES30.glTexImage2D(GLES30.GL_TEXTURE_2D, 0, GLES30.GL_R16F, w, h, 0, GLES30.GL_RED, GLES30.GL_FLOAT, bb);
        depthW = w; depthH = h;
    }

    /** Returns the texture to upscale: a parallax-warped copy of [tex], or [tex] itself when the effect is off or has no depth yet. */
    private int[] target(int w, int h, int format) {
        int[] id = new int[2];
        GLES20.glGenFramebuffers(1, id, 0);
        GLES20.glGenTextures(1, id, 1);
        GLES20.glActiveTexture(GLES20.GL_TEXTURE0);
        GLES20.glBindTexture(GLES20.GL_TEXTURE_2D, id[1]);
        GLES30.glTexStorage2D(GLES20.GL_TEXTURE_2D, 1, format, w, h);
        GLES20.glTexParameteri(GLES20.GL_TEXTURE_2D, GLES20.GL_TEXTURE_MIN_FILTER, GLES20.GL_LINEAR);
        GLES20.glTexParameteri(GLES20.GL_TEXTURE_2D, GLES20.GL_TEXTURE_WRAP_S, GLES20.GL_CLAMP_TO_EDGE);
        GLES20.glTexParameteri(GLES20.GL_TEXTURE_2D, GLES20.GL_TEXTURE_WRAP_T, GLES20.GL_CLAMP_TO_EDGE);
        GLES20.glBindFramebuffer(GLES20.GL_FRAMEBUFFER, id[0]);
        GLES20.glFramebufferTexture2D(GLES20.GL_FRAMEBUFFER, GLES20.GL_COLOR_ATTACHMENT0, GLES20.GL_TEXTURE_2D, id[1], 0);
        return id;
    }

    private void lightPass(int pass, int i, int w, int h, int format, int in0, int in1) {
        if (lightFbo[i] == 0 || lightW[i] != w || lightH[i] != h) {
            if (lightFbo[i] != 0) { GLES20.glDeleteFramebuffers(1, new int[]{lightFbo[i]}, 0); GLES20.glDeleteTextures(1, new int[]{lightTex[i]}, 0); }
            final int[] id = target(w, h, format);
            lightFbo[i] = id[0]; lightTex[i] = id[1]; lightW[i] = w; lightH[i] = h;
        }
        GLES20.glBindFramebuffer(GLES20.GL_FRAMEBUFFER, lightFbo[i]);
        GLES20.glViewport(0, 0, w, h);
        GLES20.glActiveTexture(GLES20.GL_TEXTURE1);
        GLES20.glBindTexture(GLES20.GL_TEXTURE_2D, in1);
        GLES20.glActiveTexture(GLES20.GL_TEXTURE0);
        GLES20.glBindTexture(GLES20.GL_TEXTURE_2D, in0);
        GLES20.glUniform1i(GLES20.glGetUniformLocation(progRelight, "uPass"), pass);
        drawQuad();
    }

    /** Lights [tex] using the refined depth. Returns [tex] unchanged if the shader is unavailable. */
    private int relight(int tex, int w, int h) {
        if (progRelight == 0 && !relightFailed) {
            try { progRelight = build("#version 300 es\n" + UP_VERT_BODY, readAsset("relight.frag")); }
            catch (Exception e) { Log.w(TAG, "Relight shader not available: " + e.getMessage()); }
            relightFailed = progRelight == 0;
        }
        if (progRelight == 0) return tex;
        GLES20.glUseProgram(progRelight);
        int n = 0;
        final FaceRestorer fr = faces;
        if (fr != null && faceAmt > 0f) {
            final float[] m = new float[16];
            for (FaceTracks.Face f : fr.snapshot(faceClock - (long) (pictureLagMs * 1e6f))) {
                if (n == 4) break;
                System.arraycopy(f.pose, 0, m, n++ * 4, 4);
                GLES20.glUniform2f(GLES20.glGetUniformLocation(progRelight, "uCap"), f.capW, f.capH);
            }
            final float[] rad = FaceMath.maskRadii(faceRep);
            GLES20.glUniform2f(GLES20.glGetUniformLocation(progRelight, "uRad"), rad[0], rad[1]);
            GLES20.glUniform4fv(GLES20.glGetUniformLocation(progRelight, "uM"), 4, m, 0);
        }
        GLES20.glUniform1i(GLES20.glGetUniformLocation(progRelight, "uFaces"), n);
        GLES20.glUniform1i(GLES20.glGetUniformLocation(progRelight, "ps0"), 0);
        GLES20.glUniform1i(GLES20.glGetUniformLocation(progRelight, "ps1"), 1);
        GLES20.glUniform1f(GLES20.glGetUniformLocation(progRelight, "uStructure"), structure);
        GLES20.glUniform1f(GLES20.glGetUniformLocation(progRelight, "uTone"), tone);
        lightPass(1, 0, refW, refH, GLES30.GL_RGBA16F, refTex, 0);
        lightPass(2, 1, 960, 540, GLES30.GL_RGBA16F, lightTex[0], 0);
        // Advance the history only for a new picture, not for a redraw caused by tilting.
        final long key = faceClock * 31 + tex;
        if (key != lightKey || !histOk) {
            lightKey = key;
            final int next = lightOut == lightTex[3] && histOk ? 4 : 3;
            final boolean moved = flowSteps > 0 && flowTex != 0;
            if (moved) flowSteps--;
            GLES20.glActiveTexture(GLES20.GL_TEXTURE2);
            GLES20.glBindTexture(GLES20.GL_TEXTURE_2D, moved ? flowTex : 0);
            GLES20.glActiveTexture(GLES20.GL_TEXTURE3);
            GLES20.glBindTexture(GLES20.GL_TEXTURE_2D, tex);
            GLES20.glUniform1i(GLES20.glGetUniformLocation(progRelight, "ps2"), 2);
            GLES20.glUniform1i(GLES20.glGetUniformLocation(progRelight, "ps3"), 3);
            // each presented step (to the midpoint, then to the frame) covers half of the flow
            GLES20.glUniform2f(GLES20.glGetUniformLocation(progRelight, "uStep"), moved ? 0.5f / flowTexW : 0f, moved ? 0.5f / flowTexH : 0f);
            GLES20.glUniform1f(GLES20.glGetUniformLocation(progRelight, "uKeep"), !histOk ? 0f : moved ? 0.85f : 0.6f);
            lightPass(3, next, 960, 540, GLES30.GL_RGBA16F, lightTex[1], histOk ? lightOut : 0);
            lightOut = lightTex[next];
            histOk = true;
        }
        lightPass(4, 2, w, h, GLES30.GL_RGBA8, tex, lightOut);
        return lightTex[2];
    }

    private int parallaxSource(int tex, int w, int h) {
        shownK = 0f;
        captureForDepth(tex);
        syncDepth();
        final float s = motionGate == null ? parStrength : parStrength * motionGate.strength();
        final boolean lit = structure > 0f || tone > 0f;
        if (progPar == 0 || compare || heat >= HeatGuard.NO_EFFECTS || (s <= 0.001f && !lit) || depthTex == 0 || w <= 0 || h <= 0) return tex;
        if (parFbo == 0 || parW != w || parH != h) {
            if (parFbo != 0) { GLES20.glDeleteFramebuffers(1, new int[]{parFbo}, 0); GLES20.glDeleteTextures(1, new int[]{parTex}, 0); parFbo = 0; parTex = 0; }
            try {
                int[] a = makeFbo(w, h);
                parFbo = a[0]; parTex = a[1]; parW = w; parH = h;
            } catch (IllegalStateException e) {
                Log.e(TAG, "Parallax target failed: " + e.getMessage());
                parFbo = 0; parTex = 0; parW = 0; parH = 0;
                return tex;
            }
        }
        final int rw = depthW * 2, rh = depthH * 2;
        if (refFbo == 0 || refW != rw || refH != rh) {
            if (refFbo != 0) { GLES20.glDeleteFramebuffers(1, new int[]{refFbo}, 0); GLES20.glDeleteTextures(1, new int[]{refTex}, 0); refFbo = 0; refTex = 0; }
            try {
                int[] a = target(rw, rh, GLES30.GL_RGBA16F);
                refFbo = a[0]; refTex = a[1]; refW = rw; refH = rh;
            } catch (IllegalStateException e) {
                Log.e(TAG, "Depth refine target failed: " + e.getMessage());
                refFbo = 0; refTex = 0;
                return tex;
            }
        }
        GLES20.glUseProgram(progPar);
        GLES20.glActiveTexture(GLES20.GL_TEXTURE0);
        GLES20.glBindTexture(GLES20.GL_TEXTURE_2D, tex);
        GLES20.glActiveTexture(GLES20.GL_TEXTURE1);
        GLES20.glBindTexture(GLES20.GL_TEXTURE_2D, depthTex);
        GLES20.glUniform1i(GLES20.glGetUniformLocation(progPar, "ps0"), 0);
        GLES20.glUniform1i(GLES20.glGetUniformLocation(progPar, "ps1"), 1);
        GLES20.glUniform2f(GLES20.glGetUniformLocation(progPar, "uEye"), parEyeX, parEyeY);
        GLES20.glUniform1f(GLES20.glGetUniformLocation(progPar, "uStrength"), s);
        GLES20.glUniform1f(GLES20.glGetUniformLocation(progPar, "uMaxShift"), parMaxShift);
        GLES20.glUniform2f(GLES20.glGetUniformLocation(progPar, "uDepthSize"), depthW, depthH);
        GLES20.glUniform1i(GLES20.glGetUniformLocation(progPar, "uPass"), 0);
        GLES20.glBindFramebuffer(GLES20.GL_FRAMEBUFFER, refFbo);
        GLES20.glViewport(0, 0, rw, rh);
        drawQuad();
        final int colour = lit ? relight(tex, w, h) : tex;
        GLES20.glActiveTexture(GLES20.GL_TEXTURE0);
        if (s <= 0.001f) return colour;
        GLES20.glUseProgram(progPar);
        GLES20.glBindTexture(GLES20.GL_TEXTURE_2D, colour);
        GLES20.glActiveTexture(GLES20.GL_TEXTURE1);
        GLES20.glBindTexture(GLES20.GL_TEXTURE_2D, refTex);
        GLES20.glUniform1i(GLES20.glGetUniformLocation(progPar, "uPass"), 1);
        GLES20.glBindFramebuffer(GLES20.GL_FRAMEBUFFER, parFbo);
        GLES20.glViewport(0, 0, w, h);
        drawQuad();
        GLES20.glActiveTexture(GLES20.GL_TEXTURE0);
        shownK = s * parMaxShift; shownX = parEyeX; shownY = parEyeY;
        return parTex;
    }

    /** Look target (output-sized) when [look], else the cleanup target (source-sized). False if the framebuffer can't be made. */
    private boolean ensureTarget(boolean look) { return ensureTarget(look, surfW, surfH); }

    private boolean ensureTarget(boolean look, int w, int h) {
        if (w <= 0 || h <= 0) return false;
        final int fboId = look ? lookFbo : cleanFbo, texId = look ? lookTex : cleanTex;
        if (fboId != 0 && (look ? lookW == w && lookH == h : cleanW == w && cleanH == h)) return true;
        if (fboId != 0) { GLES20.glDeleteFramebuffers(1, new int[]{fboId}, 0); GLES20.glDeleteTextures(1, new int[]{texId}, 0); }
        try {
            int[] a = makeFbo(w, h);
            if (look) { lookFbo = a[0]; lookTex = a[1]; lookW = w; lookH = h; }
            else { cleanFbo = a[0]; cleanTex = a[1]; cleanW = w; cleanH = h; }
            return true;
        } catch (IllegalStateException e) {
            Log.e(TAG, "Look target failed: " + e.getMessage());
            if (look) { lookFbo = 0; lookTex = 0; lookW = 0; lookH = 0; } else { cleanFbo = 0; cleanTex = 0; cleanW = 0; cleanH = 0; }
            return false;
        }
    }

    /** Makes [slot] hold the LUT named by [want] (null = none), uploading it as a 3D texture on [unit] when it changed. */
    private void syncLut(LutSlot slot, String want, int unit) {
        if (java.util.Objects.equals(slot.key, want)) return;
        slot.key = want; // set first, so a LUT that fails to load is not retried every frame
        if (slot.tex != 0) { GLES20.glDeleteTextures(1, new int[]{slot.tex}, 0); slot.tex = 0; }
        slot.size = 0;
        if (want == null) return;
        try {
            final String text = want.startsWith("asset:") ? readAsset(want.substring(6))
                    : new String(java.nio.file.Files.readAllBytes(java.nio.file.Paths.get(want.substring(5))), StandardCharsets.UTF_8);
            CubeLut lut = CubeLutKt.parseCube(text);
            float[] rgb = lut.getRgb();
            FloatBuffer data = ByteBuffer.allocateDirect(rgb.length * 4).order(ByteOrder.nativeOrder()).asFloatBuffer();
            data.put(rgb).position(0);
            int[] id = new int[1];
            GLES20.glGetError(); // clear any error left by earlier code, so only this upload is judged below
            GLES20.glGenTextures(1, id, 0);
            GLES20.glActiveTexture(unit);
            GLES30.glBindTexture(GLES30.GL_TEXTURE_3D, id[0]);
            GLES30.glTexImage3D(GLES30.GL_TEXTURE_3D, 0, GLES30.GL_RGB16F, lut.getSize(), lut.getSize(), lut.getSize(), 0,
                    GLES30.GL_RGB, GLES30.GL_FLOAT, data);
            for (int axis : new int[]{GLES30.GL_TEXTURE_WRAP_S, GLES30.GL_TEXTURE_WRAP_T, GLES30.GL_TEXTURE_WRAP_R})
                GLES30.glTexParameteri(GLES30.GL_TEXTURE_3D, axis, GLES30.GL_CLAMP_TO_EDGE);
            GLES30.glTexParameteri(GLES30.GL_TEXTURE_3D, GLES30.GL_TEXTURE_MIN_FILTER, GLES30.GL_LINEAR);
            GLES30.glTexParameteri(GLES30.GL_TEXTURE_3D, GLES30.GL_TEXTURE_MAG_FILTER, GLES30.GL_LINEAR);
            GLES20.glActiveTexture(GLES20.GL_TEXTURE0);
            if (GLES20.glGetError() != GLES20.GL_NO_ERROR) throw new IllegalStateException("GL error while uploading the LUT");
            slot.tex = id[0];
            slot.size = lut.getSize();
        } catch (Throwable t) {
            Log.e(TAG, "LUT not available, colour grade skipped: " + want, t);
            slot.tex = 0;
            slot.size = 0;
            GLES20.glActiveTexture(GLES20.GL_TEXTURE0);
        }
    }

    // ---------------------------------------------------------------------------------------------------
    // Frame interpolation. Timeline per decoded frame n arriving at T (frame interval dt):
    //   T+0      gray copy of frame n -> flow thread (pair n-1,n);  show frame n-1 (early swap)
    //   T+..     run the NPU / scaler on frame n (blocking, as before)
    //   T+dt/2   show the generated frame between n-1 and n (normal swap at the end of onDrawFrame)
    // so output runs at 2x with one frame of display delay. If the flow isn't ready in time the generated frame is skipped.
    // ---------------------------------------------------------------------------------------------------
    private boolean interpActive(int sw, int sh) {
        if (!interpWanted || heat >= HeatGuard.NO_EFFECTS) { if (flow != null) { flow.close(); flow = null; } return false; }
        if (mode == MODE_NEURAL && neuralEngine != null && neuralReady && !neuralEngine.isFullFrame()) return false;
        if (dtMs > 0f && (dtMs < 18f || dtMs > 100f)) return false; // already >= ~55 fps, or too slow to bridge
        final int fw = Math.max(8, Math.min(FLOW_W, sw & ~3));
        final int fh = Math.max(2, Math.round(sh * (float) fw / sw));
        if (flow == null || flow.w != fw || flow.h != fh) {
            if (flow != null) { flow.close(); flow = null; }
            if (flowFailedKey == fw * 10000 + fh) return false;
            flow = FlowEngine.create(fw, fh, FLOW_FAST_PRESET);
            if (flow == null) {
                flowFailedKey = fw * 10000 + fh;
                interpProblem = "Optical-flow library (OpenCV) could not be loaded";
                return false;
            }
            flowTexW = 0; // re-create the flow texture
        }
        if (progWarp == 0) progWarp = build("#version 300 es\n" + UP_VERT_BODY, WARP_FRAG);
        if (progGray == 0) progGray = build("#version 300 es\n" + UP_VERT_BODY, GRAY_FRAG);
        if (progWarp == 0 || progGray == 0) {
            interpProblem = "Interpolation shaders failed to compile on this GPU";
            interpWanted = false;
            return false;
        }
        return true;
    }

    private void selectSlot() { fbo = ringFbo[cur]; fboTex = ringTex[cur]; }

    private void drawInterp(boolean newFrame, boolean pairOk, int m) {
        final boolean neuralMode = m == MODE_NEURAL && neuralEngine != null && neuralReady && neuralEngine.isFullFrame();
        if ((m == MODE_NEURAL && !neuralMode) || isShader(m)) m = progGsr != 0 ? MODE_GSR : MODE_BICUBIC;   // shaders are not run on in-between frames

        if (!newFrame) {
            if (flushDue) { flushDue = false; showSlot(cur, m, neuralMode); lastShown = cur; midShown = false; return; }
            if (lastShown >= 0) showSlot(lastShown, m, neuralMode);
            else if (midShown && midTex != 0) { if (midNeural) presentNeuralTex(midTex, midW, midH); else presentSource(midTex, midW, midH, m); }
            else showSlot(cur, m, neuralMode);
            return;
        }

        final long t0 = System.nanoTime();
        timerGen++;
        flushDue = false;
        iSeq++;
        final boolean havePair = pairOk && havePrev;

        // 1) tiny gray copy of this frame -> flow thread
        byte[] g = readGray();
        if (g != null && havePair && prevGray != null && flow != null) flow.submit(prevGray, g, iSeq);
        prevGray = g;
        havePrev = true;

        // 2) show the previous frame right now
        if (havePair) {
            showSlot(prevIdx, m, neuralMode && srValid[prevIdx]);
            EGL14.eglSwapBuffers(EGL14.eglGetCurrentDisplay(), EGL14.eglGetCurrentSurface(EGL14.EGL_DRAW));
            lastShown = prevIdx; midShown = false;
        }

        // 3) scale / upscale this frame
        srValid[cur] = false;
        if (neuralMode) {
            captureSlot = cur;
            try {
                if (neuralEngine.isTiled(fboW, fboH)) drawNeuralTiled(true); else drawNeuralFull(true);
            } finally { captureSlot = -1; }
            GLES20.glBindFramebuffer(GLES20.GL_FRAMEBUFFER, 0);
            GLES20.glViewport(0, 0, surfW, surfH);
        }
        final boolean curNeural = neuralMode && srValid[cur];
        final long t1 = System.nanoTime();

        if (!havePair) { showSlot(cur, m, curNeural); lastShown = cur; midShown = false; arm(); return; }

        // 4) the generated frame at dt/2 (wait for it, but never longer than 0.9 dt)
        final float dt = dtMs > 0f ? dtMs : 41.7f;
        final long target = t0 + (long) (dt * 0.5f * 1e6f), deadline = t0 + (long) (dt * 0.9f * 1e6f);
        FlowEngine.Result r = flow != null ? flow.resultFor(iSeq) : null;
        while (r == null && flow != null && System.nanoTime() < deadline) {
            try { Thread.sleep(1); } catch (InterruptedException e) { break; }
            r = flow.resultFor(iSeq);
        }
        boolean made = false;
        if (r != null && r.cut && faces != null) faces.reset();   // a new shot: the faces followed so far are gone
        if (r != null && !r.cut && r.rgba != null) {
            final boolean nd = neuralMode && srValid[prevIdx] && srValid[cur];
            long wait = (target - System.nanoTime()) / 1_000_000L;
            if (wait > 1) { try { Thread.sleep(wait); } catch (InterruptedException e) { /* ignore */ } }
            made = drawMid(r, nd);
            if (made) { midNeural = nd; midShown = true; lastShown = -1; if (nd) presentNeuralTex(midTex, midW, midH); else presentSource(midTex, midW, midH, m); }
        }
        if (!made) { showSlot(prevIdx, m, neuralMode && srValid[prevIdx]); lastShown = prevIdx; midShown = false; }
        if (made) stMid++; else stSkip++;
        stIngest += (t1 - t0) / 1e6f;
        long now = System.nanoTime();
        if (stStart == 0) stStart = now;
        if (now - stStart > 2_000_000_000L) {
            int n = Math.max(1, stMid + stSkip);
            interpInfo = String.format(java.util.Locale.US, "flow %.0f ms (DIS %.0f, pack %.0f, grid %dx%d) | scale %.0f ms | generated %d/%d frames", flow != null ? flow.avgMs() : 0f, flow != null ? flow.msDis : 0f, flow != null ? flow.msPack : 0f, flow != null ? flow.w : 0, flow != null ? flow.h : 0, stIngest / n, stMid, n);
            Log.i(TAG, "interp: " + interpInfo);
            stMid = 0; stSkip = 0; stIngest = 0; stStart = now;
        }
        arm();
    }

    /** If no further frame arrives (pause, end, seek), show the newest real frame after a short while. */
    private void arm() {
        final int g = timerGen;
        final long delay = (long) Math.max(110f, 2.2f * (dtMs > 0f ? dtMs : 41.7f));
        handler.postDelayed(() -> { if (g == timerGen) { flushDue = true; view.requestRender(); } }, delay);
    }

    private void showSlot(int idx, int m, boolean neural) {
        if (neural && srValid[idx] && srTexRing[idx] != 0) presentNeuralTex(srTexRing[idx], srW, srH);
        else presentSource(ringTex[idx], fboW, fboH, m);
    }

    /** Area-averaged luma of the current frame at flow resolution, read back for the flow thread. */
    private byte[] readGray() {
        if (flow == null) return null;
        final int fw = flow.w, fh = flow.h;
        if (grayFbo == 0 || grayW != fw / 4 || grayH != fh) {
            if (grayFbo != 0) { GLES20.glDeleteFramebuffers(1, new int[]{grayFbo}, 0); GLES20.glDeleteTextures(1, new int[]{grayTex}, 0); }
            int[] a = makeFbo(fw / 4, fh); grayFbo = a[0]; grayTex = a[1]; grayW = fw / 4; grayH = fh;
            grayBuf = ByteBuffer.allocateDirect(fw * fh);
        }
        GLES20.glBindFramebuffer(GLES20.GL_FRAMEBUFFER, grayFbo);
        GLES20.glViewport(0, 0, grayW, grayH);
        GLES20.glUseProgram(progGray);
        GLES20.glActiveTexture(GLES20.GL_TEXTURE0);
        GLES20.glBindTexture(GLES20.GL_TEXTURE_2D, fboTex);
        GLES20.glUniform1i(GLES20.glGetUniformLocation(progGray, "src"), 0);
        GLES20.glUniform2f(GLES20.glGetUniformLocation(progGray, "uSize"), fw, fh);
        drawQuad();
        grayBuf.clear();
        GLES20.glReadPixels(0, 0, grayW, grayH, GLES20.GL_RGBA, GLES20.GL_UNSIGNED_BYTE, grayBuf);
        GLES20.glBindFramebuffer(GLES20.GL_FRAMEBUFFER, 0);
        GLES20.glViewport(0, 0, surfW, surfH);
        byte[] out = new byte[fw * fh];
        grayBuf.rewind();
        grayBuf.get(out);
        return out;
    }

    /** Warps the previous and the current frame to their midpoint into midTex. */
    private boolean drawMid(FlowEngine.Result r, boolean neuralDomain) {
        flowMs = r.ms;
        try {
            final int w = neuralDomain ? srW : fboW, h = neuralDomain ? srH : fboH;
            final int tA = neuralDomain ? srTexRing[prevIdx] : ringTex[prevIdx], tB = neuralDomain ? srTexRing[cur] : ringTex[cur];
            if (w <= 0 || h <= 0 || tA == 0 || tB == 0) return false;
            if (midFbo == 0 || midW != w || midH != h) {
                if (midFbo != 0) { GLES20.glDeleteFramebuffers(1, new int[]{midFbo}, 0); GLES20.glDeleteTextures(1, new int[]{midTex}, 0); }
                int[] a = makeFbo(w, h); midFbo = a[0]; midTex = a[1]; midW = w; midH = h;
            }
            final int fw = flow.w, fh = flow.h;
            if (flowTex == 0 || flowTexW != fw || flowTexH != fh) {
                if (flowTex != 0) GLES20.glDeleteTextures(1, new int[]{flowTex}, 0);
                int[] id = new int[1];
                GLES20.glGenTextures(1, id, 0);
                flowTex = id[0];
                GLES20.glBindTexture(GLES20.GL_TEXTURE_2D, flowTex);
                GLES30.glTexImage2D(GLES20.GL_TEXTURE_2D, 0, GLES30.GL_RGBA16F, fw, fh, 0, GLES20.GL_RGBA, GLES20.GL_FLOAT, null);
                GLES20.glTexParameteri(GLES20.GL_TEXTURE_2D, GLES20.GL_TEXTURE_MIN_FILTER, GLES20.GL_LINEAR);
                GLES20.glTexParameteri(GLES20.GL_TEXTURE_2D, GLES20.GL_TEXTURE_MAG_FILTER, GLES20.GL_LINEAR);
                GLES20.glTexParameteri(GLES20.GL_TEXTURE_2D, GLES20.GL_TEXTURE_WRAP_S, GLES20.GL_CLAMP_TO_EDGE);
                GLES20.glTexParameteri(GLES20.GL_TEXTURE_2D, GLES20.GL_TEXTURE_WRAP_T, GLES20.GL_CLAMP_TO_EDGE);
                flowTexW = fw; flowTexH = fh;
            }
            GLES20.glActiveTexture(GLES20.GL_TEXTURE2);
            GLES20.glBindTexture(GLES20.GL_TEXTURE_2D, flowTex);
            r.rgba.position(0);
            GLES20.glTexSubImage2D(GLES20.GL_TEXTURE_2D, 0, 0, 0, fw, fh, GLES20.GL_RGBA, GLES20.GL_FLOAT, r.rgba);
            flowSteps = 2;

            GLES20.glBindFramebuffer(GLES20.GL_FRAMEBUFFER, midFbo);
            GLES20.glViewport(0, 0, w, h);
            GLES20.glUseProgram(progWarp);
            GLES20.glActiveTexture(GLES20.GL_TEXTURE0);
            GLES20.glBindTexture(GLES20.GL_TEXTURE_2D, tA);
            GLES20.glActiveTexture(GLES20.GL_TEXTURE1);
            GLES20.glBindTexture(GLES20.GL_TEXTURE_2D, tB);
            GLES20.glUniform1i(GLES20.glGetUniformLocation(progWarp, "texA"), 0);
            GLES20.glUniform1i(GLES20.glGetUniformLocation(progWarp, "texB"), 1);
            GLES20.glUniform1i(GLES20.glGetUniformLocation(progWarp, "flow"), 2);
            GLES20.glUniform2f(GLES20.glGetUniformLocation(progWarp, "uFlowSize"), fw, fh);
            GLES20.glUniform1f(GLES20.glGetUniformLocation(progWarp, "uT"), 0.5f);
            GLES20.glUniform1f(GLES20.glGetUniformLocation(progWarp, "uEScale"), 960f / fw);
            drawQuad();
            GLES20.glActiveTexture(GLES20.GL_TEXTURE0);
            GLES20.glBindFramebuffer(GLES20.GL_FRAMEBUFFER, 0);
            GLES20.glViewport(0, 0, surfW, surfH);
            return true;
        } catch (Throwable t) {
            Log.e(TAG, "Mid-frame draw failed", t);
            interpProblem = "Interpolation failed: " + t.getClass().getSimpleName();
            interpWanted = false;
            GLES20.glBindFramebuffer(GLES20.GL_FRAMEBUFFER, 0);
            return false;
        }
    }

    /** Ring of full-colour output textures for upscaled frames. */
    private void ensureSr(int w, int h) {
        if (srFbo[0] != 0 && srW == w && srH == h) return;
        for (int i = 0; i < 2; i++) {
            if (srFbo[i] != 0) { GLES20.glDeleteFramebuffers(1, new int[]{srFbo[i]}, 0); GLES20.glDeleteTextures(1, new int[]{srTexRing[i]}, 0); }
            int[] a = makeFbo(w, h); srFbo[i] = a[0]; srTexRing[i] = a[1]; srValid[i] = false;
        }
        srW = w; srH = h;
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

            beginScreen();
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
            drawQuad();
            endScreen();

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


    // ---------------------------------------------------------------------------------------------------
    // Face restoration overlay. A small copy of the source frame goes to FaceRestorer whenever its worker is idle; each
    // frame the tracked faces are drawn over the finished picture as added detail: (restored - blurred restored), through a
    // soft face mask, scaled by strength and by how fresh and how rigid the face is. Signed detail is done with two
    // blended passes (add the positive part, reverse-subtract the negative part), so the picture underneath is never read.
    // ---------------------------------------------------------------------------------------------------
    private static final String FACE_FRAG = "#version 300 es\n"
            + "precision highp float;\n"
            + "uniform highp sampler2D uFace;\n"
            + "uniform highp sampler2D uFrame;\n"   // the newest source frame, top row first
            + "uniform float uTap;\n"              // spacing of the frame samples, frame px
            + "uniform vec2 uTrust;\n"             // colour difference where trust starts to fall / is gone
            + "uniform vec2 uSurf;\n"
            + "uniform vec2 uCap;\n"
            + "uniform vec4 uM;\n"
            + "uniform float uAmt;\n"
            + "uniform float uSign;\n"
            + "uniform float uLod;\n"
            + "uniform vec2 uRad;\n"
            + "uniform float uMode;\n"
            + "uniform highp sampler2D uDepth;\n"
            + "uniform float uK;\n"
            + "uniform vec2 uShift;\n"
            + "uniform highp sampler2D uLight;\n"
            + "uniform float uStructure;\n"
            + "uniform float uTone;\n"
            // Same march as parallax.frag, so the restored face lands where the warped one did.
            + "vec2 warp(vec2 uv) {\n"
            + "  if (uK <= 0.0) return uv;\n"
            + "  vec2 base = 0.5 + (uv - 0.5) * (1.0 - uK), far = base; float fd = 2.0;\n"
            + "  for (int i = 0; i <= 12; i++) {\n"
            + "    float t = 1.0 - float(i) / 12.0; vec2 u = base + uShift * (t - 0.5); float d = textureLod(uDepth, u, 0.0).r;\n"
            + "    if (d < fd) { fd = d; far = u; }\n"
            + "    if (d >= t && d - t <= 0.15) { vec2 h = base + uShift * (d - 0.5); return abs(textureLod(uDepth, h, 0.0).r - d) > 0.1 ? u : h; }\n"
            + "  }\n"
            + "  return far;\n"
            + "}\n"
            + "out vec4 outColor;\n"
            + "void main() {\n"
            + "  vec2 p = warp(vec2(gl_FragCoord.x / uSurf.x, 1.0 - gl_FragCoord.y / uSurf.y)) * uCap;\n"
            + "  vec2 q = vec2(uM.x * p.x - uM.y * p.y + uM.z, uM.y * p.x + uM.x * p.y + uM.w);\n"
            + "  float r = length((q - vec2(256.0, 282.0)) / uRad);\n"
            + "  float mask = 1.0 - smoothstep(0.62, 1.0, r);\n"
            + "  if (mask <= 0.0) discard;\n"
            + "  vec2 st = q / 512.0;\n"
            // Display-time trust (FaceMath.displayTrust): the restoration is how the face looked when it was made. Where its coarse
            // look differs from the frame under it (the person moved, the shot changed) it fades out instead of showing as a second face.
            + "  vec3 fl = vec3(0.0);\n"
            + "  for (int j = -1; j <= 1; j++) for (int i = -1; i <= 1; i++) fl += texture(uFrame, (p + uTap * vec2(float(i), float(j))) / uCap).rgb;\n"
            + "  vec3 dv = abs(textureLod(uFace, st, 5.0).rgb - fl / 9.0);\n"
            + "  float trust = 1.0 - smoothstep(uTrust.x, uTrust.y, max(dv.r, max(dv.g, dv.b)));\n"
            + "  vec4 tx = texture(uFace, st);\n"   // alpha = how far the restoration is trusted here (FaceMath.trustAlpha)
            + "  vec3 col = tx.rgb;\n"
            + "  vec3 l = textureLod(uLight, p / uCap, 0.0).rgb;\n"
            + "  vec3 lit = col * (1.0 + uStructure * (0.5 * l.r - 0.7 * l.g));\n"
            + "  lit += uTone * (max(l.r, 0.0) * vec3(0.20, 0.13, 0.07) + l.b * vec3(0.07, 0.05, 0.04)) * lit * (1.0 - lit) * 3.0;\n"
            + "  if (uMode > 0.5) { outColor = vec4(clamp(lit, 0.0, 1.0), mask * uAmt * tx.a * trust); return; }\n"
            + "  vec3 d = (col - textureLod(uFace, st, uLod).rgb) * (mask * uAmt * tx.a * trust);\n"
            + "  outColor = vec4(uSign > 0.0 ? max(d, 0.0) : max(-d, 0.0), 0.0);\n"
            + "}\n";

    /** Hands a small copy of the newest source frame to the face worker when it is idle. Runs on the GL thread. */
    private void captureFaces() {
        final FaceRestorer fr = faces;
        if (fr == null || faceAmt <= 0f || heat >= HeatGuard.NO_EFFECTS || compare || faceProgFailed || fboW <= 0 || fboH <= 0 || fr.hasFailed() || !fr.wantsFrame()) return;
        if (progFace == 0) {
            progFace = build("#version 300 es\n" + UP_VERT_BODY, FACE_FRAG);
            if (progFace == 0) { faceProgFailed = true; return; }
        }
        final float s = Math.min(1f, Math.min(1280f / fboW, 720f / fboH));
        final int cw = Math.max(8, Math.round(fboW * s)), ch = Math.max(8, Math.round(fboH * s));
        try {
            if (capFbo == 0 || capW != cw || capH != ch) {
                if (capFbo != 0) { GLES20.glDeleteFramebuffers(1, new int[]{capFbo}, 0); GLES20.glDeleteTextures(1, new int[]{capTex}, 0); }
                int[] a = makeFbo(cw, ch);
                capFbo = a[0]; capTex = a[1]; capW = cw; capH = ch;
                capBuf = ByteBuffer.allocateDirect(cw * ch * 4).order(ByteOrder.nativeOrder());
            }
        } catch (IllegalStateException e) {
            Log.e(TAG, "Face capture target failed: " + e.getMessage());
            capFbo = 0; capTex = 0; capW = 0; capH = 0;
            faceProgFailed = true;
            return;
        }
        GLES30.glBindFramebuffer(GLES30.GL_READ_FRAMEBUFFER, fbo);
        GLES30.glBindFramebuffer(GLES30.GL_DRAW_FRAMEBUFFER, capFbo);
        GLES30.glBlitFramebuffer(0, 0, fboW, fboH, 0, 0, cw, ch, GLES30.GL_COLOR_BUFFER_BIT, s < 1f ? GLES30.GL_LINEAR : GLES30.GL_NEAREST);
        GLES30.glBindFramebuffer(GLES30.GL_READ_FRAMEBUFFER, capFbo);
        capBuf.clear();
        GLES20.glReadPixels(0, 0, cw, ch, GLES20.GL_RGBA, GLES20.GL_UNSIGNED_BYTE, capBuf);
        capBuf.rewind();
        capBuf.get(fr.captureBuffer(), 0, cw * ch * 4);
        fr.submit(cw, ch, faceClock);
        GLES20.glBindFramebuffer(GLES20.GL_FRAMEBUFFER, fbo);
    }

    private int faceSlot(int id, java.util.List<FaceTracks.Face> all) {
        for (int i = 0; i < faceSlotId.length; i++) if (faceSlotId[i] == id) return i;
        for (int i = 0; i < faceSlotId.length; i++) {
            boolean inUse = false;
            for (FaceTracks.Face f : all) if (f.id == faceSlotId[i]) { inUse = true; break; }
            if (!inUse) { faceSlotId[i] = id; faceSlotVer[i] = -1; return i; }
        }
        return -1;
    }

    private void uploadFace(int slot, FaceTracks.Face f) {
        if (faceTex[slot] == 0) {
            int[] id = new int[1];
            GLES20.glGenTextures(1, id, 0);
            faceTex[slot] = id[0];
            GLES20.glBindTexture(GLES20.GL_TEXTURE_2D, id[0]);
            GLES20.glTexParameteri(GLES20.GL_TEXTURE_2D, GLES20.GL_TEXTURE_MIN_FILTER, GLES20.GL_LINEAR_MIPMAP_LINEAR);
            GLES20.glTexParameteri(GLES20.GL_TEXTURE_2D, GLES20.GL_TEXTURE_MAG_FILTER, GLES20.GL_LINEAR);
            GLES20.glTexParameteri(GLES20.GL_TEXTURE_2D, GLES20.GL_TEXTURE_WRAP_S, GLES20.GL_CLAMP_TO_EDGE);
            GLES20.glTexParameteri(GLES20.GL_TEXTURE_2D, GLES20.GL_TEXTURE_WRAP_T, GLES20.GL_CLAMP_TO_EDGE);
        }
        if (faceBuf == null) faceBuf = ByteBuffer.allocateDirect(FaceMath.FACE * FaceMath.FACE * 4).order(ByteOrder.nativeOrder());
        faceBuf.clear();
        faceBuf.put(f.rgba, 0, FaceMath.FACE * FaceMath.FACE * 4);
        faceBuf.rewind();
        GLES20.glBindTexture(GLES20.GL_TEXTURE_2D, faceTex[slot]);
        GLES20.glTexImage2D(GLES20.GL_TEXTURE_2D, 0, GLES20.GL_RGBA, FaceMath.FACE, FaceMath.FACE, 0, GLES20.GL_RGBA, GLES20.GL_UNSIGNED_BYTE, faceBuf);
        GLES20.glGenerateMipmap(GLES20.GL_TEXTURE_2D);
        faceSlotVer[slot] = f.version;
    }

    /** Draws the restored-face detail into whatever target is bound (the look target or the screen). */
    private void drawFaces() {
        final FaceRestorer fr = faces;
        if (fr == null || faceAmt <= 0f || heat >= HeatGuard.NO_EFFECTS || progFace == 0 || compare || surfW <= 0 || surfH <= 0) return;
        final long shownClock = faceClock - (long) (pictureLagMs * 1e6f);
        final java.util.List<FaceTracks.Face> list = fr.snapshot(shownClock);
        if (list.isEmpty()) return;
        boolean armed = false;
        for (FaceTracks.Face f : list) {
            if (faceAmt * FaceMath.faceWeight((shownClock - f.tRefresh) / 1e6f, f.motion, f.unseenMs, f.match) <= 0.01f) continue;
            final int slot = faceSlot(f.id, list);
            if (slot < 0) continue;
            if (faceSlotVer[slot] != f.version) uploadFace(slot, f);

            // screen box of the mask (face-space rectangle around the ellipse), to keep the fill small
            final float rep = faceRep;
            final float[] rect = FaceMath.maskRect(rep);
            final float[] rad = FaceMath.maskRadii(rep);
            float x0 = Float.MAX_VALUE, y0 = Float.MAX_VALUE, x1 = -Float.MAX_VALUE, y1 = -Float.MAX_VALUE;
            final float[][] corners = {{rect[0], rect[1]}, {rect[2], rect[1]}, {rect[0], rect[3]}, {rect[2], rect[3]}};
            for (float[] c : corners) {
                float[] p = FaceMath.faceToFrame(f.pose, c[0], c[1]);
                float sx = p[0] / f.capW * surfW, sy = (1f - p[1] / f.capH) * surfH;
                x0 = Math.min(x0, sx); x1 = Math.max(x1, sx); y0 = Math.min(y0, sy); y1 = Math.max(y1, sy);
            }
            final int mx = (int) (shownK * surfW) + 2, my = (int) (shownK * surfH) + 2;   // room for the warp
            final int bx = Math.max(0, (int) x0 - mx), by = Math.max(0, (int) y0 - my);
            final int bw = Math.min(surfW, (int) x1 + mx + 1) - bx, bh = Math.min(surfH, (int) y1 + my + 1) - by;
            if (bw <= 0 || bh <= 0) continue;

            if (!armed) {
                armed = true;
                GLES20.glUseProgram(progFace);
                GLES20.glEnable(GLES20.GL_BLEND);
                GLES20.glColorMask(true, true, true, false);
                GLES20.glEnable(GLES20.GL_SCISSOR_TEST);
                GLES20.glUniform1i(GLES20.glGetUniformLocation(progFace, "uFace"), 0);
                GLES20.glUniform2f(GLES20.glGetUniformLocation(progFace, "uSurf"), surfW, surfH);
                GLES20.glUniform1f(GLES20.glGetUniformLocation(progFace, "uLod"), 3f);
                GLES20.glUniform1i(GLES20.glGetUniformLocation(progFace, "uFrame"), 1);
                GLES20.glUniform2f(GLES20.glGetUniformLocation(progFace, "uTrust"), FaceMath.TRUST_LO, FaceMath.TRUST_HI);
                GLES20.glActiveTexture(GLES20.GL_TEXTURE3);
                GLES20.glBindTexture(GLES20.GL_TEXTURE_2D, lightOut);
                GLES20.glUniform1i(GLES20.glGetUniformLocation(progFace, "uLight"), 3);
                GLES20.glUniform1f(GLES20.glGetUniformLocation(progFace, "uStructure"), structure);
                GLES20.glUniform1f(GLES20.glGetUniformLocation(progFace, "uTone"), tone);
                GLES20.glActiveTexture(GLES20.GL_TEXTURE2);
                GLES20.glBindTexture(GLES20.GL_TEXTURE_2D, refTex);
                GLES20.glUniform1i(GLES20.glGetUniformLocation(progFace, "uDepth"), 2);
                GLES20.glUniform1f(GLES20.glGetUniformLocation(progFace, "uK"), shownK);
                GLES20.glUniform2f(GLES20.glGetUniformLocation(progFace, "uShift"), shownK * shownX, shownK * shownY);
                GLES20.glActiveTexture(GLES20.GL_TEXTURE1);
                GLES20.glBindTexture(GLES20.GL_TEXTURE_2D, fboTex);
            }
            GLES20.glScissor(bx, by, bw, bh);
            GLES20.glActiveTexture(GLES20.GL_TEXTURE0);
            GLES20.glBindTexture(GLES20.GL_TEXTURE_2D, faceTex[slot]);
            GLES20.glUniform2f(GLES20.glGetUniformLocation(progFace, "uCap"), f.capW, f.capH);
            GLES20.glUniform1f(GLES20.glGetUniformLocation(progFace, "uTap"), FaceMath.tapSpacing(f.pose));
            GLES20.glUniform4f(GLES20.glGetUniformLocation(progFace, "uM"), f.pose[0], f.pose[1], f.pose[2], f.pose[3]);
            GLES20.glUniform2f(GLES20.glGetUniformLocation(progFace, "uRad"), rad[0], rad[1]);
            final float[] strength = FaceMath.passStrengths(faceAmt, rep, FaceMath.faceWeight((shownClock - f.tRefresh) / 1e6f, f.motion, f.unseenMs, f.match));

            if (strength[0] > 0.01f) {          // replace pass: ordinary alpha blend of the restored face
                GLES20.glBlendEquation(GLES20.GL_FUNC_ADD);
                GLES20.glBlendFunc(GLES20.GL_SRC_ALPHA, GLES20.GL_ONE_MINUS_SRC_ALPHA);
                GLES20.glUniform1f(GLES20.glGetUniformLocation(progFace, "uMode"), 1f);
                GLES20.glUniform1f(GLES20.glGetUniformLocation(progFace, "uAmt"), strength[0]);
                drawQuad();
            }
            if (strength[1] > 0.01f) {          // detail passes: add the positive part, subtract the negative part
                GLES20.glBlendFunc(GLES20.GL_ONE, GLES20.GL_ONE);
                GLES20.glUniform1f(GLES20.glGetUniformLocation(progFace, "uMode"), 0f);
                GLES20.glUniform1f(GLES20.glGetUniformLocation(progFace, "uAmt"), strength[1]);
                GLES20.glBlendEquation(GLES20.GL_FUNC_ADD);
                GLES20.glUniform1f(GLES20.glGetUniformLocation(progFace, "uSign"), 1f);
                drawQuad();
                GLES20.glBlendEquation(GLES20.GL_FUNC_REVERSE_SUBTRACT);
                GLES20.glUniform1f(GLES20.glGetUniformLocation(progFace, "uSign"), -1f);
                drawQuad();
            }
        }
        if (armed) {
            GLES20.glDisable(GLES20.GL_SCISSOR_TEST);
            GLES20.glBlendEquation(GLES20.GL_FUNC_ADD);
            GLES20.glBlendFunc(GLES20.GL_ONE, GLES20.GL_ZERO);
            GLES20.glDisable(GLES20.GL_BLEND);
            GLES20.glColorMask(true, true, true, true);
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

    /** Copies the model input of the frame just submitted into a spare slot (never the one on screen) and returns the slot. */
    private int captureBase(boolean rescaled, int mw, int mh) {
        if (baseFbo[0] == 0 || baseW != mw || baseH != mh) {
            for (int k = 0; k < 2; k++) {
                if (baseFbo[k] != 0) { GLES20.glDeleteFramebuffers(1, new int[]{baseFbo[k]}, 0); GLES20.glDeleteTextures(1, new int[]{baseTex[k]}, 0); }
                int[] a = makeFbo(mw, mh);
                baseFbo[k] = a[0]; baseTex[k] = a[1];
            }
            baseW = mw; baseH = mh; baseShown = -1;
        }
        final int slot = baseShown == 0 ? 1 : 0;
        GLES30.glBindFramebuffer(GLES30.GL_READ_FRAMEBUFFER, rescaled ? mdlFbo : fbo);
        GLES30.glBindFramebuffer(GLES30.GL_DRAW_FRAMEBUFFER, baseFbo[slot]);
        GLES30.glBlitFramebuffer(0, 0, mw, mh, 0, 0, mw, mh, GLES30.GL_COLOR_BUFFER_BIT, GLES30.GL_NEAREST);
        GLES30.glBindFramebuffer(GLES30.GL_FRAMEBUFFER, 0);
        return slot;
    }

    /** Checks the NPU output size, uploads the uint8 result (RGB or brightness) into {@code rgbTex} (creating it when the size changes). */
    private void uploadNpuResult(SrEngine eng, ByteBuffer res, int ow, int oh, int texH) {
        if (res.remaining() != ow * oh * eng.outChannels)
            throw new IllegalStateException("Unexpected output size " + res.remaining() + " vs " + (ow * oh * eng.outChannels));

        // 5) upload the uint8 result straight to a texture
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
        }
        final ByteBuffer pixels = glReady(res);
        GLES20.glBindTexture(GLES20.GL_TEXTURE_2D, rgbTex);
        GLES20.glPixelStorei(GLES20.GL_UNPACK_ALIGNMENT, 1);
        GLES20.glTexSubImage2D(GLES20.GL_TEXTURE_2D, 0, 0, 0, ow, texH, upFmt(eng), upType(eng), pixels);
        GLES20.glPixelStorei(GLES20.GL_UNPACK_ALIGNMENT, 4);
        rgbValid = true;
    }

    /** The result as GL can read it from position 0: the runner's own direct buffer as it is, a heap array copied. */
    private ByteBuffer glReady(ByteBuffer res) {
        if (res.isDirect()) return res;
        if (rgbUpload == null || rgbUpload.capacity() < res.remaining()) rgbUpload = ByteBuffer.allocateDirect(res.remaining());
        rgbUpload.clear();
        rgbUpload.put(res.duplicate());
        rgbUpload.flip();
        return rgbUpload;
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
            final boolean luma = eng.outChannels == 1; // brightness only: coloured in the draw from the kept model input
            final int texH = eng.nchw && !luma ? oh * 3 : oh; // planar RGB is uploaded as one 3-plane luminance texture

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

                // 4) one frame ahead: collect the previous frame's result (normally finished long ago), then send this frame.
                //    The screen shows the newest finished result, so a model that takes 26-29 ms holds a 41.7 ms frame interval.
                //    The picture lags the source by one frame. A late result repeats the last picture instead of dropping to GSR.
                ByteBuffer res = null;
                if (npuPending != 0) {
                    float elapsed = (System.nanoTime() - t0) / 1e6f;
                    long wait = (long) Math.max(0f, neuralBudgetMs * 1.35f - elapsed);
                    res = pipe.await(npuPending, wait);
                    if (res != null) { npuPending = 0; baseShown = baseInFlight; }   // the kept input of the result now shown
                }
                if (npuPending == 0 && pipe.submit(packBuf, frameSeq + 1)) {
                    npuPending = ++frameSeq;
                    baseInFlight = luma || baseMix > 0f ? captureBase(fboW != mw || fboH != mh, mw, mh) : -1;
                }
                if (res == null && faces != null && faces.isRestoring()) faces.backOff();
                if (res != null)
                    missStreak = 0;
                else if (++missStreak >= 12)
                {
                    demote(String.format(java.util.Locale.US, "NPU missed %d frames in a row (%.1f ms last run). Switched to GSR.", missStreak, pipe.npuMs()));
                    return false;
                }
                if (res != null) uploadNpuResult(eng, res, ow, oh, texH);
            }
            if (!rgbValid || rgbTex == 0 || (luma && baseShown < 0)) return false;

            // 6) draw the NPU frame to the screen (bicubic, with the model's output dequantisation)
            final boolean cap = captureSlot >= 0; // interpolation: render into the full-colour ring instead of the screen
            if (cap) {
                ensureSr(ow, oh);
                GLES20.glBindFramebuffer(GLES20.GL_FRAMEBUFFER, srFbo[captureSlot]);
                GLES20.glViewport(0, 0, ow, oh);
            } else {
                beginScreen();
            }
            GLES20.glUseProgram(progCubic);
            GLES20.glActiveTexture(GLES20.GL_TEXTURE0);
            GLES20.glBindTexture(GLES20.GL_TEXTURE_2D, rgbTex);
            GLES20.glUniform1i(GLES20.glGetUniformLocation(progCubic, "ps0"), 0);
            GLES20.glUniform4f(GLES20.glGetUniformLocation(progCubic, "ViewportInfo"), 1f / ow, 1f / oh, ow, oh);
            GLES20.glUniform2f(GLES20.glGetUniformLocation(progCubic, "uOutStep"), 1f / surfW, 1f / surfH);
            GLES20.glUniform2f(GLES20.glGetUniformLocation(progCubic, "uAff"), 255f * eng.outQScale(), -eng.outQZp() * eng.outQScale());
            GLES20.glUniform1i(GLES20.glGetUniformLocation(progCubic, "uMode"), cap ? 0 : 1);
            GLES20.glUniform1i(GLES20.glGetUniformLocation(progCubic, "uPlanar"), eng.nchw && !luma ? 1 : 0);
            GLES20.glUniform1i(GLES20.glGetUniformLocation(progCubic, "uLuma"), luma ? 1 : 0);
            GLES20.glUniform1i(GLES20.glGetUniformLocation(progCubic, "uSigned"), eng.signed ? 1 : 0);
            GLES20.glUniform1i(GLES20.glGetUniformLocation(progCubic, "uFlipY"), ((fboW != mw || fboH != mh) ? 1 : 0) ^ (cap ? 1 : 0)); // rescaling goes through the quad, which flips v; an exact-size frame does not. Into an FBO the quad flips once more.
            final boolean baseOn = baseShown >= 0 && baseMix > 0f;
            if (baseOn || luma) { // the kept input of the result shown: blended back over it, or the colour of a brightness result
                GLES20.glActiveTexture(GLES20.GL_TEXTURE1);
                GLES20.glBindTexture(GLES20.GL_TEXTURE_2D, baseTex[baseShown]);
                GLES20.glActiveTexture(GLES20.GL_TEXTURE0);
            }
            GLES20.glUniform1i(GLES20.glGetUniformLocation(progCubic, "ps1"), 1);
            GLES20.glUniform1f(GLES20.glGetUniformLocation(progCubic, "uBase"), baseOn ? baseMix : 0f);
            GLES20.glUniform1f(GLES20.glGetUniformLocation(progCubic, "uSharp"), 0f);
            drawQuad();
            if (cap) { srValid[captureSlot] = true; GLES20.glBindFramebuffer(GLES20.GL_FRAMEBUFFER, 0); GLES20.glViewport(0, 0, surfW, surfH); }
            GLES20.glUniform2f(GLES20.glGetUniformLocation(progCubic, "uAff"), 0f, 0f);
            GLES20.glUniform1i(GLES20.glGetUniformLocation(progCubic, "uPlanar"), 0);
            GLES20.glUniform1i(GLES20.glGetUniformLocation(progCubic, "uSigned"), 0);
            GLES20.glUniform1i(GLES20.glGetUniformLocation(progCubic, "uFlipY"), 0);
            GLES20.glUniform1i(GLES20.glGetUniformLocation(progCubic, "uLuma"), 0);
            GLES20.glUniform1f(GLES20.glGetUniformLocation(progCubic, "uBase"), 0f);
            if (!cap) endScreen(); // after the uniform resets above, which need progCubic to still be current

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
    private void uploadTile(SrEngine eng, ByteBuffer res, int tx, int ty, int[] xs, int[] ys, int[] bx, int[] by, int oh) {
        final int sc = eng.scale, tileOW = eng.tileW * sc, tileOH = eng.tileH * sc;
        final int skipX = (bx[tx] - xs[tx]) * sc, skipY = (by[ty] - ys[ty]) * sc;
        final int cw = (bx[tx + 1] - bx[tx]) * sc, ch = (by[ty + 1] - by[ty]) * sc;
        final int dstX = bx[tx] * sc, dstY = by[ty] * sc;
        final ByteBuffer pixels = glReady(res);
        GLES20.glBindTexture(GLES20.GL_TEXTURE_2D, rgbTex);
        GLES20.glPixelStorei(GLES20.GL_UNPACK_ALIGNMENT, 1);
        GLES30.glPixelStorei(GLES30.GL_UNPACK_ROW_LENGTH, tileOW);
        GLES30.glPixelStorei(GLES30.GL_UNPACK_SKIP_PIXELS, skipX);
        GLES30.glPixelStorei(GLES30.GL_UNPACK_SKIP_ROWS, skipY);
        if (eng.nchw) {
            final int plane = tileOW * tileOH;
            for (int c = 0; c < 3; c++) {
                pixels.position(c * plane);
                GLES20.glTexSubImage2D(GLES20.GL_TEXTURE_2D, 0, dstX, c * oh + dstY, cw, ch, upFmt(eng), upType(eng), pixels);
            }
        } else {
            pixels.position(0);
            GLES20.glTexSubImage2D(GLES20.GL_TEXTURE_2D, 0, dstX, dstY, cw, ch, upFmt(eng), upType(eng), pixels);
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
                    ByteBuffer res = pipe.await(seq0 + k, Math.max(2L, left));
                    if (res == null) { fail = true; break; }
                    if (res.remaining() != tileOutBytes)
                        throw new IllegalStateException("Unexpected tile output size " + res.remaining() + " vs " + tileOutBytes);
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
            final boolean cap = captureSlot >= 0; // interpolation: render into the full-colour ring instead of the screen
            if (cap) {
                ensureSr(ow, oh);
                GLES20.glBindFramebuffer(GLES20.GL_FRAMEBUFFER, srFbo[captureSlot]);
                GLES20.glViewport(0, 0, ow, oh);
            } else {
                beginScreen();
            }
            GLES20.glUseProgram(progCubic);
            GLES20.glActiveTexture(GLES20.GL_TEXTURE0);
            GLES20.glBindTexture(GLES20.GL_TEXTURE_2D, rgbTex);
            GLES20.glUniform1i(GLES20.glGetUniformLocation(progCubic, "ps0"), 0);
            GLES20.glUniform4f(GLES20.glGetUniformLocation(progCubic, "ViewportInfo"), 1f / ow, 1f / oh, ow, oh);
            GLES20.glUniform2f(GLES20.glGetUniformLocation(progCubic, "uOutStep"), 1f / surfW, 1f / surfH);
            GLES20.glUniform2f(GLES20.glGetUniformLocation(progCubic, "uAff"), 255f * eng.outQScale(), -eng.outQZp() * eng.outQScale());
            GLES20.glUniform1i(GLES20.glGetUniformLocation(progCubic, "uMode"), cap ? 0 : 1);
            GLES20.glUniform1i(GLES20.glGetUniformLocation(progCubic, "uPlanar"), eng.nchw ? 1 : 0);
            GLES20.glUniform1i(GLES20.glGetUniformLocation(progCubic, "uSigned"), eng.signed ? 1 : 0);
            GLES20.glUniform1i(GLES20.glGetUniformLocation(progCubic, "uFlipY"), cap ? 1 : 0);
            GLES20.glUniform1f(GLES20.glGetUniformLocation(progCubic, "uSharp"), 0f);
            drawQuad();
            if (cap) { srValid[captureSlot] = true; GLES20.glBindFramebuffer(GLES20.GL_FRAMEBUFFER, 0); GLES20.glViewport(0, 0, surfW, surfH); }
            GLES20.glUniform2f(GLES20.glGetUniformLocation(progCubic, "uAff"), 0f, 0f);
            GLES20.glUniform1i(GLES20.glGetUniformLocation(progCubic, "uPlanar"), 0);
            GLES20.glUniform1i(GLES20.glGetUniformLocation(progCubic, "uSigned"), 0);
            if (!cap) endScreen(); // after the uniform resets above, which need progCubic to still be current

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
        if (ringFbo[0] != 0 && fboW == w && fboH == h) { selectSlot(); return true; }
        for (int i = 0; i < 2; i++) {
            if (ringFbo[i] != 0) {
                GLES20.glDeleteFramebuffers(1, new int[]{ringFbo[i]}, 0);
                GLES20.glDeleteTextures(1, new int[]{ringTex[i]}, 0);
                ringFbo[i] = 0; ringTex[i] = 0;
            }
        }
        fbo = 0; fboTex = 0;
        try {
            for (int i = 0; i < 2; i++) { int[] a = makeFbo(w, h); ringFbo[i] = a[0]; ringTex[i] = a[1]; }
        } catch (IllegalStateException e) {
            Log.e(TAG, "Framebuffer incomplete for " + w + "x" + h, e);
            for (int i = 0; i < 2; i++) {
                if (ringFbo[i] != 0) { GLES20.glDeleteFramebuffers(1, new int[]{ringFbo[i]}, 0); GLES20.glDeleteTextures(1, new int[]{ringTex[i]}, 0); }
                ringFbo[i] = 0; ringTex[i] = 0;
            }
            GLES20.glBindFramebuffer(GLES20.GL_FRAMEBUFFER, 0);
            return false;
        }
        GLES20.glBindFramebuffer(GLES20.GL_FRAMEBUFFER, 0);
        cur = 0; selectSlot();
        fboW = w; fboH = h; fboDirty = true;
        srValid[0] = false; srValid[1] = false; havePrev = false; lastShown = -1; midShown = false;
        return true;
    }

    /** The history target for the temporal denoise, same size as the source frame. False if it can't be made. */
    private boolean ensureHist() {
        if (histFbo != 0 && histW == fboW && histH == fboH) return true;
        if (histFbo != 0) { GLES20.glDeleteFramebuffers(1, new int[]{histFbo}, 0); GLES20.glDeleteTextures(1, new int[]{histTex}, 0); }
        histFbo = 0; histTex = 0; histValid = false;
        try {
            int[] a = makeFbo(fboW, fboH);
            histFbo = a[0]; histTex = a[1]; histW = fboW; histH = fboH;
        } catch (IllegalStateException e) {
            Log.e(TAG, "History target failed: " + e.getMessage());
            histW = 0; histH = 0;
        }
        GLES20.glBindFramebuffer(GLES20.GL_FRAMEBUFFER, fbo); // makeFbo leaves its own target bound; the OES copy draws into fbo
        return histFbo != 0;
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
